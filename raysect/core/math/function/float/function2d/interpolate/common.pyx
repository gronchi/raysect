# cython: language_level=3

# Copyright (c) 2014-2025, Dr Alex Meakins, Raysect Project
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
#     1. Redistributions of source code must retain the above copyright notice,
#        this list of conditions and the following disclaimer.
#
#     2. Redistributions in binary form must reproduce the above copyright
#        notice, this list of conditions and the following disclaimer in the
#        documentation and/or other materials provided with the distribution.
#
#     3. Neither the name of the Raysect Project nor the names of its
#        contributors may be used to endorse or promote products derived from
#        this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

import numpy as np
cimport numpy as np
from cpython.mem cimport PyMem_Malloc, PyMem_Free
from libc.stdint cimport uint64_t
from libc.string cimport memset
from raysect.core.math.spatial.kdtree2d cimport Item2D, kdnode
from raysect.core.boundingbox cimport BoundingBox2D, new_boundingbox2d
from raysect.core.math.point cimport Point2D, new_point2d
from raysect.core.math.cython cimport barycentric_inside_triangle, barycentric_coords
cimport cython


cdef struct _EdgeSlot:
    uint64_t key
    np.int32_t tri
    np.int32_t edge
    np.int32_t tri2
    np.int32_t edge2

# bounding box is padded by a small amount to avoid numerical accuracy issues
cdef const double BOX_PADDING = 1e-6

# convenience defines
cdef enum:
    V1 = 0
    V2 = 1
    V3 = 2

    X = 0
    Y = 1


@cython.cdivision(True)
cdef inline void _barycentric_coords_inline(
    double v1x, double v1y, double v2x, double v2y,
    double v3x, double v3y, double px, double py,
    double *alpha, double *beta, double *gamma
) noexcept nogil:
    cdef double x1 = v1x - v3x
    cdef double x2 = v3x - v2x
    cdef double x3 = px - v3x
    cdef double y1 = v1y - v3y
    cdef double y2 = v2y - v3y
    cdef double y3 = py - v3y
    cdef double norm = 1.0 / (x1 * y2 + y1 * x2)
    alpha[0] = norm * (x2 * y3 + y2 * x3)
    beta[0] = norm * (x1 * y3 - y1 * x3)
    gamma[0] = 1.0 - alpha[0] - beta[0]


cdef class MeshKDTree2D(KDTree2DCore):

    def __cinit__(self):
        self._neighbors = NULL
        self._num_triangles = 0

    def __dealloc__(self):
        if self._neighbors != NULL:
            PyMem_Free(self._neighbors)
            self._neighbors = NULL

    def __init__(self, object vertices not None, object triangles not None):

        vertices = np.array(vertices, dtype=np.double, order='C')
        triangles = np.array(triangles, dtype=np.int32, order='C')

        # check dimensions are correct
        if vertices.ndim != 2 or vertices.shape[1] != 2:
            raise ValueError("The vertex array must have dimensions Nx2.")

        if triangles.ndim != 2 or triangles.shape[1] != 3:
            raise ValueError("The triangle array must have dimensions Mx3.")

        # check triangles contains only valid indices
        invalid = (triangles[:, 0:3] < 0) | (triangles[:, 0:3] >= vertices.shape[0])
        if invalid.any():
            raise ValueError("The triangle array references non-existent vertices.")

        # assign to internal attributes
        self._vertices = vertices
        self._triangles = triangles

        # assign to memory views
        self._vertices_mv = vertices
        self._triangles_mv = triangles

        # initialise hit state attributes
        self.triangle_id = -1
        self.i1 = -1
        self.i2 = -1
        self.i3 = -1
        self.alpha = 0.0
        self.beta = 0.0
        self.gamma = 0.0

        # kd-Tree init
        items = []
        for triangle in range(self._triangles.shape[0]):
            items.append(Item2D(triangle, self._generate_bounding_box(triangle)))
        super().__init__(items, max_depth=0, min_items=1, hit_cost=50.0, empty_bonus=0.2)

        # todo: (possible enhancement) check if triangles are overlapping?
        # (any non-owned vertex lying inside another triangle)

        # init cache
        self._cache_available = False
        self._cached_x = 0.0
        self._cached_y = 0.0
        self._cached_result = False
        self._in_empty_leaf = False
        self._empty_min_x = 0.0
        self._empty_max_x = 0.0
        self._empty_min_y = 0.0
        self._empty_max_y = 0.0
        self._in_leaf_cache = False
        self._cached_leaf_id = -1
        self._leaf_min_x = 0.0
        self._leaf_max_x = 0.0
        self._leaf_min_y = 0.0
        self._leaf_max_y = 0.0
        self._build_neighbors()

    def __getstate__(self):
        return self._triangles, self._vertices, super().__getstate__()

    def __setstate__(self, state):

        self._triangles, self._vertices, super_state = state
        super().__setstate__(super_state)

        # rebuild memory views
        self._vertices_mv = self._vertices
        self._triangles_mv = self._triangles

        # initialise hit state attributes
        self.triangle_id = -1
        self.i1 = -1
        self.i2 = -1
        self.i3 = -1
        self.alpha = 0.0
        self.beta = 0.0
        self.gamma = 0.0

        # initialise cache values
        self._cache_available = False
        self._cached_x = 0.0
        self._cached_y = 0.0
        self._cached_result = False
        self._in_empty_leaf = False
        self._empty_min_x = 0.0
        self._empty_max_x = 0.0
        self._empty_min_y = 0.0
        self._empty_max_y = 0.0
        self._in_leaf_cache = False
        self._cached_leaf_id = -1
        self._leaf_min_x = 0.0
        self._leaf_max_x = 0.0
        self._leaf_min_y = 0.0
        self._leaf_max_y = 0.0
        self._build_neighbors()

    def __reduce__(self):
        return self.__new__, (self.__class__, ), self.__getstate__()

    @cython.boundscheck(False)
    @cython.wraparound(False)
    @cython.initializedcheck(False)
    cdef void _build_neighbors(self) except *:
        cdef:
            np.int32_t n_tris = <np.int32_t> self._triangles.shape[0]
            const np.int32_t *tris
            np.int32_t *nbrs
            _EdgeSlot *slots
            uint64_t cap, mask, key, h
            np.int32_t tid, e, a, b, lo, hi, pt, pe, pt2, pe2
            int i

        if self._neighbors != NULL:
            PyMem_Free(self._neighbors)
            self._neighbors = NULL
        self._num_triangles = n_tris
        if n_tris <= 0:
            return

        nbrs = <np.int32_t *> PyMem_Malloc(sizeof(np.int32_t) * (<size_t> n_tris) * 3)
        if nbrs == NULL:
            raise MemoryError()
        for i in range(n_tris * 3):
            nbrs[i] = -1

        cap = 16
        while cap < (<uint64_t> n_tris) * 6:
            cap <<= 1
        mask = cap - 1

        slots = <_EdgeSlot *> PyMem_Malloc(sizeof(_EdgeSlot) * (<size_t> cap))
        if slots == NULL:
            PyMem_Free(nbrs)
            raise MemoryError()
        memset(slots, 0, sizeof(_EdgeSlot) * (<size_t> cap))

        tris = &self._triangles_mv[0, 0]
        for tid in range(n_tris):
            for e in range(3):
                if e == 0:
                    a = tris[tid * 3 + 1]
                    b = tris[tid * 3 + 2]
                elif e == 1:
                    a = tris[tid * 3 + 2]
                    b = tris[tid * 3 + 0]
                else:
                    a = tris[tid * 3 + 0]
                    b = tris[tid * 3 + 1]

                if a < b:
                    lo = a
                    hi = b
                else:
                    lo = b
                    hi = a
                key = (((<uint64_t> lo) << 32) | (<uint64_t> hi)) + 1
                h = ((key * <uint64_t>0x9e3779b97f4a7c15ULL) >> 24) & mask

                while True:
                    if slots[h].key == 0:
                        slots[h].key = key
                        slots[h].tri = tid
                        slots[h].edge = e
                        slots[h].tri2 = -1
                        slots[h].edge2 = -1
                        break
                    elif slots[h].key == key:
                        if slots[h].tri2 == -1:
                            # Second triangle sharing this edge: link both
                            pt = slots[h].tri
                            pe = slots[h].edge
                            nbrs[tid * 3 + e] = pt
                            nbrs[pt * 3 + pe] = tid
                            slots[h].tri2 = tid
                            slots[h].edge2 = e
                        elif slots[h].tri2 >= 0:
                            # Non-manifold edge (3+ triangles): unlink previous pair so KD-tree handles it
                            pt = slots[h].tri
                            pe = slots[h].edge
                            pt2 = slots[h].tri2
                            pe2 = slots[h].edge2
                            nbrs[pt * 3 + pe] = -1
                            nbrs[pt2 * 3 + pe2] = -1
                            slots[h].tri2 = -2
                        break
                    h = (h + 1) & mask

        PyMem_Free(slots)
        self._neighbors = nbrs

    @cython.boundscheck(False)
    @cython.wraparound(False)
    @cython.initializedcheck(False)
    cdef BoundingBox2D _generate_bounding_box(self, np.int32_t triangle):
        """
        Generates a bounding box for the specified triangle.

        A small degree of padding is added to the bounding box to provide the
        conservative bounds required by the watertight mesh algorithm.

        :param triangle: Triangle array index.
        :return: A BoundingBox2D object.
        """

        cdef:
            np.int32_t i1, i2, i3
            BoundingBox2D bbox

        i1 = self._triangles_mv[triangle, V1]
        i2 = self._triangles_mv[triangle, V2]
        i3 = self._triangles_mv[triangle, V3]

        bbox = new_boundingbox2d(
            new_point2d(
                min(self._vertices_mv[i1, X], self._vertices_mv[i2, X], self._vertices_mv[i3, X]),
                min(self._vertices_mv[i1, Y], self._vertices_mv[i2, Y], self._vertices_mv[i3, Y]),
            ),
            new_point2d(
                max(self._vertices_mv[i1, X], self._vertices_mv[i2, X], self._vertices_mv[i3, X]),
                max(self._vertices_mv[i1, Y], self._vertices_mv[i2, Y], self._vertices_mv[i3, Y]),
            ),
        )

        # The bounding box and triangle vertices may not align following coordinate
        # transforms in the water tight mesh algorithm, therefore a small bit of padding
        # is added to avoid numerical representation issues.
        bbox.pad(max(BOX_PADDING, bbox.largest_extent() * BOX_PADDING))

        return bbox

    @cython.boundscheck(False)
    @cython.wraparound(False)
    @cython.initializedcheck(False)
    cdef bint _is_contained_leaf(self, np.int32_t id, Point2D point):

        cdef:
            np.int32_t index, count, triangle, i1, i2, i3
            double alpha, beta, gamma
            double px = point.x
            double py = point.y
            const double *verts = &self._vertices_mv[0, 0]
            const np.int32_t *tris = &self._triangles_mv[0, 0]
            np.int32_t *items = self._nodes[id].items

        count = self._nodes[id].count
        for index in range(count):

            triangle = items[index]
            i1 = tris[triangle * 3]
            i2 = tris[triangle * 3 + 1]
            i3 = tris[triangle * 3 + 2]

            _barycentric_coords_inline(
                verts[i1 * 2], verts[i1 * 2 + 1],
                verts[i2 * 2], verts[i2 * 2 + 1],
                verts[i3 * 2], verts[i3 * 2 + 1],
                px, py, &alpha, &beta, &gamma
            )

            if alpha >= 0.0 and beta >= 0.0 and gamma >= 0.0:

                self.triangle_id = triangle
                self.i1 = i1
                self.i2 = i2
                self.i3 = i3
                self.alpha = alpha
                self.beta = beta
                self.gamma = gamma

                return True

        return False

    @cython.boundscheck(False)
    @cython.wraparound(False)
    @cython.initializedcheck(False)
    cdef bint is_contained_xy(self, double px, double py) noexcept:
        cdef:
            BoundingBox2D bounds
            kdnode *nodes
            np.int32_t id, node_type, index, count, triangle, i1, i2, i3
            np.int32_t cur_tri, prev_tri, next_tri, edge, hop
            np.int32_t *items
            const double *verts
            const np.int32_t *tris
            double alpha, beta, gamma
            double split, min_x, max_x, min_y, max_y

        if self._cache_available and px == self._cached_x and py == self._cached_y:
            return self._cached_result

        if self._in_empty_leaf:
            if self._empty_min_x <= px < self._empty_max_x and self._empty_min_y <= py < self._empty_max_y:
                self._cached_x = px
                self._cached_y = py
                return False
            self._in_empty_leaf = False

        bounds = self.bounds
        min_x = bounds.lower.x
        max_x = bounds.upper.x
        min_y = bounds.lower.y
        max_y = bounds.upper.y
        if px < min_x or px > max_x or py < min_y or py > max_y:
            self._cache_available = True
            self._cached_x = px
            self._cached_y = py
            self._cached_result = False
            self._in_leaf_cache = False
            return False

        verts = &self._vertices_mv[0, 0]

        # Coherent last-triangle + adjacency walk fast-path:
        # test the previous triangle first, and if exited across a shared edge,
        # walk up to 4 adjacent triangles before falling back to the KD-tree.
        if self._cache_available and self._cached_result:
            i1 = self.i1
            i2 = self.i2
            i3 = self.i3
            _barycentric_coords_inline(
                verts[i1 * 2], verts[i1 * 2 + 1],
                verts[i2 * 2], verts[i2 * 2 + 1],
                verts[i3 * 2], verts[i3 * 2 + 1],
                px, py, &alpha, &beta, &gamma
            )
            if alpha > 1e-12 and beta > 1e-12 and gamma > 1e-12:
                self.alpha = alpha
                self.beta = beta
                self.gamma = gamma
                self._cached_x = px
                self._cached_y = py
                return True

            if self._neighbors != NULL:
                tris = &self._triangles_mv[0, 0]
                cur_tri = self.triangle_id
                prev_tri = -1
                for hop in range(4):
                    if alpha <= beta and alpha <= gamma:
                        edge = 0
                    elif beta <= gamma:
                        edge = 1
                    else:
                        edge = 2
                    next_tri = self._neighbors[cur_tri * 3 + edge]
                    if next_tri < 0 or next_tri == prev_tri:
                        break
                    prev_tri = cur_tri
                    cur_tri = next_tri
                    i1 = tris[cur_tri * 3]
                    i2 = tris[cur_tri * 3 + 1]
                    i3 = tris[cur_tri * 3 + 2]
                    _barycentric_coords_inline(
                        verts[i1 * 2], verts[i1 * 2 + 1],
                        verts[i2 * 2], verts[i2 * 2 + 1],
                        verts[i3 * 2], verts[i3 * 2 + 1],
                        px, py, &alpha, &beta, &gamma
                    )
                    if alpha > 1e-12 and beta > 1e-12 and gamma > 1e-12:
                        self.triangle_id = cur_tri
                        self.i1 = i1
                        self.i2 = i2
                        self.i3 = i3
                        self.alpha = alpha
                        self.beta = beta
                        self.gamma = gamma
                        self._cached_x = px
                        self._cached_y = py
                        return True

        # Cached non-empty leaf coherence fast-path: skip KD-tree walk if still in same leaf box
        if self._in_leaf_cache:
            if self._leaf_min_x <= px < self._leaf_max_x and self._leaf_min_y <= py < self._leaf_max_y:
                id = self._cached_leaf_id
                count = self._nodes[id].count
                if count > 0:
                    items = self._nodes[id].items
                    tris = &self._triangles_mv[0, 0]
                    for index in range(count):
                        triangle = items[index]
                        i1 = tris[triangle * 3]
                        i2 = tris[triangle * 3 + 1]
                        i3 = tris[triangle * 3 + 2]
                        _barycentric_coords_inline(
                            verts[i1 * 2], verts[i1 * 2 + 1],
                            verts[i2 * 2], verts[i2 * 2 + 1],
                            verts[i3 * 2], verts[i3 * 2 + 1],
                            px, py, &alpha, &beta, &gamma
                        )
                        if alpha >= 0.0 and beta >= 0.0 and gamma >= 0.0:
                            self.triangle_id = triangle
                            self.i1 = i1
                            self.i2 = i2
                            self.i3 = i3
                            self.alpha = alpha
                            self.beta = beta
                            self.gamma = gamma
                            self._cache_available = True
                            self._cached_x = px
                            self._cached_y = py
                            self._cached_result = True
                            self._in_leaf_cache = False
                            return True
                self._cache_available = True
                self._cached_x = px
                self._cached_y = py
                self._cached_result = False
                return False
            self._in_leaf_cache = False

        # Inlined 2D KD-tree branch traversal with leaf bounds tracking
        nodes = self._nodes
        id = 0
        node_type = nodes[0].type
        while node_type != -1:
            split = nodes[id].split
            if node_type == 0:
                if px < split:
                    max_x = split
                    id += 1
                else:
                    min_x = split
                    id = nodes[id].count
            else:
                if py < split:
                    max_y = split
                    id += 1
                else:
                    min_y = split
                    id = nodes[id].count
            node_type = nodes[id].type

        # Inlined leaf triangle containment check
        count = nodes[id].count
        if count > 0:
            items = nodes[id].items
            tris = &self._triangles_mv[0, 0]
            for index in range(count):
                triangle = items[index]
                i1 = tris[triangle * 3]
                i2 = tris[triangle * 3 + 1]
                i3 = tris[triangle * 3 + 2]
                _barycentric_coords_inline(
                    verts[i1 * 2], verts[i1 * 2 + 1],
                    verts[i2 * 2], verts[i2 * 2 + 1],
                    verts[i3 * 2], verts[i3 * 2 + 1],
                    px, py, &alpha, &beta, &gamma
                )
                if alpha >= 0.0 and beta >= 0.0 and gamma >= 0.0:
                    self.triangle_id = triangle
                    self.i1 = i1
                    self.i2 = i2
                    self.i3 = i3
                    self.alpha = alpha
                    self.beta = beta
                    self.gamma = gamma
                    self._cache_available = True
                    self._cached_x = px
                    self._cached_y = py
                    self._cached_result = True
                    self._in_leaf_cache = False
                    return True
            if px < max_x and py < max_y:
                self._in_leaf_cache = True
                self._cached_leaf_id = id
                self._leaf_min_x = min_x
                self._leaf_max_x = max_x
                self._leaf_min_y = min_y
                self._leaf_max_y = max_y
        elif px < max_x and py < max_y:
            self._in_empty_leaf = True
            self._empty_min_x = min_x
            self._empty_max_x = max_x
            self._empty_min_y = min_y
            self._empty_max_y = max_y

        self._cache_available = True
        self._cached_x = px
        self._cached_y = py
        self._cached_result = False
        return False

    @cython.boundscheck(False)
    @cython.wraparound(False)
    @cython.initializedcheck(False)
    cpdef bint is_contained(self, Point2D point):
        """
        Traverses the kd-Tree to identify if the point is contained by an item.
        :param Point2D point: A Point2D object.
        :return: True if the point lies inside an item, false otherwise.
        """

        return self.is_contained_xy(point.x, point.y)
