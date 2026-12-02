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

import io
import struct

from raysect.core.boundingbox cimport new_boundingbox3d, _bbox_intersect_inline, _bbox_contains_inline
from cpython.mem cimport PyMem_Malloc, PyMem_Realloc, PyMem_Free
from cpython.bytes cimport PyBytes_AsString
from libc.stdlib cimport qsort
from libc.stdint cimport int32_t
from libc.math cimport log, ceil
cimport cython


# constants
cdef enum:

    # this number of nodes will be pre-allocated when the kd-tree is initially created
    INITIAL_NODE_COUNT = 128

    # friendly name for first node
    ROOT_NODE = 0

    # node types
    LEAF = -1    # leaf node
    X_AXIS = 0  # branch, x-axis split
    Y_AXIS = 1  # branch, y-axis split
    Z_AXIS = 2  # branch, z-axis split


cdef class Item3D:
    """
    Item3D class. Represents an item to place into the kd-tree.

    The id should be a unique integer value identifying an external object.
    For example the id could be the index into an array of polygon objects.
    The id values are stored in the kd-tree and returned by the hit() or
    contains() methods.

    A bounding box associated with the item defines the spatial extent of the
    item along each axis. This data is used to place the items in the tree.

    :param id: An integer item id.
    :param box: A BoundingBox3D object defining the item's spatial extent.
    """

    def __init__(self, int32_t id, BoundingBox3D box):

        self.id = id
        self.box = box


cdef int _edge_compare(const void *p1, const void *p2) nogil:

    cdef edge e1, e2

    e1 = (<edge *> p1)[0]
    e2 = (<edge *> p2)[0]

    # lower edge must always be encountered first
    # break tie by ensuring lower extent sorted before upper edge
    if e1.value == e2.value:
        if e2.is_upper_edge:
            return -1
        else:
            return 1

    if e1.value < e2.value:
        return -1
    else:
        return 1


cdef inline bint _edge_less(const edge *a, const edge *b) noexcept nogil:
    if a.value != b.value:
        return a.value < b.value
    return (not a.is_upper_edge) and b.is_upper_edge


cdef inline void _insertion_sort_edges(edge *arr, int32_t n) noexcept nogil:
    cdef int32_t i, j
    cdef edge key
    for i in range(1, n):
        key = arr[i]
        j = i - 1
        while j >= 0 and _edge_less(&key, &arr[j]):
            arr[j + 1] = arr[j]
            j -= 1
        arr[j + 1] = key


cdef void _heapsort_edges(edge *arr, int32_t n) noexcept nogil:
    cdef int32_t start, end, root, child
    cdef edge tmp
    start = (n - 2) >> 1
    while start >= 0:
        root = start
        while (root << 1) + 1 < n:
            child = (root << 1) + 1
            if child + 1 < n and _edge_less(&arr[child], &arr[child + 1]):
                child += 1
            if _edge_less(&arr[root], &arr[child]):
                tmp = arr[root]
                arr[root] = arr[child]
                arr[child] = tmp
                root = child
            else:
                break
        start -= 1

    end = n - 1
    while end > 0:
        tmp = arr[end]
        arr[end] = arr[0]
        arr[0] = tmp
        root = 0
        while (root << 1) + 1 < end:
            child = (root << 1) + 1
            if child + 1 < end and _edge_less(&arr[child], &arr[child + 1]):
                child += 1
            if _edge_less(&arr[root], &arr[child]):
                tmp = arr[root]
                arr[root] = arr[child]
                arr[child] = tmp
                root = child
            else:
                break
        end -= 1


cdef void _introsort_edges(edge *arr, int32_t n, int32_t depth_limit) noexcept nogil:
    cdef int32_t i, j, mid
    cdef edge pivot, tmp
    while n > 24:
        if depth_limit == 0:
            _heapsort_edges(arr, n)
            return
        depth_limit -= 1
        mid = n >> 1
        if _edge_less(&arr[mid], &arr[0]):
            tmp = arr[0]; arr[0] = arr[mid]; arr[mid] = tmp
        if _edge_less(&arr[n - 1], &arr[0]):
            tmp = arr[0]; arr[0] = arr[n - 1]; arr[n - 1] = tmp
        if _edge_less(&arr[n - 1], &arr[mid]):
            tmp = arr[mid]; arr[mid] = arr[n - 1]; arr[n - 1] = tmp
        pivot = arr[mid]
        i = -1
        j = n
        while True:
            i += 1
            while _edge_less(&arr[i], &pivot):
                i += 1
            j -= 1
            while _edge_less(&pivot, &arr[j]):
                j -= 1
            if i >= j:
                break
            tmp = arr[i]; arr[i] = arr[j]; arr[j] = tmp
        if j + 1 < n - (j + 1):
            _introsort_edges(arr, j + 1, depth_limit)
            arr += j + 1
            n -= j + 1
        else:
            _introsort_edges(arr + j + 1, n - (j + 1), depth_limit)
            n = j + 1
    if n > 1:
        _insertion_sort_edges(arr, n)


cdef inline void _sort_edges(edge *arr, int32_t n) noexcept nogil:
    cdef int32_t depth_limit = 0, tmp = n
    while tmp > 1:
        tmp >>= 1
        depth_limit += 1
    _introsort_edges(arr, n, depth_limit * 2)


@cython.cdivision(True)
cdef int32_t _build_kdtree3d_c(
    KDTree3DCore tree,
    const double *item_boxes,
    const int32_t *item_ids,
    int32_t *indices,
    int32_t count,
    edge *edges_buf,
    double lx, double ly, double lz,
    double ux, double uy, double uz,
    int32_t depth,
) except -1:
    cdef:
        int32_t id, upper_id, i, idx, num_edges, lower_count, upper_count
        int32_t longest_axis, axis_iter, axis, best_axis
        int32_t lower_len, upper_len, li, ui
        int32_t *lower_indices = NULL
        int32_t *upper_indices = NULL
        double dx, dy, dz, ex, ey, ez, largest_ext
        double b_lo, b_hi, other_sum, other_prod, recip_total_sa
        double split, lower_sa, upper_sa, bonus, cost
        double best_cost, best_split
        double hit_cost = tree._hit_cost
        double empty_bonus = tree._empty_bonus
        bint is_leaf

    if depth == tree._max_depth or count <= tree._min_items:
        id = tree._new_node()
        tree._nodes[id].type = LEAF
        tree._nodes[id].count = count
        if count > 0:
            tree._nodes[id].items = <int32_t *> PyMem_Malloc(sizeof(int32_t) * count)
            if not tree._nodes[id].items:
                raise MemoryError()
            for i in range(count):
                tree._nodes[id].items[i] = item_ids[indices[i]]
        return id

    best_cost = count * hit_cost
    best_split = 0.0
    best_axis = -1
    is_leaf = True

    dx = ux - lx
    dy = uy - ly
    dz = uz - lz
    if (dx * dy + dx * dz + dy * dz) <= 0.0:
        id = tree._new_node()
        tree._nodes[id].type = LEAF
        tree._nodes[id].count = count
        if count > 0:
            tree._nodes[id].items = <int32_t *> PyMem_Malloc(sizeof(int32_t) * count)
            if not tree._nodes[id].items:
                raise MemoryError()
            for i in range(count):
                tree._nodes[id].items[i] = item_ids[indices[i]]
        return id
    recip_total_sa = 1.0 / (2.0 * (dx * dy + dx * dz + dy * dz))

    ex = dx if dx > 0.0 else 0.0
    ey = dy if dy > 0.0 else 0.0
    ez = dz if dz > 0.0 else 0.0
    longest_axis = 0
    largest_ext = ex
    if ey > largest_ext:
        longest_axis = 1
        largest_ext = ey
    if ez > largest_ext:
        longest_axis = 2

    num_edges = count * 2

    for axis_iter in range(3):
        axis = (longest_axis + axis_iter) % 3
        if axis == 0:
            b_lo = lx; b_hi = ux; other_sum = dy + dz; other_prod = dy * dz
        elif axis == 1:
            b_lo = ly; b_hi = uy; other_sum = dx + dz; other_prod = dx * dz
        else:
            b_lo = lz; b_hi = uz; other_sum = dx + dy; other_prod = dx * dy

        for i in range(count):
            idx = indices[i] * 6
            edges_buf[2 * i].is_upper_edge = False
            edges_buf[2 * i].value = item_boxes[idx + axis]
            edges_buf[2 * i + 1].is_upper_edge = True
            edges_buf[2 * i + 1].value = item_boxes[idx + 3 + axis]

        _sort_edges(edges_buf, num_edges)

        lower_count = 0
        upper_count = count

        for i in range(num_edges):
            if edges_buf[i].is_upper_edge:
                upper_count -= 1

            split = edges_buf[i].value
            if b_lo < split < b_hi:
                lower_sa = 2.0 * (other_prod + (split - b_lo) * other_sum)
                upper_sa = 2.0 * (other_prod + (b_hi - split) * other_sum)

                bonus = 1.0 - empty_bonus if (lower_count == 0 or upper_count == 0) else 1.0
                cost = 1.0 + bonus * (lower_sa * lower_count + upper_sa * upper_count) * recip_total_sa * hit_cost

                if cost < best_cost:
                    best_cost = cost
                    best_split = split
                    best_axis = axis
                    is_leaf = False

            if not edges_buf[i].is_upper_edge:
                lower_count += 1

        if not is_leaf:
            break

    if is_leaf:
        id = tree._new_node()
        tree._nodes[id].type = LEAF
        tree._nodes[id].count = count
        if count > 0:
            tree._nodes[id].items = <int32_t *> PyMem_Malloc(sizeof(int32_t) * count)
            if not tree._nodes[id].items:
                raise MemoryError()
            for i in range(count):
                tree._nodes[id].items[i] = item_ids[indices[i]]
        return id

    lower_len = 0
    upper_len = 0
    for i in range(count):
        idx = indices[i] * 6
        if item_boxes[idx + best_axis] < best_split:
            lower_len += 1
        if item_boxes[idx + 3 + best_axis] > best_split:
            upper_len += 1

    if lower_len > 0:
        lower_indices = <int32_t *> PyMem_Malloc(sizeof(int32_t) * lower_len)
        if not lower_indices:
            raise MemoryError()
    if upper_len > 0:
        upper_indices = <int32_t *> PyMem_Malloc(sizeof(int32_t) * upper_len)
        if not upper_indices:
            if lower_indices != NULL:
                PyMem_Free(lower_indices)
            raise MemoryError()

    li = 0
    ui = 0
    for i in range(count):
        idx = indices[i] * 6
        if item_boxes[idx + best_axis] < best_split:
            lower_indices[li] = indices[i]
            li += 1
        if item_boxes[idx + 3 + best_axis] > best_split:
            upper_indices[ui] = indices[i]
            ui += 1

    try:
        id = tree._new_node()

        if best_axis == 0:
            _build_kdtree3d_c(tree, item_boxes, item_ids, lower_indices, lower_len, edges_buf, lx, ly, lz, best_split, uy, uz, depth + 1)
        elif best_axis == 1:
            _build_kdtree3d_c(tree, item_boxes, item_ids, lower_indices, lower_len, edges_buf, lx, ly, lz, ux, best_split, uz, depth + 1)
        else:
            _build_kdtree3d_c(tree, item_boxes, item_ids, lower_indices, lower_len, edges_buf, lx, ly, lz, ux, uy, best_split, depth + 1)

        if lower_indices != NULL:
            PyMem_Free(lower_indices)
            lower_indices = NULL

        if best_axis == 0:
            upper_id = _build_kdtree3d_c(tree, item_boxes, item_ids, upper_indices, upper_len, edges_buf, best_split, ly, lz, ux, uy, uz, depth + 1)
        elif best_axis == 1:
            upper_id = _build_kdtree3d_c(tree, item_boxes, item_ids, upper_indices, upper_len, edges_buf, lx, best_split, lz, ux, uy, uz, depth + 1)
        else:
            upper_id = _build_kdtree3d_c(tree, item_boxes, item_ids, upper_indices, upper_len, edges_buf, lx, ly, best_split, ux, uy, uz, depth + 1)
    finally:
        if lower_indices != NULL:
            PyMem_Free(lower_indices)
        if upper_indices != NULL:
            PyMem_Free(upper_indices)

    tree._nodes[id].count = upper_id
    tree._nodes[id].type = best_axis
    tree._nodes[id].split = best_split
    return id


@cython.cdivision(True)
cdef bint _kdtree_trace_node(KDTree3DCore self, int32_t id, Ray ray, double min_range, double max_range):

    cdef:
        kdnode *nodes = self._nodes
        double *orig = &ray.origin.x
        double *dir_val = &ray.direction.x
        int32_t axis, lower_id, upper_id, near_id, far_id
        double split, origin, direction, plane_distance

    while nodes[id].type != LEAF:
        axis = nodes[id].type
        split = nodes[id].split
        lower_id = id + 1
        upper_id = nodes[id].count

        origin = orig[axis]
        direction = dir_val[axis]

        if direction == 0.0:
            if origin < split:
                id = lower_id
            else:
                id = upper_id
        else:
            plane_distance = (split - origin) / direction

            if origin < split or (origin == split and direction < 0.0):
                near_id = lower_id
                far_id = upper_id
            else:
                near_id = upper_id
                far_id = lower_id

            if plane_distance > max_range or plane_distance <= 0.0:
                id = near_id
            elif plane_distance < min_range:
                id = far_id
            else:
                if _kdtree_trace_node(self, near_id, ray, min_range, plane_distance):
                    return True
                id = far_id
                min_range = plane_distance

    return self._trace_leaf(id, ray, max_range)


cdef class KDTree3DCore:
    """
    Implements a 3D kd-tree for items with finite extents.

    This is a Cython abstract base class. It cannot be directly extended in
    Python due to the need to implement cdef methods _items_containing_leaf() and
     _trace_leaf(). Use the KDTree3D wrapper class if extending from Python.

    :param items: A list of Items.
    :param max_depth: The maximum tree depth (automatic if set to 0, default is 0).
    :param min_items: The item count threshold for forcing creation of a new leaf node (default 1).
    :param hit_cost: The relative computational cost of item hit evaluations vs kd-tree traversal (default 20.0).
    :param empty_bonus: The bonus applied to node splits that generate empty leaves (default 0.2).
    """

    def __cinit__(self):

        self._nodes = NULL
        self._allocated_nodes = 0
        self._next_node = 0

    @cython.boundscheck(False)
    @cython.wraparound(False)
    def __init__(self, list items, int32_t max_depth=0, int32_t min_items=1, double hit_cost=20.0, double empty_bonus=0.2):

        cdef:
            Item3D item
            int32_t n_items, i
            double *item_boxes = NULL
            int32_t *item_ids = NULL
            int32_t *root_indices = NULL
            edge *edges_buf = NULL
            BoundingBox3D box

        # sanity check
        if empty_bonus < 0.0 or empty_bonus > 1.0:
            raise ValueError("The empty_bonus cost modifier must lie in the range [0.0, 1.0].")
        self._empty_bonus = empty_bonus

        # clamp other parameters
        self._max_depth = max(0, max_depth)
        self._min_items = max(1, min_items)
        self._hit_cost = max(1.0, hit_cost)

        n_items = <int32_t> len(items)

        # if max depth is set to zero, automatically calculate a reasonable depth
        # tree depth is set to the value suggested in "Physically Based Rendering From Theory to
        # Implementation 2nd Edition", Matt Phar and Greg Humphreys, Morgan Kaufmann 2010, p232
        if self._max_depth == 0:
            self._max_depth = <int32_t> ceil(8 + 1.3 * log(n_items))

        # calculate kd-tree bounds
        self.bounds = BoundingBox3D()
        if n_items == 0:
            self._new_leaf(items)
            return

        item_boxes = <double *> PyMem_Malloc(sizeof(double) * n_items * 6)
        item_ids = <int32_t *> PyMem_Malloc(sizeof(int32_t) * n_items)
        root_indices = <int32_t *> PyMem_Malloc(sizeof(int32_t) * n_items)
        edges_buf = <edge *> PyMem_Malloc(sizeof(edge) * n_items * 2)
        if not item_boxes or not item_ids or not root_indices or not edges_buf:
            if item_boxes != NULL: PyMem_Free(item_boxes)
            if item_ids != NULL: PyMem_Free(item_ids)
            if root_indices != NULL: PyMem_Free(root_indices)
            if edges_buf != NULL: PyMem_Free(edges_buf)
            raise MemoryError()

        try:
            for i in range(n_items):
                item = <Item3D> items[i]
                box = item.box
                self.bounds.union(box)
                item_ids[i] = item.id
                root_indices[i] = i
                item_boxes[i * 6] = box.lower.x
                item_boxes[i * 6 + 1] = box.lower.y
                item_boxes[i * 6 + 2] = box.lower.z
                item_boxes[i * 6 + 3] = box.upper.x
                item_boxes[i * 6 + 4] = box.upper.y
                item_boxes[i * 6 + 5] = box.upper.z

            _build_kdtree3d_c(
                self, item_boxes, item_ids, root_indices, n_items, edges_buf,
                self.bounds.lower.x, self.bounds.lower.y, self.bounds.lower.z,
                self.bounds.upper.x, self.bounds.upper.y, self.bounds.upper.z,
                0
            )
        finally:
            PyMem_Free(item_boxes)
            PyMem_Free(item_ids)
            PyMem_Free(root_indices)
            PyMem_Free(edges_buf)

    def __getstate__(self):
        state = io.BytesIO()
        self.save(state)
        return state.getvalue()

    def __setstate__(self, state):
        self.load(io.BytesIO(state))

    def __reduce__(self):
        return self.__new__, (self.__class__, ), self.__getstate__()

    cdef int32_t _build(self, list items, BoundingBox3D bounds, int32_t depth=0):
        """
        Extends the kd-Tree by creating a new node.

        Attempts to partition space for efficient traversal.

        :param items: A list of items.
        :param bounds: A BoundingBox3D defining the node bounds.
        :param depth: The current tree depth.
        :return: The id (index) of the generated node.
        """

        if depth == self._max_depth or len(items) <= self._min_items:
            return self._new_leaf(items)

        # attempt to identify a suitable node split
        split_solution = self._split(items, bounds)

        # split solution found?
        if split_solution is None:
            return self._new_leaf(items)
        else:
            return self._new_branch(split_solution, depth)

    @cython.boundscheck(False)
    @cython.wraparound(False)
    @cython.cdivision(True)
    cdef tuple _split(self, list items, BoundingBox3D bounds):
        """
        Attempts to locate a split solution that minimises the cost of traversing the node.

        The cost of the node traversal is evaluated using the Surface Area Heuristic (SAH) method.

        :param items: A list of items.
        :param bounds: A BoundingBox3D defining the node bounds.
        :return: A tuple containing the split solution or None if a split solution is not found.
        """

        cdef:
            double split, bonus, cost
            bint is_leaf
            int32_t longest_axis, axis, axis_iter
            double best_cost, best_split
            int32_t best_axis
            edge *edges = NULL
            int32_t index, num_edges
            int32_t lower_count, upper_count
            double recip_total_sa, lower_sa, upper_sa
            double dx, dy, dz, b_lo, b_hi, other_sum, other_prod
            list lower_items, upper_items
            Item3D item

        # store cost of leaf as current best solution
        best_cost = len(items) * self._hit_cost
        best_split = 0
        best_axis = -1
        is_leaf = True

        # cache reciprocal of node's surface area and extents
        dx = bounds.upper.x - bounds.lower.x
        dy = bounds.upper.y - bounds.lower.y
        dz = bounds.upper.z - bounds.lower.z
        recip_total_sa = 1.0 / (2.0 * (dx * dy + dx * dz + dy * dz))

        # search for a solution along the longest axis first
        # if a split isn't found, then try the other axes
        longest_axis = bounds.largest_axis()
        for axis_iter in range(3):
            axis = (longest_axis + axis_iter) % 3
            if axis == 0:
                b_lo = bounds.lower.x; b_hi = bounds.upper.x; other_sum = dy + dz; other_prod = dy * dz
            elif axis == 1:
                b_lo = bounds.lower.y; b_hi = bounds.upper.y; other_sum = dx + dz; other_prod = dx * dz
            else:
                b_lo = bounds.lower.z; b_hi = bounds.upper.z; other_sum = dx + dy; other_prod = dx * dy

            # obtain sorted list of candidate edges along chosen axis
            self._get_edges(items, axis, &num_edges, &edges)

            # cache item counts in lower and upper volumes for speed
            lower_count = 0
            upper_count = len(items)

            # scan through candidate edges from lowest to highest
            for index in range(num_edges):

                # update item counts for upper volume
                if edges[index].is_upper_edge:
                    upper_count -= 1

                # a split on the node boundary serves no useful purpose
                # only consider edges that lie inside the node bounds
                split = edges[index].value
                if b_lo < split < b_hi:

                    # calculate surface area of split volumes without allocating BoundingBox3D
                    lower_sa = 2.0 * (other_prod + (split - b_lo) * other_sum)
                    upper_sa = 2.0 * (other_prod + (b_hi - split) * other_sum)

                    # is there an empty bonus?
                    bonus = 1.0
                    if lower_count == 0 or upper_count == 0:
                        bonus -= self._empty_bonus

                    # calculate SAH cost
                    cost = 1 + bonus * (lower_sa * lower_count + upper_sa * upper_count) * recip_total_sa * self._hit_cost

                    # has a better split been found?
                    if cost < best_cost:
                        best_cost = cost
                        best_split = split
                        best_axis = axis
                        is_leaf = False

                # update item counts for lower volume
                if not edges[index].is_upper_edge:
                    lower_count += 1

            # clean up edges memory
            self._free_edges(&edges)

            # stop searching through axes if we have found a reasonable split solution
            if not is_leaf:
                break

        if is_leaf:
            return None

        # using cached values split items into two lists
        # note the split boundary is defined as lying in the upper node
        lower_items = []
        upper_items = []
        for item in items:

            # is the item present in the lower node?
            if item.box.lower.get_index(best_axis) < best_split:
                lower_items.append(item)

            # is the item present in the upper node?
            if item.box.upper.get_index(best_axis) > best_split:
                upper_items.append(item)

        # construct bounding boxes that enclose the lower and upper nodes
        lower_bounds = self._get_lower_bounds(bounds, best_split, best_axis)
        upper_bounds = self._get_upper_bounds(bounds, best_split, best_axis)

        return best_axis, best_split, lower_items, lower_bounds, upper_items, upper_bounds

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cdef void _get_edges(self, list items, int32_t axis, int32_t *num_edges, edge **edges_ptr):
        """
        Generates a sorted list of edges along the specified axis.

        :param items: A list of items.
        :param axis: The axis to split along.
        :param num_edges: Pointer to number of edges (returned).
        :param edges_ptr: Pointer to array of edges (returned).
        """

        cdef:
            int32_t count, index, lower_index, upper_index
            Item3D item
            edge *edges

        # allocate edge array
        count = len(items) * 2
        edges = <edge *> PyMem_Malloc(sizeof(edge) * count)
        if not edges:
            raise MemoryError()

        # populate
        for index, item in enumerate(items):

            lower_index = 2 * index
            upper_index = lower_index + 1

            # lower edge
            edges[lower_index].is_upper_edge = False
            edges[lower_index].value = item.box.lower.get_index(axis)

            # upper edge
            edges[upper_index].is_upper_edge = True
            edges[upper_index].value = item.box.upper.get_index(axis)

        # sort
        qsort(<void *> edges, count, sizeof(edge), _edge_compare)

        # return
        num_edges[0] = count
        edges_ptr[0] = edges

    cdef void _free_edges(self, edge **edges_ptr):
        """
        Free allocated edge array.

        :param edges_ptr: Pointer to array of edges.
        """

        PyMem_Free(edges_ptr[0])

    cdef BoundingBox3D _get_lower_bounds(self, BoundingBox3D bounds, double split, int32_t axis):
        """
        Returns the lower box generated when the node bounding box is split.

        :param bounds: A BoundingBox3D defining the node bounds.
        :param split: The value along the axis at which to split.
        :param axis: The axis to split along.
        :return: A bounding box defining the lower bounds.
        """

        cdef Point3D upper
        upper = bounds.upper.copy()
        upper.set_index(axis, split)
        return new_boundingbox3d(bounds.lower.copy(), upper)

    cdef BoundingBox3D _get_upper_bounds(self, BoundingBox3D bounds, double split, int32_t axis):
        """
        Returns the upper box generated when the node bounding box is split.

        :param bounds: A BoundingBox3D defining the node bounds.
        :param split: The value along the axis at which to split.
        :param axis: The axis to split along.
        :return: A bounding box defining the upper bounds.
        """

        cdef Point3D lower
        lower = bounds.lower.copy()
        lower.set_index(axis, split)
        return new_boundingbox3d(lower, bounds.upper.copy())

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cdef int32_t _new_leaf(self, list items):
        """
        Adds a new leaf node to the kd-Tree and populates it.

        :param items: The items to add to the leaf node.
        :return: The id (index) of the generated node.
        """

        cdef int32_t id, count, index

        count = len(items)

        id = self._new_node()
        self._nodes[id].type = LEAF
        self._nodes[id].count = count
        if count > 0:
            self._nodes[id].items = <int32_t *> PyMem_Malloc(sizeof(int32_t) * count)
            if not self._nodes[id].items:
                raise MemoryError()

            for index in range(count):
                self._nodes[id].items[index] = (<Item3D> items[index]).id

        return id

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cdef int32_t _new_branch(self, tuple split_solution, int32_t depth):
        """
        Adds a new branch node to the kd-Tree and populates it.

        :param split_solution: A tuple containing the split solution.
        :param depth: The current tree depth.
        :return: The id (index) of the generated node.
        """

        cdef:
            int32_t id, upper_id
            int32_t axis
            double split
            list lower_items, upper_items
            BoundingBox3D lower_bounds,  upper_bounds

        id = self._new_node()

        # unpack split solution
        axis, split, lower_items, lower_bounds, upper_items, upper_bounds = split_solution

        # recursively build lower and upper nodes
        # the lower node is always the next node in the list
        # the upper node may be an arbitrary distance along the list
        # we store the upper node id in count for future evaluation
        self._build(lower_items, lower_bounds, depth + 1)
        upper_id = self._build(upper_items, upper_bounds, depth + 1)

        # WARNING: Don't "optimise" this code by writing self._nodes[id].count = self._build(...)
        # it appears that the self._nodes[id] is de-referenced *before* the call to _build() and
        # subsequent assignment to count. If a realloc occurs during the execution of the build
        # call, the de-referenced address will become stale and access with cause a segfault.
        # This was a forking *NIGHTMARE* to debug!
        self._nodes[id].count = upper_id
        self._nodes[id].type = axis
        self._nodes[id].split = split

        return id

    cdef int32_t _new_node(self):
        """
        Adds a new, empty node to the kd-Tree.

        :return: The id (index) of the generated node.
        """

        cdef:
            kdnode *new_nodes = NULL
            int32_t id, new_size

        # have we exhausted the allocated memory?
        if self._next_node == self._allocated_nodes:

            # double allocated memory
            new_size = max(INITIAL_NODE_COUNT, self._allocated_nodes * 2)
            new_nodes = <kdnode *> PyMem_Realloc(self._nodes, sizeof(kdnode) * new_size)
            if not new_nodes:
                raise MemoryError()

            self._nodes = new_nodes
            self._allocated_nodes = new_size

        id = self._next_node
        self._next_node += 1
        return id

    cpdef bint is_contained(self, Point3D point):
        """
        Traverses the kd-Tree to identify if the point is contained by an any item.

        :param point: A Point3D object.
        :return: True if the point lies inside an item, false otherwise.
        """

        return self._is_contained(point)

    cdef bint _is_contained(self, Point3D point):
        """
        Starts contains traversal of the kd-Tree.

        :param point: A Point3D object.
        :return: True if the point lies inside an item, false otherwise.
        """

        cdef:
            int32_t id = ROOT_NODE
            kdnode *nodes = self._nodes
            double *pt = &point.x

        # exit early if point is not inside bounds of the kd-Tree
        if not _bbox_contains_inline(self.bounds, point):
            return False

        while nodes[id].type != LEAF:
            if pt[nodes[id].type] < nodes[id].split:
                id += 1
            else:
                id = nodes[id].count

        return self._is_contained_leaf(id, point)

    cdef bint _is_contained_node(self, int32_t id, Point3D point):
        """
        Dispatches contains point look-ups to the relevant node handler.

        :param id: Index of node in node array.
        :param point: Point3D to evaluate.
        :return: True if the point lies inside an item, false otherwise.
        """

        cdef:
            kdnode *nodes = self._nodes
            double *pt = &point.x

        while nodes[id].type != LEAF:
            if pt[nodes[id].type] < nodes[id].split:
                id += 1
            else:
                id = nodes[id].count

        return self._is_contained_leaf(id, point)

    cdef bint _is_contained_branch(self, int32_t id, Point3D point):
        """
        Locates the kd-Tree node containing the point.

        :param id: Index of node in node array.
        :param point: Point3D to evaluate.
        :return: True if the point lies inside an item, false otherwise.
        """

        cdef:
            int32_t axis
            double split
            int32_t lower_id, upper_id

        # unpack branch kdnode
        # notes:
        #  * the branch type enumeration is the same as axis index
        #  * the lower_id is always the next node in the array
        #  * the upper_id is stored in the count attribute
        axis = self._nodes[id].type
        split = self._nodes[id].split
        lower_id = id + 1
        upper_id = self._nodes[id].count

        if point.get_index(axis) < split:
            return self._is_contained_node(lower_id, point)
        else:
            return self._is_contained_node(upper_id, point)

    cdef bint _is_contained_leaf(self, int32_t id, Point3D point):
        """
        Tests each item in the node to identify if they enclose the point.

        This is a virtual method and must be implemented in a derived class if
        the identification of an item enclosing a point is required. This method
        must return True is the point lies inside an item or False otherwise.

        Derived classes may need to wish to return additional information about
        the enclosing item(s). This can be done by setting object attributes
        prior to returning. Any attributes set when _is_contained_leaf() returns
        are guaranteed not to be further modified.

        :param id: Index of node in node array.
        :param point: Point3D to evaluate.
        :return: True if the point lies inside an item, false otherwise.
        """

        # virtual function that must be implemented by derived classes
        raise NotImplementedError("KDTree3DCore _is_contained_leaf() method not implemented.")

    cpdef bint trace(self, Ray ray):
        """
        Traverses the kd-Tree to find the first intersection with an item stored in the tree.

        This method returns True is an item is hit and False otherwise.

        :param ray: A Ray object.
        :return: True is an intersection occurs, false otherwise.
        """

        return self._trace(ray)

    cdef bint _trace(self, Ray ray):
        """
        Starts the ray traversal of the kd tree.

        :param ray: A Ray object.
        :return: True is a hit occurs, false otherwise.
        """

        cdef:
            bint hit
            double min_range, max_range

        # check tree bounds
        hit = _bbox_intersect_inline(self.bounds, ray, &min_range, &max_range)
        if not hit:
            return False

        # start exploration of kd-Tree
        return _kdtree_trace_node(self, ROOT_NODE, ray, min_range, max_range)

    cdef bint _trace_node(self, int32_t id, Ray ray, double min_range, double max_range):
        """
        Dispatches trace calculation to the relevant node handler.

        :param id: Index of node in node array.
        :param ray: Ray object.
        :param min_range: The minimum intersection search range.
        :param max_range: The maximum intersection search range.
        :return: True is a hit occurs, false otherwise.
        """

        return _kdtree_trace_node(self, id, ray, min_range, max_range)

    @cython.cdivision(True)
    cdef bint _trace_branch(self, int32_t id, Ray ray, double min_range, double max_range):
        """
        Traverses a kd-Tree branch node along the ray path.

        :param id: Index of node in node array.
        :param ray: Ray object.
        :param min_range: The minimum intersection search range.
        :param max_range: The maximum intersection search range.
        :return: True is a hit occurs, false otherwise.
        """

        cdef:
            int32_t axis
            double split
            bint below_split
            int32_t lower_id, upper_id
            double origin, direction
            double plane_distance
            int32_t near_id, far_id
            bint hit

        # unpack branch kdnode
        # notes:
        #  * the branch type enumeration is the same as axis index
        #  * the lower_id is always the next node in the array
        #  * the upper_id is store in the count attribute
        axis = self._nodes[id].type
        split = self._nodes[id].split
        lower_id = id + 1
        upper_id = self._nodes[id].count

        origin = ray.origin.get_index(axis)
        direction = ray.direction.get_index(axis)

        # is the ray propagating parallel to the split plane?
        if direction == 0:

            # a ray propagating parallel to the split plane
            if origin < split:
                return self._trace_node(lower_id, ray, min_range, max_range)
            else:
                return self._trace_node(upper_id, ray, min_range, max_range)

        else:

            # ray propagation is not parallel to split plane
            plane_distance = (split - origin) / direction

            # does the ray origin sit below the split
            below_split = origin < split or (origin == split and direction < 0)

            # identify the order in which the ray will interact with the nodes
            if below_split:
                near_id = lower_id
                far_id = upper_id
            else:
                near_id = upper_id
                far_id = lower_id

            # does ray only intersect with the near node?
            if plane_distance > max_range or plane_distance <= 0:
                return self._trace_node(near_id, ray, min_range, max_range)

            # does ray only intersect with the far node?
            if plane_distance < min_range:
                return self._trace_node(far_id, ray, min_range, max_range)

            # ray must intersect both nodes, try nearest node first
            # note: this could theoretically be an OR operation, but we don't
            # want to risk an optimiser inverting the logic (paranoia!)
            hit = self._trace_node(near_id, ray, min_range, plane_distance)
            if hit:
                return True
            else:
                return self._trace_node(far_id, ray, plane_distance, max_range)

    cdef bint _trace_leaf(self, int32_t id, Ray ray, double max_range):
        """
        Tests each item in the kd-Tree leaf node to identify if an intersection occurs.

        This is a virtual method and must be implemented in a derived class if
        ray intersections are to be identified. This method must return True
        if an intersection is found and False otherwise.

        Derived classes may need to return information about the intersection.
        This can be done by setting object attributes prior to returning True.
        The kd-Tree search algorithm stops as soon as the first leaf is
        identified that contains an intersection. Any attributes set when
        _trace_leaf() returns True are guaranteed not to be further modified.

        :param id: Index of node in node array.
        :param ray: Ray object.
        :param max_range: The maximum intersection search range.
        :return: True is a hit occurs, false otherwise.
        """

        # virtual function that must be implemented by derived classes
        raise NotImplementedError("KDTree3DCore _trace_leaf() method not implemented.")

    cpdef list items_containing(self, Point3D point):
        """
        Starts contains traversal of the kd-Tree.
        Traverses the kd-Tree to find the items that contain the specified point.

        :param point: A Point3D object.
        :return: A list of ids (indices) of the items containing the point
        """

        return self._items_containing(point)

    cdef list _items_containing(self, Point3D point):
        """
        Starts contains traversal of the kd-Tree.

        :param point: A Point3D object.
        :return: A list of ids (indices) of the items containing the point
        """

        cdef:
            int32_t id = ROOT_NODE
            kdnode *nodes = self._nodes
            double *pt = &point.x

        # exit early if point is not inside bounds of the kd-Tree
        if not _bbox_contains_inline(self.bounds, point):
            return []

        while nodes[id].type != LEAF:
            if pt[nodes[id].type] < nodes[id].split:
                id += 1
            else:
                id = nodes[id].count

        return self._items_containing_leaf(id, point)

    cdef list _items_containing_node(self, int32_t id, Point3D point):
        """
        Dispatches contains point look-ups to the relevant node handler.

        :param id: Index of node in node array.
        :param point: Point3D to evaluate.
        :return: List of items containing the point.
        """

        cdef:
            kdnode *nodes = self._nodes
            double *pt = &point.x

        while nodes[id].type != LEAF:
            if pt[nodes[id].type] < nodes[id].split:
                id += 1
            else:
                id = nodes[id].count

        return self._items_containing_leaf(id, point)

    cdef list _items_containing_branch(self, int32_t id, Point3D point):
        """
        Locates the kd-Tree node containing the point.

        :param id: Index of node in node array.
        :param point: Point3D to evaluate.
        :return: List of items containing the point.
        """

        cdef:
            int32_t axis
            double split
            int32_t lower_id, upper_id

        # unpack branch kdnode
        # notes:
        #  * the branch type enumeration is the same as axis index
        #  * the lower_id is always the next node in the array
        #  * the upper_id is stored in the count attribute
        axis = self._nodes[id].type
        split = self._nodes[id].split
        lower_id = id + 1
        upper_id = self._nodes[id].count

        if point.get_index(axis) < split:
            return self._items_containing_node(lower_id, point)
        else:
            return self._items_containing_node(upper_id, point)

    cdef list _items_containing_leaf(self, int32_t id, Point3D point):
        """
        Tests each item in the node to identify if they enclose the point.

        This is a virtual method and must be implemented in a derived class if
        the identification of items enclosing a point is required. This method
        must return a list of ids for the items that enclose the point. If no
        items enclose the point, an empty list must be returned.

        Derived classes may need to wish to return additional information about
        the enclosing items. This can be done by setting object attributes
        prior to returning the list. Any attributes set when
        _items_containing_leaf() returns are guaranteed not to be further
        modified.

        :param id: Index of node in node array.
        :param point: Point3D to evaluate.
        :return: List of items containing the point.
        """

        # virtual function that must be implemented by derived classes
        raise NotImplementedError("KDTree3DCore _items_containing_leaf() method not implemented.")

    cdef void _reset(self):
        """
        Resets the kd-tree state, de-allocating all memory.
        """

        cdef:
            int32_t index
            kdnode *node

        # free all leaf node item arrays
        for index in range(self._next_node):
            if self._nodes[index].type == LEAF and self._nodes[index].count > 0:
                PyMem_Free(self._nodes[index].items)

        # free the nodes
        PyMem_Free(self._nodes)

        # reset
        self._nodes = NULL
        self._allocated_nodes = 0
        self._next_node = 0

    def __dealloc__(self):
        """
        Frees the memory allocated to store the kd-Tree.
        """

        self._reset()

    # def debug_print_all(self):
    #
    #     for i in range(self._next_node):
    #         self.debug_print_node(i)
    #
    # def debug_print_node(self, id):
    #
    #     if 0 <= id < self._next_node:
    #         if self._nodes[id].type == LEAF:
    #             print("id={} LEAF: count {}, contents: [".format(id, self._nodes[id].count), end="")
    #             for i in range(self._nodes[id].count):
    #                 print("{}".format(self._nodes[id].items[i]), end="")
    #                 if i < self._nodes[id].count - 1:
    #                     print(", ", end="")
    #             print("]")
    #         else:
    #             print("id={} BRANCH: axis {}, split {}, lower_id {}, upper_id {}".format(id, self._nodes[id].type, self._nodes[id].split, id+1, self._nodes[id].count))

    def save(self, file):

        cdef:
            int32_t id, item

        close = False

        # treat as a filename if a stream is not supplied
        if not isinstance(file, io.IOBase):
            file = open(file, mode="wb")
            close = True

        # write header
        file.write(struct.pack("<i", self._max_depth))
        file.write(struct.pack("<i", self._min_items))
        file.write(struct.pack("<d", self._hit_cost))
        file.write(struct.pack("<d", self._empty_bonus))

        # write bounds
        file.write(struct.pack("<d", self.bounds.lower.x))
        file.write(struct.pack("<d", self.bounds.lower.y))
        file.write(struct.pack("<d", self.bounds.lower.z))

        file.write(struct.pack("<d", self.bounds.upper.x))
        file.write(struct.pack("<d", self.bounds.upper.y))
        file.write(struct.pack("<d", self.bounds.upper.z))

        # write nodes
        file.write(struct.pack("<i", self._next_node))  # number of nodes
        for id in range(self._next_node):

            if self._nodes[id].type == LEAF:

                # leaf node
                file.write(struct.pack("<i", self._nodes[id].type))
                file.write(struct.pack("<i", self._nodes[id].count))
                for item in range(self._nodes[id].count):
                    file.write(struct.pack("<i", self._nodes[id].items[item]))

            else:

                # branch node
                file.write(struct.pack("<i", self._nodes[id].type))
                file.write(struct.pack("<d", self._nodes[id].split))
                file.write(struct.pack("<i", self._nodes[id].count))

        # if we opened a file, we should close it
        if close:
            file.close()

    def load(self, file):

        cdef:
            int32_t id, item

        # free existing nodes
        self._reset()

        # treat as a filename if a stream is not supplied
        close = False
        if not isinstance(file, io.IOBase):
            file = open(file, mode="rb")
            close = True

        # read header
        self._max_depth = self._read_int32(file)
        self._min_items = self._read_int32(file)
        self._hit_cost = self._read_double(file)
        self._empty_bonus = self._read_double(file)

        # read bounds
        self.bounds = BoundingBox3D(
            Point3D(
                self._read_double(file),
                self._read_double(file),
                self._read_double(file)
            ),
            Point3D(
                self._read_double(file),
                self._read_double(file),
                self._read_double(file)
            )
        )

        # read nodes
        self._next_node = self._read_int32(file)
        self._allocated_nodes = self._next_node

        # allocate nodes
        self._nodes = <kdnode *> PyMem_Malloc(sizeof(kdnode) * self._allocated_nodes)
        if not self._nodes:
            raise MemoryError()

        # load nodes
        for id in range(self._next_node):

            self._nodes[id].type = self._read_int32(file)
            if self._nodes[id].type == LEAF:

                # leaf node
                self._nodes[id].count = self._read_int32(file)
                if self._nodes[id].count > 0:

                    # allocate items
                    self._nodes[id].items = <int32_t *> PyMem_Malloc(sizeof(int32_t) * self._nodes[id].count)
                    if not self._nodes[id].items:
                        raise MemoryError()

                    # read items
                    for item in range(self._nodes[id].count):
                        self._nodes[id].items[item] = self._read_int32(file)

            else:

                # branch node
                self._nodes[id].split = self._read_double(file)
                self._nodes[id].count = self._read_int32(file)

        # if we opened a file, we should close it
        if close:
            file.close()

    cdef int32_t _read_int32(self, object file):
        return (<int32_t *> PyBytes_AsString(file.read(sizeof(int32_t))))[0]

    cdef double _read_double(self, object file):
        return (<double *> PyBytes_AsString(file.read(sizeof(double))))[0]


cdef class KDTree3D(KDTree3DCore):
    """
    Implements a 3D kd-tree for items with finite extents.

    This class cannot be used directly, it must be sub-classed. One or both of
    _trace_item() and _items_containing_item() must be implemented.

    :param items: A list of Items.
    :param max_depth: The maximum tree depth (automatic if set to 0, default is 0).
    :param min_items: The item count threshold for forcing creation of a new leaf node (default 1).
    :param hit_cost: The relative computational cost of item hit evaluations vs kd-tree traversal (default 20.0).
    :param empty_bonus: The bonus applied to node splits that generate empty leaves (default 0.2).
    """

    cdef bint _trace_leaf(self, int32_t id, Ray ray, double max_range):
        """
        Wraps the C-level API so users can derive a class from KDTree3D using Python.

        Converts the arguments to types accessible from Python and re-exposes
        _trace_leaf() as the Python accessible method _trace_items().

        :param id: Index of node in node array.
        :param ray: Ray object.
        :param max_range: The maximum intersection search range.
        :return: True is a hit occurs, false otherwise.
        """

        cdef:
            int32_t index
            list items

        # convert list of items in C-array into a list
        items = []
        for index in range(self._nodes[id].count):
            items.append(self._nodes[id].items[index])

        return self._trace_items(items, ray, max_range)

    cpdef bint _trace_items(self, list item_ids, Ray ray, double max_range):
        """
        Tests each item to identify if an intersection occurs.

        This is a virtual method and must be implemented in a derived class if
        ray intersections are to be identified. This method must return True
        if an intersection is found and False otherwise.

        Derived classes may need to return information about the intersection.
        This can be done by setting object attributes prior to returning True.
        The kd-Tree search algorithm stops as soon as the first leaf is
        identified that contains an intersection. Any attributes set when
        _trace_items() returns True are guaranteed not to be further modified.

        :param item_ids: List of item ids.
        :param ray: Ray object.
        :param max_range: The maximum intersection search range.
        :return: True is a hit occurs, false otherwise.
        """

        raise NotImplementedError("KDTree3D Virtual function _trace_items() has not been implemented.")


    cdef list _items_containing_leaf(self, int32_t id, Point3D point):
        """
        Wraps the C-level API so users can derive a class from KDTree3D using Python.

        Converts the arguments to types accessible from Python and re-exposes
        _items_containing_leaf() as the Python accessible method
        _items_containing_items().

        :param id: Index of node in node array.
        :param point: Point3D to evaluate.
        :return: List of nodes containing the point.
        """

        cdef:
            int32_t index
            list items

        # convert list of items in C-array into a list
        items = []
        for index in range(self._nodes[id].count):
            items.append(self._nodes[id].items[index])

        return self._items_containing_items(items, point)

    cpdef list _items_containing_items(self, list item_ids, Point3D point):
        """
        Tests each item in the list to identify if they enclose the point.

        This is a virtual method and must be implemented in a derived class if
        the identification of items enclosing a point is required. This method
        must return a list of ids for the items that enclose the point. If no
        items enclose the point, an empty list must be returned.

        Derived classes may need to wish to return additional information about
        the enclosing items. This can be done by setting object attributes
        prior to returning the list. Any attributes set when
        _items_containing_items() returns are guaranteed not to be further
        modified.

        :param item_ids: List of item ids.
        :param point: Point3D to evaluate.
        :return: List of ids of the items containing the point.
        """


        raise NotImplementedError("KDTree3D Virtual function _items_containing_items() has not been implemented.")