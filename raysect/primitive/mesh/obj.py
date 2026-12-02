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

from math import sqrt
from raysect.core import Normal3D
from raysect.primitive.mesh import Mesh


class OBJHandler:

    @classmethod
    def import_obj(cls, filename, scaling=1.0, **kwargs):
        """
        Create a mesh instance from a Wavefront OBJ mesh file (.obj).

        :param str filename: Mesh file path.
        :param double scaling: Scale the mesh by this factor (default=1.0).
        :param kwargs: Accepts optional keyword arguments from the Mesh class.
        :rtype: Mesh

        .. code-block:: pycon

            >>> from raysect.optical import World, translate, rotate, ConstantSF, Sellmeier, Dielectric
            >>> from raysect.primitive import import_obj
            >>>
            >>> world = World()
            >>>
            >>> diamond = Dielectric(Sellmeier(0.3306, 4.3356, 0.0, 0.1750**2, 0.1060**2, 0.0),
            >>>                      ConstantSF(1.0))
            >>>
            >>> bunny_mesh = import_obj("resources/stanford_bunny.obj", scaling=1, parent=world,
            >>>                         transform=translate(0, 0, 0)*rotate(165, 0, 0), material=diamond)
        """

        vertices = []
        normals = []
        triangles = []
        v_append = vertices.append
        n_append = normals.append
        t_append = triangles.append
        use_scaling = scaling != 1.0

        with open(filename) as f:
            for line in f:

                # skip comments
                c0 = line[0]
                if c0 == "#":
                    continue

                if c0 == "v":
                    c1 = line[1:2]
                    if c1 == " " or c1 == "\t":
                        _, x, y, z = line.split()
                        if use_scaling:
                            v_append([scaling * float(x), scaling * float(y), scaling * float(z)])
                        else:
                            v_append([float(x), float(y), float(z)])
                    elif c1 == "n" and line[2:3] in (" ", "\t"):
                        _, x, y, z = line.split()
                        nx = float(x)
                        ny = float(y)
                        nz = float(z)
                        length = sqrt(nx * nx + ny * ny + nz * nz)
                        if length == 0.0:
                            raise ZeroDivisionError("A zero length normal can not be normalised as the direction of a zero length normal is undefined.")
                        inv = 1.0 / length
                        n_append([nx * inv, ny * inv, nz * inv])
                    continue

                if c0 == "f" and line[1:2] in (" ", "\t"):
                    tokens = line.split()
                    if len(tokens) != 4:
                        raise ValueError("The .obj importer only support meshes containing 3 sided faces (triangles).")

                    p0 = tokens[1].split("/")
                    p1 = tokens[2].split("/")
                    p2 = tokens[3].split("/")
                    l0 = len(p0)
                    l1 = len(p1)
                    l2 = len(p2)
                    if l0 == 3 and l1 == 3 and l2 == 3:
                        t_append([int(p0[0]) - 1, int(p1[0]) - 1, int(p2[0]) - 1,
                                  int(p0[2]) - 1, int(p1[2]) - 1, int(p2[2]) - 1])
                    elif l0 <= 3 and l1 <= 3 and l2 <= 3:
                        t_append([int(p0[0]) - 1, int(p1[0]) - 1, int(p2[0]) - 1])
                    else:
                        raise ValueError("The .obj contains an invalid face definition.")
                    continue

                # fallback for any leading-whitespace lines
                tokens = line.split()
                if not tokens:
                    continue
                cmd = tokens[0]
                if cmd == "v":
                    v_append(cls._to_point(tokens[1:], scaling))
                elif cmd == "vn":
                    n_append(cls._to_normal(tokens[1:]))
                elif cmd == "f":
                    t_append(cls._to_triangle(tokens[1:]))

        if normals:
            return Mesh(vertices, triangles, normals, **kwargs)
        return Mesh(vertices, triangles, **kwargs)

    @classmethod
    def _to_point(cls, tokens, scaling):

        x, y, z = tokens
        return [scaling * float(x), scaling * float(y), scaling * float(z)]

    @classmethod
    def _to_normal(cls, tokens):

        x, y, z = tokens
        n = Normal3D(float(x), float(y), float(z)).normalise()
        return [n.x, n.y, n.z]

    @classmethod
    def _to_triangle(cls, tokens):

        if len(tokens) != 3:
            raise ValueError("The .obj importer only support meshes containing 3 sided faces (triangles).")

        v1, n1 = cls._parse_face_token(tokens[0])
        v2, n2 = cls._parse_face_token(tokens[1])
        v3, n3 = cls._parse_face_token(tokens[2])

        # do we have a full set of normals?
        if n1 is None or n2 is None or n3 is None:
            return [v1, v2, v3]
        return [v1, v2, v3, n1, n2, n3]

    @classmethod
    def _parse_face_token(cls, token):

        # texture coordinates not currently supported
        # note indexing in obj format is 1 based, Python is 0 based
        indices = token.split("/")
        v, vn = None, None
        if len(indices) == 1 or len(indices) == 2:
            v = int(indices[0]) - 1
        elif len(indices) == 3:
            v = int(indices[0]) - 1
            vn = int(indices[2]) - 1
        else:
            raise ValueError("The .obj contains an invalid face definition.")

        return v, vn

    @classmethod
    def export_obj(cls, mesh, filename):
        """
        Write a mesh instance to a Wavefront OBJ (.obj) mesh file.

        :param Mesh mesh: The Raysect mesh instance to write to OBJ.
        :param str filename: Mesh file path.

        .. code-block:: pycon

            >>> bunny_mesh
            <raysect.primitive.mesh.mesh.Mesh at 0x7f2c09eac2e8>
            >>> from raysect.primitive import export_obj
            >>> export_obj(bunny_mesh, 'my_mesh.obj')        
        """

        # note indexing in obj format is 1 based, Python is 0 based
        with open(filename, 'w') as f:

            # header
            if mesh.name:
                f.write('# Generated by Raysect\n'
                        '# Mesh name: {}\n'.format(mesh.name))
            else:
                f.write('# Exported Raysect Mesh\n')

            # vertices
            for vertex in mesh.data.vertices:
                f.write('v {:6e} {:6e} {:6e}\n'.format(vertex[0], vertex[1], vertex[2]))

            # if the mesh has vertex normals the triangle definition is different
            if mesh.data.vertex_normals is None:

                # triangles
                for triangle in mesh.data.triangles:

                    # note indexing in obj format is 1 based, Python is 0 based
                    triangle += 1
                    f.write('f {:d} {:d} {:d}\n'.format(triangle[0], triangle[1], triangle[2]))

            else:

                # vertex normals
                for normal in mesh.data.vertex_normals:
                    f.write('vn {:6e} {:6e} {:6e}\n'.format(normal[0], normal[1], normal[2]))

                # triangles
                for triangle in mesh.data.triangles:

                    # note indexing in obj format is 1 based, Python is 0 based
                    triangle += 1
                    f.write('f {:d}//{:d} {:d}//{:d} {:d}//{:d}\n'.format(
                        triangle[0], triangle[3],
                        triangle[1], triangle[4],
                        triangle[2], triangle[5]
                    ))


import_obj = OBJHandler.import_obj
export_obj = OBJHandler.export_obj
