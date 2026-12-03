# cython: language_level=3

# Copyright (c) 2014-2026, Raysect Project
# Polarized Stokes-Mueller radiative transport extension.

cimport numpy as np
from raysect.core.math.vector cimport Vector3D
from raysect.core.math.normal cimport Normal3D
from raysect.optical.spectrum cimport Spectrum


cdef class StokesSpectrum:

    cdef:
        public double min_wavelength
        public double max_wavelength
        public int bins
        public double delta_wavelength
        public np.ndarray samples
        public double[:, ::1] samples_mv
        public Vector3D reference_axis

    cpdef StokesSpectrum copy(self)
    cpdef StokesSpectrum new_stokes_spectrum(self)
    cpdef void clear(self)
    cpdef void add_stokes(self, StokesSpectrum other)
    cpdef void rotate(self, double phi)
    cpdef void rotate_to_axis(self, Vector3D k, Vector3D new_axis)
    cpdef void apply_mueller(self, object matrix)
    cpdef Spectrum to_spectrum(self)
    cpdef np.ndarray total(self)
    cpdef bint is_physical(self, double tol=*)


cdef Vector3D default_reference_axis(Vector3D k)
cdef Vector3D compute_s_axis(Vector3D k, Vector3D n)
cdef void rotation_mueller_from_axes(Vector3D k, Vector3D e1_from, Vector3D e1_to, double* M) noexcept nogil
cdef void fresnel_conductor_mueller(double cos_i, double n, double k_ext, double* M) noexcept nogil
cdef void fresnel_dielectric_mueller(double cos_i, double eta_i, double eta_t, double* M_refl, double* M_trans, double* r_unpol) noexcept nogil
cdef void mueller_identity(double* M) noexcept nogil
cdef void mueller_mul(const double* A, const double* B, double* C) noexcept nogil
cdef void mueller_apply_vec(const double* M, double s0, double s1, double s2, double s3, double* out) noexcept nogil
