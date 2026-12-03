# cython: language_level=3

# Copyright (c) 2014-2026, Raysect Project
# Polarized Stokes-Mueller radiative transport extension.

"""
Wavelength-resolved Stokes-Mueller polarized light transport for Raysect.

Conventions (fixed across CPU and GPU):
- Right-handed transverse basis (e1, e2, k) where k is the forward photon
  propagation unit vector and e2 = k x e1.
- Stokes vector S = [I, Q, U, V]^T:
    I = |E1|^2 + |E2|^2
    Q = |E1|^2 - |E2|^2          (+Q linear polarization along e1)
    U = 2 Re(E1 E2*)             (+U linear polarization at +45 deg from e1 toward e2)
    V = 2 Im(E1 E2*)             (Collett 1971 / Goldstein 2011 convention)
- Frame rotation M_R(phi) from (e1, e2) to (e1', e2') rotated by +phi about k:
    cos(phi) = e1 . e1',  sin(phi) = e2 . e1'
    Q' =  cos(2 phi) Q + sin(2 phi) U
    U' = -sin(2 phi) Q + cos(2 phi) U
- Smooth conductor Fresnel Mueller matrix M_F maps (s, p_i, k_i) -> (s, p_r, k_r)
  with s = normalize(k_i x n), p_i = k_i x s, p_r = k_r x s.
"""

from libc.math cimport sqrt, fabs, cos, sin, M_PI, fmax, fmin
from libc.string cimport memset
import numpy as np
cimport numpy as np
cimport cython

from raysect.core.math.vector cimport Vector3D, new_vector3d
from raysect.core.math.normal cimport Normal3D
from raysect.optical.spectrum cimport Spectrum, new_spectrum


cdef Vector3D default_reference_axis(Vector3D k):
    """Return a deterministic unit vector perpendicular to propagation direction k."""
    cdef double inv_len, kx, ky, kz, ax, ay, az, dot, ex, ey, ez, elen
    inv_len = 1.0 / sqrt(k.x * k.x + k.y * k.y + k.z * k.z)
    kx = k.x * inv_len
    ky = k.y * inv_len
    kz = k.z * inv_len
    # Choose auxiliary axis least aligned with k
    if fabs(kz) < 0.9:
        ax = 0.0; ay = 0.0; az = 1.0
    else:
        ax = 1.0; ay = 0.0; az = 0.0
    dot = ax * kx + ay * ky + az * kz
    ex = ax - dot * kx
    ey = ay - dot * ky
    ez = az - dot * kz
    elen = 1.0 / sqrt(ex * ex + ey * ey + ez * ez)
    return new_vector3d(ex * elen, ey * elen, ez * elen)


cdef Vector3D compute_s_axis(Vector3D k, Vector3D n):
    """Return unit s-polarization vector perpendicular to the plane of incidence (k, n)."""
    cdef double sx, sy, sz, slen
    sx = k.y * n.z - k.z * n.y
    sy = k.z * n.x - k.x * n.z
    sz = k.x * n.y - k.y * n.x
    slen = sqrt(sx * sx + sy * sy + sz * sz)
    if slen < 1e-12:
        return default_reference_axis(k)
    slen = 1.0 / slen
    return new_vector3d(sx * slen, sy * slen, sz * slen)


cdef void mueller_identity(double* M) noexcept nogil:
    memset(M, 0, 16 * sizeof(double))
    M[0] = 1.0
    M[5] = 1.0
    M[10] = 1.0
    M[15] = 1.0


cdef void mueller_mul(const double* A, const double* B, double* C) noexcept nogil:
    """Compute C = A * B for 4x4 row-major Mueller matrices (C may alias A or B)."""
    cdef double tmp[16]
    cdef int i, j
    for i in range(4):
        for j in range(4):
            tmp[4 * i + j] = (
                A[4 * i + 0] * B[0 + j]
                + A[4 * i + 1] * B[4 + j]
                + A[4 * i + 2] * B[8 + j]
                + A[4 * i + 3] * B[12 + j]
            )
    for i in range(16):
        C[i] = tmp[i]


cdef void mueller_apply_vec(const double* M, double s0, double s1, double s2, double s3, double* out) noexcept nogil:
    out[0] = M[0] * s0 + M[1] * s1 + M[2] * s2 + M[3] * s3
    out[1] = M[4] * s0 + M[5] * s1 + M[6] * s2 + M[7] * s3
    out[2] = M[8] * s0 + M[9] * s1 + M[10] * s2 + M[11] * s3
    out[3] = M[12] * s0 + M[13] * s1 + M[14] * s2 + M[15] * s3


cdef void rotation_mueller_from_axes(Vector3D k, Vector3D e1_from, Vector3D e1_to, double* M) noexcept nogil:
    """Compute 4x4 Stokes rotation matrix M_R(e1_from -> e1_to) about forward propagation axis k."""
    cdef double kx, ky, kz, inv_k
    cdef double e2x, e2y, e2z, c, s, c2, s2

    inv_k = 1.0 / sqrt(k.x * k.x + k.y * k.y + k.z * k.z)
    kx = k.x * inv_k
    ky = k.y * inv_k
    kz = k.z * inv_k

    # e2_from = k x e1_from
    e2x = ky * e1_from.z - kz * e1_from.y
    e2y = kz * e1_from.x - kx * e1_from.z
    e2z = kx * e1_from.y - ky * e1_from.x

    c = e1_from.x * e1_to.x + e1_from.y * e1_to.y + e1_from.z * e1_to.z
    s = e2x * e1_to.x + e2y * e1_to.y + e2z * e1_to.z
    c = fmax(-1.0, fmin(1.0, c))
    s = fmax(-1.0, fmin(1.0, s))

    c2 = 2.0 * c * c - 1.0
    s2 = 2.0 * s * c

    memset(M, 0, 16 * sizeof(double))
    M[0] = 1.0
    M[5] = c2
    M[6] = s2
    M[9] = -s2
    M[10] = c2
    M[15] = 1.0


cdef void fresnel_conductor_mueller(double cos_i, double n, double k_ext, double* M) noexcept nogil:
    """
    Exact complex Fresnel reflection Mueller matrix M_F(cos_i, n + i*k_ext)
    mapping incoming (s, p_i, k_i) to outgoing (s, p_r, k_r).
    """
    cdef double c = fmax(0.0, fmin(1.0, cos_i))
    cdef double s2 = 1.0 - c * c
    cdef double n2_re = n * n - k_ext * k_ext
    cdef double n2_im = 2.0 * n * k_ext

    # a + i*b = sqrt(n_tilde^2 - sin^2(theta_i)), with a >= 0, b >= 0
    cdef double z_re = n2_re - s2
    cdef double z_im = n2_im
    cdef double z_mag = sqrt(z_re * z_re + z_im * z_im)
    cdef double a = sqrt(fmax(0.0, 0.5 * (z_mag + z_re)))
    cdef double b = sqrt(fmax(0.0, 0.5 * (z_mag - z_re)))

    # r_s = (c - (a + ib)) / (c + (a + ib))
    cdef double num_s_re = c - a
    cdef double num_s_im = -b
    cdef double den_s_re = c + a
    cdef double den_s_im = b
    cdef double den_s2 = den_s_re * den_s_re + den_s_im * den_s_im
    cdef double rs_re, rs_im
    if den_s2 > 0.0:
        rs_re = (num_s_re * den_s_re + num_s_im * den_s_im) / den_s2
        rs_im = (num_s_im * den_s_re - num_s_re * den_s_im) / den_s2
    else:
        rs_re = -1.0
        rs_im = 0.0

    # r_p = (n_tilde^2 * c - (a + ib)) / (n_tilde^2 * c + (a + ib))
    cdef double nc_re = n2_re * c
    cdef double nc_im = n2_im * c
    cdef double num_p_re = nc_re - a
    cdef double num_p_im = nc_im - b
    cdef double den_p_re = nc_re + a
    cdef double den_p_im = nc_im + b
    cdef double den_p2 = den_p_re * den_p_re + den_p_im * den_p_im
    cdef double rp_re, rp_im
    if den_p2 > 0.0:
        rp_re = (num_p_re * den_p_re + num_p_im * den_p_im) / den_p2
        rp_im = (num_p_im * den_p_re - num_p_re * den_p_im) / den_p2
    else:
        rp_re = -1.0
        rp_im = 0.0

    cdef double Rs = rs_re * rs_re + rs_im * rs_im
    cdef double Rp = rp_re * rp_re + rp_im * rp_im
    # r_s * conj(r_p) = sqrt(Rs * Rp) * exp(i * Delta)
    cdef double C = rs_re * rp_re + rs_im * rp_im
    cdef double S = rs_im * rp_re - rs_re * rp_im

    memset(M, 0, 16 * sizeof(double))
    M[0] = 0.5 * (Rs + Rp)
    M[1] = 0.5 * (Rs - Rp)
    M[4] = 0.5 * (Rs - Rp)
    M[5] = 0.5 * (Rs + Rp)
    M[10] = C
    M[11] = -S
    M[14] = S
    M[15] = C


cdef void fresnel_dielectric_mueller(
    double cos_i,
    double eta_i,
    double eta_t,
    double* M_refl,
    double* M_trans,
    double* r_unpol,
) noexcept nogil:
    """
    Exact Fresnel reflection and transmission Mueller matrices for a dielectric interface
    (including total internal reflection phase shift).
    """
    cdef double c = fmax(0.0, fmin(1.0, cos_i))
    cdef double s2 = 1.0 - c * c
    cdef double eta = eta_i / eta_t
    cdef double sin_t2 = eta * eta * s2
    cdef double cos_t, rs, rp, Rs, Rp, Ts, Tp, ts_tp, C, S
    cdef double b, rs_re, rs_im, rp_re, rp_im, den_s, den_p, e2

    memset(M_refl, 0, 16 * sizeof(double))
    memset(M_trans, 0, 16 * sizeof(double))

    if sin_t2 >= 1.0:
        # Total internal reflection: Rs = Rp = 1 with complex phase shift
        b = sqrt(fmax(0.0, sin_t2 - 1.0))
        # r_s = (eta_i*c - i*eta_t*b) / (eta_i*c + i*eta_t*b)
        den_s = (eta_i * c) * (eta_i * c) + (eta_t * b) * (eta_t * b)
        if den_s > 0.0:
            rs_re = ((eta_i * c) * (eta_i * c) - (eta_t * b) * (eta_t * b)) / den_s
            rs_im = (-2.0 * eta_i * eta_t * c * b) / den_s
        else:
            rs_re = -1.0; rs_im = 0.0
        # r_p = (eta_t*c - i*eta_i*b) / (eta_t*c + i*eta_i*b)
        den_p = (eta_t * c) * (eta_t * c) + (eta_i * b) * (eta_i * b)
        if den_p > 0.0:
            rp_re = ((eta_t * c) * (eta_t * c) - (eta_i * b) * (eta_i * b)) / den_p
            rp_im = (-2.0 * eta_i * eta_t * c * b) / den_p
        else:
            rp_re = -1.0; rp_im = 0.0
        # Continuous across the critical angle (at theta_c, b=0 => rs = rp = +1 => C = +1, S = 0)
        C = rs_re * rp_re + rs_im * rp_im
        S = rs_im * rp_re - rs_re * rp_im
        M_refl[0] = 1.0
        M_refl[5] = 1.0
        M_refl[10] = C
        M_refl[11] = -S
        M_refl[14] = S
        M_refl[15] = C
        r_unpol[0] = 1.0
        return

    cos_t = sqrt(fmax(0.0, 1.0 - sin_t2))
    rs = (eta_i * c - eta_t * cos_t) / (eta_i * c + eta_t * cos_t)
    rp = (eta_t * c - eta_i * cos_t) / (eta_t * c + eta_i * cos_t)
    Rs = rs * rs
    Rp = rp * rp
    C = rs * rp

    M_refl[0] = 0.5 * (Rs + Rp)
    M_refl[1] = 0.5 * (Rs - Rp)
    M_refl[4] = 0.5 * (Rs - Rp)
    M_refl[5] = 0.5 * (Rs + Rp)
    M_refl[10] = C
    M_refl[15] = C
    r_unpol[0] = M_refl[0]

    # Radiance transmittance (includes solid-angle factor handled by Fresnel power conservation:
    # T_s = 1 - R_s, T_p = 1 - R_p for flux; radiance scaling (eta_t/eta_i)^2 applied by caller if needed)
    Ts = 1.0 - Rs
    Tp = 1.0 - Rp
    ts_tp = sqrt(fmax(0.0, Ts * Tp))
    M_trans[0] = 0.5 * (Ts + Tp)
    M_trans[1] = 0.5 * (Ts - Tp)
    M_trans[4] = 0.5 * (Ts - Tp)
    M_trans[5] = 0.5 * (Ts + Tp)
    M_trans[10] = ts_tp
    M_trans[15] = ts_tp


cdef class StokesSpectrum:
    """
    Wavelength-resolved 4-component Stokes spectrum (I, Q, U, V).

    Stores a contiguous ``float64`` array of shape ``(4, bins)`` together with
    the transverse reference axis ``reference_axis`` perpendicular to the
    forward propagation direction.
    """

    def __init__(self, double min_wavelength, double max_wavelength, int bins, Vector3D reference_axis=None):
        if min_wavelength <= 0.0:
            raise ValueError("min_wavelength must be > 0.")
        if max_wavelength <= min_wavelength:
            raise ValueError("max_wavelength must be > min_wavelength.")
        if bins < 1:
            raise ValueError("bins must be >= 1.")

        self.min_wavelength = min_wavelength
        self.max_wavelength = max_wavelength
        self.bins = bins
        self.delta_wavelength = (max_wavelength - min_wavelength) / bins
        self.samples = np.zeros((4, bins), dtype=np.float64)
        self.samples_mv = self.samples
        self.reference_axis = reference_axis if reference_axis is not None else new_vector3d(1.0, 0.0, 0.0)

    @property
    def I(self):
        return self.samples[0]

    @property
    def Q(self):
        return self.samples[1]

    @property
    def U(self):
        return self.samples[2]

    @property
    def V(self):
        return self.samples[3]

    @property
    def wavelengths(self):
        return np.linspace(
            self.min_wavelength + 0.5 * self.delta_wavelength,
            self.max_wavelength - 0.5 * self.delta_wavelength,
            self.bins,
        )

    @property
    def degree_of_polarisation(self):
        I = self.samples[0]
        P = np.sqrt(self.samples[1] ** 2 + self.samples[2] ** 2 + self.samples[3] ** 2)
        return np.divide(P, I, out=np.zeros_like(I), where=(I > 0.0))

    cpdef StokesSpectrum copy(self):
        cdef StokesSpectrum s = StokesSpectrum(
            self.min_wavelength, self.max_wavelength, self.bins, self.reference_axis.copy()
        )
        s.samples[:, :] = self.samples
        return s

    cpdef StokesSpectrum new_stokes_spectrum(self):
        return StokesSpectrum(self.min_wavelength, self.max_wavelength, self.bins, self.reference_axis.copy())

    cpdef void clear(self):
        self.samples.fill(0.0)

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cpdef void add_stokes(self, StokesSpectrum other):
        cdef int c, i
        if other.bins != self.bins:
            raise ValueError("StokesSpectrum bin counts must match.")
        for c in range(4):
            for i in range(self.bins):
                self.samples_mv[c, i] += other.samples_mv[c, i]

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cpdef void rotate(self, double phi):
        """Rotate Stokes (Q, U) by angle phi (radians) about propagation direction."""
        cdef double c2 = cos(2.0 * phi)
        cdef double s2 = sin(2.0 * phi)
        cdef double q, u
        cdef int i
        for i in range(self.bins):
            q = self.samples_mv[1, i]
            u = self.samples_mv[2, i]
            self.samples_mv[1, i] = c2 * q + s2 * u
            self.samples_mv[2, i] = -s2 * q + c2 * u

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cpdef void rotate_to_axis(self, Vector3D k, Vector3D new_axis):
        """Rotate this StokesSpectrum from self.reference_axis to new_axis about forward axis k."""
        cdef double M[16]
        cdef double out[4]
        cdef int i
        rotation_mueller_from_axes(k, self.reference_axis, new_axis, M)
        for i in range(self.bins):
            mueller_apply_vec(
                M,
                self.samples_mv[0, i],
                self.samples_mv[1, i],
                self.samples_mv[2, i],
                self.samples_mv[3, i],
                out,
            )
            self.samples_mv[0, i] = out[0]
            self.samples_mv[1, i] = out[1]
            self.samples_mv[2, i] = out[2]
            self.samples_mv[3, i] = out[3]
        self.reference_axis = new_axis.normalise()

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cpdef void apply_mueller(self, object matrix):
        """Apply a 4x4 (or (bins, 4, 4)) Mueller matrix in-place."""
        cdef np.ndarray arr = np.ascontiguousarray(matrix, dtype=np.float64)
        cdef double[:, ::1] m2
        cdef double[:, :, ::1] m3
        cdef double s0, s1, s2, s3
        cdef int i
        if arr.ndim == 2 and arr.shape[0] == 4 and arr.shape[1] == 4:
            m2 = arr
            for i in range(self.bins):
                s0 = self.samples_mv[0, i]
                s1 = self.samples_mv[1, i]
                s2 = self.samples_mv[2, i]
                s3 = self.samples_mv[3, i]
                self.samples_mv[0, i] = m2[0, 0] * s0 + m2[0, 1] * s1 + m2[0, 2] * s2 + m2[0, 3] * s3
                self.samples_mv[1, i] = m2[1, 0] * s0 + m2[1, 1] * s1 + m2[1, 2] * s2 + m2[1, 3] * s3
                self.samples_mv[2, i] = m2[2, 0] * s0 + m2[2, 1] * s1 + m2[2, 2] * s2 + m2[2, 3] * s3
                self.samples_mv[3, i] = m2[3, 0] * s0 + m2[3, 1] * s1 + m2[3, 2] * s2 + m2[3, 3] * s3
        elif arr.ndim == 3 and arr.shape[0] == self.bins and arr.shape[1] == 4 and arr.shape[2] == 4:
            m3 = arr
            for i in range(self.bins):
                s0 = self.samples_mv[0, i]
                s1 = self.samples_mv[1, i]
                s2 = self.samples_mv[2, i]
                s3 = self.samples_mv[3, i]
                self.samples_mv[0, i] = m3[i, 0, 0] * s0 + m3[i, 0, 1] * s1 + m3[i, 0, 2] * s2 + m3[i, 0, 3] * s3
                self.samples_mv[1, i] = m3[i, 1, 0] * s0 + m3[i, 1, 1] * s1 + m3[i, 1, 2] * s2 + m3[i, 1, 3] * s3
                self.samples_mv[2, i] = m3[i, 2, 0] * s0 + m3[i, 2, 1] * s1 + m3[i, 2, 2] * s2 + m3[i, 2, 3] * s3
                self.samples_mv[3, i] = m3[i, 3, 0] * s0 + m3[i, 3, 1] * s1 + m3[i, 3, 2] * s2 + m3[i, 3, 3] * s3
        else:
            raise ValueError("Mueller matrix must have shape (4, 4) or (bins, 4, 4).")

    cpdef Spectrum to_spectrum(self):
        """Return the scalar intensity component I as a Raysect Spectrum."""
        cdef Spectrum spec = new_spectrum(self.min_wavelength, self.max_wavelength, self.bins)
        cdef int i
        for i in range(self.bins):
            spec.samples_mv[i] = self.samples_mv[0, i]
        return spec

    cpdef np.ndarray total(self):
        """Return wavelength-integrated [I, Q, U, V] total."""
        return self.samples.sum(axis=1) * self.delta_wavelength

    @cython.boundscheck(False)
    @cython.wraparound(False)
    cpdef bint is_physical(self, double tol=1e-12):
        """Check I >= -tol and I^2 >= Q^2 + U^2 + V^2 - tol*(1 + I^2) in every bin."""
        cdef int i
        cdef double I, Q, U, V, p2
        for i in range(self.bins):
            I = self.samples_mv[0, i]
            Q = self.samples_mv[1, i]
            U = self.samples_mv[2, i]
            V = self.samples_mv[3, i]
            if I < -tol:
                return False
            p2 = Q * Q + U * U + V * V
            if p2 > I * I + tol * (1.0 + I * I):
                return False
        return True


def linear_polariser_mueller(double angle=0.0):
    """Return 4x4 Mueller matrix of an ideal linear polarizer at transmission angle (rad) from e1."""
    cdef double c2 = cos(2.0 * angle)
    cdef double s2 = sin(2.0 * angle)
    return 0.5 * np.array([
        [1.0, c2, s2, 0.0],
        [c2, c2 * c2, c2 * s2, 0.0],
        [s2, c2 * s2, s2 * s2, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ], dtype=np.float64)


def quarter_wave_plate_mueller(double fast_axis=0.0):
    """Return 4x4 Mueller matrix of an ideal quarter-wave retarder with fast axis at angle (rad) from e1."""
    cdef double c2 = cos(2.0 * fast_axis)
    cdef double s2 = sin(2.0 * fast_axis)
    return np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, c2 * c2, c2 * s2, -s2],
        [0.0, c2 * s2, s2 * s2, c2],
        [0.0, s2, -c2, 0.0],
    ], dtype=np.float64)


def conductor_fresnel_mueller(double incidence_angle, double n, double k_ext):
    """Python wrapper returning the 4x4 Fresnel reflection Mueller matrix for a smooth conductor."""
    cdef double M[16]
    fresnel_conductor_mueller(cos(incidence_angle), n, k_ext, M)
    return np.array(
        [[M[4 * i + j] for j in range(4)] for i in range(4)],
        dtype=np.float64,
    )


def thin_film_conductor_mueller_array(
    double cos_i,
    np.ndarray wavelengths,
    np.ndarray n_film,
    np.ndarray k_film,
    double thickness_nm,
    np.ndarray n_sub,
    np.ndarray k_sub,
):
    """
    Exact single-layer Airy transfer-matrix reflection Mueller matrices of shape
    ``(bins, 4, 4)`` for a coherent dielectric/absorbing thin film (thickness in nm)
    on a conducting substrate (e.g. WO3 or boronization film on tungsten).
    Reduces identically to ``conductor_fresnel_mueller_array`` when ``thickness_nm == 0``.
    """
    c = max(0.0, min(1.0, float(cos_i)))
    s2 = 1.0 - c * c
    wl = np.ascontiguousarray(wavelengths, dtype=np.float64)
    n1 = np.ascontiguousarray(n_film, dtype=np.float64) + 1j * np.ascontiguousarray(k_film, dtype=np.float64)
    n2 = np.ascontiguousarray(n_sub, dtype=np.float64) + 1j * np.ascontiguousarray(k_sub, dtype=np.float64)

    n1_sq = n1 * n1
    n2_sq = n2 * n2
    c1 = np.sqrt(n1_sq - s2)
    c1 = np.where(c1.imag < 0.0, -c1, c1)
    c2 = np.sqrt(n2_sq - s2)
    c2 = np.where(c2.imag < 0.0, -c2, c2)

    r01_s = (c - c1) / (c + c1)
    r01_p = (n1_sq * c - c1) / (n1_sq * c + c1)
    r12_s = (c1 - c2) / (c1 + c2)
    r12_p = (n2_sq * c1 - n1_sq * c2) / (n2_sq * c1 + n1_sq * c2)

    beta = (2.0 * M_PI * thickness_nm / np.maximum(wl, 1e-9)) * c1
    phase = np.exp(2j * beta)

    rs = (r01_s + r12_s * phase) / (1.0 + r01_s * r12_s * phase)
    rp = (r01_p + r12_p * phase) / (1.0 + r01_p * r12_p * phase)

    Rs = rs.real * rs.real + rs.imag * rs.imag
    Rp = rp.real * rp.real + rp.imag * rp.imag
    C = rs.real * rp.real + rs.imag * rp.imag
    S = rs.imag * rp.real - rs.real * rp.imag

    out = np.zeros((len(wl), 4, 4), dtype=np.float64)
    out[:, 0, 0] = 0.5 * (Rs + Rp)
    out[:, 0, 1] = 0.5 * (Rs - Rp)
    out[:, 1, 0] = 0.5 * (Rs - Rp)
    out[:, 1, 1] = 0.5 * (Rs + Rp)
    out[:, 2, 2] = C
    out[:, 2, 3] = -S
    out[:, 3, 2] = S
    out[:, 3, 3] = C
    return out


def rotation_mueller(double phi):
    """Return 4x4 Stokes frame rotation matrix M_R(phi)."""
    cdef double c2 = cos(2.0 * phi)
    cdef double s2 = sin(2.0 * phi)
    return np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, c2, s2, 0.0],
        [0.0, -s2, c2, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)


def default_ref_axis(Vector3D k):
    """Return a deterministic unit transverse reference axis perpendicular to k."""
    return default_reference_axis(k)


def s_axis(Vector3D k, Vector3D n):
    """Return unit s-polarization vector perpendicular to the plane of incidence (k, n)."""
    return compute_s_axis(k, n)


def axes_rotation_mueller(Vector3D k, Vector3D e1_from, Vector3D e1_to):
    """Return 4x4 Stokes rotation matrix from e1_from to e1_to about forward propagation axis k."""
    cdef double M[16]
    rotation_mueller_from_axes(k, e1_from, e1_to, M)
    return np.array(
        [[M[4 * i + j] for j in range(4)] for i in range(4)],
        dtype=np.float64,
    )


@cython.boundscheck(False)
@cython.wraparound(False)
def conductor_fresnel_mueller_array(double cos_i, object n_vals, object k_vals):
    """Return (bins, 4, 4) smooth-conductor Fresnel Mueller matrices across wavelength bins."""
    cdef np.ndarray n_arr = np.ascontiguousarray(n_vals, dtype=np.float64)
    cdef np.ndarray k_arr = np.ascontiguousarray(k_vals, dtype=np.float64)
    cdef int bins = n_arr.shape[0]
    cdef np.ndarray out = np.empty((bins, 4, 4), dtype=np.float64)
    cdef double[::1] n_mv = n_arr
    cdef double[::1] k_mv = k_arr
    cdef double[:, :, ::1] out_mv = out
    cdef double M[16]
    cdef int i, r, c
    for i in range(bins):
        fresnel_conductor_mueller(cos_i, n_mv[i], k_mv[i], M)
        for r in range(4):
            for c in range(4):
                out_mv[i, r, c] = M[4 * r + c]
    return out


@cython.boundscheck(False)
@cython.wraparound(False)
def dielectric_fresnel_mueller_array(double cos_i, object eta_i_vals, object eta_t_vals):
    """Return (M_refl, M_trans, r_unpol) across wavelength bins for a dielectric interface."""
    cdef np.ndarray ei_arr = np.ascontiguousarray(eta_i_vals, dtype=np.float64)
    cdef np.ndarray et_arr = np.ascontiguousarray(eta_t_vals, dtype=np.float64)
    cdef int bins = ei_arr.shape[0]
    cdef np.ndarray mr = np.empty((bins, 4, 4), dtype=np.float64)
    cdef np.ndarray mt = np.empty((bins, 4, 4), dtype=np.float64)
    cdef np.ndarray ru = np.empty(bins, dtype=np.float64)
    cdef double[::1] ei_mv = ei_arr
    cdef double[::1] et_mv = et_arr
    cdef double[:, :, ::1] mr_mv = mr
    cdef double[:, :, ::1] mt_mv = mt
    cdef double[::1] ru_mv = ru
    cdef double Mr[16]
    cdef double Mt[16]
    cdef double r_avg
    cdef int i, r, c
    for i in range(bins):
        fresnel_dielectric_mueller(cos_i, ei_mv[i], et_mv[i], Mr, Mt, &r_avg)
        ru_mv[i] = r_avg
        for r in range(4):
            for c in range(4):
                mr_mv[i, r, c] = Mr[4 * r + c]
                mt_mv[i, r, c] = Mt[4 * r + c]
    return mr, mt, ru
