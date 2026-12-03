# Copyright (c) 2014-2026, Raysect Project
# Polarized rough-metal, mixed-surface, and measured Mueller-BRDF materials.

"""
Polarized surface reflection models (pBRDFs) for Stokes-Mueller ray tracing:

- ``AnisotropicRoughConductor``: Single-scattering polarized anisotropic GGX
  microfacet conductor (Family B: machined / rolled metallic PFCs).
- ``PolarisedMixture``: Passive specular + depolarizing Lambertian mixture
  with optional specular depolarization (Family C: oxidized / degraded PFCs).
- ``MeasuredMuellerBRDF``: Tabulated wavelength- and angle-resolved 4x4 Mueller
  BRDF with realizability verification and specular+cosine mixture importance
  sampling (Level 4: coupon / WEST-style polarimetric gonioreflectometer data).

All classes subclass ``raysect.optical.material.Material`` and implement the
``evaluate_stokes_surface(...)`` protocol consumed by ``raysect.optical.trace_stokes``.
"""

from __future__ import annotations

import math
import random
from typing import Optional, Tuple

import numpy as np

from raysect.core import Point3D, Vector3D
from raysect.optical.material.material import Material
from raysect.optical.spectralfunction import ConstantSF, SpectralFunction
from raysect.optical.stokes import (
    axes_rotation_mueller,
    conductor_fresnel_mueller_array,
    default_ref_axis,
    s_axis,
)


def _tangent_frame(n_face: Vector3D, tangent: Optional[Vector3D]) -> Tuple[Vector3D, Vector3D]:
    """Build orthonormal (t1, t2) tangent frame perpendicular to unit normal n_face."""
    if tangent is not None:
        proj = tangent - n_face * tangent.dot(n_face)
        if proj.length > 1e-12:
            t1 = proj.normalise()
            t2 = n_face.cross(t1).normalise()
            return t1, t2
    t1 = default_ref_axis(n_face)
    t2 = n_face.cross(t1).normalise()
    return t1, t2


def _smith_g1_aniso_ggx(vx: float, vy: float, vz: float, ax: float, ay: float) -> float:
    if vz <= 0.0:
        return 0.0
    return (2.0 * vz) / (vz + math.sqrt((ax * vx) ** 2 + (ay * vy) ** 2 + vz * vz))


def _sample_cosine_hemisphere(n_face: Vector3D) -> Vector3D:
    u1 = random.random()
    u2 = random.random()
    r = math.sqrt(u1)
    phi = 2.0 * math.pi * u2
    lx = r * math.cos(phi)
    ly = r * math.sin(phi)
    lz = math.sqrt(max(0.0, 1.0 - u1))
    t1, t2 = _tangent_frame(n_face, None)
    return (t1 * lx + t2 * ly + n_face * lz).normalise()


def _apply_output_depolariser(M: np.ndarray, depolarisation: float) -> np.ndarray:
    """Apply physical output depolarizer D = diag(1, 1-d, 1-d, 1-d) to M (bins, 4, 4)."""
    if depolarisation <= 0.0:
        return M
    keep = 1.0 - depolarisation
    out = M.copy()
    out[:, 1:, :] *= keep
    return out


class AnisotropicRoughConductor(Material):
    """
    Single-scattering polarized anisotropic GGX microfacet conductor.

    Models rough or directionally machined/rolled metallic surfaces (e.g., W / WHA
    tokamak tiles) with independent roughnesses ``roughness_x`` and ``roughness_y``
    aligned to a surface ``tangent`` direction, exact complex Fresnel Mueller
    matrices evaluated about the sampled microfacet half-vector, and optional
    physically realizable output depolarization.
    """

    def __init__(
        self,
        index: SpectralFunction,
        extinction: SpectralFunction,
        roughness_x: float,
        roughness_y: Optional[float] = None,
        tangent: Optional[Vector3D] = None,
        depolarisation: float = 0.0,
    ):
        super().__init__()
        self.index = index
        self.extinction = extinction
        if roughness_x <= 0.0:
            raise ValueError("roughness_x must be > 0.")
        if roughness_y is None:
            roughness_y = roughness_x
        if roughness_y <= 0.0:
            raise ValueError("roughness_y must be > 0.")
        if not (0.0 <= depolarisation <= 1.0):
            raise ValueError("depolarisation must be in [0, 1].")
        self.roughness_x = float(roughness_x)
        self.roughness_y = float(roughness_y)
        self.tangent = tangent.normalise() if tangent is not None else None
        self.depolarisation = float(depolarisation)

    def evaluate_stokes_surface(
        self,
        world,
        ray,
        intersection,
        k_fwd: Vector3D,
        cur_e1: Vector3D,
        n_face: Vector3D,
        refl_origin: Point3D,
        trans_origin: Point3D,
    ):
        ax = self.roughness_x
        ay = self.roughness_y
        t1, t2 = _tangent_frame(n_face, self.tangent)

        # Express outgoing forward direction (toward detector = k_fwd) in tangent frame
        wo_x = k_fwd.dot(t1)
        wo_y = k_fwd.dot(t2)
        wo_z = k_fwd.dot(n_face)
        if wo_z <= 1e-12:
            return None, None, None, None, cur_e1

        # Sample anisotropic GGX microfacet normal h in tangent space: p(h) = D(h) * h_z
        u1 = min(1.0 - 1e-12, max(1e-12, random.random()))
        u2 = random.random()
        r_slope = math.sqrt(u1 / (1.0 - u1))
        phi = 2.0 * math.pi * u2
        hx_u = ax * r_slope * math.cos(phi)
        hy_u = ay * r_slope * math.sin(phi)
        hz_u = 1.0
        inv_hlen = 1.0 / math.sqrt(hx_u * hx_u + hy_u * hy_u + hz_u * hz_u)
        hx = hx_u * inv_hlen
        hy = hy_u * inv_hlen
        hz = hz_u * inv_hlen

        h_world = (t1 * hx + t2 * hy + n_face * hz).normalise()
        cos_oh = k_fwd.dot(h_world)
        if cos_oh <= 1e-12:
            return None, None, None, None, cur_e1

        # Reflected backward ray direction (points toward incoming light source)
        d_next = (h_world * (2.0 * cos_oh) - k_fwd).normalise()
        wi_x = d_next.dot(t1)
        wi_y = d_next.dot(t2)
        wi_z = d_next.dot(n_face)
        if wi_z <= 1e-12:
            return None, None, None, None, cur_e1

        # Exact anisotropic Smith GGX masking-shadowing weight (D(h) cancels analytically!)
        G = _smith_g1_aniso_ggx(wo_x, wo_y, wo_z, ax, ay) * _smith_g1_aniso_ggx(wi_x, wi_y, wi_z, ax, ay)
        weight = (G * cos_oh) / (wo_z * max(hz, 1e-12))

        k_in = -d_next
        s_vec = s_axis(k_in, h_world)
        R_out = axes_rotation_mueller(k_fwd, s_vec, cur_e1)

        n_arr = self.index.sample(ray.min_wavelength, ray.max_wavelength, ray.bins)
        k_arr = self.extinction.sample(ray.min_wavelength, ray.max_wavelength, ray.bins)
        M_F = conductor_fresnel_mueller_array(cos_oh, n_arr, k_arr)
        M_F = _apply_output_depolariser(M_F, self.depolarisation)

        M_surf = np.einsum("ij,bjk->bik", R_out, M_F) * weight
        return None, d_next, refl_origin, M_surf, s_vec


class PolarisedMixture(Material):
    """
    Passive polarized specular + depolarizing diffuse mixture (Family C).

    Combines a polarized metallic specular lobe (smooth ``Conductor``, isotropic
    ``RoughConductor``, or ``AnisotropicRoughConductor``) weighted by
    ``specular_fraction`` with an ideal depolarizing Lambertian component weighted
    by ``diffuse_albedo``. Enforces ``specular_fraction + diffuse_albedo <= 1.0``
    for energy conservation.
    """

    def __init__(
        self,
        index: SpectralFunction,
        extinction: SpectralFunction,
        specular_fraction: float = 0.7,
        diffuse_albedo: float = 0.2,
        roughness_x: float = 0.15,
        roughness_y: Optional[float] = None,
        tangent: Optional[Vector3D] = None,
        depolarisation: float = 0.0,
    ):
        super().__init__()
        if not (0.0 <= specular_fraction <= 1.0):
            raise ValueError("specular_fraction must be in [0, 1].")
        if not (0.0 <= diffuse_albedo <= 1.0):
            raise ValueError("diffuse_albedo must be in [0, 1].")
        if specular_fraction + diffuse_albedo > 1.0 + 1e-12:
            raise ValueError("Passivity violated: specular_fraction + diffuse_albedo must be <= 1.0.")
        if not (0.0 <= depolarisation <= 1.0):
            raise ValueError("depolarisation must be in [0, 1].")

        self.index = index
        self.extinction = extinction
        self.specular_fraction = float(specular_fraction)
        self.diffuse_albedo = float(diffuse_albedo)
        self.depolarisation = float(depolarisation)
        self._roughness_x = float(roughness_x)
        self._roughness_y = float(roughness_y) if roughness_y is not None else float(roughness_x)
        self._specular_lobe = (
            AnisotropicRoughConductor(
                index,
                extinction,
                roughness_x=self._roughness_x,
                roughness_y=self._roughness_y,
                tangent=tangent,
                depolarisation=self.depolarisation,
            )
            if self._roughness_x > 0.0
            else None
        )

    def evaluate_stokes_surface(
        self,
        world,
        ray,
        intersection,
        k_fwd: Vector3D,
        cur_e1: Vector3D,
        n_face: Vector3D,
        refl_origin: Point3D,
        trans_origin: Point3D,
    ):
        ws = self.specular_fraction
        wd = self.diffuse_albedo
        w_tot = ws + wd
        if w_tot <= 0.0:
            return None, None, None, None, cur_e1

        p_spec = ws / w_tot
        if random.random() < p_spec:
            if self._specular_lobe is not None:
                emitted, d_next, orig, M_surf, next_e1 = self._specular_lobe.evaluate_stokes_surface(
                    world, ray, intersection, k_fwd, cur_e1, n_face, refl_origin, trans_origin
                )
                if d_next is None:
                    return None, None, None, None, cur_e1
                return emitted, d_next, orig, M_surf * (ws / p_spec), next_e1

            # Smooth specular fallback (roughness_x == 0)
            cos_i = max(0.0, min(1.0, n_face.dot(k_fwd)))
            d_next = (n_face * (2.0 * cos_i) - k_fwd).normalise()
            k_in = -d_next
            s_vec = s_axis(k_in, n_face)
            R_out = axes_rotation_mueller(k_fwd, s_vec, cur_e1)
            n_arr = self.index.sample(ray.min_wavelength, ray.max_wavelength, ray.bins)
            k_arr = self.extinction.sample(ray.min_wavelength, ray.max_wavelength, ray.bins)
            M_F = conductor_fresnel_mueller_array(cos_i, n_arr, k_arr)
            M_F = _apply_output_depolariser(M_F, self.depolarisation)
            M_surf = np.einsum("ij,bjk->bik", R_out, M_F) * (ws / p_spec)
            return None, d_next, refl_origin, M_surf, s_vec

        # Ideal depolarizing Lambertian branch
        d_next = _sample_cosine_hemisphere(n_face)
        k_in = -d_next
        M_depol = np.zeros((ray.bins, 4, 4), dtype=np.float64)
        M_depol[:, 0, 0] = wd / (1.0 - p_spec)
        return None, d_next, refl_origin, M_depol, default_ref_axis(k_in)


class MeasuredMuellerBRDF(Material):
    """
    Tabulated wavelength- and angle-resolved 4x4 Mueller BRDF (Level 4).

    Parameters
    ----------
    wavelengths : 1D array of wavelengths (nm), strictly increasing.
    theta_i : 1D array of incident polar angles (rad) in [0, pi/2], strictly increasing.
    theta_o : 1D array of outgoing polar angles (rad) in [0, pi/2], strictly increasing.
    mueller_table : ndarray of shape ``(n_wl, n_ti, n_to, 4, 4)`` (isotropic in azimuth)
        or ``(n_wl, n_ti, n_to, n_dp, 4, 4)`` (azimuth-resolved), in units of ``sr^-1``,
        expressed in the local macroscopic ``(s_i, p_i) -> (s_o, p_o)`` planes.
    delta_phi : optional 1D array of relative azimuths ``|phi_o - phi_i|`` in ``[0, pi]``.
    lobe_roughness : float, optional
        GGX roughness of the importance-sampling specular lobe (default=0.15).
    lobe_weight : float, optional
        Mixture probability of sampling the specular GGX lobe vs. cosine hemisphere (default=0.7).
    validate : bool, optional
        If True (default), verify physicality across all tabulated entries on init.
    """

    def __init__(
        self,
        wavelengths,
        theta_i,
        theta_o,
        mueller_table,
        delta_phi=None,
        lobe_roughness: float = 0.15,
        lobe_weight: float = 0.7,
        validate: bool = True,
    ):
        super().__init__()
        self.wavelengths = np.ascontiguousarray(wavelengths, dtype=np.float64)
        self.theta_i = np.ascontiguousarray(theta_i, dtype=np.float64)
        self.theta_o = np.ascontiguousarray(theta_o, dtype=np.float64)
        self.mueller_table = np.ascontiguousarray(mueller_table, dtype=np.float64)
        self.delta_phi = (
            np.ascontiguousarray(delta_phi, dtype=np.float64) if delta_phi is not None else None
        )
        self.lobe_roughness = max(1e-3, float(lobe_roughness))
        self.lobe_weight = float(np.clip(lobe_weight, 0.0, 1.0))

        if self.delta_phi is None:
            expected_shape = (len(self.wavelengths), len(self.theta_i), len(self.theta_o), 4, 4)
        else:
            expected_shape = (
                len(self.wavelengths),
                len(self.theta_i),
                len(self.theta_o),
                len(self.delta_phi),
                4,
                4,
            )
        if self.mueller_table.shape != expected_shape:
            raise ValueError(
                f"mueller_table shape {self.mueller_table.shape} does not match expected {expected_shape}."
            )

        if validate and not self.check_realizability():
            raise ValueError("Tabulated Mueller BRDF violates Stokes physicality (I >= 0, I^2 >= Q^2+U^2+V^2).")

    def check_realizability(self, tol: float = 1e-9) -> bool:
        """
        Verify every 4x4 Mueller table entry is physically realizable via the
        exact necessary and sufficient Cloude Hermitian coherency matrix PSD
        criterion (Cloude 1986; Gil & Bernabeu 1985):
            H(M) = (1/4) sum_{i,j} M_ij (sigma_i kron sigma_j*) >= 0,
        which guarantees I_out >= 0 and I_out^2 >= Q_out^2 + U_out^2 + V_out^2
        for ALL physical Stokes inputs on the Poincare sphere (not only the 6
        cardinal axes).
        """
        M = self.mueller_table.reshape(-1, 4, 4)
        if np.any(M[:, 0, 0] < -tol):
            return False

        # Pauli basis matrices (I, Z, X, Y) matching Stokes (I, Q, U, V)
        s0 = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
        s1 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
        s2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
        s3 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
        pauli = (s0, s1, s2, s3)

        # Precompute 4x4 basis tensors B[i, j] = 0.25 * kron(sigma_i, sigma_j.conj())
        basis = np.empty((4, 4, 4, 4), dtype=np.complex128)
        for i in range(4):
            for j in range(4):
                basis[i, j] = 0.25 * np.kron(pauli[i], pauli[j].conj())

        # H: (N_entries, 4, 4) Hermitian coherency matrices
        H = np.einsum("nij,ijkl->nkl", M, basis)
        H = 0.5 * (H + np.swapaxes(H.conj(), -1, -2))
        eigvals = np.linalg.eigvalsh(H)
        scale = np.maximum(1.0, np.max(np.abs(M), axis=(1, 2)))
        if np.any(eigvals[:, 0] < -tol * scale):
            return False
        return True

    @staticmethod
    def _interp_idx_w(grid: np.ndarray, x: float) -> Tuple[int, int, float]:
        n = len(grid)
        if n == 1 or x <= grid[0]:
            return 0, 0, 0.0
        if x >= grid[-1]:
            return n - 1, n - 1, 0.0
        j = int(np.searchsorted(grid, x, side="right")) - 1
        j = max(0, min(n - 2, j))
        w = (x - grid[j]) / (grid[j + 1] - grid[j])
        return j, j + 1, float(w)

    def evaluate_mueller(self, wls: np.ndarray, ti: float, to: float, dphi: float = 0.0) -> np.ndarray:
        """Interpolate 4x4 Mueller BRDF at (wls, ti, to[, dphi]) -> shape (len(wls), 4, 4)."""
        i0, i1, wi = self._interp_idx_w(self.theta_i, ti)
        o0, o1, wo = self._interp_idx_w(self.theta_o, to)

        # Interpolate over angles first -> (n_wl, 4, 4)
        if self.delta_phi is None:
            m_ang = (
                (1.0 - wi) * (1.0 - wo) * self.mueller_table[:, i0, o0]
                + (1.0 - wi) * wo * self.mueller_table[:, i0, o1]
                + wi * (1.0 - wo) * self.mueller_table[:, i1, o0]
                + wi * wo * self.mueller_table[:, i1, o1]
            )
        else:
            p0, p1, wp = self._interp_idx_w(self.delta_phi, dphi)
            m_p0 = (
                (1.0 - wi) * (1.0 - wo) * self.mueller_table[:, i0, o0, p0]
                + (1.0 - wi) * wo * self.mueller_table[:, i0, o1, p0]
                + wi * (1.0 - wo) * self.mueller_table[:, i1, o0, p0]
                + wi * wo * self.mueller_table[:, i1, o1, p0]
            )
            m_p1 = (
                (1.0 - wi) * (1.0 - wo) * self.mueller_table[:, i0, o0, p1]
                + (1.0 - wi) * wo * self.mueller_table[:, i0, o1, p1]
                + wi * (1.0 - wo) * self.mueller_table[:, i1, o0, p1]
                + wi * wo * self.mueller_table[:, i1, o1, p1]
            )
            m_ang = (1.0 - wp) * m_p0 + wp * m_p1

        # Interpolate over wavelengths -> (bins, 4, 4)
        bins = len(wls)
        out = np.empty((bins, 4, 4), dtype=np.float64)
        if len(self.wavelengths) == 1:
            out[:] = m_ang[0]
            return out

        idx = np.searchsorted(self.wavelengths, wls, side="right") - 1
        idx = np.clip(idx, 0, len(self.wavelengths) - 2)
        denom = self.wavelengths[idx + 1] - self.wavelengths[idx]
        t = np.clip((wls - self.wavelengths[idx]) / denom, 0.0, 1.0)
        out = (1.0 - t)[:, None, None] * m_ang[idx] + t[:, None, None] * m_ang[idx + 1]
        return out

    def _ggx_pdf(self, n_face: Vector3D, k_fwd: Vector3D, d_next: Vector3D) -> float:
        h = k_fwd + d_next
        hlen = h.length
        if hlen <= 1e-12:
            return 0.0
        h = h * (1.0 / hlen)
        hz = n_face.dot(h)
        oh = k_fwd.dot(h)
        if hz <= 0.0 or oh <= 1e-12:
            return 0.0
        r2 = self.lobe_roughness ** 2
        denom = hz * hz * (r2 - 1.0) + 1.0
        D = r2 / (math.pi * denom * denom)
        return (D * hz) / (4.0 * oh)

    def evaluate_stokes_surface(
        self,
        world,
        ray,
        intersection,
        k_fwd: Vector3D,
        cur_e1: Vector3D,
        n_face: Vector3D,
        refl_origin: Point3D,
        trans_origin: Point3D,
    ):
        cos_o = n_face.dot(k_fwd)
        if cos_o <= 1e-12:
            return None, None, None, None, cur_e1

        # Mixture importance sampling: GGX specular lobe + cosine hemisphere
        wlobe = self.lobe_weight
        if random.random() < wlobe:
            u1 = min(1.0 - 1e-12, max(1e-12, random.random()))
            u2 = random.random()
            theta = math.atan(self.lobe_roughness * math.sqrt(u1) / math.sqrt(1.0 - u1))
            phi = 2.0 * math.pi * u2
            st = math.sin(theta)
            t1, t2 = _tangent_frame(n_face, None)
            h = (t1 * (st * math.cos(phi)) + t2 * (st * math.sin(phi)) + n_face * math.cos(theta)).normalise()
            cos_oh = k_fwd.dot(h)
            if cos_oh <= 1e-12:
                return None, None, None, None, cur_e1
            d_next = (h * (2.0 * cos_oh) - k_fwd).normalise()
        else:
            d_next = _sample_cosine_hemisphere(n_face)

        cos_i = n_face.dot(d_next)
        if cos_i <= 1e-12:
            return None, None, None, None, cur_e1

        pdf = wlobe * self._ggx_pdf(n_face, k_fwd, d_next) + (1.0 - wlobe) * (cos_i / math.pi)
        if pdf <= 1e-15:
            return None, None, None, None, cur_e1

        ti = math.acos(max(0.0, min(1.0, cos_i)))
        to = math.acos(max(0.0, min(1.0, cos_o)))

        # Relative azimuth |phi_o - phi_i| in [0, pi]
        t1, t2 = _tangent_frame(n_face, None)
        phi_i = math.atan2(d_next.dot(t2), d_next.dot(t1))
        phi_o = math.atan2(k_fwd.dot(t2), k_fwd.dot(t1))
        dphi = abs((phi_o - phi_i + math.pi) % (2.0 * math.pi) - math.pi)

        wls = np.linspace(
            ray.min_wavelength + 0.5 * (ray.max_wavelength - ray.min_wavelength) / ray.bins,
            ray.max_wavelength - 0.5 * (ray.max_wavelength - ray.min_wavelength) / ray.bins,
            ray.bins,
        )
        M_brdf = self.evaluate_mueller(wls, ti, to, dphi)

        k_in = -d_next
        s_in = s_axis(k_in, n_face)
        s_out = s_axis(k_fwd, n_face)
        R_out = axes_rotation_mueller(k_fwd, s_out, cur_e1)

        M_surf = np.einsum("ij,bjk->bik", R_out, M_brdf) * (cos_i / pdf)
        return None, d_next, refl_origin, M_surf, s_in


# ---------------------------------------------------------------------------
# Family D: Diagnostic optical elements (windows, polarisers, waveplates)
# ---------------------------------------------------------------------------

class MuellerOpticalElement(Material):
    """
    Transmissive diagnostic optical element described by a 4x4 Mueller matrix.

    Can be used in two ways:
    1. Composed via :class:`MuellerChain` and passed as ``detector_mueller`` to
       ``observe_stokes`` / ``StokesSpectralPipeline0D`` / ``trace_stokes``.
    2. Assigned directly as the ``material`` of a thin optical window / baffle
       primitive in a 3D Raysect scene (transmits rays straight through while
       applying its Mueller matrix in ``axis``).
    """

    def __init__(self, matrix: np.ndarray, axis: Optional[Vector3D] = None):
        super().__init__()
        m = np.ascontiguousarray(matrix, dtype=np.float64)
        if m.shape != (4, 4):
            raise ValueError("MuellerOpticalElement matrix must have shape (4, 4).")
        self._matrix = m
        self.axis = axis

    def mueller_matrix(self, wavelengths: Optional[np.ndarray] = None) -> np.ndarray:
        """Return the element Mueller matrix of shape (4, 4) or (len(wavelengths), 4, 4)."""
        if wavelengths is None:
            return self._matrix.copy()
        n = len(wavelengths)
        return np.broadcast_to(self._matrix, (n, 4, 4)).copy()

    def evaluate_volume(self, spectrum, world, ray, primitive, start_point, end_point, to_local, to_world):
        return spectrum

    def evaluate_stokes_surface(
        self,
        world,
        ray,
        intersection,
        k_fwd: Vector3D,
        cur_e1: Vector3D,
        n_face: Vector3D,
        refl_origin: Point3D,
        trans_origin: Point3D,
    ):
        bins = ray.bins
        dw = (ray.max_wavelength - ray.min_wavelength) / bins
        wls = np.linspace(ray.min_wavelength + 0.5 * dw, ray.max_wavelength - 0.5 * dw, bins)
        M = self.mueller_matrix(wls)
        if self.axis is not None:
            proj = self.axis - k_fwd * self.axis.dot(k_fwd)
            e_elem = proj.normalise() if proj.length > 1e-12 else cur_e1
            R_to_cur = axes_rotation_mueller(k_fwd, e_elem, cur_e1)
            R_to_elem = axes_rotation_mueller(k_fwd, cur_e1, e_elem)
            M = np.einsum("ij,bjk,kl->bil", R_to_cur, M, R_to_elem)
        return None, ray.direction, trans_origin, M, cur_e1


class LinearPolariser(MuellerOpticalElement):
    """
    Linear polariser / diattenuator with transmission axis at ``angle`` (radians)
    relative to the reference ``e1`` axis.

    Parameters
    ----------
    angle : float
        Transmission axis angle in radians (0 = +Q / ``e1``, pi/2 = -Q / ``e2``).
    transmittance : float
        Maximum intensity transmittance ``T_max`` along the pass axis (default 1.0).
    extinction_ratio : float
        Leakage ratio ``T_min / T_max`` along the blocked axis (default 0.0 for ideal).
    """

    def __init__(
        self,
        angle: float = 0.0,
        transmittance: float = 1.0,
        extinction_ratio: float = 0.0,
        axis: Optional[Vector3D] = None,
    ):
        self.angle = float(angle)
        self.transmittance = float(transmittance)
        self.extinction_ratio = float(extinction_ratio)
        t_max = self.transmittance
        t_min = self.transmittance * max(0.0, self.extinction_ratio)
        a = 0.5 * (t_max + t_min)
        b = 0.5 * (t_max - t_min)
        c = math.sqrt(max(0.0, t_max * t_min))
        M0 = np.array([
            [a, b, 0.0, 0.0],
            [b, a, 0.0, 0.0],
            [0.0, 0.0, c, 0.0],
            [0.0, 0.0, 0.0, c],
        ], dtype=np.float64)
        c2 = math.cos(2.0 * self.angle)
        s2 = math.sin(2.0 * self.angle)
        R_pos = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, c2, -s2, 0.0],
            [0.0, s2, c2, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)
        R_neg = R_pos.T
        super().__init__(R_pos @ M0 @ R_neg, axis=axis)


class QuarterWavePlate(MuellerOpticalElement):
    """
    Linear retarder (default: quarter-wave plate, ``retardance = pi / 2``; also
    models half-wave plates or stress-birefringent vacuum windows).

    Parameters
    ----------
    fast_axis_angle : float
        Fast-axis angle in radians relative to ``e1``.
    retardance : float
        Phase retardance delta in radians (default ``pi / 2``).
    transmittance : float
        Intensity transmittance (default 1.0).
    """

    def __init__(
        self,
        fast_axis_angle: float = 0.0,
        retardance: float = 0.5 * math.pi,
        transmittance: float = 1.0,
        axis: Optional[Vector3D] = None,
    ):
        self.fast_axis_angle = float(fast_axis_angle)
        self.retardance = float(retardance)
        self.transmittance = float(transmittance)
        cd = math.cos(self.retardance)
        sd = math.sin(self.retardance)
        M0 = self.transmittance * np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, cd, sd],
            [0.0, 0.0, -sd, cd],
        ], dtype=np.float64)
        c2 = math.cos(2.0 * self.fast_axis_angle)
        s2 = math.sin(2.0 * self.fast_axis_angle)
        R_pos = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, c2, -s2, 0.0],
            [0.0, s2, c2, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)
        super().__init__(R_pos @ M0 @ R_pos.T, axis=axis)


class MuellerChain:
    """
    Ordered sequence of :class:`MuellerOpticalElement` (or raw ``(4, 4)`` arrays)
    from light entry to detector: ``M_total = M_N @ ... @ M_2 @ M_1``.
    """

    def __init__(self, elements):
        self.elements = list(elements)

    def mueller_matrix(self, wavelengths: Optional[np.ndarray] = None) -> np.ndarray:
        if wavelengths is None:
            M = np.eye(4, dtype=np.float64)
            for el in self.elements:
                Me = el.mueller_matrix() if hasattr(el, "mueller_matrix") else np.asarray(el, dtype=np.float64)
                M = Me @ M
            return M
        n = len(wavelengths)
        M = np.broadcast_to(np.eye(4, dtype=np.float64), (n, 4, 4)).copy()
        for el in self.elements:
            if hasattr(el, "mueller_matrix"):
                Me = el.mueller_matrix(wavelengths)
            else:
                arr = np.asarray(el, dtype=np.float64)
                Me = np.broadcast_to(arr, (n, 4, 4)) if arr.ndim == 2 else arr
            M = np.einsum("bij,bjk->bik", Me, M)
        return M


# ---------------------------------------------------------------------------
# Coherent Thin-Film Dielectric-on-Metal (Oxide / Boronization on Tungsten)
# ---------------------------------------------------------------------------

class ThinFilmConductor(Material):
    """
    Coherent single-layer dielectric/absorbing thin film (thickness ``thickness_nm``)
    over a smooth or GGX-rough conducting substrate (e.g. WO3 oxide or boronization
    film on SPARC tungsten tiles).

    Uses the exact Airy transfer-matrix reflection amplitudes ``(r_s, r_p)`` at
    each wavelength bin, reducing identically to ``Conductor`` / ``RoughConductor``
    when ``thickness_nm == 0``.
    """

    def __init__(
        self,
        index,
        extinction,
        film_index,
        film_extinction=None,
        thickness_nm: float = 0.0,
        roughness: float = 0.0,
    ):
        super().__init__()
        self.index = index
        self.extinction = extinction
        self.film_index = film_index
        self.film_extinction = film_extinction
        self.thickness_nm = max(0.0, float(thickness_nm))
        self.roughness = max(0.0, float(roughness))

    def evaluate_stokes_surface(
        self,
        world,
        ray,
        intersection,
        k_fwd: Vector3D,
        cur_e1: Vector3D,
        n_face: Vector3D,
        refl_origin: Point3D,
        trans_origin: Point3D,
    ):
        from raysect.optical.stokes import thin_film_conductor_mueller_array

        cos_o = n_face.dot(k_fwd)
        if cos_o <= 1e-12:
            return None, None, None, None, cur_e1

        bins = ray.bins
        dw = (ray.max_wavelength - ray.min_wavelength) / bins
        wls = np.linspace(ray.min_wavelength + 0.5 * dw, ray.max_wavelength - 0.5 * dw, bins)

        n_sub = self.index.sample(ray.min_wavelength, ray.max_wavelength, bins)
        k_sub = self.extinction.sample(ray.min_wavelength, ray.max_wavelength, bins)
        n_flm = self.film_index.sample(ray.min_wavelength, ray.max_wavelength, bins)
        if self.film_extinction is not None:
            k_flm = self.film_extinction.sample(ray.min_wavelength, ray.max_wavelength, bins)
        else:
            k_flm = np.zeros(bins, dtype=np.float64)

        if self.roughness <= 1e-9:
            cos_i = max(0.0, min(1.0, cos_o))
            d_next = (n_face * (2.0 * cos_i) - k_fwd).normalise()
            s_vec = s_axis(-d_next, n_face)
            R_out = axes_rotation_mueller(k_fwd, s_vec, cur_e1)
            M_F = thin_film_conductor_mueller_array(
                cos_i, wls, n_flm, k_flm, self.thickness_nm, n_sub, k_sub
            )
            M_step = np.einsum("ij,bjk->bik", R_out, M_F)
            return None, d_next, refl_origin, M_step, s_vec

        # Polarized GGX microfacet with Airy thin-film Fresnel at microfacet angle theta_d
        r = self.roughness
        r2 = r * r
        u1 = min(1.0 - 1e-12, max(1e-12, random.random()))
        u2 = random.random()
        theta = math.atan(r * math.sqrt(u1) / math.sqrt(1.0 - u1))
        phi = 2.0 * math.pi * u2
        st = math.sin(theta)
        t1, t2 = _tangent_frame(n_face, None)
        h = (t1 * (st * math.cos(phi)) + t2 * (st * math.sin(phi)) + n_face * math.cos(theta)).normalise()

        cos_oh = k_fwd.dot(h)
        if cos_oh <= 1e-12:
            return None, None, None, None, cur_e1
        d_next = (h * (2.0 * cos_oh) - k_fwd).normalise()
        cos_i = n_face.dot(d_next)
        if cos_i <= 1e-12:
            return None, None, None, None, cur_e1
        cos_nh = max(1e-12, n_face.dot(h))

        g1o = (2.0 * cos_o) / (cos_o + math.sqrt(r2 + (1.0 - r2) * cos_o * cos_o))
        g1i = (2.0 * cos_i) / (cos_i + math.sqrt(r2 + (1.0 - r2) * cos_i * cos_i))
        weight = (g1o * g1i * cos_oh) / (cos_o * cos_nh)

        s_vec = s_axis(-d_next, h)
        R_out = axes_rotation_mueller(k_fwd, s_vec, cur_e1)
        M_F = thin_film_conductor_mueller_array(
            cos_oh, wls, n_flm, k_flm, self.thickness_nm, n_sub, k_sub
        )
        M_step = np.einsum("ij,bjk->bik", R_out, M_F) * weight
        return None, d_next, refl_origin, M_step, s_vec
