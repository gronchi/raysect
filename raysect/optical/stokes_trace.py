# Copyright (c) 2014-2026, Raysect Project
# Polarized Stokes-Mueller backward ray tracer.

"""
Backward Stokes-Mueller polarized ray tracing for Raysect scenes.

Tracks forward photon propagation direction ``k = -ray.direction``, a right-handed
transverse reference axis ``e1`` perpendicular to ``k``, and a per-wavelength-bin
cumulative 4x4 Mueller throughput matrix ``M_path`` from the detector back through
every surface reflection/refraction and volume emission segment.
"""

from __future__ import annotations

import math
import random
from typing import List, Optional, Tuple, Union

import numpy as np

from raysect.core import Point3D, Vector3D
from raysect.optical.ray import Ray
from raysect.optical.stokes import (
    StokesSpectrum,
    axes_rotation_mueller,
    conductor_fresnel_mueller_array,
    default_ref_axis,
    dielectric_fresnel_mueller_array,
    s_axis,
)


def _apply_path_mueller_and_accumulate(
    dest: StokesSpectrum,
    M_path: np.ndarray,
    local_stokes: StokesSpectrum,
    k_fwd: Vector3D,
    e1_ray: Vector3D,
) -> None:
    """Rotate local_stokes into e1_ray, apply M_path (bins, 4, 4), and add into dest."""
    if local_stokes.reference_axis is not None:
        R = axes_rotation_mueller(k_fwd, local_stokes.reference_axis, e1_ray)
        S_rot = R @ local_stokes.samples  # (4, bins)
    else:
        S_rot = local_stokes.samples
    # M_path: (bins, 4, 4), S_rot: (4, bins) -> out: (4, bins)
    out = np.einsum("bij,jb->ib", M_path, S_rot)
    dest.samples += out


def _sample_volumes_stokes(
    world,
    ray: Ray,
    end_point: Point3D,
    k_fwd: Vector3D,
    e1_ray: Vector3D,
    M_path: np.ndarray,
    accum: StokesSpectrum,
) -> None:
    """Integrate volume emission along [ray.origin, end_point] for all enclosing volumes."""
    primitives = world.contains(ray.origin)
    if not primitives:
        return
    for prim in primitives:
        mat = prim.material
        if mat is None:
            continue
        if hasattr(mat, "integrate_stokes"):
            local_s = StokesSpectrum(ray.min_wavelength, ray.max_wavelength, ray.bins, e1_ray)
            local_s = mat.integrate_stokes(
                local_s,
                world,
                ray,
                prim,
                ray.origin,
                end_point,
                prim.to_local(),
                prim.to_root(),
                e1_ray,
            )
            _apply_path_mueller_and_accumulate(accum, M_path, local_s, k_fwd, e1_ray)
        else:
            # Fallback for unpolarized volume emitters (contributes to I only)
            spec = ray.new_spectrum()
            spec = mat.evaluate_volume(
                spec,
                world,
                ray,
                prim,
                ray.origin,
                end_point,
                prim.to_local(),
                prim.to_root(),
            )
            if spec is not None:
                local_s = StokesSpectrum(ray.min_wavelength, ray.max_wavelength, ray.bins, e1_ray)
                local_s.samples[0, :] = spec.samples
                _apply_path_mueller_and_accumulate(accum, M_path, local_s, k_fwd, e1_ray)


def _sample_cosine_hemisphere(n_world: Vector3D) -> Vector3D:
    """Sample a cosine-weighted direction in the hemisphere around unit normal n_world."""
    u1 = random.random()
    u2 = random.random()
    r = math.sqrt(u1)
    phi = 2.0 * math.pi * u2
    lx = r * math.cos(phi)
    ly = r * math.sin(phi)
    lz = math.sqrt(max(0.0, 1.0 - u1))
    t1 = default_ref_axis(n_world)
    t2 = n_world.cross(t1).normalise()
    return (t1 * lx + t2 * ly + n_world * lz).normalise()


def _sample_ggx_half_vector(n_world: Vector3D, roughness: float) -> Vector3D:
    """Sample GGX microfacet half-vector h in world space around unit normal n_world."""
    u1 = min(1.0 - 1e-12, max(1e-12, random.random()))
    u2 = random.random()
    theta = math.atan(roughness * math.sqrt(u1) / math.sqrt(1.0 - u1))
    phi = 2.0 * math.pi * u2
    st = math.sin(theta)
    lx = st * math.cos(phi)
    ly = st * math.sin(phi)
    lz = math.cos(theta)
    t1 = default_ref_axis(n_world)
    t2 = n_world.cross(t1).normalise()
    return (t1 * lx + t2 * ly + n_world * lz).normalise()


def _smith_g1_ggx(cos_theta: float, r2: float) -> float:
    if cos_theta <= 0.0:
        return 0.0
    return (2.0 * cos_theta) / (cos_theta + math.sqrt(r2 + (1.0 - r2) * cos_theta * cos_theta))


def _scalar_mueller(M: np.ndarray) -> np.ndarray:
    """Project a (bins, 4, 4) Mueller matrix onto its unpolarized M_00 scalar component."""
    out = np.zeros_like(M)
    out[:, 0, 0] = M[:, 0, 0]
    return out


def trace_stokes(
    world,
    ray: Ray,
    ref_axis: Optional[Vector3D] = None,
    detector_mueller: Optional[np.ndarray] = None,
    max_depth: Optional[int] = None,
    record_bounces: bool = False,
    scalar_mode: bool = False,
) -> Union[StokesSpectrum, Tuple[StokesSpectrum, List[StokesSpectrum]]]:
    """
    Trace a single ray backward through ``world`` with full wavelength-resolved
    Stokes-Mueller polarization transport.

    Parameters
    ----------
    world : raysect.optical.World
        Scenegraph world to trace.
    ray : raysect.optical.Ray
        Primary backward ray from the detector into the scene.
    ref_axis : Vector3D, optional
        Detector transverse reference axis perpendicular to ``-ray.direction``.
        If omitted, a deterministic axis perpendicular to ``-ray.direction`` is used.
    detector_mueller : ndarray of shape (4, 4) or (bins, 4, 4), optional
        Mueller matrix of the detector optical train (polarizer, retarder, window,
        grating, etc.). Defaults to the 4x4 identity matrix.
    max_depth : int, optional
        Maximum reflection/refraction bounces (defaults to ``ray.max_depth``).
    record_bounces : bool, optional
        If ``True``, return ``(total_stokes, bounce_list)`` where ``bounce_list[b]``
        is the contribution from bounce order ``b`` (``0`` = direct light).

    Returns
    -------
    StokesSpectrum or (StokesSpectrum, list[StokesSpectrum])
    """
    bins = ray.bins
    min_wl = ray.min_wavelength
    max_wl = ray.max_wavelength
    limit_depth = ray.max_depth if max_depth is None else int(max_depth)

    k_fwd0 = (-ray.direction).normalise()
    if ref_axis is None:
        e1_det = default_ref_axis(k_fwd0)
    else:
        # Project ref_axis perpendicular to k_fwd0
        proj = ref_axis - k_fwd0 * ref_axis.dot(k_fwd0)
        if proj.length < 1e-12:
            e1_det = default_ref_axis(k_fwd0)
        else:
            e1_det = proj.normalise()

    # Cumulative Mueller throughput M_path: shape (bins, 4, 4)
    M_path = np.broadcast_to(np.eye(4, dtype=np.float64), (bins, 4, 4)).copy()
    if detector_mueller is not None:
        dm = np.ascontiguousarray(detector_mueller, dtype=np.float64)
        if dm.ndim == 2 and dm.shape == (4, 4):
            M_path = np.broadcast_to(dm, (bins, 4, 4)).copy()
        elif dm.ndim == 3 and dm.shape == (bins, 4, 4):
            M_path = dm.copy()
        else:
            raise ValueError("detector_mueller must have shape (4, 4) or (bins, 4, 4).")
    if scalar_mode:
        M_path = _scalar_mueller(M_path)

    total = StokesSpectrum(min_wl, max_wl, bins, e1_det)
    bounces: Optional[List[StokesSpectrum]] = (
        [StokesSpectrum(min_wl, max_wl, bins, e1_det) for _ in range(limit_depth + 1)]
        if record_bounces
        else None
    )

    cur_ray = ray
    cur_e1 = e1_det
    depth = 0
    max_segments = max(64, (limit_depth + 1) * 8)

    for _seg in range(max_segments):
        k_fwd = (-cur_ray.direction).normalise()
        target_buf = bounces[depth] if bounces is not None else total

        intersection = world.hit(cur_ray)
        if intersection is None:
            break

        hit_w = intersection.hit_point.transform(intersection.primitive_to_world)

        # 1. Volume emission along this segment [cur_ray.origin -> hit_w]
        _sample_volumes_stokes(world, cur_ray, hit_w, k_fwd, cur_e1, M_path, target_buf)

        prim = intersection.primitive
        mat = prim.material
        if mat is None:
            next_orig = (
                intersection.outside_point.transform(intersection.primitive_to_world)
                if intersection.exiting
                else intersection.inside_point.transform(intersection.primitive_to_world)
            )
            cur_ray = cur_ray.spawn_daughter(next_orig, cur_ray.direction)
            continue

        mat_name = type(mat).__name__

        # World-space geometric normal oriented toward incoming backward ray (-cur_ray.direction = k_fwd)
        n_world = intersection.normal.transform(intersection.primitive_to_world).normalise()
        n_vec = Vector3D(n_world.x, n_world.y, n_world.z)
        n_face = -n_vec if n_vec.dot(k_fwd) < 0.0 else n_vec
        exiting_geom = bool(intersection.exiting)
        refl_origin = (
            intersection.inside_point.transform(intersection.primitive_to_world)
            if exiting_geom
            else intersection.outside_point.transform(intersection.primitive_to_world)
        )
        trans_origin = (
            intersection.outside_point.transform(intersection.primitive_to_world)
            if exiting_geom
            else intersection.inside_point.transform(intersection.primitive_to_world)
        )

        # 2. Check custom Mueller surface hook first
        if hasattr(mat, "evaluate_stokes_surface"):
            emitted, next_dir, next_orig, M_surf, next_e1 = mat.evaluate_stokes_surface(
                world, cur_ray, intersection, k_fwd, cur_e1, n_face, refl_origin, trans_origin
            )
            if emitted is not None:
                _apply_path_mueller_and_accumulate(target_buf, M_path, emitted, k_fwd, cur_e1)
            if next_dir is None or depth >= limit_depth:
                break
            if scalar_mode:
                M_surf = _scalar_mueller(M_surf)
            M_path = np.einsum("bij,bjk->bik", M_path, M_surf)
            cur_ray = cur_ray.spawn_daughter(next_orig, next_dir)
            cur_e1 = next_e1
            depth += 1
            continue

        # 3. Built-in Raysect materials
        if mat_name == "AbsorbingSurface":
            break

        if mat_name in ("PlasmaMaterial", "BeamMaterial", "RadiationFunction", "VolumeTransform", "NullSurface", "NullMaterial"):
            # Pure volume boundary: pass straight through without incrementing bounce count
            cur_ray = cur_ray.spawn_daughter(trans_origin, cur_ray.direction)
            continue

        if mat_name == "UniformSurfaceEmitter":
            em_samples = mat.emission_spectrum.sample(min_wl, max_wl, bins) * float(mat.scale)
            local_s = StokesSpectrum(min_wl, max_wl, bins, cur_e1)
            local_s.samples[0, :] = em_samples
            _apply_path_mueller_and_accumulate(target_buf, M_path, local_s, k_fwd, cur_e1)
            break

        if depth >= limit_depth:
            break

        if mat_name == "Conductor":
            cos_i = max(0.0, min(1.0, n_face.dot(k_fwd)))
            d_next = (n_face * (2.0 * cos_i) - k_fwd).normalise()
            k_in = -d_next

            s_vec = s_axis(k_in, n_face)
            R_out = axes_rotation_mueller(k_fwd, s_vec, cur_e1)

            n_arr = mat.index.sample(min_wl, max_wl, bins)
            k_arr = mat.extinction.sample(min_wl, max_wl, bins)
            M_F = conductor_fresnel_mueller_array(cos_i, n_arr, k_arr)

            M_step = np.einsum("ij,bjk->bik", R_out, M_F)
            if scalar_mode:
                M_step = _scalar_mueller(M_step)
            M_path = np.einsum("bij,bjk->bik", M_path, M_step)
            cur_e1 = s_vec
            cur_ray = cur_ray.spawn_daughter(refl_origin, d_next)
            depth += 1
            continue

        if mat_name == "RoughConductor":
            rough = float(mat.roughness)
            r2 = rough * rough
            cos_o = n_face.dot(k_fwd)
            if cos_o <= 1e-12:
                break

            h = _sample_ggx_half_vector(n_face, rough)
            cos_oh = k_fwd.dot(h)
            if cos_oh <= 1e-12:
                break
            d_next = (h * (2.0 * cos_oh) - k_fwd).normalise()
            cos_i_macro = n_face.dot(d_next)
            if cos_i_macro <= 1e-12:
                break
            cos_nh = max(1e-12, n_face.dot(h))

            G = _smith_g1_ggx(cos_o, r2) * _smith_g1_ggx(cos_i_macro, r2)
            weight = (G * cos_oh) / (cos_o * cos_nh)

            k_in = -d_next
            s_vec = s_axis(k_in, h)
            R_out = axes_rotation_mueller(k_fwd, s_vec, cur_e1)

            n_arr = mat.index.sample(min_wl, max_wl, bins)
            k_arr = mat.extinction.sample(min_wl, max_wl, bins)
            M_F = conductor_fresnel_mueller_array(cos_oh, n_arr, k_arr)

            M_step = np.einsum("ij,bjk->bik", R_out, M_F) * weight
            if scalar_mode:
                M_step = _scalar_mueller(M_step)
            M_path = np.einsum("bij,bjk->bik", M_path, M_step)
            cur_e1 = s_vec
            cur_ray = cur_ray.spawn_daughter(refl_origin, d_next)
            depth += 1
            continue

        if mat_name == "Lambert":
            d_next = _sample_cosine_hemisphere(n_face)
            k_in = -d_next
            refl_sf = getattr(mat, "reflectivity", getattr(mat, "albedo", None))
            if refl_sf is not None and hasattr(refl_sf, "sample"):
                alb = refl_sf.sample(min_wl, max_wl, bins)
            else:
                alb = np.ones(bins, dtype=np.float64) * 0.5
            M_depol = np.zeros((bins, 4, 4), dtype=np.float64)
            M_depol[:, 0, 0] = alb
            M_path = np.einsum("bij,bjk->bik", M_path, M_depol)
            cur_e1 = default_ref_axis(k_in)
            cur_ray = cur_ray.spawn_daughter(refl_origin, d_next)
            depth += 1
            continue

        if mat_name == "Dielectric":
            cos_i = max(0.0, min(1.0, n_face.dot(k_fwd)))
            n_int = mat.index.sample(min_wl, max_wl, bins)
            n_ext = mat.external_index.sample(min_wl, max_wl, bins)
            if exiting_geom:
                eta_i, eta_t = n_int, n_ext
            else:
                eta_i, eta_t = n_ext, n_int

            M_refl, M_trans, r_unpol = dielectric_fresnel_mueller_array(cos_i, eta_i, eta_t)
            p_refl = float(np.clip(r_unpol[bins // 2], 0.0, 1.0))
            if random.random() < p_refl:
                d_next = (n_face * (2.0 * cos_i) - k_fwd).normalise()
                k_in = -d_next
                s_vec = s_axis(k_in, n_face)
                R_out = axes_rotation_mueller(k_fwd, s_vec, cur_e1)
                M_step = np.einsum("ij,bjk->bik", R_out, M_refl) / max(p_refl, 1e-12)
                if scalar_mode:
                    M_step = _scalar_mueller(M_step)
                M_path = np.einsum("bij,bjk->bik", M_path, M_step)
                cur_e1 = s_vec
                cur_ray = cur_ray.spawn_daughter(refl_origin, d_next)
            else:
                eta = float(eta_i[bins // 2] / eta_t[bins // 2])
                sin_t2 = eta * eta * max(0.0, 1.0 - cos_i * cos_i)
                if sin_t2 >= 1.0:
                    break
                cos_t = math.sqrt(1.0 - sin_t2)
                d_next = ((-k_fwd) * eta + n_face * (eta * cos_i - cos_t)).normalise()
                k_in = -d_next
                s_vec = s_axis(k_in, n_face)
                R_out = axes_rotation_mueller(k_fwd, s_vec, cur_e1)
                M_step = np.einsum("ij,bjk->bik", R_out, M_trans) / max(1.0 - p_refl, 1e-12)
                if scalar_mode:
                    M_step = _scalar_mueller(M_step)
                M_path = np.einsum("bij,bjk->bik", M_path, M_step)
                cur_e1 = s_vec
                cur_ray = cur_ray.spawn_daughter(trans_origin, d_next)
            depth += 1
            continue

        break

    if bounces is not None:
        for b in bounces:
            total.add_stokes(b)
        return total, bounces

    return total
