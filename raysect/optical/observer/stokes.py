# Copyright (c) 2014-2026, Raysect Project
# Polarized Stokes-Mueller observer pipelines and observe_stokes() driver.

"""
Stokes-Mueller polarized observer pipelines and integration helpers for Raysect
0D (``SightLine``, ``FibreOptic``) and 2D (``PinholeCamera``) observers.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Union

import numpy as np

from raysect.core import Point3D, Vector3D
from raysect.optical.observer.base.pipeline import Pipeline0D, Pipeline2D
from raysect.optical.ray import Ray
from raysect.optical.stokes import StokesSpectrum, default_ref_axis
from raysect.optical.stokes_trace import trace_stokes


@dataclass
class StokesObservation0D:
    """Result of a polarized 0D observation (SightLine / FibreOptic)."""

    wavelengths: np.ndarray          # (bins,)
    mean: np.ndarray                 # (4, bins) spectral radiance [I, Q, U, V]
    variance: np.ndarray             # (4, bins) sample variance across rays
    samples_count: int
    delta_wavelength: float
    reference_axis: Vector3D
    bounces: Optional[List[np.ndarray]] = None  # list of (4, bins) per bounce order

    @property
    def error(self) -> np.ndarray:
        return np.sqrt(np.maximum(0.0, self.variance) / max(1, self.samples_count))

    @property
    def I(self) -> np.ndarray:
        return self.mean[0]

    @property
    def Q(self) -> np.ndarray:
        return self.mean[1]

    @property
    def U(self) -> np.ndarray:
        return self.mean[2]

    @property
    def V(self) -> np.ndarray:
        return self.mean[3]

    @property
    def power(self) -> np.ndarray:
        """Wavelength-integrated [I, Q, U, V]."""
        return self.mean.sum(axis=1) * self.delta_wavelength

    def to_stokes_spectrum(self) -> StokesSpectrum:
        bins = len(self.wavelengths)
        min_wl = float(self.wavelengths[0] - 0.5 * self.delta_wavelength)
        max_wl = float(self.wavelengths[-1] + 0.5 * self.delta_wavelength)
        s = StokesSpectrum(min_wl, max_wl, bins, self.reference_axis)
        s.samples[:, :] = self.mean
        return s

    def f_refl(self) -> np.ndarray:
        """Reflected intensity fraction (I_full - I_direct) / I_full per wavelength bin."""
        if not self.bounces:
            raise RuntimeError("record_bounces=True is required to compute f_refl().")
        I_full = self.mean[0]
        I_dir = self.bounces[0][0]
        return np.divide(I_full - I_dir, I_full, out=np.zeros_like(I_full), where=(I_full > 0.0))

    def delta_pol(self, scalar_samples: np.ndarray) -> np.ndarray:
        """Polarization-neglect relative error (I_Stokes - I_scalar) / I_scalar."""
        sc = np.asarray(scalar_samples, dtype=np.float64)
        return np.divide(self.mean[0] - sc, sc, out=np.zeros_like(sc), where=(sc > 0.0))


@dataclass
class StokesObservation2D:
    """Result of a polarized 2D camera observation (PinholeCamera)."""

    wavelengths: np.ndarray          # (bins,)
    mean: np.ndarray                 # (nx, ny, 4, bins)
    variance: np.ndarray             # (nx, ny, 4, bins)
    samples_count: int
    delta_wavelength: float
    bounces: Optional[List[np.ndarray]] = None  # list of (nx, ny, 4, bins)

    @property
    def power(self) -> np.ndarray:
        """Wavelength-integrated Stokes frame of shape (nx, ny, 4)."""
        return self.mean.sum(axis=-1) * self.delta_wavelength

    @property
    def I(self) -> np.ndarray:
        return self.mean[:, :, 0, :]

    @property
    def Q(self) -> np.ndarray:
        return self.mean[:, :, 1, :]

    @property
    def U(self) -> np.ndarray:
        return self.mean[:, :, 2, :]

    @property
    def V(self) -> np.ndarray:
        return self.mean[:, :, 3, :]

    def f_refl_map(self) -> np.ndarray:
        """Total reflected intensity fraction map (nx, ny)."""
        if not self.bounces:
            raise RuntimeError("record_bounces=True is required to compute f_refl_map().")
        I_full = self.power[:, :, 0]
        I_dir = self.bounces[0][:, :, 0, :].sum(axis=-1) * self.delta_wavelength
        return np.divide(I_full - I_dir, I_full, out=np.zeros_like(I_full), where=(I_full > 0.0))

    def delta_pol_map(self, scalar_power_frame: np.ndarray) -> np.ndarray:
        """Polarization-neglect error map (nx, ny) against a scalar power frame."""
        sc = np.asarray(scalar_power_frame, dtype=np.float64)
        I_full = self.power[:, :, 0]
        return np.divide(I_full - sc, sc, out=np.zeros_like(sc), where=(sc > 0.0))


class StokesSpectralPipeline0D(Pipeline0D):
    """0D pipeline storing wavelength-resolved Stokes (I, Q, U, V) spectra."""

    def __init__(
        self,
        detector_mueller: Optional[np.ndarray] = None,
        ref_axis: Optional[Vector3D] = None,
        record_bounces: bool = False,
        name: str = "StokesSpectralPipeline0D",
    ):
        super().__init__()
        self.name = name
        self.detector_mueller = detector_mueller
        self.ref_axis = ref_axis
        self.record_bounces = bool(record_bounces)
        self.result: Optional[StokesObservation0D] = None

    @property
    def samples(self) -> Optional[np.ndarray]:
        return self.result.mean if self.result is not None else None


class StokesPowerPipeline0D(Pipeline0D):
    """0D pipeline storing wavelength-integrated Stokes [I, Q, U, V] power."""

    def __init__(
        self,
        detector_mueller: Optional[np.ndarray] = None,
        ref_axis: Optional[Vector3D] = None,
        record_bounces: bool = False,
        name: str = "StokesPowerPipeline0D",
    ):
        super().__init__()
        self.name = name
        self.detector_mueller = detector_mueller
        self.ref_axis = ref_axis
        self.record_bounces = bool(record_bounces)
        self.result: Optional[StokesObservation0D] = None

    @property
    def value(self) -> Optional[np.ndarray]:
        return self.result.power if self.result is not None else None


class StokesSpectralPipeline2D(Pipeline2D):
    """2D camera pipeline storing wavelength-resolved Stokes (nx, ny, 4, bins)."""

    def __init__(
        self,
        detector_mueller: Optional[np.ndarray] = None,
        ref_axis: Optional[Vector3D] = None,
        record_bounces: bool = False,
        name: str = "StokesSpectralPipeline2D",
    ):
        super().__init__()
        self.name = name
        self.detector_mueller = detector_mueller
        self.ref_axis = ref_axis
        self.record_bounces = bool(record_bounces)
        self.result: Optional[StokesObservation2D] = None

    @property
    def frame(self) -> Optional[np.ndarray]:
        return self.result.mean if self.result is not None else None


class StokesPowerPipeline2D(Pipeline2D):
    """2D camera pipeline storing wavelength-integrated Stokes (nx, ny, 4)."""

    def __init__(
        self,
        detector_mueller: Optional[np.ndarray] = None,
        ref_axis: Optional[Vector3D] = None,
        record_bounces: bool = False,
        name: str = "StokesPowerPipeline2D",
    ):
        super().__init__()
        self.name = name
        self.detector_mueller = detector_mueller
        self.ref_axis = ref_axis
        self.record_bounces = bool(record_bounces)
        self.result: Optional[StokesObservation2D] = None

    @property
    def frame(self) -> Optional[np.ndarray]:
        return self.result.power if self.result is not None else None


def _sample_0d_ray(observer, tf, min_wl: float, max_wl: float, bins: int, max_depth: int) -> Tuple[Ray, float]:
    cls_name = type(observer).__name__
    if cls_name == "FibreOptic":
        # Disk origin + uniform cone direction in observer local frame (+Z forward).
        # Uniform cone sampling requires a cos(theta) projected-area weight matching
        # Raysect's scalar FibreOptic observer convention.
        rad = float(observer.radius)
        u1, u2 = random.random(), random.random()
        r_d = rad * math.sqrt(u1)
        phi_d = 2.0 * math.pi * u2
        orig_l = Point3D(r_d * math.cos(phi_d), r_d * math.sin(phi_d), 0.0)

        half_rad = math.radians(float(observer.acceptance_angle))
        cos_max = math.cos(half_rad)
        u3, u4 = random.random(), random.random()
        cos_t = 1.0 - u3 * (1.0 - cos_max)
        sin_t = math.sqrt(max(0.0, 1.0 - cos_t * cos_t))
        phi_c = 2.0 * math.pi * u4
        dir_l = Vector3D(sin_t * math.cos(phi_c), sin_t * math.sin(phi_c), cos_t)
        min_d = min(3, max_depth)
        return (
            Ray(orig_l.transform(tf), dir_l.transform(tf).normalise(), min_wl, max_wl, bins, max_depth=max_depth, extinction_min_depth=min_d),
            cos_t,
        )

    # SightLine (or generic 0D observer looking along local +Z)
    orig_w = Point3D(0.0, 0.0, 0.0).transform(tf)
    dir_w = Vector3D(0.0, 0.0, 1.0).transform(tf).normalise()
    return Ray(orig_w, dir_w, min_wl, max_wl, bins, max_depth=max_depth, extinction_min_depth=min(3, max_depth)), 1.0


def observe_stokes_0d(
    observer,
    ref_axis: Optional[Vector3D] = None,
    detector_mueller: Optional[np.ndarray] = None,
    record_bounces: bool = False,
    samples: Optional[int] = None,
    max_depth: Optional[int] = None,
    scalar_mode: bool = False,
) -> StokesObservation0D:
    """Integrate a 0D observer (SightLine / FibreOptic) using Stokes-Mueller transport."""
    world = observer.root
    tf = observer.to_root()
    min_wl = float(observer.min_wavelength)
    max_wl = float(observer.max_wavelength)
    bins = int(observer.spectral_bins)
    dw = (max_wl - min_wl) / bins
    wls = np.linspace(min_wl + 0.5 * dw, max_wl - 0.5 * dw, bins)
    n_samp = int(samples if samples is not None else observer.pixel_samples)
    lim_depth = int(max_depth if max_depth is not None else observer.ray_max_depth)

    fwd_axis = Vector3D(0.0, 0.0, -1.0).transform(tf).normalise()
    if ref_axis is None:
        # Default detector reference axis: observer local +X projected perpendicular to -Z
        ref_w = Vector3D(1.0, 0.0, 0.0).transform(tf).normalise()
    else:
        ref_w = ref_axis
    proj = ref_w - fwd_axis * ref_w.dot(fwd_axis)
    ref_w = proj.normalise() if proj.length > 1e-12 else default_ref_axis(fwd_axis)

    mean = np.zeros((4, bins), dtype=np.float64)
    m2 = np.zeros((4, bins), dtype=np.float64)
    bounce_sums = (
        [np.zeros((4, bins), dtype=np.float64) for _ in range(lim_depth + 1)]
        if record_bounces
        else None
    )

    for k in range(1, n_samp + 1):
        ray, ray_weight = _sample_0d_ray(observer, tf, min_wl, max_wl, bins, lim_depth)
        if record_bounces:
            s_tot, b_list = trace_stokes(
                world, ray, ref_axis=ref_w, detector_mueller=detector_mueller,
                max_depth=lim_depth, record_bounces=True, scalar_mode=scalar_mode,
            )
            for b_idx, bs in enumerate(b_list):
                bounce_sums[b_idx] += bs.samples * ray_weight
        else:
            s_tot = trace_stokes(
                world, ray, ref_axis=ref_w, detector_mueller=detector_mueller,
                max_depth=lim_depth, record_bounces=False, scalar_mode=scalar_mode,
            )
        weighted = s_tot.samples * ray_weight
        delta = weighted - mean
        mean += delta / k
        m2 += delta * (weighted - mean)

    var = m2 / max(1, n_samp - 1) if n_samp > 1 else np.zeros_like(mean)
    bounces_avg = [bs / n_samp for bs in bounce_sums] if bounce_sums is not None else None
    return StokesObservation0D(
        wavelengths=wls,
        mean=mean,
        variance=var,
        samples_count=n_samp,
        delta_wavelength=dw,
        reference_axis=ref_w,
        bounces=bounces_avg,
    )


def observe_stokes_2d(
    camera,
    ref_axis: Optional[Vector3D] = None,
    detector_mueller: Optional[np.ndarray] = None,
    record_bounces: bool = False,
    samples: Optional[int] = None,
    max_depth: Optional[int] = None,
) -> StokesObservation2D:
    """Integrate a 2D PinholeCamera using Stokes-Mueller transport."""
    world = camera.root
    tf = camera.to_root()
    nx, ny = int(camera.pixels[0]), int(camera.pixels[1])
    min_wl = float(camera.min_wavelength)
    max_wl = float(camera.max_wavelength)
    bins = int(camera.spectral_bins)
    dw = (max_wl - min_wl) / bins
    wls = np.linspace(min_wl + 0.5 * dw, max_wl - 0.5 * dw, bins)
    n_samp = int(samples if samples is not None else camera.pixel_samples)
    lim_depth = int(max_depth if max_depth is not None else camera.ray_max_depth)

    # PinholeCamera image plane at z = 1.0 matching Raysect's convention
    image_width = 2.0 * math.tan(0.5 * math.radians(float(camera.fov)))
    pixel_step = image_width / nx
    image_start_x = 0.5 * nx * pixel_step
    image_start_y = 0.5 * ny * pixel_step

    orig_w = Point3D(0.0, 0.0, 0.0).transform(tf)
    cam_right = Vector3D(1.0, 0.0, 0.0).transform(tf).normalise() if ref_axis is None else ref_axis

    mean = np.zeros((nx, ny, 4, bins), dtype=np.float64)
    var = np.zeros((nx, ny, 4, bins), dtype=np.float64)
    bounces_arr = (
        [np.zeros((nx, ny, 4, bins), dtype=np.float64) for _ in range(lim_depth + 1)]
        if record_bounces
        else None
    )

    for ix in range(nx):
        for iy in range(ny):
            p_mean = np.zeros((4, bins), dtype=np.float64)
            p_m2 = np.zeros((4, bins), dtype=np.float64)
            for k in range(1, n_samp + 1):
                ux = random.random()
                uy = random.random()
                px = image_start_x - (ix + ux) * pixel_step
                py = image_start_y - (iy + uy) * pixel_step
                dir_w = Vector3D(px, py, 1.0).transform(tf).normalise()
                ray = Ray(orig_w, dir_w, min_wl, max_wl, bins, max_depth=lim_depth, extinction_min_depth=min(3, lim_depth))
                if record_bounces:
                    s_tot, b_list = trace_stokes(
                        world, ray, ref_axis=cam_right, detector_mueller=detector_mueller,
                        max_depth=lim_depth, record_bounces=True,
                    )
                    for b_idx, bs in enumerate(b_list):
                        bounces_arr[b_idx][ix, iy] += bs.samples / n_samp
                else:
                    s_tot = trace_stokes(
                        world, ray, ref_axis=cam_right, detector_mueller=detector_mueller,
                        max_depth=lim_depth, record_bounces=False,
                    )
                delta = s_tot.samples - p_mean
                p_mean += delta / k
                p_m2 += delta * (s_tot.samples - p_mean)
            mean[ix, iy] = p_mean
            if n_samp > 1:
                var[ix, iy] = p_m2 / (n_samp - 1)

    return StokesObservation2D(
        wavelengths=wls,
        mean=mean,
        variance=var,
        samples_count=n_samp,
        delta_wavelength=dw,
        bounces=bounces_arr,
    )


def observe_stokes(
    observer,
    ref_axis: Optional[Vector3D] = None,
    detector_mueller: Optional[np.ndarray] = None,
    record_bounces: bool = False,
    samples: Optional[int] = None,
    max_depth: Optional[int] = None,
    use_gpu: bool = True,
) -> Union[StokesObservation0D, StokesObservation2D]:
    """
    Observe ``observer`` (``SightLine``, ``FibreOptic``, or ``PinholeCamera``)
    with full Stokes-Mueller polarized light transport.

    Automatically uses ``observer.render_engine.observe_stokes(...)`` when a
    GPU render engine is attached and ``use_gpu=True``, falling back to CPU
    ``observe_stokes_0d`` / ``observe_stokes_2d`` otherwise. Also populates any
    attached ``Stokes*Pipeline*`` objects on ``observer.pipelines``.
    """
    # Check attached Stokes pipelines for default settings
    stokes_pipes = [
        p for p in getattr(observer, "pipelines", [])
        if isinstance(
            p,
            (StokesSpectralPipeline0D, StokesPowerPipeline0D, StokesSpectralPipeline2D, StokesPowerPipeline2D),
        )
    ]
    if stokes_pipes:
        p0 = stokes_pipes[0]
        if ref_axis is None:
            ref_axis = p0.ref_axis
        if detector_mueller is None:
            detector_mueller = p0.detector_mueller
        if not record_bounces:
            record_bounces = p0.record_bounces

    eng = getattr(observer, "render_engine", None)
    if use_gpu and eng is not None and hasattr(eng, "observe_stokes") and not record_bounces:
        res = eng.observe_stokes(
            observer,
            ref_axis=ref_axis,
            detector_mueller=detector_mueller,
            samples=samples,
            max_depth=max_depth,
        )
    elif hasattr(observer, "pixels"):
        res = observe_stokes_2d(
            observer,
            ref_axis=ref_axis,
            detector_mueller=detector_mueller,
            record_bounces=record_bounces,
            samples=samples,
            max_depth=max_depth,
        )
    else:
        res = observe_stokes_0d(
            observer,
            ref_axis=ref_axis,
            detector_mueller=detector_mueller,
            record_bounces=record_bounces,
            samples=samples,
            max_depth=max_depth,
        )

    for p in stokes_pipes:
        p.result = res
    return res
