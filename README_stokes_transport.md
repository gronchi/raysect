# Polarized Stokes–Mueller Radiative Transport in Raysect

This document describes how to use the wavelength-resolved polarized **Stokes–Mueller radiative transport** implemented on the `feature/polarized-stokes-transport` branch of **Raysect**.

> **Installation note (existing environments):** Running `pip install` into an active Python/conda environment overwrites the existing installation in that environment. To keep an existing installation untouched, install into a fresh environment (e.g., `mamba create -n cherab-stokes python=3.11 && mamba activate cherab-stokes`). To overwrite an existing `raysect` / `cherab` / `cherab-solps` installation cleanly when version numbers are unchanged (avoiding `Requirement already satisfied` on dependencies), run:
> ```bash
> pip install --upgrade --force-reinstall --no-deps \
>   "git+https://github.com/gronchi/raysect.git@feature/polarized-stokes-transport" \
>   "git+https://github.com/gronchi/cherab-core.git@feature/polarized-stokes-transport" \
>   "git+https://github.com/gronchi/cherab-solps.git@feature/polarized-stokes-transport"
> ```

---

## 1. Conventions & Physics Overview

Raysect's polarized transport propagates a 4-component spectral Stokes vector

$$\mathbf{S}(\lambda) = \begin{bmatrix} I(\lambda) \\ Q(\lambda) \\ U(\lambda) \\ V(\lambda) \end{bmatrix}$$

along each ray in a right-handed orthonormal frame $(\hat{\mathbf{e}}_1, \hat{\mathbf{e}}_2, \hat{\mathbf{k}}_{\mathrm{fwd}})$:

- **Propagation direction**: $\hat{\mathbf{k}}_{\mathrm{fwd}} = -\hat{\mathbf{d}}_{\mathrm{ray}}$ points *from the emitter toward the detector* (opposite to the backward-traced `Ray.direction`).
- **Basis**: $\hat{\mathbf{e}}_1 \perp \hat{\mathbf{k}}_{\mathrm{fwd}}$ defines the $+Q$ reference axis, and $\hat{\mathbf{e}}_2 = \hat{\mathbf{k}}_{\mathrm{fwd}} \times \hat{\mathbf{e}}_1$.
- **Stokes sign convention**:
  - $+Q$: linear polarization along $\hat{\mathbf{e}}_1$; $-Q$: along $\hat{\mathbf{e}}_2$.
  - $+U$: linear polarization at $+45^\circ$ from $\hat{\mathbf{e}}_1$ toward $\hat{\mathbf{e}}_2$; $-U$: at $-45^\circ$.
  - $+V$: right-handed circular polarization (consistent with Mitsuba 3 `scalar_spectral_polarized`).
- **Frame rotation**: Rotating the reference axis from $\hat{\mathbf{e}}_1$ to $\hat{\mathbf{e}}'_1$ by angle $\phi$ about $\hat{\mathbf{k}}_{\mathrm{fwd}}$ multiplies $\mathbf{S}$ by the $4\times 4$ rotation Mueller matrix $\mathbf{R}(\phi)$ (`axes_rotation_mueller(k_fwd, e1_from, e1_to)`).
- **Physicality**: Every valid Stokes spectrum satisfies $I \ge 0$ and $I^2 \ge Q^2 + U^2 + V^2$ per wavelength bin (`StokesSpectrum.is_physical()`).

Existing scalar Raysect tracing (`ray.trace()`, `observe()`, `SpectralRadiancePipeline0D`, etc.) is completely unchanged and unaffected.

---

## 2. Core Data Structures & Mueller Helpers (`raysect.optical.stokes`)

All low-level primitives are re-exported from `raysect.optical`:

```python
import numpy as np
from raysect.core import Vector3D
from raysect.optical import (
    StokesSpectrum,
    default_ref_axis,
    s_axis,
    axes_rotation_mueller,
    conductor_fresnel_mueller,
    conductor_fresnel_mueller_array,
    dielectric_fresnel_mueller,
    thin_film_conductor_mueller_array,
    linear_polariser_mueller,
    quarter_wave_plate_mueller,
)
```

### Creating and Manipulating a `StokesSpectrum`

```python
k_fwd = Vector3D(0, 0, -1)
ref = Vector3D(1, 0, 0)
stokes = StokesSpectrum(min_wavelength=400.0, max_wavelength=700.0, bins=300, reference_axis=ref)

# stokes.samples has shape (4, bins) for [I, Q, U, V]
stokes.samples[0, :] = 1.0   # I
stokes.samples[1, :] = 0.6   # Q

# Rotate reference frame, apply a 4x4 or (bins, 4, 4) Mueller matrix
stokes.rotate_to_axis(k_fwd, Vector3D(0, 1, 0))
stokes.apply_mueller(linear_polariser_mueller(0.0))

assert stokes.is_physical()
scalar_spec = stokes.to_spectrum()  # extracts I(lambda) as a Raysect Spectrum
total_stokes = stokes.total()       # wavelength-integrated [I, Q, U, V]
```

### Exact Fresnel & Thin-Film Mueller Matrices

- `conductor_fresnel_mueller(incidence_angle, n, k)` — exact complex Fresnel $4\times 4$ reflection Mueller matrix in the local $(s, p)$ plane (`incidence_angle` in **radians**).
- `conductor_fresnel_mueller_array(cos_i, n_arr, k_arr)` — vectorized `(bins, 4, 4)` conductor Fresnel Mueller matrix.
- `dielectric_fresnel_mueller(cos_i, eta_i, eta_t)` — returns `(M_refl, M_trans, r_unpol)`, including continuous total internal reflection (TIR) phase retardance above the critical angle.
- `thin_film_conductor_mueller_array(cos_i, wavelengths_nm, n_film, k_film, thickness_nm, n_sub, k_sub)` — exact coherent single-layer Airy transfer-matrix reflection Mueller matrix `(bins, 4, 4)`.

---

## 3. Polarized Surface Materials & Diagnostic Optics

### Built-in Raysect Materials (Automatically Polarized)

When traced with `trace_stokes` or `observe_stokes`, existing Raysect materials automatically use exact polarized Mueller physics:

| Built-in Material | Polarized Behavior |
| :--- | :--- |
| `Conductor` | Exact complex Fresnel reflection Mueller matrix $\mathbf{M}_F(\theta_i, n(\lambda), k(\lambda))$ in $(s, p)$ plane |
| `RoughConductor` | Polarized GGX microfacet reflection with Fresnel evaluated at the sampled microfacet half-vector $\hat{\mathbf{h}}$ |
| `Dielectric` | Exact Fresnel reflection & refraction Mueller matrices, including TIR phase retardance (Brewster angle, Fresnel rhomb, windows) |
| `Lambert` | Ideal depolarizing diffuse reflection: $\mathbf{M} = \mathrm{diag}(\rho(\lambda), 0, 0, 0)$ |
| `UniformSurfaceEmitter` | Unpolarized thermal/calibration surface emission $[E(\lambda), 0, 0, 0]^T$ |
| `AbsorbingSurface` | Zero reflection / zero emission |

### Specialized Polarized pBRDFs (`raysect.optical.material.polarised`)

Import from `raysect.optical.material.polarised` (or `raysect.optical`):

```python
from raysect.optical.material.polarised import (
    AnisotropicRoughConductor,
    PolarisedMixture,
    ThinFilmConductor,
    MeasuredMuellerBRDF,
    MuellerOpticalElement,
    LinearPolariser,
    QuarterWavePlate,
    MuellerChain,
)
```

#### 1. `AnisotropicRoughConductor` (Machined / Rolled Metallic Surfaces)

Single-scattering polarized anisotropic GGX microfacet conductor with independent roughnesses $(\alpha_x, \alpha_y)$ aligned to a surface `tangent` vector and optional output depolarization:

```python
from raysect.optical.library.metal import Tungsten

w = Tungsten()
machined_w = AnisotropicRoughConductor(
    index=w.index,
    extinction=w.extinction,
    roughness_x=0.10,
    roughness_y=0.35,
    tangent=Vector3D(1, 0, 0),
    depolarisation=0.05,  # optional physical depolarizer in [0, 1]
)
```

#### 2. `PolarisedMixture` (Degraded / Partially Diffuse Metal Surfaces)

Energy-conserving mixture of a polarized metallic specular lobe (smooth, isotropic, or anisotropic GGX) and an ideal depolarizing Lambertian component (`specular_fraction + diffuse_albedo <= 1.0`):

```python
degraded_w = PolarisedMixture(
    index=w.index,
    extinction=w.extinction,
    specular_fraction=0.65,
    diffuse_albedo=0.25,
    roughness_x=0.18,
    roughness_y=0.22,
    depolarisation=0.10,
)
```

#### 3. `ThinFilmConductor` (Oxidized / Boronized Metallic Surfaces)

Coherent single-layer dielectric or absorbing thin film of thickness `thickness_nm` over a smooth or GGX-rough conducting substrate using exact Airy interference. Reduces identically to `Conductor`/`RoughConductor` when `thickness_nm == 0`:

```python
from raysect.optical import ConstantSF

oxidised_w = ThinFilmConductor(
    index=w.index,
    extinction=w.extinction,
    film_index=ConstantSF(2.3),        # e.g., WO3 oxide layer
    film_extinction=ConstantSF(0.02),  # optional; defaults to 0 (non-absorbing)
    thickness_nm=45.0,
    roughness=0.12,                    # 0.0 for smooth, >0 for GGX rough
)
```

#### 4. `MeasuredMuellerBRDF` (Tabulated Gonioreflectometer Data)

Tabulated wavelength- and angle-resolved $4\times 4$ Mueller BRDF (in $\mathrm{sr}^{-1}$, expressed in the local macroscopic $(s_i, p_i) \to (s_o, p_o)$ planes). On initialization (`validate=True`), every table entry is verified for full Poincaré-sphere physical realizability via **Cloude's $4\times 4$ Hermitian coherency matrix PSD criterion** ($\mathbf{H}(\mathbf{M}) \ge 0$):

```python
brdf = MeasuredMuellerBRDF(
    wavelengths=wl_grid_nm,     # shape (n_wl,)
    theta_i=ti_rad,             # shape (n_ti,) in [0, pi/2]
    theta_o=to_rad,             # shape (n_to,) in [0, pi/2]
    mueller_table=M_table,      # (n_wl, n_ti, n_to, 4, 4) or (n_wl, n_ti, n_to, n_dp, 4, 4)
    delta_phi=dphi_rad,         # optional, shape (n_dp,) in [0, pi]
    lobe_roughness=0.15,
    lobe_weight=0.7,
    validate=True,
)
```

#### 5. Diagnostic Optical Elements (`LinearPolariser`, `QuarterWavePlate`, `MuellerChain`)

Diagnostic optics can either be composed into a `MuellerChain` and passed to `detector_mueller` on an observer, or placed directly as a transmissive `Material` on a window/baffle primitive in the 3D scene:

```python
qwp = QuarterWavePlate(fast_axis_angle=np.pi / 4, retardance=np.pi / 2)
pol = LinearPolariser(angle=0.0, transmittance=0.95, extinction_ratio=1e-4)

# Ordered from light entry -> detector: M_total = M_pol @ M_qwp
analyser = MuellerChain([qwp, pol])
M_det = analyser.mueller_matrix()  # shape (4, 4)
```

---

## 4. Tracing Rays & Observing Scenes

### Single-Ray Tracing (`trace_stokes`)

```python
from raysect.core import Point3D, Vector3D
from raysect.optical import Ray, trace_stokes

ray = Ray(
    origin=Point3D(0, 0, 0),
    direction=Vector3D(0, 0, 1),
    min_wavelength=650.0,
    max_wavelength=662.0,
    bins=120,
    max_depth=4,
)

# Full polarized Stokes-Mueller transport
stokes = trace_stokes(world, ray, ref_axis=Vector3D(1, 0, 0), detector_mueller=M_det)

# Bounce-resolved transport: returns (total_stokes, [bounce_0, bounce_1, ...])
stokes_tot, bounces = trace_stokes(world, ray, record_bounces=True)

# Unpolarized scalar reference on the exact same path/materials (uses M_00 only)
stokes_scalar = trace_stokes(world, ray, scalar_mode=True)
```

### 0D and 2D Observers (`observe_stokes` & Stokes Pipelines)

`observe_stokes` supports `SightLine`, `FibreOptic` (with exact projected-area $\cos\theta$ weighting matching Raysect's scalar `FibreOptic`), and `PinholeCamera`. If a GPU `render_engine` with `observe_stokes` (such as CHERAB's `GPUEngine`) is attached and `use_gpu=True`, it dispatches automatically to GPU:

```python
from raysect.optical.observer import (
    SightLine,
    FibreOptic,
    PinholeCamera,
    StokesSpectralPipeline0D,
    StokesPowerPipeline2D,
    observe_stokes,
)

pipe = StokesSpectralPipeline0D(
    ref_axis=Vector3D(1, 0, 0),
    detector_mueller=M_det,
    record_bounces=True,
)
fibre = FibreOptic(
    pipelines=[pipe],
    acceptance_angle=15.0,
    radius=0.002,
    min_wavelength=654.0,
    max_wavelength=658.0,
    spectral_bins=200,
    pixel_samples=256,
    ray_max_depth=4,
    parent=world,
)

obs = observe_stokes(fibre, record_bounces=True)
# obs is a StokesObservation0D (also stored in pipe.result)
print("Wavelengths:", obs.wavelengths.shape)
print("Stokes [I,Q,U,V]:", obs.mean.shape)      # (4, bins)
print("Integrated power:", obs.power)           # (4,)
print("Reflected fraction:", obs.f_refl())      # (I_full - I_direct) / I_full
```

For `PinholeCamera`, `observe_stokes(camera)` returns a `StokesObservation2D` with `obs.mean` of shape `(nx, ny, 4, bins)`, `obs.power` of shape `(nx, ny, 4)`, and `obs.f_refl_map()` of shape `(nx, ny)` when `record_bounces=True`.

---

## 5. Custom Polarized Materials & Volumes

- **Custom Surface Material**: Subclass `raysect.optical.material.Material` and implement:
  ```python
  def evaluate_stokes_surface(self, world, ray, intersection, k_fwd, cur_e1, n_face, refl_origin, trans_origin):
      # Return (emitted_stokes_or_None, d_next_or_None, next_origin_or_None, M_step_bins_4_4, next_e1)
  ```
- **Custom Emitting Volume**: Implement `integrate_stokes(self, stokes, world, ray, primitive, start_point, end_point, to_local, to_world)` on a volume material (used by CHERAB's `PlasmaMaterial` and `BeamMaterial`).

---

## 6. Verification

Run the Raysect unit test suite (all 512 tests pass):

```bash
cd /tmp && python -m unittest discover -s /path/to/raysect/source/raysect -p "test_*.py"
```

When `cherab-core` is installed alongside Raysect, the polarized transport validation suite (`test_stokes_transport.py`, 25 tests) and Mitsuba 3.7.1 cross-validation (`cross_validate_mitsuba3.py`, 5 tests covering Fresnel W, 60° single bounce, non-coplanar $U \to V$ two-bounce conversion, rough GGX W, and TIR Fresnel rhomb) verify Raysect's Stokes–Mueller engine to $\sim 10^{-7}$–$10^{-8}$.
