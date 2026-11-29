"""
Apple Metal GPU-accelerated adaptation of Raysect's classic dispersive prism demo
(see `prism.py`).

Uses `cherab.core.gpu.MetalEngine` directly on the original Raysect CSG scene
(`SF11` dispersive glass prism, `N-BK7` curved glass stand, `Lambert` target
screen, `d65_white` collimated slit emitter, `RGBPipeline2D`, and
`RGBAdaptiveSampler2D`) — no scene rewrite required.

Examples
--------
Quick preview (640x360, 1 pass @ 64 spp x 32 spectral rays):
    python prism_metal.py --width 640 --height 360 --spp 64 --passes 1

Progressive 1080p render with adaptive sampling (matching prism.py):
    python prism_metal.py --width 1920 --height 1080 --spp 64 --passes 20
"""

import argparse
from math import pi, tan
import pickle
import time

from raysect.optical import ConstantSF, Node, Point3D, World, d65_white, rotate, translate
from raysect.optical.library import schott
from raysect.optical.material import Lambert
from raysect.optical.material.emitter import UniformSurfaceEmitter
from raysect.optical.observer import PinholeCamera, RGBAdaptiveSampler2D, RGBPipeline2D
from raysect.primitive import Box, Cylinder, Intersect, Sphere, Subtract

from cherab.core.gpu import GPUEngine, gpu_device_info, is_gpu_available


def equilateral_prism(width=1.0, height=1.0, parent=None, transform=None, material=None):
    half_width = width / 2
    mid_point = half_width * tan(60 / 180 * pi) / 2

    centre = Box(
        Point3D(-half_width * 1.001, 0, 0),
        Point3D(half_width * 1.001, height, width),
    )
    left = Box(
        Point3D(0, -height * 0.001, -width * 0.001),
        Point3D(width, height * 1.001, 2 * width),
        transform=translate(half_width, 0, 0) * rotate(30, 0, 0),
    )
    right = Box(
        Point3D(-width, -height * 0.001, -width * 0.001),
        Point3D(0.0, height * 1.001, 2 * width),
        transform=translate(-half_width, 0, 0) * rotate(-30, 0, 0),
    )

    return Subtract(
        Subtract(centre, left),
        right,
        parent=parent,
        transform=transform * translate(0, 0, -mid_point),
        material=material,
    )


def light_box(parent, transform=None):
    node = Node(parent=parent, transform=transform)

    outer = Box(Point3D(-0.01, 0, -0.05), Point3D(0.01, 0.15, 0.0))
    slit = Box(Point3D(-0.0015, 0.03, -0.045), Point3D(0.0015, 0.12, 0.0001))

    Subtract(outer, slit, parent=node, material=Lambert(reflectivity=ConstantSF(0.1)))
    Box(
        Point3D(-0.0015, 0.03, -0.045),
        Point3D(0.0015, 0.12, -0.04),
        parent=node,
        material=UniformSurfaceEmitter(d65_white, 250),
    )
    return node


def build_prism_world():
    world = World()

    # Diffuse floor surface
    Box(Point3D(-1000, -0.1, -1000), Point3D(1000, 0, 1000), parent=world, material=Lambert())

    # Dispersive SF11 glass prism
    prism = equilateral_prism(
        0.06,
        0.15,
        parent=world,
        material=schott("SF11"),
        transform=translate(0, 1e-6, -0.01),
    )

    # Curved N-BK7 glass stand and white diffuse target screen
    stand = Intersect(
        Box(Point3D(-10, -10, -10), Point3D(10, 10, 0)),
        Subtract(
            Cylinder(0.21, 0.15),
            Cylinder(0.20, 0.16, transform=translate(0, 0, -0.005)),
            transform=rotate(0, 90, 0),
        ),
        transform=translate(0.0, 1e-6, 0.0),
        parent=world,
        material=schott("N-BK7"),
    )
    Intersect(
        Box(Point3D(-10, -10, -10), Point3D(10, 10, -0.015)),
        Subtract(
            Cylinder(0.1999, 0.12, transform=translate(0, 0, 0.015)),
            Cylinder(0.1998, 0.13, transform=translate(0, 0, 0.010)),
            transform=rotate(0, 90, 0),
        ),
        parent=stand,
        material=Lambert(ConstantSF(1.0)),
    )

    # Main collimated slit light source + background overhead sphere light
    light_box(
        parent=world,
        transform=rotate(-35.5, 0, 0) * translate(0.10, 0, 0) * rotate(90, 0, 0),
    )
    Sphere(
        0.25,
        parent=world,
        transform=translate(-1, 2, 1),
        material=UniformSurfaceEmitter(d65_white, scale=5),
    )

    # High importance on the prism to accelerate caustic sampling
    prism.material.importance = 9
    return world


def main():
    parser = argparse.ArgumentParser(description="Apple Metal GPU-accelerated Raysect Prism Demo")
    parser.add_argument("--width", type=int, default=640, help="Image width in pixels (default: 640)")
    parser.add_argument("--height", type=int, default=360, help="Image height in pixels (default: 360)")
    parser.add_argument("--spp", type=int, default=64, help="Pixel samples per pass (default: 64)")
    parser.add_argument("--passes", type=int, default=4, help="Number of progressive passes (default: 4)")
    parser.add_argument("--spectral-bins", type=int, default=32, help="Dispersive wavelength bins (default: 32)")
    parser.add_argument("--spectral-rays", type=int, default=None, help="Spectral rays per sample (default: same as --spectral-bins; set 1 for ultra-fast Hero-Wavelength preview)")
    parser.add_argument("--no-hero-wavelength", action="store_true", help="Disable 4-bin Hero-Wavelength sampling on GPU (use per-bin mono slices)")
    parser.add_argument("--min-samples", type=int, default=128, help="Adaptive sampler min_samples (default: 128)")
    parser.add_argument("--output-prefix", type=str, default="prism_metal", help="Output filename prefix")
    parser.add_argument("--save-pickle", action="store_true", help="Also save RGBPipeline2D pickle each pass")
    parser.add_argument("--cpu", action="store_true", help="Force CPU MulticoreEngine instead of Metal GPU")
    args = parser.parse_args()

    world = build_prism_world()

    rgb = RGBPipeline2D(display_progress=False)
    rgb.display_sensitivity = 2.0
    sampler = RGBAdaptiveSampler2D(rgb, min_samples=args.min_samples)

    camera = PinholeCamera(
        (args.width, args.height),
        fov=45,
        parent=world,
        pipelines=[rgb],
        frame_sampler=sampler,
    )
    camera.transform = translate(0, 0.075, -0.05) * rotate(180, -45, 0) * translate(0, 0, -0.75)
    camera.ray_importance_sampling = True
    camera.ray_important_path_weight = 0.75
    camera.ray_max_depth = 500
    camera.ray_extinction_prob = 0.01
    camera.spectral_bins = args.spectral_bins
    camera.spectral_rays = args.spectral_bins if args.spectral_rays is None else args.spectral_rays
    camera.pixel_samples = args.spp

    if not args.cpu and is_gpu_available():
        info = gpu_device_info() or {}
        print(f"Using GPU ({info.get('backend', 'gpu')}): {info.get('name', 'GPU')} (raytracing={info.get('supports_raytracing')})")
        camera.render_engine = GPUEngine(fallback=False, hero_wavelength=not args.no_hero_wavelength)
    else:
        print("Using CPU MulticoreEngine")

    for p in range(args.passes):
        t0 = time.perf_counter()
        print(f"Rendering pass {p + 1}/{args.passes}...")
        camera.observe()
        dt = time.perf_counter() - t0

        out_png = f"{args.output_prefix}_{p + 1}.png"
        rgb.save(out_png)
        print(f"Pass {p + 1} finished in {dt:.2f} s -> saved {out_png}")

        if args.save_pickle:
            with open(f"{args.output_prefix}_{p + 1}.pickle", "wb") as f:
                pickle.dump(rgb, f)

        if camera.render_complete:
            print("Adaptive sampler converged — render complete.")
            break


if __name__ == "__main__":
    main()
