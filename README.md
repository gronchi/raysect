[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.1341346.svg)](https://doi.org/10.5281/zenodo.1341346)

<a name="logo"/>
<a href="https://www.raysect.org/" target="_blank">
<img src="https://raysect.github.io/documentation/_images/RaysectLogo_small.png" alt="Raysect Logo"></img>
</a>

Raysect Python Raytracing Package
=================================

A ray-tracing framework for optical/non-optical physics simulations.

The aims of the Raysect project are as follows:

* develop a ray-tracer that is easy for scientists and engineers to use and extend

* the raytracer must be robust and high precision

The general development philosophy is ease of use trumps performance, but performance is not to be ignored.

For more information, see the [documentation pages](http://www.raysect.org/).


![Dispersion of light passing through a prism](docs/source/demonstrations/optics/prism_720x405.png)

*Caption: a simulation of Newton's classic experiment, white light being dispersed by a glass prism.*


Installation
------------

Raysect supports **Linux** and **macOS** (including Apple Silicon) on Python >= 3.9,
using `meson-python`, Cython >= 3.1, and NumPy >= 2.0.

To install this optimized fork branch directly with `pip`:

```bash
pip install "git+https://github.com/gronchi/raysect.git@feature/polarized-stokes-transport"
```

### Building from Source (Developers)

Clone the repository, check out `feature/polarized-stokes-transport`, and install
in editable or standard mode inside a virtual/conda environment:

```bash
git clone -b feature/polarized-stokes-transport https://github.com/gronchi/raysect.git
cd raysect
pip install meson-python setuptools setuptools-scm wheel "numpy>=2" "cython>=3.1" matplotlib
pip install --no-build-isolation -e .
```

When using the GPU-accelerated CHERAB backend (`cherab.core.gpu.GPUEngine`),
see `demos/prism_metal.py` for an example of running Raysect's dispersive prism
scene on Apple Metal or NVIDIA CUDA.

Please note, for legal reasons we require the copyright to any contributed code to be passed to the Raysect project. Please see CONTRIBUTING.txt in the repository.

Development Team
----------------

* Dr Alex Meakins
* Dr Matthew Carr

Citing the Code
---------------

* Dr Alex Meakins, & Matthew Carr. (2018, August 7). raysect/source: v0.5.2 Release (Version v0.5.2). Zenodo. http://doi.org/10.5281/zenodo.1341376
