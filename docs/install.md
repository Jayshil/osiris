# Installation

osiris is on PyPI as [`osiris-exo`](https://pypi.org/project/osiris-exo/) and needs Python
3.12 or later:

```bash
pip install osiris-exo
```

## With conda and pip

A separate environment is the safest choice; `[plots]` adds `corner`, for corner plots:

```bash
conda create -n osiris python=3.13
conda activate osiris
pip install "osiris-exo[plots]"
```

In Python it is always `import osiris`. (`osiris` on PyPI is another project with the same
import name: do not install both in one environment.)

To update to the latest release:

```bash
pip install --upgrade osiris-exo
```

### From a clone

For the development version, or to work on the code:

```bash
git clone https://github.com/Jayshil/osiris.git
cd osiris
pip install -e ".[plots]"
```

`-e` installs in editable mode, so a `git pull` updates the package.

### Optional extras

| extra | what it adds |
| --- | --- |
| `plots` | `corner`, for {meth}`~osiris.plots.Plots.plot_corner` |
| `test` | `pytest` and the reference packages of the tests (juliet, batman, catwoman, radvel, celerite, george, dynesty) |
| `docs` | Sphinx and the extensions that build this documentation |

Combine them as `pip install "osiris-exo[plots,docs]"`, or `pip install -e ".[plots,test]"`
in a clone.

Progress bars come with the base install (blackjax's `progress` extra, which brings
`jax-tap` and `tqdm`). In Jupyter they are text; with `ipywidgets` installed they are
widgets.

### Dependencies

osiris installs these with it: NumPy, SciPy, Astropy, Matplotlib, and the JAX ecosystem:
[JAX](https://docs.jax.dev) (0.12 or later), [jaxoplanet](https://jax.exoplanet.codes)
(orbits and limb-darkened transits), [blackjax](https://blackjax-devs.github.io/blackjax/)
and [numpyro](https://num.pyro.ai) (samplers) and [tinygp](https://tinygp.readthedocs.io)
(Gaussian processes).

## GPUs

osiris is JAX code: with JAX's GPU build the same scripts run on an NVIDIA GPU.

```bash
pip install "jax[cuda12]"
python -c "import jax; print(jax.devices())"    # should list the GPU
```

Volta GPUs (V100) need CUDA 12. `JAX_PLATFORMS=cpu` forces the CPU. osiris computes in
double precision: data-centre GPUs (V100, A100, H100) are fast in it, consumer GPUs much
less so. See {doc}`user_guide/09_gpu`.

## Check the installation

```python
import osiris
print(osiris.__version__)
```

Importing osiris switches JAX to double precision (`jax_enable_x64`). Full BJD times
(about 2.46 million days, needed to a fraction of a second) and ppm-level signals need
it. Import osiris **before** you trace any JAX function of your own, or call
`jax.config.update('jax_enable_x64', True)` yourself first.

From a clone, the quick tests take about 12 minutes:

```bash
pip install -e ".[test]"
pytest
```

See {doc}`development` for the full test suites.
