# Development

## Tests

```bash
pip install -e ".[test]"
pytest                 # quick tests (about 12 minutes)
pytest -m slow         # sampler runs (about 20 minutes)
pytest -m ''           # everything
```

Tests marked `reference` compare osiris with juliet, batman, catwoman, radvel, celerite, george,
kelp and dynesty, and are skipped when those packages are not installed. The models
agree with juliet's to 1e-7 of the flux (0.1 ppm for quadratic limb darkening), and the
radial velocities with radvel's to 1e-8 m/s.

## Documentation

The documentation is built with [Sphinx](https://www.sphinx-doc.org) and
[MyST-NB](https://myst-nb.readthedocs.io) from `docs/`:

```bash
pip install -e ".[docs]"
sphinx-build -b html docs docs/_build/html
open docs/_build/html/index.html
```

- The pages are Markdown (MyST); the API reference is generated from the docstrings
  (numpydoc style) by `sphinx.ext.autodoc`.
- The tutorials in `docs/tutorials/` are notebooks stored with their outputs; the build
  does not execute them. After changing osiris, re-execute a notebook from its folder and
  commit it:

  ```bash
  cd docs/tutorials
  jupyter nbconvert --to notebook --execute --inplace 01_transit.ipynb
  ```

  Delete `docs/tutorials/fits/<name>` first if the notebook's fits should be sampled
  again.
- Read the Docs builds the site from `.readthedocs.yaml` at the repository root.

## Examples

The scripts in [`examples/`](https://github.com/Jayshil/osiris/tree/main/examples) are
the tutorials as plain Python. Run them from that folder (`python 01_transit.py`); they
save tables and figures in `examples/output/`.

## Benchmark

```bash
python -m osiris.benchmark --quick
```

times the log density and its gradient, complete fits and `fit_many` on your hardware
({doc}`user_guide/09_gpu`).

## Licence

osiris is distributed under the GPL-3.0-or-later. The notices of the code it adapts are in
`licenses/`: kelp's phase curves (BSD-3, Brett M. Morris), juliet's quantiles, binning,
phases and text formats (MIT, Nestor Espinoza and Diana Kossakowski), and pycheops's
`lcbin` (GPL-3.0-or-later, Pierre Maxted).
