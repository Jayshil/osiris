# osiris

Light-curve and radial-velocity fits in JAX, with a front end that works like
[juliet](https://github.com/nespinoza/juliet): data as dicts keyed by
instrument, priors with juliet's parameter names, and `load` / `fit`.

Models: transits (all limb-darkening laws), eclipses, phase curves,
light-travel delay, supersampling, dilution, several planets, eclipse mapping,
Keplerian radial velocities, linear models, GPs and your own non-linear
functions. Samplers: NUTS (blackjax, numpyro) and blackjax nested slice
sampling (with the evidence).

Named after HD 209458 b ("Osiris"). This package is not related to the OSIRIS
instruments on Keck and on the GTC.

**Status:** in development. The models and samplers are ported from the JAX
back end of [jstark](https://github.com/Jayshil/jstark); the `load` / `fit`
front end is not written yet.

## Install (development)

```bash
conda create -n osiris python=3.13
conda activate osiris
pip install -e ".[test]"
```

The package is `osiris-exo` on PyPI (not released yet); import it as
`import osiris`.

## Tests

```bash
pytest                 # quick tests
pytest -m slow         # sampler runs
pytest -m ''           # everything
```

Tests marked `reference` compare with juliet, batman, radvel, celerite,
george and dynesty, and are skipped when those are not installed.

## Licence

GPL-3.0-or-later.
