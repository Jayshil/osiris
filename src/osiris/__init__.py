"""osiris: light-curve and radial-velocity fits in JAX, with a juliet-like front end.

Importing osiris switches JAX to double precision (``jax_enable_x64``)
before anything else is imported: full BJD times and ppm-level light curves
need it. Import osiris before you trace any JAX function of your own.

Usage, as juliet::

    dataset = osiris.load(priors=priors, t_lc=..., y_lc=..., yerr_lc=..., out_folder='fit')
    results = dataset.fit(sampler='blackjax-nuts')
    model, upper, lower = results.lc.evaluate('TESS', return_err=True)
    results = osiris.fit.load('fit')            # later

Main pieces:

* :class:`load` (inputs) and :class:`fit` (results); :func:`fit_many` for many
  fits of one model at once (one compilation, vmapped on a GPU).
* :class:`MissingPriorError`: every missing prior at once, with suggestions.
* :class:`PriorSet`: juliet's prior distributions with transforms to an
  unconstrained space for gradient-based samplers.
* :class:`JaxModel`: light-curve and RV models and their log-likelihood.
* :func:`run_sampler`: ``'blackjax-nuts'``, ``'numpyro-nuts'``,
  ``'blackjax-nss'`` (nested slice sampling, with the evidence) and
  ``'blackjax-smc'`` (adaptive tempered SMC, with the evidence);
  :class:`JaxResults` holds the draws.
* :class:`EclipseMap`, :class:`EigenMap`: eclipse mapping.
"""
import jax

jax.config.update('jax_enable_x64', True)

import warnings as _warnings  # noqa: E402

# numpyro and blackjax draw their progress bars with tqdm.auto. In Jupyter without
# ipywidgets, importing tqdm.auto warns ("IProgress not found") and falls back to text
# progress bars, which work. Import it here without that warning; the module is then
# cached, so the samplers' own imports do not warn either.
with _warnings.catch_warnings():
    _warnings.filterwarnings('ignore', message='IProgress not found')
    try:
        import tqdm.auto as _tqdm_auto  # noqa: F401, E402
    except ImportError:
        pass

from importlib.metadata import version as _version, PackageNotFoundError  # noqa: E402

try:
    __version__ = _version('osiris-exo')
except PackageNotFoundError:          # running from a source checkout
    __version__ = 'unknown'

from .distributions import PriorSet  # noqa: E402
from .models import JaxModel  # noqa: E402
from .results import JaxResults  # noqa: E402
from .samplers import run_sampler, OPTIONS, NSS_OPTIONS, SMC_OPTIONS, SAMPLERS  # noqa: E402
from .evaluate import JaxEvaluator  # noqa: E402
from .maps import EclipseMap, EigenMap, lognormal_prior, scale_map_priors  # noqa: E402
from .priors import MissingPriorError  # noqa: E402
from .load import load  # noqa: E402
from .fit import fit  # noqa: E402
from .many import fit_many  # noqa: E402

__all__ = ['load', 'fit', 'fit_many', 'MissingPriorError', 'PriorSet', 'JaxModel', 'JaxResults', 'JaxEvaluator', 'run_sampler', 'OPTIONS',
           'NSS_OPTIONS', 'SMC_OPTIONS', 'SAMPLERS', 'EclipseMap', 'EigenMap', 'lognormal_prior',
           'scale_map_priors', '__version__']
