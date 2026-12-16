"""juliet's model of an ``osiris.load`` dataset, for the reference tests only.

The reference tests build one dataset with :func:`osiris.load` and give juliet
the same arrays (the rows osiris keeps, in its order), the same priors and the
same options. juliet's own differences are bridged here, never in osiris:

* phase curves: juliet needs ``C2``/``D2`` priors, osiris counts missing ones
  as 0 (fixed 0 is added for juliet);
* ramps and non-linear functions: juliet has no ramps, so the ramp of an
  instrument goes into its juliet non-linear function (:class:`NonLinear`);
* groups: the priors are the expanded ones (``sigma_w_N2_N3``, juliet's
  sharing); the functions see the group names through the aliases.
"""
import os
import sys

from osiris.models.systematics import ExpRamp, ramp_terms
from osiris.priors import _one


class NonLinear:
    """A juliet non-linear function: the osiris function of an instrument times its ramp."""

    def __init__(self, function, multiplicative=False, ramp=None, aliases=None):
        self.function, self.multiplicative, self.ramp = function, bool(multiplicative), ramp
        self.aliases = dict(aliases or {})

    def __call__(self, x, pv):
        if self.aliases:
            pv = dict(pv, **{a: pv[k] for a, k in self.aliases.items() if k in pv})
        if self.ramp is None:
            return self.function(x, pv)
        return self.ramp(x[0], pv) * self.function(x[1], pv)


def juliet_priors(ds):
    pri = dict(ds.priors)
    for k in [k for k in pri if k.split('_')[0] == 'C1']:
        for c in ('C2', 'D2'):
            pri.setdefault(c + k[len('C1'):], _one(('fixed', 0.0)))
    return pri


def _non_linear_functions(ds, priors):
    out = {}
    for n in ds.inames_lc:
        d = ds.data[n]
        ramp = ExpRamp(n, priors) if ramp_terms(priors, n)[0] else None
        nl = ds.non_linear.get(n)
        if nl:
            f = NonLinear(nl['function'], nl['multiplicative'], ramp=ramp, aliases=ds.aliases)
            out[n] = dict(function=f, multiplicative=nl['multiplicative'],
                          regressor=d['N'] if ramp is None else (d['ramp_x'], d['N']))
        elif ramp is not None:
            out[n] = dict(function=ramp, regressor=d['ramp_x'], multiplicative=True)
    return out


def juliet_dataset(ds, folder):
    """``juliet.load`` of the data, priors and options of the osiris dataset ``ds``."""
    import juliet
    os.makedirs(folder, exist_ok=True)
    pri = juliet_priors(ds)
    data = {n: ds.data[n] for n in ds.inames_lc}
    kw = {}
    if data:
        kw.update(t_lc={n: d['t'] for n, d in data.items()}, y_lc={n: d['y'] for n, d in data.items()},
                  yerr_lc={n: d['e'] for n, d in data.items()}, ld_laws=ds._ld_string(),
                  linear_regressors_lc={n: d['X'] for n, d in data.items() if d['X'].shape[1] > 0} or None,
                  GP_regressors_lc={n: d['G'] for n, d in data.items() if 'G' in d} or None)
    if ds.rvs:
        kw.update(t_rv={n: v['t'] for n, v in ds.rvs.items()}, y_rv={n: v['rv'] for n, v in ds.rvs.items()},
                  yerr_rv={n: v['err'] for n, v in ds.rvs.items()},
                  linear_regressors_rv={n: v['X'] for n, v in ds.rvs.items()
                                        if v.get('X') is not None and v['X'].shape[1] > 0} or None,
                  GP_regressors_rv={n: v['G'] for n, v in ds.rvs.items() if 'G' in v} or None)
    if ds.supersample:
        k = list(ds.supersample)
        kw.update(lc_instrument_supersamp=k, lc_n_supersamp=[ds.supersample[n][0] for n in k],
                  lc_exptime_supersamp=[ds.supersample[n][1] for n in k])
    nlf = _non_linear_functions(ds, pri)
    return juliet.load(priors=pri, out_folder=str(folder), non_linear_functions=nlf,
                       verbose=False, **kw)


_MODEL_OPTIONS = (('pl', 0.), ('pu', 1.), ('ecclim', 1.), ('light_travel_delay', False),
                  ('stellar_radius', None))


def juliet_model(ds, folder, modeltype='lc', **options):
    """juliet's ``model`` (log-likelihood switched on) of :func:`juliet_dataset` with the
    osiris model options ``options``."""
    jd = juliet_dataset(ds, folder)
    kw = {k: options.get(k, d) for k, d in _MODEL_OPTIONS}
    if 'ta' in options:
        kw['ta'] = options['ta']
    return sys.modules['juliet.fit'].model(jd, modeltype=modeltype, log_like_calc=True, **kw)


def juliet_values(ds, pv):
    """``pv`` plus the values of the priors that only juliet has (fixed ``C2``/``D2``)."""
    extra = {k: v['hyperparameters'] for k, v in juliet_priors(ds).items() if k not in ds.priors}
    return dict(extra, **pv)
