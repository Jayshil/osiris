"""Forward models: the model of a fit, with every parameter fixed, at given times.

``osiris.load(priors=..., t_lc={...}, t_rv={...})`` without ``y_lc``/``y_rv`` gives a
*forward-model dataset*: every prior must be fixed (``('fixed', v)`` or a number), and
:meth:`osiris.load.generate_forward_model` (which calls :func:`generate`) returns the
model of each instrument at its times. The model is the one a fit of these priors
would use (:meth:`~osiris.models.JaxModel.components`,
:meth:`~osiris.models.JaxModel.rv_components`): planets, dilution and flux offset,
linear models, ramps and functions of your own, RV offsets and trends. On top of it,
optionally:

* a random draw of each instrument's GP with the fixed hyperparameters (``gp=True``,
  the default): there are no data to condition the GP on, so the GP is a draw from its
  prior, seeded;
* white noise (``noise=True``): Gaussian, with variance ``yerr^2 + sigma_w^2`` (the
  errors given to :class:`osiris.load`, 0 where none were given, and the jitter), so the
  output is simulated data, e.g. for injection-recovery tests.
"""
import json

import numpy as np

import jax
import jax.numpy as jnp

from .models import gp as _gp
from .priors import MissingPriorError, prior_centre

__all__ = ['generate', 'fixed_suggestions']

# GP draws: jitter on the diagonal (relative to the kernel's variance at zero lag), so the
# Cholesky factor of a kernel without white noise exists. Adds white noise of 1e-5 of the
# GP's amplitude.
_GP_JITTER = 1e-10


def fixed_suggestions(err):
    """``err`` (a :class:`~osiris.priors.MissingPriorError`) with fixed values as the
    suggestions, for forward models: the jitters 0, any other parameter with a suggested
    prior at its centre (``mflux`` 0, ``theta`` 0, ``q1``/``q2`` 0.5, ``t_secondary`` at
    ``t0 + P/2``, GP hyperparameters, ...)."""
    missing = {}
    for k, (why, sug) in err.missing.items():
        if sug is not None:
            d, h = sug
            v = 0. if k.split('_')[0] == 'sigma' else prior_centre({'distribution': d, 'hyperparameters': h})
            sug = ('fixed', float(v))
        missing[k] = (why, sug)
    return MissingPriorError(missing, err.problems)


def _model(ds, options):
    """The :class:`~osiris.models.JaxModel` of a forward-model dataset for model
    ``options`` (cached), with ``ta`` (RV trends) the middle of the RV times given to
    :class:`osiris.load` unless given, as a fit takes it from the RV data."""
    from .fit import MODEL_OPTIONS
    unknown = sorted(k for k in options if k not in MODEL_OPTIONS)
    if unknown:
        raise TypeError(f'generate_forward_model(): unknown argument(s) {unknown} (model options: '
                        f'{list(MODEL_OPTIONS)}).')
    opts = {k: v for k, v in options.items() if v is not None}
    if ds.rvs and opts.get('ta') is None:
        tr = np.concatenate([v['t'] for v in ds.rvs.values()])
        opts['ta'] = float(0.5 * (tr.min() + tr.max()))
    key = json.dumps(opts, sort_keys=True)
    cache = ds.__dict__.setdefault('_forward_models', {})
    if key not in cache:
        try:
            cache[key] = ds.model(**opts)
        except MissingPriorError as err:
            raise fixed_suggestions(err) from None
    return cache[key]


def _gp_draw(model, pv, inst, d, key):
    """A draw of the GP of instrument ``inst`` (its prior, zero mean) at the inputs ``d['G']``."""
    from tinygp import GaussianProcess
    cfg = model.instrument_config(inst)
    p = {v: pv[k] for v, k in cfg['gp_params'].items()}
    kern = _gp.build_kernel(cfg['gp'], p, cfg['gp_scale'])
    X = _gp.scale_input(cfg['gp'], p, d['G'])
    k0 = kern(X[:1], X[:1])[0, 0]
    return GaussianProcess(kern, X, diag=_GP_JITTER * k0).sample(key)


def _one(model, inst, d, key, gp, noise, components):
    """Forward model of one instrument at the arrays ``d`` (in the model's order)."""
    from .evaluate import LCModel
    pv = model.params(jnp.zeros(0))
    rv = inst in model.rv_inst_config
    cfg = model.instrument_config(inst)
    c = model.rv_components(pv, inst, d) if rv else model.components(pv, inst, d)
    det = c['model']
    out = dict(deterministic=det, valid=c['valid'])
    total = det
    kg, kn = jax.random.split(key)
    if gp and cfg['gp'] is not None:
        out['gp'] = _gp_draw(model, pv, inst, d, kg)
        total = total + out['gp']
    if noise:
        out['noise'] = jnp.sqrt(c['variance']) * jax.random.normal(kn, det.shape)
        total = total + out['noise']
    out['model'] = total
    if not components:
        return out
    if rv:
        r = model.rv_parts(pv, d['t'])
        kep = jnp.zeros_like(d['t'])
        for k in r['planets']:
            kep = kep + k
        out.update(keplerian=kep, trend=r['trend'], mu=jnp.full_like(d['t'], pv[cfg['mu']]))
        out.update({f'p{pp["n"]}': v for pp, v in zip(model.rv_config, r['planets'])})
        if cfg['theta']:
            out['lm'] = c['linear']
        if cfg['non_linear'] is not None:
            out['function'] = c['function']
    else:
        win = {k[4:]: v for k, v in d.items() if k.startswith('win_')}
        M, _, lcs = model._planet(pv, inst, d['t'], d.get('t_super', d['t']), win, parts=True)
        out.update(LCModel._components(cfg, M, lcs, c['linear'], c['ramp'], c['function']))
    return out


def _per_instrument(ds, value, what):
    from .load import _per_instrument as check
    from .priors import expand_group_options
    names = ds.inames_lc + ds.inames_rv
    return expand_group_options(check(value, what, names + list(ds.groups)), ds.groups)


def _new_inputs(ds, model, inst, t, X, G, N, err):
    """Arrays of ``inst`` at new times (sorted by a 1D GP regressor, as ``load`` sorts the
    data) and the order: ``out[order] = model``."""
    rv = inst in ds.rvs
    cfg = model.instrument_config(inst)
    t = np.asarray(t, float).ravel()
    n = t.size
    if n < 1:
        raise ValueError(f'times[{inst!r}]: no times.')
    cols = dict(t=t)
    if cfg['theta']:
        if X is None:
            raise ValueError(f'{inst} has a linear model: give linear_regressors={{{inst!r}: ...}} at its '
                             'new times.')
        X = np.asarray(X, float)
        X = X[:, None] if X.ndim == 1 else X
        if X.shape != (n, len(cfg['theta'])):
            raise ValueError(f'linear_regressors[{inst!r}]: shape {X.shape}, expected {(n, len(cfg["theta"]))}.')
        st = ds.lm_stats.get(inst)
        cols['X'] = X if st is None else (X - st[:, 0]) / st[:, 1]
    elif X is not None:
        raise ValueError(f'{inst} has no linear model: linear_regressors are not used.')
    if cfg['gp'] is not None:
        if G is None:
            raise ValueError(f'{inst} has a GP: give GP_regressors={{{inst!r}: ...}} at its new times.')
        G = np.asarray(G, float)
        Gd = np.asarray((ds.rvs if rv else ds.data)[inst]['G'])
        G = G[:, 0] if G.ndim == 2 and Gd.ndim == 1 and G.shape[1] == 1 else G
        if G.shape[0] != n or G.ndim != Gd.ndim:
            raise ValueError(f'GP_regressors[{inst!r}]: shape {G.shape} for {n} times (the GP regressor '
                             f'given to load has shape {Gd.shape}).')
        cols['G'] = G
    elif G is not None:
        raise ValueError(f'{inst} has no GP: GP_regressors are not used.')
    if cfg['non_linear'] is not None:
        if N is None:
            if ds.non_linear[inst]['regressor'] is not None:
                raise ValueError(f'{inst} has a non-linear function of a regressor other than the time: '
                                 f'give non_linear_regressors={{{inst!r}: ...}} at its new times.')
        else:
            N = np.asarray(N, float)
            if N.shape[0] != n:
                raise ValueError(f'non_linear_regressors[{inst!r}]: {N.shape[0]} rows for {n} times.')
            cols['N'] = N
    elif N is not None:
        raise ValueError(f'{inst} has no non-linear function: non_linear_regressors are not used.')
    if err is not None:
        err = np.asarray(err, float).ravel()
        if err.size != n:
            raise ValueError(f'yerr[{inst!r}]: {err.size} errors for {n} times.')
        cols['err'] = err
    for k, v in cols.items():
        if not np.all(np.isfinite(v)):
            raise ValueError(f'{inst}: non-finite values in the new {k if k != "err" else "errors"}.')
    if cols.get('err') is not None and np.any(cols['err'] < 0):
        raise ValueError(f'yerr[{inst!r}]: negative errors.')
    order = np.arange(n)
    if 'G' in cols and cols['G'].ndim == 1 and np.any(np.diff(cols['G']) < 0):
        order = np.argsort(cols['G'], kind='stable')
        cols = {k: v[order] for k, v in cols.items()}
    d = model.inputs(inst, cols['t'], X=cols.get('X'), G=cols.get('G'), N=cols.get('N'), err=cols.get('err'))
    return d, order


def generate(ds, times=None, linear_regressors=None, GP_regressors=None, non_linear_regressors=None,
             yerr=None, gp=True, noise=False, seed=0, return_components=False, **options):
    """Forward model of every instrument of a forward-model dataset ``ds``
    (:meth:`osiris.load.generate_forward_model`, which documents the arguments)."""
    if not getattr(ds, 'forward', False):
        raise ValueError('generate_forward_model() is for forward-model datasets: osiris.load(priors=..., '
                         't_lc=..., t_rv=...) with every prior fixed and no y_lc / y_rv.')
    times = _per_instrument(ds, times, 'times')
    lin = _per_instrument(ds, linear_regressors, 'linear_regressors')
    gpr = _per_instrument(ds, GP_regressors, 'GP_regressors')
    nlr = _per_instrument(ds, non_linear_regressors, 'non_linear_regressors')
    errs = _per_instrument(ds, yerr, 'yerr')
    for what, v in (('linear_regressors', lin), ('GP_regressors', gpr), ('non_linear_regressors', nlr),
                    ('yerr', errs)):
        extra = sorted(set(v) - set(times))
        if extra:
            raise ValueError(f'{what} of {extra}: only for instruments given new times (at the times '
                             'given to load, the regressors and errors given to load are used).')
    if noise:
        need = sorted(n for n in times if ds.errors_given.get(n) and n not in errs)
        if need:
            raise ValueError(f'noise=True: give yerr={{...}} at the new times of {need} (the errors given to '
                             'load are for its times).')
    model = _model(ds, options)
    fns = ds.__dict__.setdefault('_forward_fns', {})
    root = jax.random.PRNGKey(int(seed))
    out, bad = {}, []
    for i, n in enumerate(ds.inames_lc + ds.inames_rv):
        rv = n in ds.rvs
        if n in times:
            d, order = _new_inputs(ds, model, n, times[n], lin.get(n), gpr.get(n), nlr.get(n), errs.get(n))
        else:
            d = (model.rv_data if rv else model.data)[n]
            order = (ds.index_rv if rv else ds.index_lc)[n]
        fkey = (id(model), n, bool(gp), bool(noise), bool(return_components))
        if fkey not in fns:
            fns[fkey] = jax.jit(lambda dd, k, n=n: _one(model, n, dd, k, gp, noise, return_components))
        res = fns[fkey](d, jax.random.fold_in(root, i))
        if not bool(res.pop('valid')):
            bad.append(n)
        npts = order.size
        comps = {}
        for k, v in res.items():
            v = np.asarray(v, float)
            if v.shape == (npts,):
                u = np.empty_like(v)
                u[order] = v                   # back to the order of the times given
                v = u
            comps[k] = v
        out[n] = comps if return_components else comps['model']
    if bad:
        raise ValueError(f'The fixed parameters are outside the model of {bad}: a fit would reject them '
                         '(as juliet: b > 1 + p, eccentricity above ecclim, periods not increasing with the '
                         'planet number, or parameters outside the range of a phase-curve model).')
    return out
