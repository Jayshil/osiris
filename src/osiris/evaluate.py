"""Posterior models of an osiris fit (used by the results, plots and ``evaluate``).

:class:`JaxEvaluator` evaluates the model for posterior draws in vmapped,
jitted chunks. :class:`LCModel` and :class:`RVModel` are ``results.lc`` and
``results.rv``: juliet's ``evaluate`` (same arguments and return values) on
top of it. Unlike juliet, the draws are the same on every call (a fixed seed).

Ported from jstark ``fitting/jaxfit/evaluate.py`` (commit 4b13bd2).
"""
import numpy as np

import jax
import jax.numpy as jnp

from .models import gp as _gp, planet as _planet, orbit as _orbit

__all__ = ['JaxEvaluator', 'LCModel', 'RVModel', 'regressors_at']

_ELEMENTS = 2e6        # model elements per vmapped chunk (bounds the memory)


def _quantiles(s):
    """Median and 68% interval (upper, lower) over the draws (axis 0)."""
    m, u, lo = np.nanpercentile(s, [50., 84., 16.], axis=0)
    return m, u, lo


class JaxEvaluator:
    """Data and posterior models of a :class:`~osiris.models.JaxModel` fit.

    Posterior draws are picked at random without replacement (as juliet),
    with a fixed ``seed``, so repeated calls give the same models.
    """

    kind = 'jax'

    def __init__(self, model, results, index=None, seed=0):
        self.model, self.results = model, results
        self.names, self.rv_names = list(model.names), list(model.rv_names)
        self._index = dict(index or {})
        self.seed = seed
        self._fn = {}

    @property
    def posteriors(self):
        return self.results.posteriors['posterior_samples']

    @property
    def priors(self):
        return self.model.priors

    def data(self, name):
        d = self.model.data[name]
        return tuple(np.asarray(d[k], float) for k in ('t', 'y', 'e'))

    def regressors(self, name):
        d = self.model.data[name]
        X = np.asarray(d['X'])
        return dict(linear=X if X.shape[1] else None, gp=np.asarray(d['G']) if 'G' in d else None)

    def fit_type(self, name):
        c = self.model.config[name]
        if c.get('map'):
            return 'phasecurve' if c['law'] is not None else 'eclipse'
        return 'phasecurve' if c['traneclipse'] else ('eclipse' if c['eclipse'] else 'transit')

    def median_params(self, values=None):
        """Parameter dict at the posterior medians (``values``: {name: value} replacing some)."""
        x = np.nanmedian(self.results.flat()[0], axis=0)
        pv = {k: jnp.asarray(v) for k, v in self.model.params(jnp.asarray(x)).items()}
        for k, v in (values or {}).items():
            if k not in pv:
                raise KeyError(f'No parameter {k!r} in the fit.')
            pv[k] = jnp.asarray(float(v))
        return pv

    def index(self, name):
        i = self._index.get(name)
        return None if i is None else np.asarray(i)

    def draw_index(self, nsamples=1000):
        """Positions of the :meth:`draws` among the posterior draws
        (:meth:`osiris.results.JaxResults.flat`), or None when they are all of them."""
        n = self.results.nkept
        if nsamples is None or nsamples >= n:
            return None
        return np.sort(np.random.default_rng(self.seed).choice(n, int(nsamples), replace=False))

    def draws(self, nsamples=1000):
        """``(n, ndim)`` posterior draws (all of them if ``nsamples`` is None or larger)."""
        x = self.results.flat()[0]
        idx = self.draw_index(nsamples)
        return x if idx is None else x[idx]

    def _chunk(self, name):
        d, cfg = self.model.data[name], self.model.config[name]
        n = int(d['t'].size) * (int(cfg['supersample'][0]) if cfg['supersample'] else 1)
        if cfg['law'] not in (None, 'quadratic', 'linear', 'uniform'):
            n *= 2 * _planet._NQ
        if cfg['gp'] is not None and cfg['gp'] not in _gp.QUASISEP:
            n *= int(d['t'].size)              # dense GP: N x N per draw
        return max(1, int(_ELEMENTS // max(n, 1)))

    @staticmethod
    def _map(f, x, b):
        """``f`` (vmapped, jitted) over the draws ``x`` in chunks of ``b``."""
        x = np.atleast_2d(np.asarray(x, float))
        outs = []
        for i in range(0, len(x), b):
            xc = x[i:i + b]
            k = len(xc)
            if k < b and len(x) > b:          # same shape for every chunk: compile once
                xc = np.concatenate([xc, np.repeat(xc[-1:], b - k, axis=0)])
            outs.append([np.asarray(o)[:k] for o in f(jnp.asarray(xc))])
        return [np.concatenate([o[j] for o in outs]) for j in range(len(outs[0]))]

    def components(self, name, x):
        """``(n, npoints)`` models of one dataset for draws ``x``: ``model`` (deterministic
        model plus the GP prediction, juliet's full model), ``planet``, ``gp``."""
        if name not in self._fn:
            m = self.model

            def one(q):
                pv = m.params(q)
                c = m.components(pv, name)
                g = m.gp_prediction(pv, name, comp=c)
                return c['model'] + g, c['planet'], g, c['linear']

            self._fn[name] = jax.jit(jax.vmap(one))
        mm, pp, gg, ll = self._map(self._fn[name], x, self._chunk(name))
        return dict(model=mm, planet=pp, gp=gg, linear=ll)

    def phase_curve(self, name, planet='p1', nsamples=1000, ngrid=720):
        """Phase curve of ``planet`` in dataset ``name`` for posterior draws: ``(phase, F,
        derived)`` with ``phase`` from :func:`osiris.utils.phase_grid`, ``F`` the planet
        flux ``(ngrid, n)`` (relative to the star, without the eclipse) and ``derived``
        the model-specific quantities (:meth:`JaxModel.phase_curve_parameters`), arrays of
        ``n`` draws."""
        from .utils import phase_grid
        key = ('pc', name, planet, ngrid)
        phase = phase_grid(ngrid)
        if key not in self._fn:
            m = self.model
            ph = jnp.asarray(phase)
            names = sorted(m.phase_curve_parameters(m.params(jnp.asarray(self.results.flat()[0][0])),
                                                    name, planet))

            def one(q):
                pv = m.params(q)
                d = m.phase_curve_parameters(pv, name, planet)
                return [m.planet_phase_curve(pv, name, planet, ph)] + [d[k] for k in names]

            self._fn[key] = (jax.jit(jax.vmap(one)), names)
        f, names = self._fn[key]
        out = self._map(f, self.draws(nsamples), 64)
        return phase, out[0].T, dict(zip(names, out[1:]))

    def lc(self, name, nsamples=1000, components=False):
        c = self.components(name, self.draws(nsamples))
        out = dict(model=np.nanmedian(c['model'], axis=0))
        if components:
            out['planet'] = np.nanmedian(c['planet'], axis=0)
            out['gp'] = np.nanmedian(c['gp'], axis=0)
        return out

    def lc_models(self, name, nsamples=1000):
        c = self.components(name, self.draws(nsamples))
        med, up, lo = _quantiles(c['model'])
        reg = self.regressors(name)
        out = dict(samples=c['model'], median=med, upper=up, lower=lo,
                   linear=np.nanmedian(c['linear'], axis=0) if reg['linear'] is not None else None)
        if reg['gp'] is not None:
            out['gp'], out['gp_upper'], out['gp_lower'] = _quantiles(c['gp'])
            out['gp_samples'] = c['gp']
        return out

    def offset_levels(self, name, x):
        """Level the offset gives the model of one dataset, per draw of ``x``: ``1 / (1 + D
        mflux)`` for a light curve (its out-of-transit flux without systematics), ``mu`` for
        RVs. ``plot_gp`` adds its departure from the median to the GP of each draw: a GP
        with a long timescale and the offset both move the level (degenerate), and the sum
        is what the data constrain."""
        key = ('level', name)
        if key not in self._fn:
            m = self.model
            if name in m.rv_names:
                mu = m.rv_inst_config[name]['mu']

                def one(q):
                    return jnp.asarray(m.params(q)[mu], float)
            else:
                cfg = m.config[name]

                def one(q):
                    pv = m.params(q)
                    return 1. / (1. + pv[cfg['mdilution']] * pv[cfg['mflux']])

            self._fn[key] = jax.jit(jax.vmap(one))
        return np.asarray(self._fn[key](jnp.asarray(np.atleast_2d(np.asarray(x, float)))), float)

    def planet_models(self, name, nsamples=1000, t=None):
        x = self.draws(nsamples)
        if t is None:
            s = self.components(name, x)['planet']
        else:
            t = np.asarray(t, float)
            key = ('planet', name, t.size)
            if key not in self._fn:
                m = self.model
                self._fn[key] = jax.jit(jax.vmap(lambda q, tt: (m.planet_model(m.params(q), name, tt),),
                                                 in_axes=(0, None)))
            f = self._fn[key]
            n = t.size * (int(self.model.config[name]['supersample'][0])
                          if self.model.config[name]['supersample'] else 1)
            if self.model.config[name]['law'] not in (None, 'quadratic', 'linear', 'uniform'):
                n *= 2 * _planet._NQ
            tj = jnp.asarray(t)
            (s,) = self._map(lambda xc: f(xc, tj), x, max(1, int(_ELEMENTS // max(n, 1))))
        med, up, lo = _quantiles(s)
        return dict(samples=s, median=med, upper=up, lower=lo)

    def non_linear(self, name):
        """Ramp and non-linear function of a dataset at the posterior medians: ``(ramp,
        function, multiplicative)`` (``ramp`` or ``function`` None when absent)."""
        pv = self.median_params()
        ramp, f = self.model._non_linear(pv, name, self.model.data[name])
        ramp = None if ramp is None else np.asarray(ramp, float)
        f = None if f is None else np.broadcast_to(np.asarray(f, float), self.model.data[name]['t'].shape)
        return ramp, f, bool(self.model.config[name]['multiplicative'])

    def orbit(self, planet='p1', name=None):
        """Posterior medians of the orbit of a planet (derived quantities per draw, then the
        median), in the model of dataset ``name`` (default: the first with that planet)."""
        n = int(planet[1:])
        names = [name] if name is not None else self.names
        name = next((k for k in names if any(q['n'] == n for q in self.model.config[k]['planets'])), None)
        if name is None:
            raise KeyError(f'No light-curve model of planet {planet}.')
        key = ('orbit', name, n)
        if key not in self._fn:
            m = self.model
            self._fn[key] = jax.jit(jax.vmap(lambda q: m.geometry(m.params(q), name, n)))
        g = {k: np.asarray(v) for k, v in self._fn[key](jnp.asarray(self.draws(None))).items()}
        out = {k: float(np.nanmedian(v)) for k, v in g.items() if k != 't_secondary'}
        ph = ((g['t_secondary'] - g['t0']) / g['P']) % 1.
        out['eclipse_phase'] = float(np.nanmedian(ph))
        return out

    def gp_predict(self, name, x, resid, err, x_pred, params=None):
        """GP of a light-curve dataset or RV instrument ``name`` at the posterior medians;
        ``params``: ``{prior name: value}`` replacing some of them (e.g. ``{'GP_rho_V1': 0.1}``)."""
        cfg = self.model.instrument_config(name)
        if cfg['gp'] is None:
            raise ValueError(f'Dataset {name} has no GP.')
        if params is not None and not isinstance(params, dict):
            raise TypeError('Give GP parameters as {prior name: value}.')
        pv = self.median_params(params)
        x, resid, err = (jnp.asarray(np.asarray(v, float)) for v in (x, resid, err))
        x_pred = np.asarray(x_pred, float)
        if x.ndim != x_pred.ndim:
            raise ValueError('x_pred must have the dimensions of the GP regressor x.')
        key = ('gp_predict', name)
        if key not in self._fn:
            self._fn[key] = jax.jit(lambda p, xx, r, e, xp: self.model.gp_predict(p, name, xx, r, e ** 2, xp))
        b = max(1, int(_ELEMENTS // max(int(x.shape[0]), 1)))
        mean, std = [], []
        for i in range(0, len(x_pred), b):
            xp = x_pred[i:i + b]
            k = len(xp)
            if k < b and len(x_pred) > b:
                xp = np.concatenate([xp, np.repeat(xp[-1:], b - k, axis=0)])
            mu, sd = self._fn[key](pv, x, resid, err, jnp.asarray(xp))
            mean.append(np.asarray(mu)[:k])
            std.append(np.asarray(sd)[:k])
        return np.concatenate(mean), np.concatenate(std)

    @property
    def rv_ta(self):
        return 0. if self.model.ta is None else self.model.ta

    @staticmethod
    def keplerian(t, P, t0, ecc, w, K):
        """Keplerian RVs of the JAX model (converged Kepler solver)."""
        P, t0, ecc, w, K = (jnp.atleast_1d(jnp.asarray(v, float)) for v in (P, t0, ecc, w, K))
        t = jnp.asarray(t, float)
        f = jax.vmap(_orbit.rv_keplerian, in_axes=(0 if t.ndim == 2 else None, 0, 0, 0, 0, 0))
        return np.asarray(jax.jit(f)(t, t0, P, K, ecc, w))

    def rv_data(self, name):
        d = self.model.rv_data[name]
        return tuple(np.asarray(d[k], float) for k in ('t', 'rv', 'err'))

    def rv_regressors(self, name):
        d = self.model.rv_data[name]
        X = np.asarray(d['X'])
        return dict(linear=X if X.shape[1] else None, gp=np.asarray(d['G']) if 'G' in d else None)

    def rv_components(self, name, x):
        """``(n, npoints)`` RV models of one instrument for draws ``x``: ``model``
        (deterministic model plus the GP prediction), ``deterministic``, ``gp``, ``linear``,
        ``function`` (the non-linear function; 1 or 0 without one, as its ``multiplicative``)."""
        key = ('rv', name)
        if key not in self._fn:
            m = self.model

            def one(q):
                pv = m.params(q)
                c = m.rv_components(pv, name)
                g = m.gp_prediction(pv, name, comp=c)
                f = c.get('function', jnp.full_like(c['model'], float(m.rv_inst_config[name]['multiplicative'])))
                return c['model'] + g, c['model'], g, c['linear'], f

            self._fn[key] = jax.jit(jax.vmap(one))
        cfg, n = self.model.rv_inst_config[name], int(self.model.rv_data[name]['t'].size)
        cost = n * (len(self.model.rv_config) + 4) + (n * n if cfg['gp'] not in (None,) + _gp.QUASISEP else 0)
        mm, dd, gg, ll, ff = self._map(self._fn[key], x, max(1, int(_ELEMENTS // max(cost, 1))))
        return dict(model=mm, deterministic=dd, gp=gg, linear=ll, function=ff)

    def rv(self, name, nsamples=1000, components=False):
        """Median RV model of one instrument (offset, trend, Keplerians, linear model and
        GP); ``components=True``: a dict with ``model``, ``deterministic``, ``gp``,
        ``linear`` and ``function``."""
        c = self.rv_components(name, self.draws(nsamples))
        if not components:
            return np.nanmedian(c['model'], axis=0)
        return {k: np.nanmedian(c[k], axis=0) for k in ('model', 'deterministic', 'gp', 'linear', 'function')}


def regressors_at(dataset, model, inst, n, X=None, G=None, N=None, gp=True, strict=True,
                  names=('LMregressors', 'GPregressors', 'NLregressors')):
    """Regressors of the instrument ``inst`` at ``n`` new times, checked:
    ``{'X', 'G', 'N'}`` (those it needs). Linear regressors are standardised as at
    ``load`` (``standardise_lm``); ``N`` (a non-linear function's regressor) may be left
    out when the function's regressor is the time. ``gp=False``: GP inputs not needed
    (planet-only models). ``strict``: regressors the instrument does not use raise.
    ``names``: the argument names in the messages. Used by ``evaluate(t=...)`` and by
    :func:`osiris.forward.generate`."""
    cfg = model.instrument_config(inst)
    lx, lg, ln = names
    out = {}
    ntheta = len(cfg['theta'])
    if ntheta:
        if X is None:
            raise ValueError(f'{inst} has a linear model: give {lx} at the times t.')
        X = np.asarray(X, float)
        X = X[:, None] if X.ndim == 1 else X
        if X.shape != (n, ntheta):
            raise ValueError(f'{lx}: shape {X.shape}, expected {(n, ntheta)}.')
        st = dataset.lm_stats.get(inst)
        out['X'] = X if st is None else (X - st[:, 0]) / st[:, 1]
    elif X is not None and strict:
        raise ValueError(f'{inst} has no linear model: {lx} are not used.')
    if cfg['gp'] is not None and gp:
        if G is None:
            raise ValueError(f'{inst} has a GP: give {lg} at the times t.')
        G = np.asarray(G, float)
        Gd = np.asarray((model.rv_data if inst in model.rv_inst_config else model.data)[inst]['G'])
        G = G[:, 0] if G.ndim == 2 and Gd.ndim == 1 and G.shape[1] == 1 else G
        if G.shape[0] != n or G.ndim != Gd.ndim:
            raise ValueError(f'{lg}: shape {G.shape} for {n} times (the fitted GP regressor has shape '
                             f'{Gd.shape}).')
        out['G'] = G
    elif G is not None and cfg['gp'] is None and strict:
        raise ValueError(f'{inst} has no GP: {lg} are not used.')
    if cfg['non_linear'] is not None:
        if N is None:
            if dataset.non_linear[inst]['regressor'] is not None:
                raise ValueError(f'{inst} has a non-linear function of a regressor other than the time: '
                                 f'give {ln} at the times t.')
        else:
            N = np.asarray(N, float)
            if N.shape[0] != n:
                raise ValueError(f'{ln}: {N.shape[0]} rows for {n} times.')
            out['N'] = N
    elif N is not None and strict:
        raise ValueError(f'{inst} has no non-linear function: {ln} are not used.')
    return out


class _Evaluate:
    """juliet's ``results.lc`` / ``results.rv``: ``evaluate`` and the ``model`` dict."""

    kind = None

    def __init__(self, fit):
        self._fit = fit
        self._fn = {}
        names = fit.model.names if self.kind == 'lc' else fit.model.rv_names
        self.model = {n: {} for n in names}

    @property
    def instruments(self):
        return list(self.model)

    def _instrument(self, instrument):
        if instrument is None:
            if len(self.model) == 1:
                return self.instruments[0]
            raise ValueError(f'Give the instrument ({self.instruments}).')
        if instrument not in self.model:
            raise ValueError(f'No {"light curve" if self.kind == "lc" else "RVs"} of {instrument!r} in this '
                             f'fit ({self.instruments}).')
        return instrument

    def _draws(self, parameter_values, all_samples, nsamples):
        """``(x, fixed, single)``: free parameter values of the draws, fixed values replacing
        the fit's, and whether ``parameter_values`` holds single values."""
        fit = self._fit
        ps = fit.model.prior_set
        if parameter_values is None:
            return fit.evaluator.draws(None if all_samples else nsamples), None, False
        aliases = fit.dataset.aliases
        pv = {aliases.get(k, k): v for k, v in parameter_values.items()}
        missing = [n for n in ps.free if n not in pv]
        if missing:
            raise KeyError(f'parameter_values has no values of {missing}.')
        cols = [np.asarray(pv[n], float) for n in ps.free]
        single = all(c.ndim == 0 for c in cols)
        if single:
            x = np.asarray([[float(c) for c in cols]])
        else:
            n = max(c.size for c in cols)
            x = np.stack([np.broadcast_to(c, (n,)) for c in cols], axis=1)
            if not all_samples and nsamples is not None and nsamples < n:
                idx = np.random.default_rng(fit.evaluator.seed).choice(n, int(nsamples), replace=False)
                x = x[np.sort(idx)]
        fixed = {}
        for k, v in pv.items():
            if k in ps.fixed:
                v = np.unique(np.asarray(v, float))
                if v.size != 1:
                    raise ValueError(f'{k} is fixed in this fit: give one value, not different ones '
                                     'per draw.')
                if float(v[0]) != ps.fixed[k]:
                    fixed[k] = float(v[0])
        return x, (fixed or None), single

    @staticmethod
    def _output(samples, comps, single, return_samples, return_err, alpha, return_components):
        """juliet's return values: ``[samples], median | (median, upper, lower), [components]``."""
        from .utils import quantile_band
        if single:
            out = [samples[0]]
        else:
            out = [samples] if return_samples else []
            if return_err:
                out += list(quantile_band(samples, alpha))
            else:
                out.append(np.nanmedian(samples, axis=0))
        if return_components:
            out.append({k: (v[0] if single else np.median(v, axis=0)) for k, v in comps.items()})
        return out[0] if len(out) == 1 else tuple(out)

    def _finish(self, inst, samples, comps, has_gp, single, return_samples, return_err, alpha,
                return_components):
        """juliet's ``model[inst]['deterministic']``/``['GP']`` of a GP instrument, then the
        return values."""
        if has_gp and not single:
            from .utils import quantile_band
            store = self.model[inst]
            det, gp = comps.pop('_deterministic'), comps.pop('_gp')
            if return_err:
                (store['deterministic'], store['deterministic_uerror'],
                 store['deterministic_lerror']) = quantile_band(det, alpha)
                store['GP'], store['GP_uerror'], store['GP_lerror'] = quantile_band(gp, alpha)
            else:
                store['deterministic'], store['GP'] = np.nanmedian(det, axis=0), np.nanmedian(gp, axis=0)
            if return_components:
                comps['gp'] = gp
        else:
            comps.pop('_deterministic', None)
            gp = comps.pop('_gp', None)
            if has_gp and return_components:
                comps['gp'] = gp
        return self._output(samples, comps, single, return_samples, return_err, alpha, return_components)

    def _run_dict(self, key, one, x, cost, extra=None):
        """Run ``one(q)`` (or ``one(q, extra)``) returning a dict over the draws ``x``; the keys
        are fixed by a trace on the first draw. ``extra``: arrays passed to the compiled
        function as an argument (new times and their inputs), so a later call with other
        values uses them (of the same shapes, without compiling again)."""
        if key not in self._fn:
            if extra is None:
                keys = sorted(jax.eval_shape(one, jnp.asarray(x[0])).keys())
                f = jax.jit(jax.vmap(lambda q: tuple(one(q)[k] for k in keys)))
            else:
                keys = sorted(jax.eval_shape(one, jnp.asarray(x[0]), extra).keys())
                f = jax.jit(jax.vmap(lambda q, e: tuple(one(q, e)[k] for k in keys), in_axes=(0, None)))
            self._fn[key] = (keys, f)
        keys, f = self._fn[key]
        b = max(1, int(_ELEMENTS // max(cost, 1)))
        g = f if extra is None else (lambda xc: f(xc, extra))
        return dict(zip(keys, JaxEvaluator._map(g, x, b)))

    @staticmethod
    def _split(res):
        samples = res.pop('model')
        return samples, res

    def _run(self, key, one, x, cost):
        """``one`` (vmapped, jitted, cached under ``key``) over the draws ``x`` in chunks."""
        if key not in self._fn:
            self._fn[key] = jax.jit(jax.vmap(one))
        b = max(1, int(_ELEMENTS // max(cost, 1)))
        return JaxEvaluator._map(self._fn[key], x, b)


class LCModel(_Evaluate):
    """Light-curve models of a fit (``results.lc``)."""

    kind = 'lc'

    def evaluate(self, instrument=None, parameter_values=None, all_samples=False, nsamples=1000,
                 return_samples=False, t=None, GPregressors=None, LMregressors=None, return_err=False,
                 alpha=0.68, return_components=False, evaluate_transit=False, NLregressors=None):
        """Model of one instrument from the posterior draws (juliet's ``evaluate``).

        Parameters
        ----------
        instrument : str
        parameter_values : dict, optional
            ``{name: array of draws}`` (or ``{name: value}`` for one model) instead
            of the posterior draws; fixed parameters may be given single values.
        all_samples : bool
            Use every draw (default: ``nsamples`` of them, the same ones on every
            call).
        nsamples : int
        return_samples : bool
            Also return the ``(ndraws, npoints)`` models of the draws (first).
        t : array, optional
            Times to evaluate the model at (default: the fitted points, in the order
            of ``dataset.times_lc``). With a linear model, ``LMregressors`` (``(n, k)``),
            with a GP ``GPregressors`` (its inputs at ``t``; the GP is conditioned on
            the residuals of the data) and with a non-linear function whose regressor
            is not the time, ``NLregressors`` are needed.
        return_err : bool
            Return the median and the bounds of the ``alpha`` credible interval
            (juliet's order statistics) instead of the median alone.
        alpha : float
        return_components : bool
            Also return (last) a dict of median components: ``p1``, ``p2``, ... (the
            model of each planet, before dilution), ``transit`` (``1 + sum(p_i - 1)``),
            ``lm`` (linear model), and osiris's ``ramp``, ``function`` and ``gp``
            where the instrument has them.
        evaluate_transit : bool
            The planet model alone, with dilution and flux offset (no linear model,
            GP, ramp or non-linear function).

        Returns
        -------
        As juliet: ``[samples], median | (median, upper, lower), [components]``.
        """
        m = self._fit.model
        inst = self._instrument(instrument)
        cfg, d = m.config[inst], m.data[inst]
        x, fixed, single = self._draws(parameter_values, all_samples, nsamples)
        fkey = None if fixed is None else tuple(sorted(fixed.items()))
        has_gp = cfg['gp'] is not None and not evaluate_transit
        npts = int(d['t'].size)
        ss = int(cfg['supersample'][0]) if cfg['supersample'] else 1
        ldf = 1 if cfg['law'] in (None, 'quadratic', 'linear', 'uniform') else 2 * _planet._NQ
        if t is None:
            cost = npts * ss * ldf + (npts * npts if has_gp and cfg['gp'] not in _gp.QUASISEP else 0)
            samples, comps = self._at_data(inst, x, fixed, fkey, evaluate_transit, has_gp,
                                           return_components, cost)
        else:
            t = np.asarray(t, float).ravel()
            inputs = self._new_inputs(inst, t, GPregressors, LMregressors, NLregressors,
                                      evaluate_transit, has_gp)
            cost = t.size * ss * ldf + (npts * t.size if has_gp else 0) \
                + (npts * npts if has_gp and cfg['gp'] not in _gp.QUASISEP else 0)
            samples, comps = self._at_times(inst, x, fixed, fkey, t, inputs, evaluate_transit, has_gp,
                                            return_components, cost)
        return self._finish(inst, samples, comps, has_gp, single, return_samples, return_err, alpha,
                            return_components)

    def _new_inputs(self, inst, t, G, X, N, evaluate_transit, has_gp):
        """Arrays of ``inst`` at the times ``t`` as the model holds them for the data
        (:meth:`JaxModel.inputs`), plus ``G_pred``: the GP inputs where the GP is predicted.
        Regressors the instrument does not use are ignored (as before)."""
        m = self._fit.model
        cols = {} if evaluate_transit else regressors_at(self._fit.dataset, m, inst, t.size, X, G, N,
                                                         gp=has_gp, strict=False)
        d = m.inputs(inst, t, X=cols.get('X'), N=cols.get('N'))
        if 'G' in cols:
            d['G_pred'] = jnp.asarray(cols['G'])
        return d

    def _at_data(self, inst, x, fixed, fkey, transit_only, has_gp, return_components, cost):
        m = self._fit.model
        cfg = m.config[inst]

        def one(q):
            pv = m.params(q, fixed)
            d = m.data[inst]
            c = m.components(pv, inst)
            out = {}
            if transit_only:
                out['model'] = m.dilute(pv, inst, c['planet'])
            else:
                g = m.gp_prediction(pv, inst, comp=c) if has_gp else 0.
                out['model'] = c['model'] + g
                if has_gp:
                    out['_deterministic'], out['_gp'] = c['model'], g
            if return_components:
                win = {k[4:]: v for k, v in d.items() if k.startswith('win_')}
                M, _, lcs = m._planet(pv, inst, d['t'], d.get('t_super', d['t']), win, parts=True)
                out.update(self._components(cfg, M, lcs, c['linear'], c['ramp'], c['function']))
            return out

        key = ('data', inst, fkey, transit_only, has_gp, return_components)
        return self._split(self._run_dict(key, one, x, cost))

    def _at_times(self, inst, x, fixed, fkey, t, inputs, transit_only, has_gp, return_components, cost):
        """Models at new times: :meth:`JaxModel.components` on the arrays ``inputs`` (the
        fit's own model), the GP conditioned on the residuals of the data and predicted at
        ``inputs['G_pred']``. The arrays are an argument of the compiled function, so new
        times of the same number reuse it."""
        m = self._fit.model
        cfg = m.config[inst]

        def one(q, dd):
            pv = m.params(q, fixed)
            win = {k[4:]: v for k, v in dd.items() if k.startswith('win_')}
            if transit_only:
                M, valid, lcs = m._planet(pv, inst, dd['t'], dd.get('t_super', dd['t']), win, parts=True)
                det = m.dilute(pv, inst, M)
                ones = jnp.ones_like(dd['t'])
                lin, ramp, f = jnp.zeros_like(dd['t']), ones, ones
            else:
                c = m.components(pv, inst, dd)
                det, valid, lin, ramp, f = c['model'], c['valid'], c['linear'], c['ramp'], c['function']
            out = {'_valid': valid}
            if has_gp:
                d = m.data[inst]
                c0 = m.components(pv, inst)
                g = m.gp_predict(pv, inst, d['G'], d['y'] - c0['model'], c0['variance'], dd['G_pred'], std=False)
                out['model'] = det + g
                out['_deterministic'], out['_gp'] = det, g
            else:
                out['model'] = det
            if return_components:
                if not transit_only:
                    M, _, lcs = m._planet(pv, inst, dd['t'], dd.get('t_super', dd['t']), win, parts=True)
                out.update(self._components(cfg, M, lcs, lin, ramp, f))
            return out

        key = ('times', inst, fkey, transit_only, has_gp, return_components)
        res = self._run_dict(key, one, x, cost, extra=inputs)
        valid = res.pop('_valid').astype(bool)
        if cfg['map'] and not valid.all():
            # eclipse-map draws whose eclipse leaves the fit's windows (possible only for
            # parameter_values a fit would reject): those draws without windows, exactly
            nowin = {k: v for k, v in inputs.items() if not k.startswith('win_')}
            redo = self._run_dict(key, one, np.atleast_2d(np.asarray(x, float))[~valid], cost, extra=nowin)
            for k, v in redo.items():
                if k in res:
                    res[k][~valid] = v
        return self._split(res)

    @staticmethod
    def _components(cfg, M, lcs, linear, ramp, function):
        out = {f'p{pp["n"]}': lc for pp, lc in zip(cfg['planets'], lcs)}
        out['transit'] = M
        if cfg['theta']:
            out['lm'] = linear
        if cfg['ramp']:
            out['ramp'] = ramp
        if cfg['non_linear'] is not None:
            out['function'] = function
        return out



class RVModel(_Evaluate):
    """Radial-velocity models of a fit (``results.rv``)."""

    kind = 'rv'

    def evaluate(self, instrument=None, parameter_values=None, all_samples=False, nsamples=1000,
                 return_samples=False, t=None, GPregressors=None, LMregressors=None, return_err=False,
                 alpha=0.68, return_components=False, evaluate_transit=False, NLregressors=None):
        """RV model of one instrument from the posterior draws (juliet's ``evaluate``;
        arguments as :meth:`LCModel.evaluate`): offset, trend, Keplerians, linear model,
        non-linear function and GP (conditioned on the residuals of the data). At new
        times ``t``, an instrument with a linear model needs ``LMregressors``, one with a
        GP ``GPregressors`` and one with a non-linear function of another regressor than
        the time ``NLregressors``. Components: ``p1``, ``p2``, ... (Keplerian of each
        planet), ``keplerian`` (their sum), ``trend``, ``mu``, and ``lm``, ``function``
        and ``gp`` where the instrument has them."""
        if evaluate_transit:
            raise ValueError('evaluate_transit is for light curves.')
        m = self._fit.model
        inst = self._instrument(instrument)
        cfg, d = m.rv_inst_config[inst], m.rv_data[inst]
        x, fixed, single = self._draws(parameter_values, all_samples, nsamples)
        fkey = None if fixed is None else tuple(sorted(fixed.items()))
        has_gp = cfg['gp'] is not None
        npts = int(d['t'].size)
        if t is None:
            dd = d
        else:
            tt = np.asarray(t, float).ravel()
            cols = regressors_at(self._fit.dataset, m, inst, tt.size, LMregressors, GPregressors, NLregressors)
            dd = m.inputs(inst, tt, X=cols.get('X'), N=cols.get('N'))
            if has_gp:
                dd['G_pred'] = jnp.asarray(cols['G'])
        mu = cfg['mu']

        def one(q, dd):
            # the fit's own model (rv_components) at the arrays dd: the data or new times
            pv = m.params(q, fixed)
            c = m.rv_components(pv, inst, dd)
            r = m.rv_parts(pv, dd['t'])
            kep = jnp.zeros_like(dd['t'])
            for k in r['planets']:
                kep = kep + k
            out = dict(keplerian=kep, trend=r['trend'], mu=jnp.asarray(pv[mu]), model=c['model'])
            out.update({f'p{pp["n"]}': v for pp, v in zip(m.rv_config, r['planets'])})
            if cfg['theta']:
                out['lm'] = c['linear']
            if cfg['non_linear'] is not None:
                out['function'] = c['function']
            if has_gp:
                if 'G_pred' in dd:
                    c0 = m.rv_components(pv, inst)
                    g = m.gp_predict(pv, inst, d['G'], d['rv'] - c0['model'], c0['variance'], dd['G_pred'],
                                     std=False)
                else:
                    g = m.gp_prediction(pv, inst, comp=c)
                out['model'] = c['model'] + g
                out['_deterministic'], out['_gp'] = c['model'], g
            return out

        n = int(dd['t'].size)
        cost = n * (len(m.rv_config) + 4) + (npts * n if has_gp else 0) \
            + (npts * npts if has_gp and cfg['gp'] not in _gp.QUASISEP else 0)
        key = ('rv', inst, fkey, t is None, has_gp)
        samples, comps = self._split(self._run_dict(key, one, x, cost, extra=dd))
        return self._finish(inst, samples, comps, has_gp, single, return_samples, return_err, alpha,
                            return_components)
