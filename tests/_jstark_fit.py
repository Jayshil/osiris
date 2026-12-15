"""Test-only stand-in for jstark's ``BroadbandFit`` and ``LightCurves`` (Phase 0).

The ported jstark tests build a ``BroadbandFit`` only to get the inputs of a
``JaxModel`` (``JaxModel.from_fit``) and the matching juliet dataset
(``load_juliet``). :class:`Fit` prepares the same inputs as jstark at commit
4b13bd2 (``BroadbandFit.prepare``: white light normalised by its median,
standardised linear regressors, datasets sorted by a 1D GP regressor, and
the default nuisance priors of jstark's ``build_priors``). osiris itself never
adds priors (decision D2); the defaults here only reproduce jstark's test
inputs. Phase 1 replaces this module by ``osiris.load``.
"""
import os

import numpy as np

from osiris.maps import EclipseMap, expand_map_priors
from osiris.models.systematics import ExpRamp
from osiris.priors import (DEFAULT_NUISANCE, GP_KERNELS, _gp_defaults, _one, _ramp_defaults,
                           check_groups, check_name, covers, expand_group_options,
                           expand_group_priors, gp_variables, model_report, normalise_priors)

_NL_ARRAY = 'nonlinearinput'


class LightCurves:
    """The parts of jstark's ``LightCurves`` the tests use."""

    def __init__(self, times, flux, err, wavelength=None, regressors=None):
        t = np.asarray(times, float).ravel()
        f, e = np.asarray(flux, float), np.asarray(err, float)
        if f.ndim == 1:
            f, e = f[:, None], e[:, None]
        self.times, self.flux, self.err = t, f, e
        self.wavelength = np.atleast_1d(np.asarray(wavelength if wavelength is not None else np.nan, float))
        self.regressors = {k: np.asarray(v, float) for k, v in (regressors or {}).items()}
        self.index = np.arange(t.size)

    @property
    def nint(self):
        return self.times.size

    def regressor(self, name):
        if name in ('time', 'time2', 'time3'):
            x = self.times - 0.5 * (self.times.min() + self.times.max())
            return (x ** {'time': 1, 'time2': 2, 'time3': 3}[name])[:, None]
        v = self.regressors[name]
        return v[:, None] if v.ndim == 1 else v

    def white_light(self):
        return np.sum(self.flux, axis=1), np.sqrt(np.sum(self.err ** 2, axis=1))

    def design_matrix(self, names):
        if not names:
            return np.zeros((self.nint, 0))
        X = np.concatenate([self.regressor(n) for n in names], axis=1)
        return (X - X.mean(axis=0)) / X.std(axis=0)


def _as_list(v):
    if v is None:
        return []
    return [v] if isinstance(v, str) else list(v)


def _per_dataset(value, names, groups):
    if isinstance(value, dict):
        value = expand_group_options(value, groups)
        return {n: value.get(n) for n in names}
    return {n: value for n in names}


def build_priors(priors, datasets, rvs=None):
    """jstark's ``build_priors`` (commit 4b13bd2): the user's priors plus the defaults."""
    out = normalise_priors(priors)
    nuis = {k: _one(v) for k, v in DEFAULT_NUISANCE.items()}

    def add(name, prior):
        if name not in out:
            out[name] = _one(prior)

    for ds, info in datasets.items():
        for p in ('mdilution', 'mflux', 'sigma_w'):
            if not covers(out, p, ds):
                add(f'{p}_{ds}', nuis[p])
        for i in range(int(info.get('nlin', 0))):
            if not covers(out, f'theta{i}', ds):
                add(f'theta{i}_{ds}', nuis['theta'])
        nramp = int(info.get('ramp', 0))
        for k in range(1, nramp + 1):
            sfx = '' if nramp == 1 else str(k)          # osiris naming (decision D9)
            for name, prior in zip((f'rampamp{sfx}', f'ramptau{sfx}'), _ramp_defaults(info.get('ramp_x'))):
                if not covers(out, name, ds):
                    add(f'{name}_{ds}', prior)
        kern = info.get('gp_kernel')
        if kern:
            have = [v for v in GP_KERNELS[kern] if covers(out, f'GP_{v}', ds)]
            other = gp_variables(out, ds) - set(GP_KERNELS[kern])
            if len(have) < len(GP_KERNELS[kern]) and not other:
                x = info.get('gp_x')
                x = np.asarray(x)[:, 0] if np.ndim(x) == 2 else x
                d = _gp_defaults(kern, x)
                for v in GP_KERNELS[kern]:
                    if v not in have:
                        add(f'GP_{v}_{ds}', d[v])
    if rvs:
        for n, v in rvs.items():
            lo, hi, err = np.min(v['rv']), np.max(v['rv']), float(np.median(v['err']))
            w = max(hi - lo, 3. * err)
            add(f'mu_{n}', ('uniform', [float(lo - 5. * w), float(hi + 5. * w)]))
            add(f'sigma_w_{n}', ('loguniform', [0.01 * err, float(10. * max(np.std(v['rv']), err))]))
        if 'rv_slope' in out:
            add('rv_intercept', ('fixed', 0.0))
    for k in [k for k in out if k.split('_')[0] == 'C1']:
        sfx = k[len('C1'):]
        for c in ('C2', 'D2'):
            add(c + sfx, ('fixed', 0.0))
    return out


class NonLinear:
    """jstark's juliet wrapper of a non-linear function (with the ramp of the dataset)."""

    def __init__(self, function, multiplicative=False, ramp=None, aliases=None):
        self.function, self.multiplicative, self.ramp = function, bool(multiplicative), ramp
        self.aliases = dict(aliases or {})

    def __call__(self, x, pv):
        if self.aliases:
            pv = dict(pv, **{a: pv[k] for a, k in self.aliases.items() if k in pv})
        if self.ramp is None:
            return self.function(x, pv)
        return self.ramp(x[0], pv) * self.function(x[1], pv)


class Fit:
    """jstark's ``BroadbandFit`` up to ``prepare`` and ``load_juliet`` (no fitting)."""

    def __init__(self, datasets, priors=None, out_folder='fit', linear=None, gp=None, ramp=None,
                 gp_kernel='matern', ld_laws='quadratic', supersample=None, non_linear=None,
                 groups=None, rvs=None, planet_map=None, verbose=False):
        for n in datasets:
            check_name(n)
        self.names = list(datasets)
        self.groups = check_groups(groups, self.names)
        self.datasets = dict(datasets)
        self.out_folder = os.path.abspath(str(out_folder))
        self.rvs = {}
        for n, v in (rvs or {}).items():
            t, y, e = (np.asarray(q, float) for q in v)
            o = np.argsort(t, kind='stable')
            self.rvs[n] = dict(t=t[o], rv=y[o], err=e[o])
        self.non_linear = {}
        for n, spec in _per_dataset(non_linear or {}, self.names, self.groups).items():
            if spec is None:
                continue
            reg = spec.get('regressor', 'time')
            if isinstance(reg, str) or (isinstance(reg, (list, tuple)) and all(isinstance(r, str) for r in reg)):
                reg = _as_list(reg)
            else:
                self.datasets[n].regressors[_NL_ARRAY] = np.asarray(reg, float)
            self.non_linear[n] = dict(function=spec['function'], regressor=reg,
                                      multiplicative=bool(spec.get('multiplicative', False)))
        self.supersample = {}
        for n, k in _per_dataset(supersample, self.names, self.groups).items():
            if isinstance(k, (tuple, list)):
                self.supersample[n] = (int(k[0]), float(k[1]))
        self.linear = {n: _as_list(v) for n, v in _per_dataset(linear, self.names, self.groups).items()}
        self.gp = {n: _as_list(v) for n, v in _per_dataset(gp, self.names, self.groups).items()}
        self.gp_kernel = _per_dataset(gp_kernel, self.names, self.groups)
        self.ramp = {n: int(v or 0) for n, v in _per_dataset(ramp, self.names, self.groups).items()}
        self.ld_laws = expand_group_options(ld_laws, self.groups)
        if planet_map is None:
            self.planet_maps = {}
        elif isinstance(planet_map, EclipseMap):
            self.planet_maps = {'p1': planet_map}
        else:
            self.planet_maps = {str(k): EclipseMap.from_spec(v) for k, v in planet_map.items()}
        upri = normalise_priors(priors)
        if self.planet_maps:
            upri = expand_map_priors(upri, self.planet_maps)
        self.user_priors, self.aliases = expand_group_priors(upri, self.groups, self.names)
        self.prepare()

    def prepare(self):
        self.data, info = {}, {}
        for n, lc in self.datasets.items():
            y, e = lc.white_light()
            X = lc.design_matrix(self.linear[n])
            G = np.concatenate([lc.regressor(g) for g in self.gp[n]], axis=1) if self.gp[n] else None
            N = None
            if n in self.non_linear:
                reg = self.non_linear[n]['regressor']
                N = np.concatenate([lc.regressor(r) for r in (reg if isinstance(reg, list) else [_NL_ARRAY])],
                                   axis=1)
            m = np.median(y)
            d = dict(t=lc.times, y=y / m, e=e / m, X=X)
            d['ramp_x'] = d['t'] - d['t'].min()
            if N is not None:
                d['N'] = N[:, 0] if N.shape[1] == 1 else N
            if G is not None:
                d['G'] = G[:, 0] if G.shape[1] == 1 else G
                if d['G'].ndim == 1 and np.any(np.diff(d['G']) < 0):
                    o = np.argsort(d['G'], kind='stable')
                    for k in ('t', 'y', 'e', 'X', 'G', 'ramp_x', 'N'):
                        if k in d:
                            d[k] = d[k][o]
            self.data[n] = d
            info[n] = dict(nlin=X.shape[1], gp_kernel=self.gp_kernel[n] if G is not None else None,
                           gp_x=d.get('G'), ramp=self.ramp[n], ramp_x=d['ramp_x'])
        self.priors = build_priors(self.user_priors, info, rvs=self.rvs)
        self.models = model_report(self.priors, self.names)

    def _ld_string(self):
        if isinstance(self.ld_laws, dict):
            return ','.join(f'{n}-{self.ld_laws.get(n, "quadratic")}' for n in self.names)
        return self.ld_laws

    def _non_linear_functions(self):
        out = {}
        for n in self.names:
            ramp = ExpRamp(n, self.priors) if self.ramp[n] else None
            nl = self.non_linear.get(n)
            if nl:
                f = NonLinear(nl['function'], nl['multiplicative'], ramp=ramp, aliases=self.aliases)
                x = self.data[n]['N']
                out[n] = dict(function=f, multiplicative=nl['multiplicative'],
                              regressor=x if ramp is None else (self.data[n]['ramp_x'], x))
            elif ramp:
                out[n] = dict(function=ramp, regressor=self.data[n]['ramp_x'], multiplicative=True)
        return out

    def load_juliet(self):
        """juliet's dataset of the same data (jstark's ``BroadbandFit.load_juliet``)."""
        import juliet
        os.makedirs(self.out_folder, exist_ok=True)
        t = {n: d['t'] for n, d in self.data.items()}
        y = {n: d['y'] for n, d in self.data.items()}
        e = {n: d['e'] for n, d in self.data.items()}
        lin = {n: d['X'] for n, d in self.data.items() if d['X'].shape[1] > 0} or None
        gp = {n: d['G'] for n, d in self.data.items() if 'G' in d} or None
        rv = {}
        if self.rvs:
            rv = dict(t_rv={n: v['t'] for n, v in self.rvs.items()},
                      y_rv={n: v['rv'] for n, v in self.rvs.items()},
                      yerr_rv={n: v['err'] for n, v in self.rvs.items()})
        ss = {}
        if self.supersample:
            k = list(self.supersample)
            ss = dict(lc_instrument_supersamp=k, lc_n_supersamp=[self.supersample[n][0] for n in k],
                      lc_exptime_supersamp=[self.supersample[n][1] for n in k])
        self.dataset = juliet.load(priors=self.priors, t_lc=t, y_lc=y, yerr_lc=e, **rv,
                                   linear_regressors_lc=lin, GP_regressors_lc=gp,
                                   out_folder=self.out_folder, ld_laws=self._ld_string(),
                                   non_linear_functions=self._non_linear_functions(), verbose=False, **ss)
        return self.dataset

