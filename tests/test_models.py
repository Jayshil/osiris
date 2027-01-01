"""The light-curve and RV models against juliet's (batman's, radvel's, celerite's), on
synthetic data; priors, kernels, samplers and checkpoints.

Ported from jstark ``jstark/tests/test_jaxfit.py`` (commit 4b13bd2), keeping the numbers
and tolerances. Every model is built through the front end, ``osiris.load(...).model()``;
juliet gets the same arrays and priors (:mod:`_juliet_ref`).
"""
import os
import pickle
import warnings

import numpy as np
import pytest

import jax
import jax.numpy as jnp

import osiris
from osiris.distributions import PriorSet
from osiris.models import planet
from osiris.priors import _ramp_defaults
from _juliet_ref import juliet_model, juliet_values


def _juliet():
    return pytest.importorskip('juliet')


T0 = 2460000.0
NDRAW = 40


def _lc(t, seed, nch=3, depth=0.01, fp=0., per=3.):
    """A synthetic light curve: the white light of ``nch`` channels normalised by its
    median (the numbers of jstark's tests), and two regressors ``dy`` and ``ds``."""
    rng = np.random.default_rng(seed)
    flux = 100. * (1. + rng.normal(0, 3e-4, (t.size, nch)))
    flux *= (1. - depth * (np.abs((t - T0 + 0.5 * per) % per - 0.5 * per) < 0.04))[:, None]
    flux *= (1. + fp * (np.abs((t - T0) % per - 0.5 * per) > 0.04))[:, None]
    err = np.full_like(flux, 0.03)
    regs = {'dy': rng.normal(0, 1, t.size), 'ds': np.cumsum(rng.normal(0, 0.1, t.size))}
    return _white_light(t, flux, err, **regs)


def _white_light(t, flux, err, **regressors):
    y, e = np.sum(flux, axis=1), np.sqrt(np.sum(err ** 2, axis=1))
    m = np.median(y)
    return dict(t=np.asarray(t, float), y=y / m, e=e / m, **regressors)


def _regressors(lc, names):
    """Columns of the named regressors (``time``: centred times)."""
    names = [names] if isinstance(names, str) else list(names)
    cols = [lc['t'] - 0.5 * (lc['t'].min() + lc['t'].max()) if r == 'time' else lc[r] for r in names]
    return cols[0] if len(cols) == 1 else np.column_stack(cols)


def _per_lc(value, names):
    if value is None:
        return {}
    return dict(value) if isinstance(value, dict) else {n: value for n in names}


def _ramp_priors(lc, inst, nterms=1):
    """Priors of an exponential ramp (the suggested ones; decision D9 names)."""
    amp, tau = _ramp_defaults(lc['t'] - lc['t'].min())
    sfx = [''] if nterms == 1 else [str(k) for k in range(1, nterms + 1)]
    return {k: v for s in sfx for k, v in ((f'rampamp{s}_{inst}', amp), (f'ramptau{s}_{inst}', tau))}


def _load(lcs, priors, tmp_path, linear=None, gp=None, non_linear=None, supersample=None, rvs=None,
          complete=True, **kw):
    """``osiris.load`` of synthetic light curves ``{inst: _lc(...)}``.

    ``linear``, ``gp``: regressor names (``'time'``, ``'dy'``, ``'ds'``), for all
    instruments or ``{inst: names}``; the linear regressors are standardised (as in
    jstark). ``non_linear``: ``{inst: {'function', 'regressor': names, 'multiplicative'}}``.
    ``supersample``: ``{inst: (n, exposure time)}``. ``rvs``: ``{inst: (t, rv, err)}``.
    ``complete``: the missing priors that have a suggestion get it (the nuisance
    parameters; the tests give all others). ``kw``: other ``load`` options.
    """
    names = list(lcs)
    args = dict(t_lc={n: v['t'] for n, v in lcs.items()}, y_lc={n: v['y'] for n, v in lcs.items()},
                yerr_lc={n: v['e'] for n, v in lcs.items()}, **kw)
    lin = {n: _regressors(lcs[n], r) for n, r in _per_lc(linear, names).items() if r}
    if lin:
        args.update(linear_regressors_lc=lin, standardise_lm=True)
    gpr = {n: _regressors(lcs[n], r) for n, r in _per_lc(gp, names).items() if r}
    if gpr:
        args['GP_regressors_lc'] = gpr
    if non_linear:
        args['non_linear_functions'] = {
            n: dict(function=v['function'], multiplicative=v.get('multiplicative', False),
                    regressor=_regressors(lcs[n], v.get('regressor', 'time')))
            for n, v in non_linear.items()}
    if supersample:
        k = list(supersample)
        args.update(lc_instrument_supersamp=k, lc_n_supersamp=[supersample[n][0] for n in k],
                    lc_exptime_supersamp=[supersample[n][1] for n in k])
    if rvs:
        args.update(t_rv={n: v[0] for n, v in rvs.items()}, y_rv={n: v[1] for n, v in rvs.items()},
                    yerr_rv={n: v[2] for n, v in rvs.items()})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            ds = osiris.load(priors=priors, **args)
        except osiris.MissingPriorError as err:
            if not complete or err.problems or len(err.suggested) < len(err.missing):
                raise
            ds = osiris.load(priors=dict(priors, **err.suggested), **args)
    ds.ref_folder = str(tmp_path)
    return ds



def _juliet_model(ds, modeltype='lc', **options):
    _juliet()
    return juliet_model(ds, os.path.join(ds.ref_folder, 'juliet'), modeltype=modeltype, **options)


def _compare(ds, tol_model=1e-7, ndraw=NDRAW, seed=1, **options):
    """Compare JAX and juliet at prior draws; returns the largest model difference.

    Checked per draw: the same draws are rejected; the full model of every
    dataset agrees to ``tol_model`` (relative flux) and the variances to
    rounding; the log-likelihoods differ by no more than the model
    difference explains (prior draws can be far from the data, with
    residuals of hundreds of sigma, so the bound is computed, not fixed).
    """
    jm = ds.model(**options)
    jl = _juliet_model(ds, **options)
    ps = jm.prior_set
    draws = ps.sample(np.random.default_rng(seed), ndraw)
    worst, nvalid = 0., 0
    for x in draws:
        pv = juliet_values(ds, {k: float(v) for k, v in ps.as_dict(x).items()})
        jl.generate(dict(pv))
        ll_j = jl.get_log_likelihood(dict(pv)) if jl.modelOK else -np.inf
        ll_x = float(jm.log_likelihood(x))
        assert np.isfinite(ll_j) == np.isfinite(ll_x), (pv, ll_j, ll_x)
        if not np.isfinite(ll_j):
            continue
        nvalid += 1
        bound = 1e-6 + 1e-12 * abs(ll_j)
        for n in ds.inames_lc:
            mj = np.asarray(jl.model[n]['deterministic'])
            vj = np.asarray(jl.model[n]['deterministic_variances'])
            c = jm.evaluate(x, n)
            dm = np.abs(mj - c['model'])
            worst = max(worst, float(dm.max()))
            assert np.allclose(vj, c['variance'], rtol=1e-12, atol=0)
            r = np.asarray(jl.data[n]) - mj
            bound += np.sum((np.abs(r) * dm + dm ** 2) / vj)
        assert abs(ll_j - ll_x) <= 1.01 * bound, (ll_j, ll_x, bound)
    assert nvalid >= ndraw // 4, f'only {nvalid} valid draws'
    assert worst < tol_model, worst
    return worst


def _compare_accurate_batman(ds, tol=3e-7, ndraw=20, seed=2):
    """Planet models against batman with an accurate integration step.

    juliet's batman models fix their integration step once, at juliet's
    initial parameters, so for non-polynomial laws they are only good to a
    few ppm elsewhere; batman with ``max_err=0.01`` is the reference here.
    """
    import batman
    jm = ds.model()
    jl = _juliet_model(ds)
    ps = jm.prior_set
    for x in ps.sample(np.random.default_rng(seed), ndraw):
        jl.generate(juliet_values(ds, {k: float(v) for k, v in ps.as_dict(x).items()}))
        if not jl.modelOK:
            continue
        for n in ds.inames_lc:
            prm = jl.model[n]['params']
            ref = batman.TransitModel(prm, np.asarray(jl.times[n]), max_err=0.01).light_curve(prm)
            assert np.max(np.abs(ref - jm.evaluate(x, n)['planet'])) < tol, n



# ----------------------------------------------------------------------
# Priors and components
# ----------------------------------------------------------------------
def test_prior_transforms_and_densities():
    from scipy import stats
    pri = {'a': {'distribution': 'uniform', 'hyperparameters': [1., 3.]},
           'b': {'distribution': 'loguniform', 'hyperparameters': [1e-3, 10.]},
           'c': {'distribution': 'normal', 'hyperparameters': [2., 0.5]},
           'd': {'distribution': 'truncatednormal', 'hyperparameters': [0., 1., -0.5, 2.]},
           'e': {'distribution': 'beta', 'hyperparameters': [2., 5.]},
           'f': {'distribution': 'exponential', 'hyperparameters': [2.5]},
           'g': {'distribution': 'modjeffreys', 'hyperparameters': [0.1, 5.]},
           'h': {'distribution': 'fixed', 'hyperparameters': 4.2},
           'i': {'distribution': 'jeffreys', 'hyperparameters': [1., 2.]}}
    ps = PriorSet(pri)
    assert ps.free == list('abcdefgi') and ps.fixed == {'h': 4.2}
    x = ps.sample(np.random.default_rng(0), 200)
    ref = [stats.uniform(1, 2), stats.loguniform(1e-3, 10.), stats.norm(2, 0.5),
           stats.truncnorm(-0.5, 2., 0., 1.), stats.beta(2, 5), stats.gamma(2.5), None,
           stats.loguniform(1., 2.)]
    lp = np.array([float(ps.log_prior(jnp.asarray(xi))) for xi in x])
    expect = np.zeros(len(x))
    for j, r in enumerate(ref):
        if r is None:
            expect += -np.log(x[:, j] + 0.1) - np.log(np.log(5.1 / 0.1))
        else:
            expect += r.logpdf(x[:, j])
    assert np.allclose(lp, expect, atol=1e-9)
    # transforms: round trip and the Jacobian (numerical derivative)
    z = ps.unconstrain(x[0])
    xx, lj = ps.constrain(jnp.asarray(z))
    assert np.allclose(xx, x[0], rtol=1e-9)
    J = jax.jacfwd(lambda zz: ps.constrain(zz)[0])(jnp.asarray(z))
    assert np.isclose(float(lj), np.sum(np.log(np.abs(np.diag(np.asarray(J))))))
    with pytest.raises(ValueError, match='not available'):
        PriorSet({'a': {'distribution': 'student', 'hyperparameters': [0., 1.]}})


@pytest.mark.reference
def test_limb_darkening_laws_against_batman():
    batman = pytest.importorskip('batman')
    z = np.linspace(0.0003, 1.2, 1500)            # avoids z = p exactly (batman fails there)
    t = np.arcsin(z / 10.) / (2 * np.pi)
    cases = [('quadratic', [0.4, 0.25], 0.05), ('linear', [0.5], 0.05), ('squareroot', [0.3, 0.4], 0.1),
             ('logarithmic', [0.6, 0.2], 0.1), ('power2', [0.7, 0.6], 0.1),
             ('nonlinear', [0.5, -0.2, 0.6, -0.3], 0.1), ('uniform', [], 1e-3)]
    for law, u, tol in cases:
        for p in (0.02, 0.1, 0.15):
            pm = batman.TransitParams()
            pm.t0, pm.per, pm.rp, pm.a, pm.inc, pm.ecc, pm.w = 0., 1., p, 10., 90., 0., 90.
            pm.limb_dark, pm.u = law, u
            fb = batman.TransitModel(pm, t, max_err=0.01).light_curve(pm)
            fj = np.asarray(planet.transit_flux(law, [jnp.asarray(c) for c in u], jnp.asarray(z), p))
            assert np.max(np.abs(fb - fj)) * 1e6 < tol, (law, p, np.max(np.abs(fb - fj)) * 1e6)
    # exponential: batman stops its integral short of the limb, where this profile diverges;
    # away from the limb both agree
    pm.limb_dark, pm.u, pm.rp = 'exponential', [0.3, 0.1], 0.1
    fb = batman.TransitModel(pm, t, max_err=0.01).light_curve(pm)
    fj = np.asarray(planet.transit_flux('exponential', [jnp.asarray(0.3), jnp.asarray(0.1)], jnp.asarray(z), 0.1))
    assert np.max(np.abs(fb - fj)[z < 0.8]) * 1e6 < 0.5


def test_eclipse_and_overlap():
    z = jnp.linspace(0., 1.3, 1301)
    v = np.asarray(planet.eclipse_visible(z, 0.1))
    assert np.all(np.isfinite(v)) and v[0] == 0. and v[-1] == 1.
    assert np.isclose(v[1000], 0.5, atol=0.02)              # z = 1: about half visible
    g = jax.grad(lambda zz: planet.eclipse_visible(zz, 0.1))(jnp.asarray(0.95))
    assert np.isfinite(float(g)) and float(g) > 0


def _transit_priors(datasets, law='q', shared_ld=False):
    pri = {'P_p1': ('fixed', 3.0), 't0_p1': ('normal', [T0, 0.002]), 'p_p1': ('uniform', [0.08, 0.12]),
           'b_p1': ('uniform', [0., 0.8]), 'a_p1': ('uniform', [8., 12.]),
           'ecc_p1': ('fixed', 0.), 'omega_p1': ('fixed', 90.)}
    names = ['_'.join(datasets)] if shared_ld else datasets
    for n in names:
        if law == 'q':
            pri[f'q1_{n}'] = ('uniform', [0., 1.])
            pri[f'q2_{n}'] = ('uniform', [0., 1.])
        elif law == 'u':
            pri[f'u1_{n}'] = ('uniform', [0.2, 0.6])
            pri[f'u2_{n}'] = ('uniform', [0.3, 0.8])
    return pri


@pytest.mark.reference
def test_transit_two_visits_linear_and_ramp(tmp_path):
    t1 = T0 + np.linspace(-0.12, 0.12, 300)
    t2 = T0 + 3. + np.linspace(-0.15, 0.1, 250)
    lcs = {'V1': _lc(t1, 1), 'V2': _lc(t2, 2)}
    pri = dict(_transit_priors(['V1', 'V2']), **_ramp_priors(lcs['V2'], 'V2'))
    bb = _load(lcs, pri, tmp_path, linear={'V1': ['time', 'dy'], 'V2': ['ds']})
    assert bb.model().config['V2']['ramp'] and not bb.model().config['V1']['ramp']
    _compare(bb)


@pytest.mark.reference
def test_transit_rho_eccentric_and_laws(tmp_path):
    t1 = T0 + np.linspace(-0.12, 0.12, 300)
    lcs = {'V1': _lc(t1, 1), 'V2': _lc(t1 + 3., 2), 'V3': _lc(t1 + 6., 3)}
    pri = _transit_priors(['V1', 'V2'])
    del pri['a_p1']
    pri.update({'rho': ('uniform', [2000., 4000.]), 'ecc_p1': ('uniform', [0., 0.4]),
                'omega_p1': ('uniform', [0., 360.]), 'u1_V3': ('uniform', [0.3, 0.6]),
                'u2_V3': ('uniform', [0.4, 0.8])})
    # V2: square-root law (Kipping), V3: power-2 law (u1 = c, u2 = alpha)
    bb = _load(lcs, pri, tmp_path, ld_laws={'V1': 'quadratic', 'V2': 'squareroot', 'V3': 'power2'},
              linear=['time'])
    _compare(bb, tol_model=1e-5)          # juliet's own batman: a few ppm (see _compare_accurate_batman)
    _compare_accurate_batman(bb)


@pytest.mark.reference
def test_eclipse_secosomega_and_supersampling(tmp_path):
    per = 2.6
    t = T0 + per / 2 + np.linspace(-0.15, 0.15, 400)
    lcs = {'E1': _lc(t, 4, nch=1, depth=0., fp=5e-4, per=per), 'E2': _lc(t + per, 5, nch=1, depth=0., fp=5e-4, per=per)}
    pri = {'P_p1': ('fixed', per), 't0_p1': ('fixed', T0), 'p_p1': ('fixed', 0.03),
           'b_p1': ('uniform', [0., 0.5]), 'a_p1': ('normal', [16., 0.3]),
           'secosomega_p1': ('uniform', [-0.1, 0.1]), 'sesinomega_p1': ('uniform', [-0.1, 0.1]),
           'fp_p1': ('uniform', [0., 1e-3]), 't_secondary_p1': ('normal', [T0 + per / 2, 0.005])}
    bb = _load(lcs, pri, tmp_path, linear=['time'], supersample={'E2': (5, 0.01)})
    _compare(bb)


@pytest.mark.reference
def test_transit_eclipse_phase_curves(tmp_path):
    per = 1.5
    t = T0 + np.linspace(-0.2, per + 0.2, 900)
    lcs = {'PC': _lc(t, 6, nch=2, depth=0.01, fp=3e-3, per=per), 'PS': _lc(t, 7, nch=2, depth=0.01, fp=3e-3, per=per)}
    pri = {'P_p1': ('fixed', per), 't0_p1': ('normal', [T0, 0.001]), 'p_p1': ('uniform', [0.09, 0.11]),
           'b_p1': ('uniform', [0., 0.6]), 'a_p1': ('uniform', [4.5, 5.5]), 'ecc_p1': ('fixed', 0.),
           'omega_p1': ('fixed', 90.), 'q1_PC': ('uniform', [0., 1.]), 'q2_PC': ('uniform', [0., 1.]),
           'q1_PS': ('uniform', [0., 1.]), 'q2_PS': ('uniform', [0., 1.]),
           't_secondary_p1': ('normal', [T0 + per / 2, 0.003]),
           'fp_p1_PC': ('uniform', [1e-3, 5e-3]), 'C1_p1_PC': ('uniform', [0., 2e-3]),
           'D1_p1_PC': ('uniform', [-5e-4, 5e-4]), 'C2_p1_PC': ('uniform', [-2e-4, 2e-4]),
           'fp_p1_PS': ('uniform', [1e-3, 5e-3]), 'phaseoffset_p1_PS': ('uniform', [-30., 30.])}
    bb = _load(lcs, pri, tmp_path, supersample={'PC': (3, 0.003)})
    assert bb.models['PC']['phasecurve'] and bb.models['PS']['phasecurve']
    _compare(bb)


@pytest.mark.reference
def test_eclipse_with_transit_no_phase_curve(tmp_path):
    per = 1.5
    t = T0 + np.linspace(-0.1, per * 0.6, 500)
    lcs = {'TE': _lc(t, 8, nch=1, depth=0.01, fp=1e-3, per=per)}
    pri = {'P_p1': ('fixed', per), 't0_p1': ('normal', [T0, 0.001]), 'p_p1': ('uniform', [0.09, 0.11]),
           'b_p1': ('uniform', [0., 0.6]), 'a_p1': ('uniform', [4.5, 5.5]), 'ecc_p1': ('fixed', 0.),
           'omega_p1': ('fixed', 90.), 'q1_TE': ('uniform', [0., 1.]), 'q2_TE': ('uniform', [0., 1.]),
           't_secondary_p1': ('normal', [T0 + per / 2, 0.003]), 'fp_p1': ('uniform', [0., 2e-3])}
    _compare(_load(lcs, pri, tmp_path))


@pytest.mark.reference
def test_two_planets_r1r2_and_ecosomega(tmp_path):
    t = T0 + np.linspace(-0.2, 4., 1200)
    lcs = {'W': _lc(t, 9, nch=1)}
    pri = {'P_p1': ('fixed', 3.0), 't0_p1': ('normal', [T0, 0.002]), 'r1_p1': ('uniform', [0., 1.]),
           'r2_p1': ('uniform', [0., 1.]), 'a_p1': ('uniform', [8., 12.]),
           'ecosomega_p1': ('uniform', [-0.1, 0.1]), 'esinomega_p1': ('uniform', [-0.1, 0.1]),
           'P_p2': ('normal', [3.7, 0.01]), 't0_p2': ('normal', [T0 + 1.1, 0.002]),
           'p_p2': ('uniform', [0.03, 0.06]), 'b_p2': ('uniform', [0., 0.7]), 'a_p2': ('uniform', [10., 14.]),
           'ecc_p2': ('fixed', 0.), 'omega_p2': ('fixed', 90.),
           'q1_W': ('uniform', [0., 1.]), 'q2_W': ('uniform', [0., 1.])}
    bb = _load(lcs, pri, tmp_path)
    _compare(bb, pl=0.05, pu=0.15)
    # periods must increase with the planet number (juliet rejects such a draw)
    jm = bb.model(pl=0.05, pu=0.15)
    x = jm.prior_set.centre()
    assert np.isfinite(float(jm.log_likelihood(x)))
    x[jm.prior_set.index['P_p2']] = 2.9
    assert float(jm.log_likelihood(x)) == -np.inf
    # juliet sorts the planet numbers: the same with the priors of p2 first
    rev = dict(sorted(pri.items(), key=lambda kv: not kv[0].endswith('p2')))
    assert list(rev)[0].endswith('p2')
    bb2 = _load(lcs, rev, str(tmp_path) + '_rev')
    assert bb2.model(pl=0.05, pu=0.15).planets == [1, 2]
    _compare(bb2, pl=0.05, pu=0.15)


def sine_mult(x, pv):
    return 1. + pv['amp_N1'] * jnp.sin(2. * jnp.pi * x / 0.05)


def offset_add(x, pv):
    return pv['off_N'] * x[:, 0] + pv['off2_N'] * x[:, 1] ** 2


@pytest.mark.reference
def test_non_linear_groups_and_shared_parameters(tmp_path):
    t1 = T0 + np.linspace(-0.12, 0.12, 300)
    lcs = {'N1': _lc(t1, 10), 'N2': _lc(t1 + 3., 11), 'N3': _lc(t1 + 6., 12)}
    pri = _transit_priors(['N1', 'N2'], shared_ld=True)
    pri.update({'q1_N3': ('uniform', [0., 1.]), 'q2_N3': ('uniform', [0., 1.]),
                'p_p1_N1_N2': ('uniform', [0.08, 0.12]), 'p_p1_N3': ('uniform', [0.08, 0.12]),
                'amp_N1': ('uniform', [-1e-3, 1e-3]), 'off_N': ('uniform', [-1e-3, 1e-3]),
                'off2_N': ('uniform', [-1e-3, 1e-3]), 'sigma_w_G': ('loguniform', [1., 1e3]),
                **_ramp_priors(lcs['N1'], 'N1', 2)})
    del pri['p_p1']
    nl = {'N1': {'function': sine_mult, 'regressor': 'time', 'multiplicative': True},
          'N3': {'function': offset_add, 'regressor': ['dy', 'ds']}}
    bb = _load(lcs, pri, tmp_path, non_linear=nl, linear={'N2': ['dy']},
              groups={'G': ['N2', 'N3']})
    jm = bb.model()
    assert jm.config['N2']['sigma_w'] == 'sigma_w_N2_N3'
    assert jm.config['N1']['planets'][0]['p'] == 'p_p1_N1_N2'
    _compare(bb)


def _ttv_lcs():
    """Three transits of p1 (period 3 d) in two datasets, V2 supersampled: V1 has
    transits 0 and 1, V2 transit 2."""
    t1 = T0 + np.concatenate([np.linspace(-0.12, 0.12, 200), 3. + np.linspace(-0.1, 0.12, 180)])
    t2 = T0 + 6. + np.linspace(-0.12, 0.1, 160)
    return {'V1': _lc(t1, 1), 'V2': _lc(t2, 2)}


@pytest.mark.reference
def test_ttvs_dt_against_juliet(tmp_path):
    lcs = _ttv_lcs()
    pri = dict(_transit_priors(['V1', 'V2']), P_p1=('normal', [3., 0.001]),
               dt_p1_V1_0=('normal', [0., 0.005]), dt_p1_V1_1=('normal', [0., 0.005]),
               dt_p1_V2_2=('normal', [0., 0.005]))
    bb = _load(lcs, pri, tmp_path, supersample={'V2': (5, 0.01)})
    jm = bb.model()
    assert jm.ttv['p1']['kind'] == 'dt' and len(jm.ttv['p1']['entries']) == 3
    _compare(bb)
    # a shift moves the transit: the model with dt equals the one without at shifted times
    x = jm.prior_set.centre()
    pv = jm.params(x)
    i = jm.prior_set.free.index('dt_p1_V1_1')
    x2 = np.array(x)
    x2[i] = 0.004
    t = np.asarray(jm.data['V1']['t'])
    m0 = np.asarray(jm.evaluate(x, 'V1')['planet'])
    m1 = np.asarray(jm.evaluate(x2, 'V1')['planet'])
    second = t > T0 + 1.5
    assert np.allclose(m0[~second], m1[~second], rtol=0, atol=0)
    assert np.allclose(m1[second], np.asarray(jm.planet_model(pv, 'V1', t[second] - 0.004)), atol=1e-12)
    # derived transit times, as juliet adds them to its posteriors
    post = {k: np.array([float(v)]) for k, v in pv.items()}
    d = jm.derived_samples(post)
    assert np.isclose(d['T_p1_V1_1'][0], float(pv['t0_p1']) + float(pv['P_p1']) + float(pv['dt_p1_V1_1']))


@pytest.mark.reference
def test_ttvs_transit_times_against_juliet(tmp_path):
    lcs = _ttv_lcs()
    pri = {k: v for k, v in _transit_priors(['V1', 'V2']).items() if k not in ('P_p1', 't0_p1')}
    pri.update(T_p1_V1_0=('normal', [T0, 0.003]), T_p1_V1_1=('normal', [T0 + 3., 0.003]),
               T_p1_V2_2=('normal', [T0 + 6., 0.003]))
    bb = _load(lcs, pri, tmp_path, supersample={'V2': (5, 0.01)})
    jm = bb.model()
    assert 'P_p1' not in jm.priors and jm.ttv['p1']['kind'] == 'T'
    _compare(bb)
    # P and t0: the least-squares line through the transit times
    x = jm.prior_set.sample(np.random.default_rng(3), 1)[0]
    pv = jm.params(x)
    T = np.array([float(pv[f'T_p1_{i}_{n}']) for i, n in (('V1', 0), ('V1', 1), ('V2', 2))])
    slope, icpt = np.polyfit([0., 1., 2.], T, 1)
    assert np.isclose(float(pv['P_p1']), slope, rtol=0, atol=1e-10)
    assert np.isclose(float(pv['t0_p1']), icpt, rtol=0, atol=1e-8)
    d = jm.derived_samples({k: np.atleast_1d(float(v)) for k, v in pv.items() if k in jm.priors})
    assert np.isclose(d['P_p1'][0], slope, atol=1e-10)


@pytest.mark.reference
def test_other_ld_parametrisations(tmp_path):
    t1 = T0 + np.linspace(-0.12, 0.12, 300)
    lcs = {'L1': _lc(t1, 13), 'L2': _lc(t1 + 3., 14), 'L3': _lc(t1 + 6., 15)}
    pri = {'P_p1': ('fixed', 3.0), 't0_p1': ('normal', [T0, 0.002]), 'p_p1': ('uniform', [0.08, 0.12]),
           'b_p1': ('uniform', [0., 0.8]), 'a_p1': ('uniform', [8., 12.]), 'ecc_p1': ('fixed', 0.),
           'omega_p1': ('fixed', 90.),
           'q1_L1': ('uniform', [0., 1.]),                                          # linear
           'u1_L2': ('uniform', [0.3, 0.6]), 'u2_L2': ('uniform', [0.0, 0.3]),      # logarithmic, normal
           'c1_L3': ('uniform', [0.4, 0.6]), 'c2_L3': ('uniform', [-0.3, -0.1]),    # nonlinear
           'c3_L3': ('uniform', [0.5, 0.7]), 'c4_L3': ('uniform', [-0.4, -0.2])}
    bb = _load(lcs, pri, tmp_path, ld_laws={'L1': 'linear', 'L2': 'logarithmic', 'L3': 'nonlinear'})
    jm = bb.model()
    assert [jm.config[n]['law'] for n in ('L1', 'L2', 'L3')] == ['linear', 'logarithmic', 'nonlinear']
    _compare(bb, tol_model=1e-5)
    _compare_accurate_batman(bb)


@pytest.mark.reference
def test_dilution_and_shared_normal_ld(tmp_path):
    """Free dilution factors (one shared by two instruments), u1/u2 of the quadratic law shared
    by two instruments, and juliet's limb-darkening string."""
    t1 = T0 + np.linspace(-0.12, 0.12, 300)
    lcs = {'X1': _lc(t1, 16), 'X2': _lc(t1 + 3., 17, depth=0.008), 'X3': _lc(t1 + 6., 18, depth=0.006)}
    pri = _transit_priors(['X1', 'X2'], law='u', shared_ld=True)
    pri.update({'q1_X3': ('uniform', [0., 1.]), 'q2_X3': ('uniform', [0., 1.]),
                'mdilution_X1_X2': ('uniform', [0.6, 1.]), 'mdilution_X3': ('uniform', [0.5, 1.]),
                'mflux_X1_X3': ('normal', [0., 1e-3])})
    bb = _load(lcs, pri, tmp_path, ld_laws='X1-quadratic,X2-quadratic,X3-squareroot')
    jm = bb.model()
    assert [jm.config[n]['law'] for n in lcs] == ['quadratic', 'quadratic', 'squareroot']
    assert jm.config['X2']['mdilution'] == 'mdilution_X1_X2' and jm.config['X3']['mflux'] == 'mflux_X1_X3'
    _compare(bb, tol_model=1e-5)          # square-root law: juliet's batman step (see above)
    _compare_accurate_batman(bb)


def test_unsupported_features_raise(tmp_path):
    t1 = T0 + np.linspace(-0.12, 0.12, 300)
    lcs = {'V1': _lc(t1, 1)}
    # TTVs: one parametrisation per planet, and T_ priors replace P_ and t0_
    with pytest.raises(ValueError, match='one TTV parametrisation'):
        _load(lcs, dict(_transit_priors(['V1']), dt_p1_V1_0=('normal', [0., 0.01]),
                        T_p1_V1_1=('normal', [T0 + 3., 0.01])), tmp_path)
    with pytest.raises(ValueError, match='least-squares line'):
        _load(lcs, dict(_transit_priors(['V1']), T_p1_V1_0=('normal', [T0, 0.01]),
                        T_p1_V1_1=('normal', [T0 + 3., 0.01])), tmp_path)
    tp = {k: v for k, v in _transit_priors(['V1']).items() if k not in ('P_p1', 't0_p1')}
    with pytest.raises(ValueError, match='at least two different transits'):
        _load(lcs, dict(tp, T_p1_V1_0=('normal', [T0, 0.01])), tmp_path)
    # juliet's global GPs (one GP over the residuals of all instruments): out of scope
    for k in ('GP_sigma_lc', 'GP_sigma_rv'):
        with pytest.raises(NotImplementedError, match='Global'):
            _load(lcs, dict(_transit_priors(['V1']), **{k: ('loguniform', [1e-5, 1e-3])}), tmp_path,
                  gp='time', complete=False)
    bb = _load(lcs, _transit_priors(['V1']), tmp_path)
    with pytest.raises(ValueError, match='stellar_radius'):
        bb.model(light_travel_delay=True)


def test_gradient_and_density(tmp_path):
    t1 = T0 + np.linspace(-0.12, 0.12, 300)
    bb = _load({'V1': _lc(t1, 1)}, _transit_priors(['V1']), tmp_path, linear=['time'])
    jm = bb.model()
    z = jnp.asarray(jm.prior_set.unconstrain(jm.prior_set.centre()))
    v, g = jax.value_and_grad(jm._log_density)(z)
    assert np.isfinite(float(v)) and np.all(np.isfinite(np.asarray(g)))
    # numerical check of the gradient
    # (steps large enough for t0 near BJD 2.46e6, where one float64 step is 5e-10 d)
    eps = 1e-3
    for i in range(len(z)):
        dz = jnp.zeros_like(z).at[i].set(eps)
        num = (float(jm.log_density(z + dz)) - float(jm.log_density(z - dz))) / (2 * eps)
        assert np.isclose(num, float(g[i]), rtol=1e-3, atol=1e-2), (jm.prior_set.free[i], num, float(g[i]))



# ----------------------------------------------------------------------
# Samplers (short chains)
# ----------------------------------------------------------------------
SHORT = dict(nchains=2, nwarmup=200, nsamples=200, progress=False)


TRUTH = dict(p_p1=0.1, b_p1=0.3, a_p1=10.)


def _batman_lc(seed=1, n=250, noise=5e-4):
    import batman
    rng = np.random.default_rng(seed)
    t = T0 + np.linspace(-0.12, 0.12, n)
    pm = batman.TransitParams()
    pm.t0, pm.per, pm.rp, pm.a, pm.ecc, pm.w = T0, 3., TRUTH['p_p1'], TRUTH['a_p1'], 0., 90.
    pm.inc = np.degrees(np.arccos(TRUTH['b_p1'] / TRUTH['a_p1']))
    pm.u, pm.limb_dark = [0.3, 0.2], 'quadratic'
    f = batman.TransitModel(pm, t).light_curve(pm)
    flux = 100. * (f[:, None] + rng.normal(0, noise, (n, 2)))
    return _white_light(t, flux, np.full_like(flux, 100. * noise))


def _sampler_priors():
    return {'P_p1': ('fixed', 3.0), 't0_p1': ('normal', [T0, 0.002]), 'p_p1': ('uniform', [0.05, 0.15]),
            'b_p1': ('uniform', [0., 0.9]), 'a_p1': ('uniform', [5., 15.]), 'ecc_p1': ('fixed', 0.),
            'omega_p1': ('fixed', 90.), 'q1_V1': ('uniform', [0, 1]), 'q2_V1': ('uniform', [0, 1])}



def test_sampler_names():
    from osiris.samplers import sampler_name
    assert sampler_name('blackjax_nuts') == 'blackjax-nuts'
    assert sampler_name(' NumPyro-NUTS ') == 'numpyro-nuts'
    assert sampler_name('dynamic_dynesty') is None and sampler_name(None) is None


@pytest.mark.slow
def test_sampler_options_and_starts(tmp_path):
    bb = _load({'V1': _batman_lc()}, _sampler_priors(), tmp_path)
    from osiris.samplers import run_sampler
    with pytest.raises(TypeError, match='Unknown option'):
        run_sampler(bb.model(), 'blackjax-nuts', nsample=10)
    with pytest.raises(TypeError, match='Unknown option'):
        run_sampler(bb.model(), 'blackjax-nss', nchains=2)
    # other starts and the sequential chains
    m = bb.model()
    tiny = dict(nchains=2, nwarmup=100, nsamples=50, progress=False)
    for init in ('prior', dict(zip(m.prior_set.free, m.prior_set.centre()))):
        for method in ('vectorized', 'sequential'):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                r = run_sampler(m, 'blackjax-nuts', init=init, chain_method=method,
                                checkpoint_every=None, **tiny)
            assert r.samples.shape == (2, 50, m.prior_set.ndim) and np.all(np.isfinite(r.loglike))
            if init != 'prior':          # prior starts + 100 warmup steps: chains may not reach the mode
                p = r.posteriors['posterior_samples']['p_p1']
                assert abs(np.median(p) - 0.1) < 0.01, (init, method)


def np_mult(x, pv):                          # NumPy applied to a parameter: cannot be traced by JAX
    return 1. + np.sin(pv['amp_V1'] * x)


@pytest.mark.slow
def test_jax_fit_needs_jax_numpy_functions(tmp_path):
    pri = dict(_sampler_priors(), amp_V1=('uniform', [-1e-3, 1e-3]))
    bb = _load({'V1': _batman_lc()}, pri, tmp_path,
              non_linear={'V1': {'function': np_mult, 'multiplicative': True}})
    from osiris.samplers import run_sampler
    with pytest.raises(TypeError, match='jax.numpy'):
        run_sampler(bb.model(), 'blackjax-nuts', **SHORT)



# ----------------------------------------------------------------------
# GPs, RVs, light-travel delay
# ----------------------------------------------------------------------
GP_KERNEL_PRIORS = {
    'CeleriteExpKernel': ('exp', 'time', {'GP_sigma_V1': ('loguniform', [1e-9, 1e-5]),
                                          'GP_timescale_V1': ('loguniform', [1., 1000.])}),
    'CeleriteMaternKernel': ('matern', 'time', {'GP_sigma_V1': ('loguniform', [1e-5, 1e-3]),
                                                'GP_rho_V1': ('loguniform', [1e-3, 1.])}),
    'CeleriteMaternExpKernel': ('matern-exp', 'time', {
        'GP_sigma_V1': ('loguniform', [1e-9, 1e-5]), 'GP_timescale_V1': ('loguniform', [1., 100.]),
        'GP_rho_V1': ('loguniform', [1e-3, 1.])}),
    'CeleriteSHOKernel': ('sho', 'time', {'GP_S0_V1': ('loguniform', [1e-14, 1e-8]),
                                          'GP_Q_V1': ('loguniform', [0.2, 5.]),
                                          'GP_omega0_V1': ('loguniform', [10., 1000.])}),
    'CeleriteQPKernel': ('qp', 'time', {'GP_B_V1': ('loguniform', [1e-9, 1e-6]), 'GP_L_V1': ('loguniform', [0.01, 1.]),
                                        'GP_Prot_V1': ('loguniform', [0.05, 0.5]),
                                        'GP_C_V1': ('loguniform', [0.01, 10.])}),
    'CeleriteDoubleSHOKernel': (None, 'time', {
        'GP_sigma_V1': ('loguniform', [1e-5, 1e-3]), 'GP_Q0_V1': ('loguniform', [0.1, 5.]),
        'GP_period_V1': ('loguniform', [0.05, 1.]), 'GP_f_V1': ('uniform', [0.1, 1.]),
        'GP_dQ_V1': ('loguniform', [0.1, 5.])}),
    'CeleriteMaternSHOKernel': ('matern', 'time', {
        'GP_sigma_V1': ('loguniform', [1e-5, 1e-3]), 'GP_rho_V1': ('loguniform', [1e-3, 1.]),
        'GP_S0_V1': ('loguniform', [1e-14, 1e-8]), 'GP_Q_V1': ('loguniform', [0.6, 5.]),
        'GP_omega0_V1': ('loguniform', [10., 1000.])}),
    'SEKernel': (None, ['time', 'dy'], {'GP_sigma_V1': ('loguniform', [10., 1000.]),
                                        'GP_alpha0_V1': ('loguniform', [1., 1e3]),
                                        'GP_alpha1_V1': ('loguniform', [0.01, 1.])}),
    'M32Kernel': (None, 'time', {'GP_sigma_V1': ('loguniform', [10., 1000.]),
                                 'GP_malpha0_V1': ('loguniform', [1., 1e3])}),
    'ExpSineSquaredSEKernel': (None, 'time', {
        'GP_sigma_V1': ('loguniform', [10., 1000.]), 'GP_alpha_V1': ('loguniform', [1., 1e3]),
        'GP_Gamma_V1': ('loguniform', [1.5, 20.]), 'GP_Prot_V1': ('loguniform', [0.05, 0.5])}),
}


@pytest.mark.reference
@pytest.mark.parametrize('kernel', list(GP_KERNEL_PRIORS))
def test_gp_kernels_against_juliet(tmp_path, kernel):
    """GP log-likelihood and prediction of every juliet kernel at juliet's residuals.

    juliet's george kernels use the approximate HODLR solver; they are compared
    with the exact solution for george's kernel matrix. The Matern kernels
    differ by celerite's eps = 0.01 approximation (the JAX kernel is exact).
    """
    _, gpin, gpri = GP_KERNEL_PRIORS[kernel]
    t1 = T0 + np.linspace(-0.12, 0.12, 300)
    bb = _load({'V1': _lc(t1, 1)}, dict(_transit_priors(['V1']), **gpri), tmp_path, gp=gpin,
              linear=['time'])
    # no suggested priors added to the GP priors (the prior names choose the kernel)
    assert sorted(k for k in bb.priors if k.startswith('GP_')) == sorted(gpri)
    jm, jl = bb.model(), _juliet_model(bb)
    assert jm.config['V1']['gp'] == kernel
    george = kernel in ('SEKernel', 'M32Kernel', 'ExpSineSquaredSEKernel')
    matern = 'Matern' in kernel and 'M32' not in kernel
    nm = jl.dictionary['V1']['noise_model']
    ps = jm.prior_set
    nvalid = 0
    for x in ps.sample(np.random.default_rng(3), 20):
        pv = {k: float(v) for k, v in ps.as_dict(x).items()}
        jl.generate(dict(pv))
        if not jl.modelOK:
            continue
        nvalid += 1
        mj = np.asarray(jl.model['V1']['deterministic'])
        vj = np.asarray(jl.model['V1']['deterministic_variances'])
        r = np.asarray(jl.data['V1']) - mj
        jl.residuals = r
        _, pred_j, _ = jl.get_GP_plus_deterministic_model(dict(pv), instrument='V1')
        ll_j = jl.get_log_likelihood(dict(pv))
        if george:
            K = nm.GP.get_matrix(nm.X)
            _, ldet = np.linalg.slogdet(K + np.diag(vj))
            ll_j = -0.5 * (r @ np.linalg.solve(K + np.diag(vj), r) + ldet + r.size * np.log(2 * np.pi))
            pred_j = K @ np.linalg.solve(K + np.diag(vj), r)
        pvj = jm.params(jnp.asarray(x))
        g = jm._gp(pvj, 'V1', jm.data['V1'], jnp.asarray(vj))
        ll_x = float(g.log_probability(jnp.asarray(r)))
        a = g.solver.solve_triangular(g.solver.solve_triangular(jnp.asarray(r)), transpose=True)
        pred_x = r - vj * np.asarray(a)
        assert abs(ll_x - ll_j) <= (1e-4 if matern else 1e-10) * abs(ll_j) + 1e-6, (ll_j, ll_x)
        # celerite's eps = 0.01 Matern: up to 1.0e-5 std(r) at small jitters (sigma_w prior 0.1-1e4)
        assert np.max(np.abs(pred_x - pred_j)) <= (2e-5 if matern else 1e-9) * np.std(r)
        # the model's own GP prediction and likelihood (JAX deterministic model)
        c = jm.evaluate(x, 'V1')
        assert np.max(np.abs(c['model'] - mj)) < 1e-7
        assert np.isfinite(float(jm.log_likelihood(x)))
    assert nvalid >= 10


def _celerite_ll(terms, t, r, var):
    import celerite
    gp = celerite.GP(terms, mean=0.)
    gp.compute(t, yerr=np.sqrt(var))
    return gp.log_likelihood(r)


@pytest.mark.reference
def test_sho_rho_and_two_sho_kernels():
    """SHO with rho = 2 pi / omega0 and two independent SHOs against celerite."""
    from celerite import terms
    from tinygp import GaussianProcess
    from osiris.models import gp as G
    rng = np.random.default_rng(2)
    t = np.sort(rng.uniform(0., 0.3, 300))
    r, var = rng.normal(0, 4e-4, t.size), rng.uniform(1e-8, 4e-8, t.size)

    def ll(name, p):
        return float(GaussianProcess(G.build_kernel(name, p), jnp.asarray(t), diag=jnp.asarray(var))
                     .log_probability(jnp.asarray(r)))

    for S0, Q, rho in [(2e-10, 1 / np.sqrt(2), 0.01), (5e-9, 3., 0.07), (1e-9, 0.3, 0.02)]:
        w0 = 2 * np.pi / rho
        ref = _celerite_ll(terms.SHOTerm(np.log(S0), np.log(Q), np.log(w0)), t, r, var)
        a = ll('CeleriteSHORhoKernel', dict(S0=S0, Q=Q, rho=rho))
        assert abs(a - ref) < 1e-9 * abs(ref)
        assert a == ll('CeleriteSHOKernel', dict(S0=S0, Q=Q, omega0=w0))
    p = dict(S01=2e-10, Q1=1 / np.sqrt(2), rho1=0.01, S02=5e-9, Q2=2., rho2=0.08)
    ref = _celerite_ll(terms.SHOTerm(np.log(p['S01']), np.log(p['Q1']), np.log(2 * np.pi / p['rho1']))
                       + terms.SHOTerm(np.log(p['S02']), np.log(p['Q2']), np.log(2 * np.pi / p['rho2'])),
                       t, r, var)
    assert abs(ll('CeleriteTwoSHOKernel', p) - ref) < 1e-9 * abs(ref)
    # the terms are interchangeable: swapped, the same kernel
    q = dict(S01=p['S02'], Q1=p['Q2'], rho1=p['rho2'], S02=p['S01'], Q2=p['Q1'], rho2=p['rho1'])
    assert abs(ll('CeleriteTwoSHOKernel', q) - ref) < 1e-9 * abs(ref)
    # relabelling: swap where rho1 > rho2; nothing when the terms are not interchangeable
    names = {v: f'GP_{v}_V1' for v in p}
    free = [names[v] for v in ('S01', 'rho1', 'S02', 'rho2')]
    x = np.array([[1., 0.01, 2., 0.05], [1., 0.05, 2., 0.01]])
    fixed = {names['Q1']: 0.7, names['Q2']: 0.7}
    assert np.array_equal(G.relabel('CeleriteTwoSHOKernel', names, free, fixed, x),
                          [[1., 0.01, 2., 0.05], [2., 0.01, 1., 0.05]])
    assert np.array_equal(G.relabel('CeleriteTwoSHOKernel', names, free, {names['Q1']: 0.7, names['Q2']: 3.}, x), x)
    assert np.array_equal(G.relabel('CeleriteSHOKernel', names, free, fixed, x), x)


@pytest.mark.parametrize('Q0, dQ', [(0.1, 0.1), (1., 5.), (10., 10.)])
def test_double_sho_periods(Q0, dQ):
    """celerite2's RotationTerm: damped oscillations at exactly the period and half of it,
    with variances in the ratio 1 : f."""
    from osiris.models import gp as G
    sigma, P, f = 2., 3.45, 0.5
    tau = np.linspace(0., 10., 400)
    k = G.build_kernel('CeleriteDoubleSHOKernel', dict(sigma=sigma, Q0=Q0, period=P, f=f, dQ=dQ))
    got = np.asarray(k(jnp.zeros(1), jnp.asarray(tau)))[0]
    ref = 0.
    for var, Q, per in [(sigma ** 2 / (1. + f), 0.5 + Q0 + dQ, P), (f * sigma ** 2 / (1. + f), 0.5 + Q0, P / 2.)]:
        eta = np.sqrt(4. * Q ** 2 - 1.)          # oscillation at w = eta w0 / (2 Q), damping w / eta
        w = 2. * np.pi / per
        ref = ref + var * np.exp(-w * tau / eta) * (np.cos(w * tau) + np.sin(w * tau) / eta)
    assert np.allclose(got, ref, rtol=0., atol=1e-10)


def test_george_kernels_amplitude_and_gamma():
    """Variance sigma^2 for any number of regressors, and a linear Gamma (juliet >= 2.2.11)."""
    from osiris.models import gp as G
    x = jnp.zeros((1, 3))
    for name, v in [('SEKernel', 'alpha'), ('M32Kernel', 'malpha')]:
        k = G.build_kernel(name, dict(sigma=5., **{f'{v}{i}': 1. for i in range(3)}), sigma_factor=1.)
        assert abs(float(k(x, x)[0, 0]) - 25.) < 1e-12
    k = G.build_kernel('ExpSineSquaredSEKernel', dict(sigma=5., alpha=1e-12, Gamma=0.7, Prot=2.), sigma_factor=1.)
    assert abs(float(k(jnp.zeros(1), jnp.ones(1))[0, 0]) - 25. * np.exp(-0.7)) < 1e-9


def test_quantiles_and_bins_use_every_point():
    """The median is numpy's, its bounds are symmetric, and bins leave no point out."""
    from osiris.utils import bin_data, get_quantiles, quantile_band
    for n in (20, 21, 1000):
        x = np.random.default_rng(n).permutation(np.arange(n, dtype=float))
        med, up, down = get_quantiles(x)
        assert med == np.median(x) and up - med == med - down
        assert np.array_equal(np.ravel(quantile_band(x[:, None])), [med, up, down])
    x = np.arange(10.)
    xb, yb, eb = bin_data(x, x ** 2, 4, yerr=np.ones(10), method='mean')
    assert np.allclose(xb, [1.5, 5.5, 8.5]) and np.allclose(yb, [3.5, 31.5, 72.5])
    assert np.allclose(eb, [0.5, 0.5, 1. / np.sqrt(2.)])


TWO_SHO = {'GP_S01_V1': ('loguniform', [1e-13, 1e-6]), 'GP_Q1_V1': ('fixed', 1 / np.sqrt(2)),
           'GP_rho1_V1': ('loguniform', [0.002, 0.5]), 'GP_S02_V1': ('loguniform', [1e-13, 1e-6]),
           'GP_Q2_V1': ('fixed', 1 / np.sqrt(2)), 'GP_rho2_V1': ('loguniform', [0.002, 0.5])}


def test_sho_rho_kernels_setup(tmp_path):
    """Kernels chosen by the prior names, and relabelled two-SHO draws."""
    lc = _batman_lc(n=150)
    sho = {'GP_S0_V1': ('loguniform', [1e-13, 1e-6]), 'GP_Q_V1': ('fixed', 1 / np.sqrt(2)),
           'GP_rho_V1': ('loguniform', [0.002, 0.5])}
    bb = _load({'V1': lc}, dict(_sampler_priors(), **sho), tmp_path / 'a', gp='time')
    assert sorted(k for k in bb.priors if k.startswith('GP')) == sorted(sho)   # no GP_sigma added
    assert bb.model().config['V1']['gp'] == 'CeleriteSHORhoKernel'
    # two independent SHOs
    bb = _load({'V1': lc}, dict(_sampler_priors(), **TWO_SHO), tmp_path / 'd', gp='time')
    m = bb.model()
    assert m.config['V1']['gp'] == 'CeleriteTwoSHOKernel'
    xs = m.prior_set.sample(np.random.default_rng(1), 50)
    i1, i2 = m.prior_set.free.index('GP_rho1_V1'), m.prior_set.free.index('GP_rho2_V1')
    assert np.any(xs[:, i1] > xs[:, i2])
    xr = m.relabel(xs)
    assert np.all(xr[:, i1] <= xr[:, i2])
    for a, b in zip(xs[:5], xr[:5]):          # same model, same likelihood
        assert abs(float(m.log_likelihood(a)) - float(m.log_likelihood(b))) < 1e-9 * abs(float(m.log_likelihood(a)))


@pytest.mark.slow
def test_two_sho_fit_recovers_timescales(tmp_path):
    """NUTS on a transit with red noise from two SHOs (periods 0.012 and 0.08 d, identical
    priors): relabelled draws (rho1 < rho2), converged chains, both periods recovered."""
    from tinygp import GaussianProcess
    from osiris.models import gp as G
    lc = _batman_lc(n=500, noise=2e-4)
    truth = dict(S01=None, Q1=1 / np.sqrt(2), rho1=0.012, S02=None, Q2=1 / np.sqrt(2), rho2=0.08)
    for k, amp in (('1', 5e-4), ('2', 5e-4)):        # S0 for an rms of amp: S0 omega0 Q = amp^2
        truth['S0' + k] = amp ** 2 / (2 * np.pi / truth['rho' + k] * truth['Q' + k])
    t = lc['t']
    red = np.asarray(GaussianProcess(G.build_kernel('CeleriteTwoSHOKernel', truth), jnp.asarray(t - t[0]))
                     .sample(jax.random.PRNGKey(7)))
    m = np.median(lc['y'] * (1. + red))       # the white light of the reddened channels, renormalised
    lc = dict(lc, y=lc['y'] * (1. + red) / m, e=lc['e'] / m)
    bb = _load({'V1': lc}, dict(_sampler_priors(), **TWO_SHO), tmp_path, gp='time')
    from osiris.samplers import run_sampler
    res = run_sampler(bb.model(), 'blackjax-nuts',
                      **dict(SHORT, nchains=4, nwarmup=500, nsamples=300, checkpoint_every=None))
    r1, r2 = res.chains('GP_rho1_V1'), res.chains('GP_rho2_V1')
    assert np.all(r1 <= r2)
    d = res.diagnostics()
    assert np.max(d['rhat']) < 1.05 and d.meta['divergences'] < 0.01 * r1.size, (d, d.meta)
    for k, v in ((r1, truth['rho1']), (r2, truth['rho2'])):
        lo, hi = np.percentile(k, [0.5, 99.5])
        assert lo < v < hi, (lo, v, hi)
    assert abs(np.median(res.chains('p_p1')) - 0.1) < 0.01



def _rv_data(seed=5, n=40, K=30., per=3., ecc=0.2, w=60., slope=0.):
    from osiris.models import orbit
    rng = np.random.default_rng(seed)
    t = T0 + np.sort(rng.uniform(-30, 30, n))
    rv = np.asarray(orbit.rv_keplerian(jnp.asarray(t), T0, per, K, ecc, np.radians(w))) + 5. + \
        slope * (t - t.mean())
    err = np.full(n, 3.)
    return t, rv + rng.normal(0, 3., n), err


def _converged_kepler(M, e):
    """Kepler's equation solved to 1e-14 (radvel 1.5.0's NumPy solver stops after one
    iteration: ``nd = np.sum(convd is True)`` is always 0)."""
    M, e = np.asarray(M, float), np.asarray(e, float)
    E = M + np.sign(np.sin(M)) * 0.85 * e
    for _ in range(50):
        E = E - (E - e * np.sin(E) - M) / (1. - e * np.cos(E))
    return E


@pytest.mark.reference
def test_radial_velocities_against_juliet(tmp_path, monkeypatch):
    """Keplerian RVs (radvel's conventions) with a transiting and an RV-only planet and a trend.

    radvel's Kepler solver is replaced by a converged one: with its own, juliet's
    eccentric RVs are off by up to ~4e-5 (e = 0.35) to 3e-3 (e = 0.7) of K.
    """
    import radvel.kepler
    monkeypatch.setattr(radvel.kepler, 'kepler', _converged_kepler)
    t1 = T0 + np.linspace(-0.12, 0.12, 200)
    pri = dict(_transit_priors(['V1']))
    pri.update(ecc_p1=('uniform', [0., 0.5]), omega_p1=('uniform', [0., 360.]),
               K_p1=('uniform', [0., 100.]),
               P_p2=('uniform', [8., 12.]), t0_p2=('uniform', [T0 - 5., T0 + 5.]), K_p2=('uniform', [0., 50.]),
               secosomega_p2=('uniform', [-0.5, 0.5]), sesinomega_p2=('uniform', [-0.5, 0.5]),
               rv_slope=('uniform', [-1., 1.]), rv_quad=('uniform', [-0.01, 0.01]))
    rvs = {'HARPS': _rv_data(), 'ESPR': _rv_data(seed=6, n=25)}
    bb = _load({'V1': _lc(t1, 1)}, pri, tmp_path, rvs=rvs)
    ta = 0.5 * (min(v[0].min() for v in rvs.values()) + max(v[0].max() for v in rvs.values()))
    jm = bb.model(ta=ta)
    assert jm.rv_planets == [1, 2] and jm.rv_trend == 'quad'
    jr = _juliet_model(bb, modeltype='rv', ta=ta)
    ps = jm.prior_set
    nvalid = 0
    for x in ps.sample(np.random.default_rng(7), 40):
        pv = {k: float(v) for k, v in ps.as_dict(x).items()}
        jr.generate(dict(pv))
        pvj = jm.params(jnp.asarray(x))
        ok = bool(jr.modelOK)
        ll_r = sum(float(np.asarray(-0.5 * np.sum(np.log(2 * np.pi * c['variance'])
                                                + (jm.rv_data[n]['rv'] - c['model']) ** 2 / c['variance'])))
                   for n, c in ((n, jm.rv_components(pvj, n)) for n in jm.rv_names))
        assert ok == all(bool(jm.rv_components(pvj, n)['valid']) for n in jm.rv_names)
        if not ok:
            continue
        nvalid += 1
        for n in jm.rv_names:
            c = jm.rv_components(pvj, n)
            assert np.allclose(np.asarray(jr.model[n]['deterministic']), c['model'], rtol=0, atol=1e-8)
            assert np.allclose(np.asarray(jr.model[n]['deterministic_variances']), c['variance'], rtol=1e-12)
        assert np.isclose(ll_r, jr.get_log_likelihood(dict(pv)), rtol=1e-10)
    assert nvalid >= 10



def test_stacked_gps_equal_tinygp():
    """Celerite log-likelihoods of several datasets in one loop (as on a GPU): tinygp's values
    and gradients, for every celerite kernel, datasets of different lengths, one point, repeated
    and widely spaced regressors, and padded points of batched fits."""
    from tinygp import GaussianProcess
    from osiris.models import gp as G
    P = dict(sigma=0.8, timescale=2., rho=0.7, S0=0.3, Q=1.4, omega0=5., B=0.6, L=3., Prot=1.3, C=0.4, Q0=0.8,
             period=1.7, f=0.5, dQ=0.6, S01=0.2, Q1=0.9, rho1=0.5, S02=0.4, Q2=2., rho2=1.9)
    rng = np.random.default_rng(1)
    X = [jnp.asarray(np.sort(rng.uniform(0., 10., n))) for n in (1, 16, 37, 90)]
    X += [jnp.asarray(np.repeat(np.arange(12.), 3)), jnp.asarray(np.concatenate([X[2], X[2] + 1e4]))]
    r = [jnp.asarray(rng.normal(size=x.size)) for x in X]
    v = [jnp.asarray(rng.uniform(0.01, 0.5, x.size)).at[x.size // 2 + 1:].set(1e20 if i == 3 else 0.1)
         for i, x in enumerate(X)]
    assert len(G.QUASISEP) == 9
    for name in G.QUASISEP:
        ps = [{k: P[k] * (1. + 0.1 * i) for k in G.KERNELS[name]} for i in range(len(X))]

        def one_by_one(ps, r, v, X=X):
            return jnp.stack([GaussianProcess(G.build_kernel(name, p), x, diag=vi).log_probability(ri)
                              for p, x, ri, vi in zip(ps, X, r, v)])

        def stacked(ps, r, v, X=X):
            return G.stacked_log_likelihoods(name, ps, X, r, v)

        a, b = np.asarray(one_by_one(ps, r, v)), np.asarray(jax.jit(stacked)(ps, r, v))
        assert np.all(np.isfinite(a)) and np.allclose(b, a, rtol=1e-11, atol=1e-10), name
        some = [[q[i] for i in (0, 2, 4)] for q in (ps, r, v, X)]         # (gradients are slow to compile)
        ga, gb = (jax.tree.leaves(jax.jit(jax.grad(lambda *q: f(*q).sum(), argnums=(0, 1, 2)))(*some))
                  for f in (one_by_one, stacked))
        for x, y in zip(ga, gb):
            assert np.all(np.isfinite(x)) and np.allclose(y, x, rtol=1e-8, atol=1e-8 * np.max(np.abs(x)) + 1e-12), name


def test_stacked_gp_groups():
    from osiris.models.gp import stack_groups
    sizes = [100, 20000, 900, 3000, 110, 100]
    groups = stack_groups(sizes)
    assert groups == [[1, 3], [2], [4, 0, 5]]
    assert all(max(sizes[i] for i in g) <= 8 * min(sizes[i] for i in g) for g in groups)
    assert stack_groups([]) == []


def test_stacked_gps_in_the_model(tmp_path, monkeypatch):
    """The model's log-likelihood and gradient with the GPs in one loop: light curves with
    shared and own kernel parameters, another celerite kernel, a dense one and none, and an RV
    instrument."""
    from osiris.models import gp as G
    assert G.STACK is None and G.use_stacked() == (jax.default_backend() != 'cpu')
    names = ['V1', 'V2', 'V3', 'V4', 'V5', 'V6']
    lcs = {n: _lc(T0 + np.linspace(-0.12, 0.12, 60 + 37 * i), i) for i, n in enumerate(names)}
    pri = dict(_transit_priors(names),
               GP_sigma_V1_V2=('loguniform', [1e-5, 1e-3]), GP_rho_V1_V2=('loguniform', [1e-3, 1.]),
               GP_sigma_V3=('loguniform', [1e-5, 1e-3]), GP_rho_V3=('loguniform', [1e-3, 1.]),
               GP_sigma_V4=('loguniform', [1e-9, 1e-5]), GP_timescale_V4=('loguniform', [1., 1000.]),
               GP_sigma_V5=('loguniform', [10., 1000.]), GP_malpha0_V5=('loguniform', [1., 1e3]))
    m = _load(lcs, pri, tmp_path, gp={n: 'time' for n in names[:5]}).model()
    _check_stacked(m, monkeypatch, stacked=4)
    rvd = _rv_systematics_data()
    pri = dict(_rv_systematics_priors(), **RV_GP_PRIORS['CeleriteMaternKernel'][1])
    _check_stacked(_rv_load(rvd, pri, tmp_path, gp='time').model(), monkeypatch, stacked=1)


def _check_stacked(m, monkeypatch, stacked):
    from osiris.models import gp as G
    z = jnp.asarray([m.prior_set.unconstrain(x) for x in m.prior_set.sample(np.random.default_rng(2), 12)])
    out, calls, real = [], [], G.stacked_log_likelihoods
    monkeypatch.setattr(G, 'stacked_log_likelihoods', lambda *a, **k: calls.append(len(a[2])) or real(*a, **k))
    for s in (False, True):
        monkeypatch.setattr(G, 'STACK', s)
        out.append([np.asarray(q) for q in jax.jit(jax.vmap(jax.value_and_grad(lambda q: m._log_density(q))))(z)])
        assert sum(calls) == (stacked if s else 0)
    (la, ga), (lb, gb) = out
    ok = np.isfinite(la)
    assert ok.sum() >= 5 and np.array_equal(ok, np.isfinite(lb))
    assert np.allclose(lb[ok], la[ok], rtol=1e-10)
    assert np.allclose(gb[ok], ga[ok], rtol=1e-6, atol=1e-6 * np.max(np.abs(ga[ok])))


# RV GP priors of every juliet kernel (amplitudes in m/s, timescales in days; the george
# kernels' sigma in m/s: juliet's sigma_factor is 1 for RVs)
RV_GP_PRIORS = {
    'CeleriteExpKernel': ('time', {'GP_sigma_HARPS': ('loguniform', [1., 100.]),
                                   'GP_timescale_HARPS': ('loguniform', [0.02, 1.])}),
    'CeleriteMaternKernel': ('time', {'GP_sigma_HARPS': ('loguniform', [0.5, 20.]),
                                      'GP_rho_HARPS': ('loguniform', [0.5, 30.])}),
    'CeleriteMaternExpKernel': ('time', {'GP_sigma_HARPS': ('loguniform', [1., 100.]),
                                         'GP_timescale_HARPS': ('loguniform', [0.02, 1.]),
                                         'GP_rho_HARPS': ('loguniform', [0.5, 30.])}),
    'CeleriteSHOKernel': ('time', {'GP_S0_HARPS': ('loguniform', [0.1, 100.]),
                                   'GP_Q_HARPS': ('loguniform', [0.2, 5.]),
                                   'GP_omega0_HARPS': ('loguniform', [0.2, 5.])}),
    'CeleriteQPKernel': ('time', {'GP_B_HARPS': ('loguniform', [1., 100.]), 'GP_L_HARPS': ('loguniform', [2., 50.]),
                                  'GP_Prot_HARPS': ('loguniform', [5., 30.]),
                                  'GP_C_HARPS': ('loguniform', [0.01, 10.])}),
    'CeleriteDoubleSHOKernel': ('time', {'GP_sigma_HARPS': ('loguniform', [0.5, 20.]),
                                         'GP_Q0_HARPS': ('loguniform', [0.1, 5.]),
                                         'GP_period_HARPS': ('loguniform', [5., 30.]),
                                         'GP_f_HARPS': ('uniform', [0.1, 1.]),
                                         'GP_dQ_HARPS': ('loguniform', [0.1, 5.])}),
    'CeleriteMaternSHOKernel': ('time', {'GP_sigma_HARPS': ('loguniform', [0.5, 20.]),
                                         'GP_rho_HARPS': ('loguniform', [0.5, 30.]),
                                         'GP_S0_HARPS': ('loguniform', [0.1, 100.]),
                                         'GP_Q_HARPS': ('loguniform', [0.6, 5.]),
                                         'GP_omega0_HARPS': ('loguniform', [0.2, 5.])}),
    'SEKernel': ('time+fwhm', {'GP_sigma_HARPS': ('loguniform', [0.5, 20.]),
                               'GP_alpha0_HARPS': ('loguniform', [1e-3, 1.]),
                               'GP_alpha1_HARPS': ('loguniform', [0.01, 1.])}),
    'M32Kernel': ('time', {'GP_sigma_HARPS': ('loguniform', [0.5, 20.]),
                           'GP_malpha0_HARPS': ('loguniform', [1e-3, 1.])}),
    'ExpSineSquaredSEKernel': ('time', {'GP_sigma_HARPS': ('loguniform', [0.5, 20.]),
                                        'GP_alpha_HARPS': ('loguniform', [1e-4, 0.1]),
                                        'GP_Gamma_HARPS': ('loguniform', [1.5, 20.]),
                                        'GP_Prot_HARPS': ('loguniform', [5., 30.])}),
}


def _rv_systematics_data(seed=11):
    """Two RV instruments with activity (a sine), linear trends in two regressors (HARPS)
    and one (ESPR), and a second GP input (fwhm) for HARPS."""
    rng = np.random.default_rng(seed)
    out = {}
    for n, s0, nrow, ncol in (('HARPS', 5, 45, 2), ('ESPR', 6, 30, 1)):
        t, rv, err = _rv_data(seed=s0, n=nrow)
        X = rng.normal(0, 1, (nrow, ncol))
        rv = rv + 8. * np.sin(2 * np.pi * (t - T0) / 13.) + X @ np.array([2., -1.][:ncol])
        out[n] = dict(t=t, rv=rv, err=err, X=X, fwhm=rng.normal(0, 1, nrow))
    return out


def _rv_systematics_priors():
    return {'P_p1': ('normal', [3., 0.001]), 't0_p1': ('normal', [T0, 0.01]), 'K_p1': ('uniform', [20., 40.]),
            'ecc_p1': ('uniform', [0., 0.4]), 'omega_p1': ('uniform', [0., 360.]),
            'mu_HARPS': ('uniform', [-10., 20.]), 'mu_ESPR': ('uniform', [-10., 20.]),
            'sigma_w_HARPS': ('loguniform', [0.1, 10.]), 'sigma_w_ESPR': ('loguniform', [0.1, 10.]),
            'theta0_HARPS_ESPR': ('uniform', [-5., 5.]), 'theta1_HARPS': ('uniform', [-5., 5.])}


def _rv_load(rvd, priors, tmp_path, gp=None, gp_instruments=('HARPS',), **kw):
    G = {}
    for n in gp_instruments:
        if gp == 'time':
            G[n] = rvd[n]['t']
        elif gp == 'time+fwhm':
            G[n] = np.column_stack([rvd[n]['t'] - T0, rvd[n]['fwhm']])
    ds = osiris.load(priors=priors, **kw, t_rv={n: v['t'] for n, v in rvd.items()},
                     y_rv={n: v['rv'] for n, v in rvd.items()}, yerr_rv={n: v['err'] for n, v in rvd.items()},
                     linear_regressors_rv={n: v['X'] for n, v in rvd.items()}, GP_regressors_rv=G or None)
    ds.ref_folder = str(tmp_path)
    return ds


def _exact_matern_covariance(kernel, p, t):
    """Exact covariance of juliet's Matern kernels (celerite approximates the Matern-3/2 with
    eps = 0.01; its SHO term is exact)."""
    from celerite import terms
    tau = np.abs(t[:, None] - t[None, :])

    def matern(sigma, rho):
        d = np.sqrt(3.) * tau / rho
        return sigma ** 2 * (1. + d) * np.exp(-d)

    if kernel == 'CeleriteMaternKernel':
        return matern(p['sigma'], p['rho'])
    if kernel == 'CeleriteMaternExpKernel':
        return p['sigma'] * np.exp(-p['timescale'] * tau) * matern(1., p['rho'])
    sho = terms.SHOTerm(np.log(p['S0']), np.log(p['Q']), np.log(p['omega0']))
    return matern(p['sigma'], p['rho']) + sho.get_value(tau)


@pytest.mark.reference
@pytest.mark.parametrize('kernel', list(RV_GP_PRIORS))
def test_rv_linear_and_gp_kernels_against_juliet(tmp_path, monkeypatch, kernel):
    """RV linear models (a coefficient shared by two instruments) and a GP on one RV
    instrument, every juliet kernel: deterministic models, variances, GP log-likelihoods and
    predictions against juliet at prior draws. As for light curves, the george kernels are
    compared with the exact solution of george's kernel matrix. The Matern kernels are
    compared with the exact Matern-3/2 (dense); juliet's celerite approximates it (eps =
    0.01), which over RV time spans of many points costs up to a few 1e-3 of lnL."""
    import radvel.kepler
    monkeypatch.setattr(radvel.kepler, 'kepler', _converged_kepler)
    gpin, gpri = RV_GP_PRIORS[kernel]
    ds = _rv_load(_rv_systematics_data(), dict(_rv_systematics_priors(), **gpri), tmp_path, gp=gpin)
    jm = ds.model()
    cfg = jm.rv_inst_config['HARPS']
    assert cfg['gp'] == kernel and cfg['theta'] == ['theta0_HARPS_ESPR', 'theta1_HARPS']
    assert jm.rv_inst_config['ESPR']['gp'] is None and jm.rv_inst_config['ESPR']['theta'] == ['theta0_HARPS_ESPR']
    jr = _juliet_model(ds, modeltype='rv', ta=jm.ta)
    george = kernel in ('SEKernel', 'M32Kernel', 'ExpSineSquaredSEKernel')
    matern = 'Matern' in kernel and 'M32' not in kernel
    nm = jr.dictionary['HARPS']['noise_model']
    ps = jm.prior_set
    nvalid, worst = 0, [0., 0.]
    for x in ps.sample(np.random.default_rng(3), 30):
        pv = {k: float(v) for k, v in ps.as_dict(x).items()}
        jr.generate(dict(pv))
        pvj = jm.params(jnp.asarray(x))
        ok = bool(jr.modelOK)
        assert np.isfinite(float(jm.log_likelihood(x))) == ok
        if not ok:
            continue
        nvalid += 1
        ll_j = 0.
        for n in jm.rv_names:
            c = jm.rv_components(pvj, n)
            mj = np.asarray(jr.model[n]['deterministic'])
            vj = np.asarray(jr.model[n]['deterministic_variances'])
            assert np.max(np.abs(mj - np.asarray(c['model']))) < 1e-8
            assert np.allclose(vj, c['variance'], rtol=1e-12, atol=0)
            r = np.asarray(jr.data[n]) - mj
            if n == 'ESPR':
                ll_j += -0.5 * np.sum(np.log(2 * np.pi * vj) + r ** 2 / vj)
                continue
            jr.residuals = r
            _, pred_j, _ = jr.get_GP_plus_deterministic_model(dict(pv), instrument=n)
            nm.set_parameter_vector(dict(pv))
            K = None
            if george:
                K = nm.GP.get_matrix(nm.X)
            elif matern:
                K = _exact_matern_covariance(kernel, {v: pv[k] for v, k in cfg['gp_params'].items()},
                                             np.asarray(jm.rv_data[n]['t']))
            ll_c = nm.GP.log_likelihood(r)               # juliet's (celerite or george HODLR)
            if K is not None:
                _, ldet = np.linalg.slogdet(K + np.diag(vj))
                llg = -0.5 * (r @ np.linalg.solve(K + np.diag(vj), r) + ldet + r.size * np.log(2 * np.pi))
                pred_c, pred_j = pred_j, K @ np.linalg.solve(K + np.diag(vj), r)
            else:
                llg = ll_c
            ll_j += llg
            g = jm._gp(pvj, n, jm.rv_data[n], jnp.asarray(vj))
            llx = float(g.log_probability(jnp.asarray(r)))
            assert abs(llx - llg) <= 1e-10 * abs(llg) + 1e-6, (llg, llx)
            pred_x = np.asarray(jm.gp_prediction(pvj, n))
            assert np.max(np.abs(pred_x - pred_j)) <= 1e-8 * np.std(r), np.max(np.abs(pred_x - pred_j)) / np.std(r)
            if matern:                                   # juliet itself: celerite's eps
                worst[0] = max(worst[0], abs(llx - ll_c) / abs(ll_c))
                worst[1] = max(worst[1], np.max(np.abs(pred_x - pred_c)) / np.std(r))
        ll_x = float(jm.log_likelihood(x))
        assert abs(ll_x - ll_j) <= 1e-10 * abs(ll_j) + 1e-6, (ll_j, ll_x)
    assert nvalid >= 10
    print(kernel, 'juliet (celerite eps) relative lnL, prediction / std(r):', worst)
    assert worst[0] < 5e-3 and worst[1] < 0.05, worst


def _same_loglike_as_separate(shared, separate, names, ndraw=10, seed=4):
    """``shared`` (one parameter for several instruments) and ``separate`` (one per
    instrument) give the same log-likelihood when the separate ones are equal.
    ``names``: ``{separate name: shared name}``."""
    ps = shared.prior_set
    for x in ps.sample(np.random.default_rng(seed), ndraw):
        pv = ps.as_dict(x)
        xs = np.array([float(pv[names.get(k, k)]) for k in separate.prior_set.free])
        a, b = float(shared.log_likelihood(x)), float(separate.log_likelihood(xs))
        assert np.isfinite(a) and abs(a - b) <= 1e-12 * abs(a), (a, b)


def test_shared_gp_hyperparameters(tmp_path):
    """One GP kernel on several instruments, its hyperparameters shared by naming the
    instruments (juliet: GP_rho_S1_S2) or a group (GP_rho_S): one parameter, and the
    likelihood of separate GPs with equal values; light curves and RVs; an amplitude per
    instrument with a shared timescale."""
    t1 = T0 + np.linspace(-0.12, 0.12, 200)
    lcs = {'S1': _lc(t1, 21), 'S2': _lc(t1 + 3., 22)}
    base = _transit_priors(['S1', 'S2'])
    sig, rho = ('loguniform', [1e-5, 1e-3]), ('loguniform', [1e-3, 1.])
    sep = _load(lcs, dict(base, GP_sigma_S1=sig, GP_sigma_S2=sig, GP_rho_S1=rho, GP_rho_S2=rho),
                tmp_path, gp='time').model()
    names = {'GP_sigma_S1': 'GP_sigma_S1_S2', 'GP_sigma_S2': 'GP_sigma_S1_S2',
             'GP_rho_S1': 'GP_rho_S1_S2', 'GP_rho_S2': 'GP_rho_S1_S2'}
    shared = _load(lcs, dict(base, GP_sigma_S1_S2=sig, GP_rho_S1_S2=rho), tmp_path, gp='time').model()
    gp_free = [k for k in shared.prior_set.free if k.startswith('GP_')]
    assert gp_free == ['GP_sigma_S1_S2', 'GP_rho_S1_S2']
    assert shared.config['S2']['gp_params'] == {'sigma': 'GP_sigma_S1_S2', 'rho': 'GP_rho_S1_S2'}
    _same_loglike_as_separate(shared, sep, names)
    # a group shortens the names: the same model
    grp = _load(lcs, dict(base, GP_sigma_S=sig, GP_rho_S=rho), tmp_path, gp='time', groups={'S': ['S1', 'S2']})
    assert grp.priors.keys() == _load(lcs, dict(base, GP_sigma_S1_S2=sig, GP_rho_S1_S2=rho), tmp_path,
                                      gp='time').priors.keys()
    # shared timescale, an amplitude per instrument
    mixed = _load(lcs, dict(base, GP_sigma_S1=sig, GP_sigma_S2=sig, GP_rho_S1_S2=rho), tmp_path, gp='time').model()
    assert mixed.config['S1']['gp_params'] == {'sigma': 'GP_sigma_S1', 'rho': 'GP_rho_S1_S2'}
    _same_loglike_as_separate(mixed, sep, {k: v for k, v in names.items() if 'rho' in k})
    # radial velocities
    rvd = _rv_systematics_data()
    rbase = {k: v for k, v in _rv_systematics_priors().items() if not k.startswith('theta')}
    rbase['theta0_HARPS_ESPR'] = ('uniform', [-5., 5.])
    rbase['theta1_HARPS'] = ('uniform', [-5., 5.])
    qp = {v: p for v, p in RV_GP_PRIORS['CeleriteQPKernel'][1].items()}
    sep_rv = {}
    for n in ('HARPS', 'ESPR'):
        sep_rv.update({k.replace('HARPS', n): p for k, p in qp.items()})
    kw = dict(gp='time', gp_instruments=('HARPS', 'ESPR'))
    sep = _rv_load(rvd, dict(rbase, **sep_rv), tmp_path, **kw).model()
    shared = _rv_load(rvd, dict(rbase, **{k.replace('HARPS', 'HARPS_ESPR'): p for k, p in qp.items()}),
                      tmp_path, **kw).model()
    assert [k for k in shared.prior_set.free if k.startswith('GP_')] == \
        [k.replace('HARPS', 'HARPS_ESPR') for k in qp]
    assert shared.rv_inst_config['ESPR']['gp'] == 'CeleriteQPKernel'
    names = {k.replace('HARPS', n): k.replace('HARPS', 'HARPS_ESPR') for k in qp for n in ('HARPS', 'ESPR')}
    _same_loglike_as_separate(shared, sep, names)
    # a group of RV instruments: offsets and jitters stay per instrument (juliet), the GP is shared
    grp = _rv_load(rvd, dict(rbase, **{k.replace('HARPS', 'R'): p for k, p in qp.items()}), tmp_path,
                   groups={'R': ['HARPS', 'ESPR']}, **kw).model()
    assert grp.prior_set.free == shared.prior_set.free
    x = shared.prior_set.centre()
    assert float(grp.log_likelihood(x)) == float(shared.log_likelihood(x))


@pytest.mark.reference
def test_keplerian_of_the_evaluators(monkeypatch):
    """The RV plots' Keplerians: JAX against radvel (juliet's) with a converged Kepler solver."""
    radvel = pytest.importorskip('radvel')
    import radvel.kepler
    from osiris.evaluate import JaxEvaluator

    class JulietEvaluator:                # jstark's JulietEvaluator.keplerian: radvel (juliet's RV model)
        @staticmethod
        def keplerian(t, P, t0, ecc, w, K):
            P, t0, ecc, w, K = (np.atleast_1d(np.asarray(v, float)) for v in (P, t0, ecc, w, K))
            t = np.asarray(t, float)
            out = np.empty((P.size, t.shape[-1]))
            for i in range(P.size):
                tp = radvel.orbit.timetrans_to_timeperi(t0[i], P[i], ecc[i], w[i])
                ti = t[i] if t.ndim == 2 else t
                out[i] = radvel.kepler.rv_drive(ti, np.array([P[i], tp, ecc[i], w[i], K[i]]))
            return out

    monkeypatch.setattr(radvel.kepler, 'kepler', _converged_kepler)
    rng = np.random.default_rng(3)
    n = 5
    P, t0, e = rng.uniform(2, 10, n), T0 + rng.uniform(-1, 1, n), rng.uniform(0, 0.7, n)
    w, K = rng.uniform(0, 2 * np.pi, n), rng.uniform(5, 50, n)
    t = T0 + np.linspace(-20, 20, 300)
    a = JaxEvaluator.keplerian(t, P, t0, e, w, K)
    b = JulietEvaluator.keplerian(t, P, t0, e, w, K)
    assert a.shape == (n, t.size) and np.max(np.abs(a - b)) < 1e-8
    t2 = t0[:, None] + np.linspace(-0.5, 0.5, 50)[None, :] * P[:, None]     # per-draw times
    assert np.max(np.abs(JaxEvaluator.keplerian(t2, P, t0, e, w, K)
                         - JulietEvaluator.keplerian(t2, P, t0, e, w, K))) < 1e-8



@pytest.mark.reference
@pytest.mark.parametrize('ecc', [0., 0.3])
def test_light_travel_delay_against_juliet(tmp_path, ecc):
    """Eclipses and phase curves at the light-travel delayed times (juliet's correction)."""
    per = 3.
    t1 = T0 + 0.5 * per + np.linspace(-0.15, 0.15, 300)
    pri = {'P_p1': ('fixed', per), 't0_p1': ('normal', [T0, 0.002]), 'p_p1': ('uniform', [0.08, 0.12]),
           'b_p1': ('uniform', [0., 0.8]), 'a_p1': ('uniform', [4., 12.]),
           'ecc_p1': ('fixed', ecc), 'omega_p1': ('uniform', [0., 360.]) if ecc else ('fixed', 90.),
           'fp_p1': ('uniform', [0., 2e-3]), 'C1_p1': ('uniform', [0., 5e-4]), 'D1_p1': ('uniform', [-1e-4, 1e-4]),
           'q1_V1': ('uniform', [0., 1.]), 'q2_V1': ('uniform', [0., 1.])}
    bb = _load({'V1': _lc(t1, 1, depth=0., fp=1e-3, per=per)}, pri, tmp_path, supersample={'V1': (3, 0.002)})
    opts = dict(light_travel_delay=True, stellar_radius=0.9)
    _compare(bb, **opts)
    # the delay: eclipse model at t - dt, with dt (x(t0) - x(t)) / c ~ 2 a R* / c at the eclipse
    from osiris.models import orbit
    a = 8.
    te = orbit.light_travel_times(jnp.asarray(t1), T0, per, a, 1., 0., np.pi / 2, 0.9)
    dt = np.asarray(t1 - te) * 86400.
    assert np.isclose(dt.mean(), 2 * a * 0.9 * orbit.R_SUN / orbit.C_LIGHT, rtol=0.01)



def _draws_results(jm, ndraw=30, seed=3):
    """JaxResults of prior draws that juliet accepts (no sampling)."""
    from osiris.results import JaxResults
    ps = jm.prior_set
    x = np.asarray([q for q in ps.sample(np.random.default_rng(seed), 4 * ndraw)
                    if np.isfinite(float(jm.log_likelihood(q)))][:ndraw])
    return JaxResults('blackjax-nuts', ps.free, x[None], np.zeros((1, len(x))), stats={})


def test_planet_models_at_any_times(tmp_path):
    """Planet models at given times (high-resolution plots) equal those at the data: supersampled
    phase curves with the light-travel delay, eclipses with secosomega and two planets."""
    from osiris.evaluate import JaxEvaluator
    per = 3.
    t1 = T0 + 0.5 * per + np.linspace(-0.15, 0.15, 300)
    pri = {'P_p1': ('fixed', per), 't0_p1': ('normal', [T0, 0.002]), 'p_p1': ('uniform', [0.08, 0.12]),
           'b_p1': ('uniform', [0., 0.8]), 'a_p1': ('uniform', [4., 12.]),
           'secosomega_p1': ('uniform', [-0.3, 0.3]), 'sesinomega_p1': ('uniform', [-0.3, 0.3]),
           'fp_p1': ('uniform', [0., 2e-3]), 'C1_p1': ('uniform', [0., 5e-4]), 'D1_p1': ('uniform', [-1e-4, 1e-4]),
           'q1_V1': ('uniform', [0., 1.]), 'q2_V1': ('uniform', [0., 1.])}
    bb = _load({'V1': _lc(t1, 1, depth=0., fp=1e-3, per=per)}, pri, tmp_path, supersample={'V1': (3, 0.002)})
    jm = bb.model(light_travel_delay=True, stellar_radius=0.9)
    ev = JaxEvaluator(jm, _draws_results(jm))
    at_data = ev.planet_models('V1', nsamples=None)
    perm = np.random.default_rng(0).permutation(t1.size)            # any order
    at_t = ev.planet_models('V1', nsamples=None, t=t1[perm])
    assert np.max(np.abs(at_t['samples'] - at_data['samples'][:, perm])) < 1e-14
    assert ev.fit_type('V1') == 'phasecurve'
    o = ev.orbit('p1')
    assert 0.3 < o['eclipse_phase'] < 0.7 and set(o) >= {'P', 't0', 'p', 'a', 'b', 'ecc', 'w'}
    # posterior-median parameters and a replaced value
    pv = ev.median_params({'fp_p1': 1e-3})
    assert float(pv['fp_p1']) == 1e-3 and float(pv['P_p1']) == per
    with pytest.raises(KeyError):
        ev.median_params({'nope': 1.})



# ----------------------------------------------------------------------
# Checkpoints: interrupted runs continue with the same draws
# ----------------------------------------------------------------------
class _Crash(Exception):
    pass


def _crash_after(monkeypatch, nwrites, exc=_Crash):
    """Make the checkpoint writer raise ``exc`` right after its ``nwrites``-th write."""
    from osiris.samplers.checkpoint import Checkpoint
    real = Checkpoint.save
    count = [0]

    def save(self, payload):
        real(self, payload)
        count[0] += 1
        if count[0] == nwrites:
            raise exc()

    monkeypatch.setattr(Checkpoint, 'save', save)
    return count


CK = dict(nchains=2, nwarmup=60, nsamples=50, progress=False, checkpoint_every=1e-9)


@pytest.mark.slow
@pytest.mark.parametrize('sampler, method, crash', [
    ('blackjax-nuts', 'vectorized', 4), ('blackjax-nuts', 'sequential', 1),
    ('numpyro-nuts', 'vectorized', 5), ('numpyro-nuts', 'sequential', 2)])
def test_nuts_checkpoint_resume_same_draws(tmp_path, monkeypatch, sampler, method, crash):
    from osiris.samplers import run_sampler
    from osiris.samplers.checkpoint import Checkpoint, CHECKPOINT_FILE
    m = _load({'V1': _batman_lc(n=150)}, _sampler_priors(), tmp_path / 'f').model()
    ref = run_sampler(m, sampler, chain_method=method, **dict(CK, checkpoint_every=None))
    folder = str(tmp_path / 'ck')
    os.makedirs(folder)
    with monkeypatch.context() as mp:
        _crash_after(mp, crash)      # 1: start found; 2: warmup done; then every chunk of 5 draws
        with pytest.raises(_Crash):
            run_sampler(m, sampler, checkpoint=folder, chain_method=method, **CK)
    assert os.path.isfile(os.path.join(folder, CHECKPOINT_FILE))
    # other options: refused
    with pytest.raises(RuntimeError, match='other options'):
        run_sampler(m, sampler, checkpoint=folder, chain_method=method, **dict(CK, nsamples=60))
    res = run_sampler(m, sampler, checkpoint=folder, chain_method=method, **dict(CK, progress=True))
    assert np.array_equal(res.samples, ref.samples) and np.array_equal(res.loglike, ref.loglike)
    assert res.start['checkpoint']['resumes'] == 1
    for k in ('diverging', 'num_steps', 'accept', 'logdensity'):
        assert np.array_equal(res.stats[k], ref.stats[k]), k
    Checkpoint(folder, sampler, {}).remove()
    assert not os.listdir(folder)


@pytest.mark.slow
def test_nuts_checkpoint_keyboard_interrupt(tmp_path, monkeypatch):
    """Ctrl-C in the draws: the finished chunks are saved, and the run continues from them."""
    from osiris.samplers import run_sampler
    import osiris.samplers as smp
    import osiris.samplers.nuts as nuts
    m = _load({'V1': _batman_lc(n=150)}, _sampler_priors(), tmp_path / 'f').model()
    ref = run_sampler(m, 'blackjax-nuts', **dict(CK, checkpoint_every=None))
    folder = str(tmp_path / 'ck')
    os.makedirs(folder)
    real, calls = nuts._sample_chunks, [0]

    def sample_chunks(run_chunk, *a, **k):  # Ctrl-C in the fourth chunk of draws
        def chunk(*b):
            calls[0] += 1
            if calls[0] == 4:
                raise KeyboardInterrupt
            return run_chunk(*b)
        return real(chunk, *a, **k)

    with monkeypatch.context() as mp:
        mp.setattr(nuts, '_sample_chunks', sample_chunks)
        with pytest.raises(KeyboardInterrupt):
            run_sampler(m, 'blackjax-nuts', checkpoint=folder, **dict(CK, checkpoint_every=1e9))
    from osiris.samplers.checkpoint import Checkpoint
    saved = Checkpoint(folder, 'blackjax-nuts', smp.check_run('blackjax-nuts', dict(CK))[1]).load()
    assert saved['run']['sampling']['done'] == 15
    res = run_sampler(m, 'blackjax-nuts', checkpoint=folder, **CK)
    assert np.array_equal(res.samples, ref.samples)


@pytest.mark.parametrize('ndim, nlive, ndel, ninner', [(1, 30, 3, 5), (4, 80, 20, 25)])
def test_nss_chains_without_waiting_give_the_points_of_blackjax(ndim, nlive, ndel, ninner):
    """The slice moves of blackjax-nss, whose chains do not wait for each other, give exactly
    the points of blackjax's own nested slice sampler, with the same number of likelihoods and
    fewer batches."""
    import blackjax
    from osiris.samplers.nss import _algorithm
    A = np.random.default_rng(0).normal(size=(ndim, ndim))
    P = jnp.asarray(A @ A.T + 0.1 * np.eye(ndim))

    def logprior(z):
        return -0.5 * jnp.sum(z ** 2)

    def loglike(z):                               # -inf in part of the space, as for invalid models
        return jnp.where(z[0] < -1.5, -jnp.inf, -50. * (z - 0.3) @ P @ (z - 0.3) + jnp.sin(5. * z[0]))

    ref = blackjax.nss(logprior_fn=logprior, loglikelihood_fn=loglike, num_inner_steps=ninner, num_delete=ndel)
    new = _algorithm(logprior, loglike, ninner, ndel)
    z0 = jax.random.normal(jax.random.PRNGKey(1), (nlive, ndim))
    key = jax.random.PRNGKey(2)
    a, b = ref.init(z0, rng_key=key), new.init(z0, rng_key=key)
    step_a, step_b, batches = jax.jit(ref.step), jax.jit(new.step), np.zeros(2)
    for _ in range(25):
        key, k = jax.random.split(key)
        (a, ia), (b, ib) = step_a(k, a), step_b(k, b)
        u, w = ia.update_info, ib.update_info
        assert np.array_equal((u.num_expansions + u.num_shrink + 2).sum(1), w['likelihoods'])
        # waiting: at least the slowest chain of every move
        batches += (u.num_expansions + u.num_shrink + 2).max(0).sum(), w['iterations']
    assert batches[1] < batches[0]
    for x, y in zip(jax.tree.leaves((a.particles, a.integrator)), jax.tree.leaves((b.particles, b.integrator))):
        assert np.allclose(x, y, rtol=1e-10, atol=1e-12, equal_nan=True)


@pytest.mark.slow
def test_nss_checkpoint_resume_same_draws(tmp_path, monkeypatch):
    from osiris.samplers import run_sampler
    m = _load({'V1': _batman_lc(n=150)}, _sampler_priors(), tmp_path / 'f').model()
    o = dict(nlive=60, nsamples=200, progress=False, checkpoint_every=1e-9)
    ref = run_sampler(m, 'blackjax-nss', **dict(o, checkpoint_every=None))
    folder = str(tmp_path / 'ck')
    os.makedirs(folder)
    with monkeypatch.context() as mp:
        _crash_after(mp, 7)
        with pytest.raises(_Crash):
            run_sampler(m, 'blackjax-nss', checkpoint=folder, **o)
    # the dead points alone are kept; checkpoints of earlier versions also hold the diagnostics
    # of every slice move, and still resume
    path = os.path.join(folder, 'checkpoint.pkl')
    with open(path, 'rb') as f:
        rec = pickle.load(f)
    dead = rec['payload']['dead']
    assert len(dead) == rec['payload']['nstep'] and all(d.update_info is None for d in dead)
    rec['payload']['dead'] = [d._replace(update_info=dict(num_shrink=np.ones((6, 20)))) for d in dead]
    with open(path, 'wb') as f:
        pickle.dump(rec, f)
    # max_steps may change; nlive may not
    with pytest.raises(RuntimeError, match='nlive'):
        run_sampler(m, 'blackjax-nss', checkpoint=folder, **dict(o, nlive=70))
    res = run_sampler(m, 'blackjax-nss', checkpoint=folder, **dict(o, max_steps=10 ** 6))
    assert np.array_equal(res.samples, ref.samples) and res.lnZ == ref.lnZ
    assert res.start['steps'] == ref.start['steps'] and res.start['checkpoint']['resumes'] == 1


class _Box:
    """A stand-in prior set for the optimiser: starts at ones and at normal draws."""
    def __init__(self, n):
        self.n = n

    def centre(self):
        return np.ones(self.n)

    def sample(self, rng, k):
        return rng.standard_normal((k, self.n))

    def unconstrain(self, x):
        return np.asarray(x, float)


def _badly_scaled(n=12, offset=1.2e5):
    """Correlated, slightly non-Gaussian log density with widths from 1e-5 to 1, near ``offset``."""
    rng = np.random.default_rng(5)
    sd = np.logspace(-5, 0, n)
    A = rng.standard_normal((n, n))
    C = A @ A.T + n * np.eye(n)
    C /= np.sqrt(np.outer(np.diag(C), np.diag(C)))
    P, mu = jnp.asarray(np.linalg.inv(C)), jnp.asarray(0.3 * rng.standard_normal(n))

    def logd(z):
        u = (z - mu) / sd
        return offset - 0.5 * u @ P @ u - 0.01 * jnp.sum(jnp.log1p(u ** 2))
    return logd, np.asarray(mu), sd


def test_find_start_badly_scaled():
    """The maximum and the Laplace covariance of a badly scaled density with a large constant
    (there SciPy's relative tolerance stops L-BFGS early)."""
    from osiris.samplers.start import find_start
    logd, mu, sd = _badly_scaled()
    z, cov, info = find_start(logd, _Box(mu.size), np.random.default_rng(0), nstart=3)
    assert np.all(np.abs(z - mu) < 1e-3 * sd)
    assert abs(info['logdensity_max'] - 1.2e5) < 1e-5
    assert info['logdensity_max'] >= info['logdensity_end'].max()
    assert info['hessian_positive_definite']
    ref = np.linalg.inv(-np.asarray(jax.hessian(logd)(jnp.asarray(mu))) * np.outer(sd, sd))
    assert np.allclose(cov / np.outer(sd, sd), ref, atol=2e-3)


def test_laplace_covariance_limits():
    """Flat and wrongly curved directions are limited to ``max_sd``; next to a hard edge the
    gradient differences are one-sided."""
    from osiris.samplers.start import laplace_covariance
    cov, pd = laplace_covariance(lambda z: -0.5 * (z[0] / 1e-3) ** 2 + 0. * z[1], np.zeros(2))
    assert np.allclose(cov, np.diag([1e-6, 100.])) and not pd
    cov, pd = laplace_covariance(lambda z: -0.5 * z[0] ** 2 + 2. * z[1] ** 2, np.zeros(2))
    assert np.allclose(cov, np.diag([1., 0.25])) and not pd
    cov, pd = laplace_covariance(lambda z: jnp.where(z[0] > 0., -jnp.inf, -0.5 * jnp.sum(z ** 2)), np.zeros(2))
    assert np.allclose(cov, np.eye(2)) and pd


def test_warning_when_the_start_is_not_a_maximum():
    from osiris.samplers.start import _initial_positions

    class Box(_Box):
        def constrain(self, z):
            return z, 0.
    opts = dict(nchains=2, init='map', nstart=1)
    with pytest.warns(UserWarning, match='not a maximum of the posterior'):
        z0 = _initial_positions(lambda z: -0.5 * z[0] ** 2 + 0. * z[1], Box(2), opts, np.random.default_rng(0))[0]
    assert z0.shape == (2, 2) and np.all(np.isfinite(z0))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        _initial_positions(lambda z: -0.5 * jnp.sum(z ** 2), Box(2), opts, np.random.default_rng(0))


def _correlated_gaussian(n=60):
    """Gaussian log density with known covariance: widths 0.5 to 3, correlated."""
    rng = np.random.default_rng(8)
    Q = np.linalg.qr(rng.standard_normal((n, n)))[0]
    C = (Q * np.linspace(0.5, 3., n) ** 2) @ Q.T
    P = jnp.asarray(np.linalg.inv(C))
    return (lambda z: -0.5 * z @ P @ z), C


@pytest.mark.parametrize('sampler, dense', [('blackjax-nuts', True), ('numpyro-nuts', False)])
def test_nuts_with_more_parameters_than_the_first_window(sampler, dense):
    """60 parameters, more than the 25 draws of the first mass matrix: the known widths and
    correlations are recovered, with short trajectories (a dense matrix without regularisation
    reaches max_tree_depth all along the warmup)."""
    from osiris.samplers import check_run
    from osiris.samplers.nuts import _blackjax_nuts, _numpyro_nuts
    logd, C = _correlated_gaussian()
    n = len(C)
    opts = check_run(sampler, dict(nsamples=2000, progress=False), n)[1]
    assert opts['dense_mass'] is dense
    z0 = np.random.default_rng(1).multivariate_normal(np.zeros(n), C, size=4)
    out = (_blackjax_nuts if sampler == 'blackjax-nuts' else _numpyro_nuts)(
        logd, z0, None, opts, jax.random.PRNGKey(0))
    z = np.asarray(out['z']).reshape(-1, n)
    sd = np.sqrt(np.diag(C))
    assert np.all(np.abs(z.std(axis=0) / sd - 1.) < 0.06)
    assert np.all(np.abs(z.mean(axis=0) / sd) < 0.06)
    assert np.abs(np.cov(z.T) - C).max() / np.outer(sd, sd).max() < 0.08
    assert np.asarray(out['num_steps']).max() <= 63 and not np.any(out['diverging'])


def test_mass_matrix_with_few_draws():
    """After a warmup whose windows have fewer draws than parameters, no direction of
    blackjax's mass matrix is far too narrow (also in ``fit_many``, which uses the same warmup)."""
    from osiris import batch
    from osiris.samplers import check_run, nuts
    assert batch.window_adaptation is nuts.window_adaptation
    logd, C = _correlated_gaussian()
    for dense in (True, False):
        opts = check_run('blackjax-nuts', dict(dense_mass=dense))[1]
        (_, par), _ = nuts.window_adaptation(logd, opts, len(C)).run(
            jax.random.PRNGKey(3), jnp.zeros(len(C)), num_steps=150)
        imm = np.asarray(par['inverse_mass_matrix'])
        assert imm.ndim == (2 if dense else 1)
        assert np.sqrt((np.linalg.eigvalsh(imm) if dense else imm).min()) > 0.3


def test_dense_mass_default_and_choice():
    """None: dense, but diagonal for numpyro-nuts from 25 parameters on; a given value is kept."""
    from osiris.samplers import check_run

    def dense(sampler, n, **o):
        return check_run(sampler, o, n)[1]['dense_mass']
    assert dense('blackjax-nuts', 101) is True and dense('blackjax-nuts', None) is True
    assert dense('numpyro-nuts', 24) is True and dense('numpyro-nuts', 25) is False
    for sampler in ('blackjax-nuts', 'numpyro-nuts'):
        for n in (5, 101):
            assert dense(sampler, n, dense_mass=True) is True and dense(sampler, n, dense_mass=False) is False
