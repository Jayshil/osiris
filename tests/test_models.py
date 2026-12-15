"""The light-curve and RV models against juliet's (batman's, radvel's, celerite's), on
synthetic data; priors, kernels, samplers and checkpoints.

Ported from jstark ``jstark/tests/test_jaxfit.py`` (commit 4b13bd2), keeping the numbers
and tolerances. The inputs of each model come from :class:`_jstark_fit.Fit` (jstark's
``BroadbandFit`` up to its data preparation) until ``osiris.load`` exists (Phase 1);
the tests of the fit front end move with it (Phases 1-5).
"""
import os
import sys
import warnings

import numpy as np
import pytest

import jax
import jax.numpy as jnp

from osiris.models import JaxModel
from osiris.distributions import PriorSet
from osiris.models import planet
from _jstark_fit import Fit as BroadbandFit, LightCurves


def _juliet():
    return pytest.importorskip('juliet')


T0 = 2460000.0
NDRAW = 40

def _lc(t, seed, nch=3, depth=0.01, fp=0., per=3.):
    rng = np.random.default_rng(seed)
    flux = 100. * (1. + rng.normal(0, 3e-4, (t.size, nch)))
    flux *= (1. - depth * (np.abs((t - T0 + 0.5 * per) % per - 0.5 * per) < 0.04))[:, None]
    flux *= (1. + fp * (np.abs((t - T0) % per - 0.5 * per) > 0.04))[:, None]
    err = np.full_like(flux, 0.03)
    regs = {'dy': rng.normal(0, 1, t.size), 'ds': np.cumsum(rng.normal(0, 0.1, t.size))}
    return LightCurves(t, flux, err, wavelength=np.linspace(1, 2, nch), regressors=regs)


_JULIET_OPTIONS = (('pl', 0.), ('pu', 1.), ('ecclim', 1.), ('light_travel_delay', False),
                   ('stellar_radius', None))


def _juliet_model(bb, modeltype='lc', **options):
    _juliet()
    ds = bb.load_juliet()
    jfit = sys.modules['juliet.fit']
    kw = {k: options.get(k, d) for k, d in _JULIET_OPTIONS}
    if 'ta' in options:
        kw['ta'] = options['ta']
    return jfit.model(ds, modeltype=modeltype, log_like_calc=True, **kw)


def _compare(bb, tol_model=1e-7, ndraw=NDRAW, seed=1, **options):
    """Compare JAX and juliet at prior draws; returns the largest model difference.

    Checked per draw: the same draws are rejected; the full model of every
    dataset agrees to ``tol_model`` (relative flux) and the variances to
    rounding; the log-likelihoods differ by no more than the model
    difference explains (prior draws can be far from the data, with
    residuals of hundreds of sigma, so the bound is computed, not fixed).
    """
    jm = JaxModel.from_fit(bb, **options)
    jl = _juliet_model(bb, **options)
    ps = jm.prior_set
    draws = ps.sample(np.random.default_rng(seed), ndraw)
    worst, nvalid = 0., 0
    for x in draws:
        pv = {k: float(v) for k, v in ps.as_dict(x).items()}
        jl.generate(dict(pv))
        ll_j = jl.get_log_likelihood(dict(pv)) if jl.modelOK else -np.inf
        ll_x = float(jm.log_likelihood(x))
        assert np.isfinite(ll_j) == np.isfinite(ll_x), (pv, ll_j, ll_x)
        if not np.isfinite(ll_j):
            continue
        nvalid += 1
        bound = 1e-6 + 1e-12 * abs(ll_j)
        for n in bb.names:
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


def _compare_accurate_batman(bb, tol=3e-7, ndraw=20, seed=2):
    """Planet models against batman with an accurate integration step.

    juliet's batman models fix their integration step once, at juliet's
    initial parameters, so for non-polynomial laws they are only good to a
    few ppm elsewhere; batman with ``max_err=0.01`` is the reference here.
    """
    import batman
    jm = JaxModel.from_fit(bb)
    jl = _juliet_model(bb)
    ps = jm.prior_set
    for x in ps.sample(np.random.default_rng(seed), ndraw):
        jl.generate({k: float(v) for k, v in ps.as_dict(x).items()})
        if not jl.modelOK:
            continue
        for n in bb.names:
            prm = jl.model[n]['params']
            ref = batman.TransitModel(prm, np.asarray(jl.times[n]), max_err=0.01).light_curve(prm)
            assert np.max(np.abs(ref - jm.evaluate(x, n)['planet'])) < tol, n


def _fit(lcs, priors, tmp_path, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return BroadbandFit(lcs, priors=priors, out_folder=str(tmp_path), **kw)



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
    bb = _fit(lcs, _transit_priors(['V1', 'V2']), tmp_path, linear={'V1': ['time', 'dy'], 'V2': ['ds']},
              ramp={'V2': 1})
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
    bb = _fit(lcs, pri, tmp_path, ld_laws={'V1': 'quadratic', 'V2': 'squareroot', 'V3': 'power2'},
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
    bb = _fit(lcs, pri, tmp_path, linear=['time'], supersample={'E2': (5, 0.01)})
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
    bb = _fit(lcs, pri, tmp_path, supersample={'PC': (3, 0.003)})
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
    _compare(_fit(lcs, pri, tmp_path))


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
    bb = _fit(lcs, pri, tmp_path)
    _compare(bb, pl=0.05, pu=0.15)
    # periods must increase with the planet number (juliet rejects such a draw)
    jm = JaxModel.from_fit(bb, pl=0.05, pu=0.15)
    x = jm.prior_set.centre()
    assert np.isfinite(float(jm.log_likelihood(x)))
    x[jm.prior_set.index['P_p2']] = 2.9
    assert float(jm.log_likelihood(x)) == -np.inf
    # juliet sorts the planet numbers: the same with the priors of p2 first
    rev = dict(sorted(pri.items(), key=lambda kv: not kv[0].endswith('p2')))
    assert list(rev)[0].endswith('p2')
    bb2 = _fit(lcs, rev, str(tmp_path) + '_rev')
    assert JaxModel.from_fit(bb2, pl=0.05, pu=0.15).planets == [1, 2]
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
                'off2_N': ('uniform', [-1e-3, 1e-3]), 'sigma_w_G': ('loguniform', [1., 1e3])})
    del pri['p_p1']
    nl = {'N1': {'function': sine_mult, 'regressor': 'time', 'multiplicative': True},
          'N3': {'function': offset_add, 'regressor': ['dy', 'ds']}}
    bb = _fit(lcs, pri, tmp_path, non_linear=nl, ramp={'N1': 2}, linear={'N2': ['dy']},
              groups={'G': ['N2', 'N3']})
    jm = JaxModel.from_fit(bb)
    assert jm.config['N2']['sigma_w'] == 'sigma_w_N2_N3'
    assert jm.config['N1']['planets'][0]['p'] == 'p_p1_N1_N2'
    _compare(bb)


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
    bb = _fit(lcs, pri, tmp_path, ld_laws={'L1': 'linear', 'L2': 'logarithmic', 'L3': 'nonlinear'})
    jm = JaxModel.from_fit(bb)
    assert [jm.config[n]['law'] for n in ('L1', 'L2', 'L3')] == ['linear', 'logarithmic', 'nonlinear']
    _compare(bb, tol_model=1e-5)
    _compare_accurate_batman(bb)


def test_unsupported_features_raise(tmp_path):
    t1 = T0 + np.linspace(-0.12, 0.12, 300)
    lcs = {'V1': _lc(t1, 1)}
    bb = _fit(lcs, dict(_transit_priors(['V1']), dt_p1_V1_1=('normal', [0., 0.01])), tmp_path)
    with pytest.raises(NotImplementedError, match='TTV'):
        JaxModel.from_fit(bb)
    bb = _fit(lcs, _transit_priors(['V1']), tmp_path)
    with pytest.raises(ValueError, match='stellar_radius'):
        JaxModel.from_fit(bb, light_travel_delay=True)


def test_gradient_and_density(tmp_path):
    t1 = T0 + np.linspace(-0.12, 0.12, 300)
    bb = _fit({'V1': _lc(t1, 1)}, _transit_priors(['V1']), tmp_path, linear=['time'])
    jm = JaxModel.from_fit(bb)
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
    return LightCurves(t, flux, np.full_like(flux, 100. * noise), wavelength=np.array([1., 2.]))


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
    bb = _fit({'V1': _batman_lc()}, _sampler_priors(), tmp_path)
    from osiris.samplers import run_sampler
    with pytest.raises(TypeError, match='Unknown option'):
        run_sampler(JaxModel.from_fit(bb), 'blackjax-nuts', nsample=10)
    with pytest.raises(TypeError, match='Unknown option'):
        run_sampler(JaxModel.from_fit(bb), 'blackjax-nss', nchains=2)
    # other starts and the sequential chains
    m = JaxModel.from_fit(bb)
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
    bb = _fit({'V1': _batman_lc()}, pri, tmp_path,
              non_linear={'V1': {'function': np_mult, 'multiplicative': True}})
    from osiris.samplers import run_sampler
    with pytest.raises(TypeError, match='jax.numpy'):
        run_sampler(JaxModel.from_fit(bb), 'blackjax-nuts', **SHORT)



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
    jk, gpin, gpri = GP_KERNEL_PRIORS[kernel]
    t1 = T0 + np.linspace(-0.12, 0.12, 300)
    bb = _fit({'V1': _lc(t1, 1)}, dict(_transit_priors(['V1']), **gpri), tmp_path, gp=gpin,
              linear=['time'], gp_kernel=jk or 'matern')
    # no default priors added to the GP priors of another kernel than gp_kernel
    assert sorted(k for k in bb.priors if k.startswith('GP_')) == sorted(gpri)
    jm, jl = JaxModel.from_fit(bb), _juliet_model(bb)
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



TWO_SHO = {'GP_S01_V1': ('loguniform', [1e-13, 1e-6]), 'GP_Q1_V1': ('fixed', 1 / np.sqrt(2)),
           'GP_rho1_V1': ('loguniform', [0.002, 0.5]), 'GP_S02_V1': ('loguniform', [1e-13, 1e-6]),
           'GP_Q2_V1': ('fixed', 1 / np.sqrt(2)), 'GP_rho2_V1': ('loguniform', [0.002, 0.5])}


def test_sho_rho_kernels_setup(tmp_path):
    """Kernels chosen by the prior names, and relabelled two-SHO draws."""
    lc = _batman_lc(n=150)
    sho = {'GP_S0_V1': ('loguniform', [1e-13, 1e-6]), 'GP_Q_V1': ('fixed', 1 / np.sqrt(2)),
           'GP_rho_V1': ('loguniform', [0.002, 0.5])}
    bb = _fit({'V1': lc}, dict(_sampler_priors(), **sho), tmp_path / 'a', gp='time')
    assert sorted(k for k in bb.priors if k.startswith('GP')) == sorted(sho)   # no GP_sigma added
    assert JaxModel.from_fit(bb).config['V1']['gp'] == 'CeleriteSHORhoKernel'
    # two independent SHOs
    bb = _fit({'V1': lc}, dict(_sampler_priors(), **TWO_SHO), tmp_path / 'd', gp='time')
    m = JaxModel.from_fit(bb)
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
    t = np.asarray(lc.times)
    red = np.asarray(GaussianProcess(G.build_kernel('CeleriteTwoSHOKernel', truth), jnp.asarray(t - t[0]))
                     .sample(jax.random.PRNGKey(7)))
    lc = LightCurves(lc.times, lc.flux * (1. + red)[:, None], lc.err, wavelength=lc.wavelength)
    bb = _fit({'V1': lc}, dict(_sampler_priors(), **TWO_SHO), tmp_path, gp='time')
    from osiris.samplers import run_sampler
    res = run_sampler(JaxModel.from_fit(bb), 'blackjax-nuts',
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
    bb = _fit({'V1': _lc(t1, 1)}, pri, tmp_path, rvs=rvs)
    ta = 0.5 * (min(v[0].min() for v in rvs.values()) + max(v[0].max() for v in rvs.values()))
    jm = JaxModel.from_fit(bb, ta=ta)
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
    bb = _fit({'V1': _lc(t1, 1, depth=0., fp=1e-3, per=per)}, pri, tmp_path, supersample={'V1': (3, 0.002)})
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
    bb = _fit({'V1': _lc(t1, 1, depth=0., fp=1e-3, per=per)}, pri, tmp_path, supersample={'V1': (3, 0.002)})
    jm = JaxModel.from_fit(bb, light_travel_delay=True, stellar_radius=0.9)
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
    m = JaxModel.from_fit(_fit({'V1': _batman_lc(n=150)}, _sampler_priors(), tmp_path / 'f'))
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
    m = JaxModel.from_fit(_fit({'V1': _batman_lc(n=150)}, _sampler_priors(), tmp_path / 'f'))
    ref = run_sampler(m, 'blackjax-nuts', **dict(CK, checkpoint_every=None))
    folder = str(tmp_path / 'ck')
    os.makedirs(folder)
    real, calls = nuts._stage, [0]

    def stage(label, *a, **k):            # Ctrl-C in the fourth chunk of draws
        if label.startswith('sampling'):
            calls[0] += 1
            if calls[0] == 4:
                raise KeyboardInterrupt
        return real(label, *a, **k)

    with monkeypatch.context() as mp:
        mp.setattr(nuts, '_stage', stage)
        with pytest.raises(KeyboardInterrupt):
            run_sampler(m, 'blackjax-nuts', checkpoint=folder, **dict(CK, checkpoint_every=1e9))
    from osiris.samplers.checkpoint import Checkpoint
    saved = Checkpoint(folder, 'blackjax-nuts', smp.check_run('blackjax-nuts', dict(CK))[1]).load()
    assert saved['run']['sampling']['done'] == 15
    res = run_sampler(m, 'blackjax-nuts', checkpoint=folder, **CK)
    assert np.array_equal(res.samples, ref.samples)


@pytest.mark.slow
def test_nss_checkpoint_resume_same_draws(tmp_path, monkeypatch):
    from osiris.samplers import run_sampler
    m = JaxModel.from_fit(_fit({'V1': _batman_lc(n=150)}, _sampler_priors(), tmp_path / 'f'))
    o = dict(nlive=60, nsamples=200, progress=False, checkpoint_every=1e-9)
    ref = run_sampler(m, 'blackjax-nss', **dict(o, checkpoint_every=None))
    folder = str(tmp_path / 'ck')
    os.makedirs(folder)
    with monkeypatch.context() as mp:
        _crash_after(mp, 7)
        with pytest.raises(_Crash):
            run_sampler(m, 'blackjax-nss', checkpoint=folder, **o)
    # max_steps may change; nlive may not
    with pytest.raises(RuntimeError, match='nlive'):
        run_sampler(m, 'blackjax-nss', checkpoint=folder, **dict(o, nlive=70))
    res = run_sampler(m, 'blackjax-nss', checkpoint=folder, **dict(o, max_steps=10 ** 6))
    assert np.array_equal(res.samples, ref.samples) and res.lnZ == ref.lnZ
    assert res.start['steps'] == ref.start['steps'] and res.start['checkpoint']['resumes'] == 1

