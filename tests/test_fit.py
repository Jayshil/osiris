"""The front end: ``osiris.load``, ``dataset.fit``, the results object and its files (Phase 1).

The fits use short chains on synthetic data; slow ones (nested sampling) are marked.
The ports of jstark's front-end tests (``test_jaxfit.py``, commit 4b13bd2) keep
their numbers and tolerances; their inputs are now given to ``osiris.load``
explicitly (no normalisation, no default priors).
"""
import io
import json
import os
import sys
import warnings

import numpy as np
import pytest

import jax.numpy as jnp

import osiris
from osiris import MissingPriorError
from osiris.models.systematics import ExpRamp, ramp_terms
from osiris.results import JaxResults

T0 = 2460000.0
SHORT = dict(nchains=2, nwarmup=200, nsamples=200, progress=False)
TRUTH = dict(p_p1=0.1, b_p1=0.3, a_p1=10.)


def _transit(t, p=0.1, a=10., b=0.3, u=(0.3, 0.2), per=3., t0=T0):
    import batman
    pm = batman.TransitParams()
    pm.t0, pm.per, pm.rp, pm.a, pm.ecc, pm.w = t0, per, p, a, 0., 90.
    pm.inc = np.degrees(np.arccos(b / a))
    pm.u, pm.limb_dark = list(u), 'quadratic'
    return batman.TransitModel(pm, np.asarray(t, float)).light_curve(pm)


def _batman_lc(seed=1, n=250, noise=5e-4, t0=T0):
    """jstark's test light curve: the white light of two channels with ``noise`` each,
    normalised (``(t, y, err)``)."""
    rng = np.random.default_rng(seed)
    t = t0 + np.linspace(-0.12, 0.12, n)
    f = _transit(t, t0=t0)
    y = f + rng.normal(0, noise, (n, 2)).mean(axis=1)
    return t, y, np.full(n, noise / np.sqrt(2.))


def _nuisance(*insts):
    out = {}
    for n in insts:
        out.update({f'mdilution_{n}': ('fixed', 1.), f'mflux_{n}': ('normal', [0., 0.1]),
                    f'sigma_w_{n}': ('loguniform', [0.1, 1e4])})
    return out


def _sampler_priors(inst='V1'):
    return dict({'P_p1': ('fixed', 3.0), 't0_p1': ('normal', [T0, 0.002]), 'p_p1': ('uniform', [0.05, 0.15]),
                 'b_p1': ('uniform', [0., 0.9]), 'a_p1': ('uniform', [5., 15.]), 'ecc_p1': ('fixed', 0.),
                 'omega_p1': ('fixed', 90.), f'q1_{inst}': ('uniform', [0, 1]),
                 f'q2_{inst}': ('uniform', [0, 1])}, **_nuisance(inst))


def _load(tmp_path=None, priors=None, lc=None, **kw):
    t, y, e = _batman_lc() if lc is None else lc
    return osiris.load(priors=_sampler_priors() if priors is None else priors, t_lc={'V1': t},
                       y_lc={'V1': y}, yerr_lc={'V1': e},
                       out_folder=None if tmp_path is None else str(tmp_path), **kw)


def _two_instruments(seed=3):
    """Instrument A: transit with a linear regressor; B: another transit with an exponential
    ramp. Shared radius ratio, separate limb darkening."""
    rng = np.random.default_rng(seed)
    tA = T0 + np.linspace(-0.15, 0.15, 300)
    tB = T0 + 3. + np.linspace(-0.15, 0.15, 250)
    x = rng.normal(0, 1, tA.size)
    yA = _transit(tA, u=(0.33, 0.22)) + 5e-4 * x + rng.normal(0, 3e-4, tA.size)
    yB = _transit(tB, u=(0.28, 0.43)) * (1. + 2e-3 * np.exp(-(tB - tB.min()) / 0.02)) \
        + rng.normal(0, 3e-4, tB.size)
    pri = {'P_p1': ('fixed', 3.), 't0_p1': ('normal', [T0, 0.01]), 'a_p1': ('uniform', [5, 20]),
           'b_p1': ('uniform', [0, 1]), 'p_p1_A_B': ('uniform', [0, 0.3]),
           'q1_A': ('uniform', [0, 1]), 'q2_A': ('uniform', [0, 1]),
           'q1_B': ('uniform', [0, 1]), 'q2_B': ('uniform', [0, 1]),
           'ecc_p1': ('fixed', 0.), 'omega_p1': ('fixed', 90.),
           'theta0_A': ('uniform', [-0.01, 0.01]),
           'rampamp_B': ('uniform', [-0.01, 0.01]), 'ramptau_B': ('loguniform', [1e-3, 0.1])}
    pri.update(_nuisance('A', 'B'))
    data = dict(t_lc={'A': tA, 'B': tB}, y_lc={'A': yA, 'B': yB},
                yerr_lc={'A': np.full(tA.size, 3e-4), 'B': np.full(tB.size, 3e-4)},
                linear_regressors_lc={'A': x})
    truth = dict(p_p1_A_B=0.1, a_p1=10., b_p1=0.3, theta0_A=5e-4, rampamp_B=2e-3, ramptau_B=0.02)
    return pri, data, truth


def _rv_two_planets(seed=5):
    from osiris.models import orbit
    rng = np.random.default_rng(seed)
    truth = dict(P_p1=3.1, t0_p1=T0 + 0.4, K_p1=12., P_p2=11.7, t0_p2=T0 + 2., K_p2=7., mu_H=5., mu_E=-3.)

    def kep(t):
        t = jnp.asarray(t)
        return np.asarray(orbit.rv_keplerian(t, truth['t0_p1'], truth['P_p1'], truth['K_p1'], 0., np.pi / 2)
                          + orbit.rv_keplerian(t, truth['t0_p2'], truth['P_p2'], truth['K_p2'], 0., np.pi / 2))

    t1, t2 = np.sort(T0 + rng.uniform(0, 60, 40)), np.sort(T0 + rng.uniform(0, 60, 30))
    data = dict(t_rv={'H': t1, 'E': t2},
                y_rv={'H': kep(t1) + 5. + rng.normal(0, 1.5, t1.size), 'E': kep(t2) - 3. + rng.normal(0, 1.5, t2.size)},
                yerr_rv={'H': np.full(t1.size, 1.5), 'E': np.full(t2.size, 1.5)})
    pri = {'P_p1': ('normal', [3.1, 0.01]), 't0_p1': ('normal', [T0 + 0.4, 0.05]), 'K_p1': ('uniform', [0, 50]),
           'ecc_p1': ('fixed', 0.), 'omega_p1': ('fixed', 90.),
           'P_p2': ('normal', [11.7, 0.05]), 't0_p2': ('normal', [T0 + 2., 0.2]), 'K_p2': ('uniform', [0, 50]),
           'ecc_p2': ('fixed', 0.), 'omega_p2': ('fixed', 90.),
           'mu_H': ('uniform', [-50, 50]), 'mu_E': ('uniform', [-50, 50]),
           'sigma_w_H': ('loguniform', [0.01, 20]), 'sigma_w_E': ('loguniform', [0.01, 20])}
    return pri, data, truth


def _within(tab, truth, nsigma=4.):
    for k, v in truth.items():
        row = tab[tab['name'] == k][0]
        assert abs(row['median'] - v) < nsigma * max(row['err_plus'], row['err_minus']), (k, v, row)


def _draws_fit(dataset, ndraw=30, seed=3):
    """An ``osiris.fit`` of prior draws that the model accepts (no sampling, no folder)."""
    jm = dataset.model()
    ps = jm.prior_set
    x = np.asarray([q for q in ps.sample(np.random.default_rng(seed), 4 * ndraw)
                    if np.isfinite(float(jm.log_likelihood(q)))][:ndraw])
    res = JaxResults('blackjax-nuts', ps.free, x[None], np.zeros((1, len(x))), stats={})
    fo = osiris.fit.__new__(osiris.fit)
    fo.dataset, fo.model, fo.sampler, fo.out_folder, fo.verbose = dataset, jm, 'blackjax-nuts', None, False
    fo._finish(res, new=False)
    return fo


# ----------------------------------------------------------------------
# Priors: every missing one at once, with suggestions
# ----------------------------------------------------------------------
def test_missing_priors_are_listed_with_suggestions():
    pri, data, _ = _two_instruments()
    bad = {k: v for k, v in pri.items() if k not in ('sigma_w_A', 'theta0_A', 'ramptau_B', 'mflux_B', 'a_p1')}
    with pytest.raises(MissingPriorError) as err:
        osiris.load(priors=bad, **data)
    e = err.value
    assert set(e.missing) == {'sigma_w_A', 'theta0_A', 'ramptau_B', 'mflux_B', 'a_p1'}
    assert e.suggested['sigma_w_A'] == ('loguniform', [0.1, 1e4])
    assert e.suggested['ramptau_B'][0] == 'loguniform' and 'a_p1' not in e.suggested
    for k in e.missing:
        assert k in str(e)
    # the suggestions complete the priors
    osiris.load(priors=dict(bad, a_p1=('uniform', [5., 20.]), **e.suggested), **data)
    # as in juliet, q1 alone with one law for all instruments is the linear law; with laws
    # per instrument, the law's coefficients are needed
    del bad['q2_A']
    with pytest.raises(MissingPriorError) as err:
        osiris.load(priors=bad, ld_laws='A-quadratic,B-quadratic', **data)
    assert 'q2_A' in err.value.missing and err.value.suggested['q2_A'] == ('uniform', [0., 1.])
    # GP variables of a regressor without GP priors; RV offsets and jitters from the data
    t, y, err_ = _batman_lc()
    rv = dict(t_rv={'H': t}, y_rv={'H': np.zeros(t.size)}, yerr_rv={'H': np.ones(t.size)})
    with pytest.raises(MissingPriorError) as err:
        osiris.load(priors=dict(_sampler_priors(), K_p1=('uniform', [0, 10])), t_lc={'V1': t},
                    y_lc={'V1': y}, yerr_lc={'V1': err_}, GP_regressors_lc={'V1': t}, **rv)
    assert {'GP_sigma_V1', 'GP_rho_V1', 'mu_H', 'sigma_w_H'} == set(err.value.missing)
    assert set(err.value.suggested) == set(err.value.missing)
    # a GP kernel with a missing variable
    with pytest.raises(MissingPriorError) as err:
        _load(priors=dict(_sampler_priors(), GP_S0_V1=('loguniform', [1e-10, 1e-4]),
                          GP_omega0_V1=('loguniform', [1., 100.])), GP_regressors_lc={'V1': t})
    assert set(err.value.missing) == {'GP_Q_V1'}
    # planet parameters of a planet without b_ or r1_ (juliet ignores them)
    with pytest.raises(MissingPriorError, match='b_p2'):
        _load(priors=dict(_sampler_priors(), p_p2=('uniform', [0., 0.1]), P_p2=('fixed', 5.)))


def test_eclipse_priors_fp_and_t_secondary():
    """A missing fp is an error (decision D8; juliet uses 100 ppm); eclipses need t_secondary
    unless light_travel_delay is on (checked by fit, which knows that option)."""
    t = T0 + 1.5 + np.linspace(-0.15, 0.15, 200)
    pri = {'P_p1': ('fixed', 3.), 't0_p1': ('fixed', T0), 'p_p1': ('fixed', 0.1), 'b_p1': ('fixed', 0.3),
           'a_p1': ('fixed', 10.), 'ecc_p1': ('fixed', 0.), 'omega_p1': ('fixed', 90.),
           'P_p2': ('fixed', 7.), 't0_p2': ('fixed', T0 + 1.), 'p_p2': ('fixed', 0.05), 'b_p2': ('fixed', 0.1),
           'a_p2': ('fixed', 20.), 'ecc_p2': ('fixed', 0.), 'omega_p2': ('fixed', 90.),
           'fp_p1': ('uniform', [0., 1e-3])}
    pri.update(_nuisance('E'))
    data = dict(t_lc={'E': t}, y_lc={'E': np.ones(t.size)}, yerr_lc={'E': np.full(t.size, 1e-4)})
    with pytest.raises(MissingPriorError) as err:
        osiris.load(priors=pri, **data)
    assert set(err.value.missing) == {'fp_p2'}
    pri['fp_p2'] = ('uniform', [0., 1e-3])
    ds = osiris.load(priors=pri, **data)
    with pytest.raises(MissingPriorError) as err:
        ds.fit(nchains=1, nwarmup=5, nsamples=5)
    assert set(err.value.missing) == {'t_secondary_p1', 't_secondary_p2'}
    assert err.value.suggested['t_secondary_p1'] == ('normal', [T0 + 1.5, 0.01])
    ds.model(light_travel_delay=True, stellar_radius=1.)          # no t_secondary needed


def test_ramp_priors():
    """Ramps are switched on by their priors (decision D9)."""
    assert ramp_terms({'rampamp_B': 1, 'ramptau_B': 1}, 'B') == ([('rampamp_B', 'ramptau_B')], [])
    pri = {'rampamp1_B': 1, 'ramptau1_B_C': 1, 'rampamp2_B': 1, 'ramptau2_B': 1}
    assert ramp_terms(pri, 'B')[0] == [('rampamp1_B', 'ramptau1_B_C'), ('rampamp2_B', 'ramptau2_B')]
    assert ramp_terms(pri, 'C')[0] == [('rampamp1_C', 'ramptau1_B_C')]          # amplitude missing
    assert 'without gaps' in ramp_terms({'rampamp1_B': 1, 'ramptau1_B': 1, 'rampamp3_B': 1,
                                         'ramptau3_B': 1}, 'B')[1][0]
    assert 'mixed' in ramp_terms({'rampamp_B': 1, 'ramptau_B': 1, 'rampamp1_B': 1, 'ramptau1_B': 1}, 'B')[1][0]
    assert 'several' in ramp_terms({'rampamp_B': 1, 'rampamp_B_C': 1, 'ramptau_B': 1}, 'B')[1][0]
    assert ramp_terms({'rampamp_C': 1}, 'B') == ([], [])
    # through load: a missing partner is a missing prior, a gap an error
    t, y, e = _batman_lc()
    with pytest.raises(MissingPriorError) as err:
        _load(priors=dict(_sampler_priors(), rampamp1_V1=('uniform', [-0.01, 0.01]),
                          rampamp2_V1=('uniform', [-0.01, 0.01]), ramptau2_V1=('fixed', 0.01)))
    assert set(err.value.missing) == {'ramptau1_V1'}
    with pytest.raises(MissingPriorError, match='without gaps'):
        _load(priors=dict(_sampler_priors(), rampamp2_V1=('uniform', [-0.01, 0.01]),
                          ramptau2_V1=('fixed', 0.01)))
    r = ExpRamp('V1', {'rampamp1_V1': 0, 'ramptau1_V1': 0, 'rampamp2_V1': 0, 'ramptau2_V1': 0})
    x = np.linspace(0, 0.1, 5)
    pv = dict(rampamp1_V1=1e-3, ramptau1_V1=0.01, rampamp2_V1=-2e-3, ramptau2_V1=0.05)
    assert np.allclose(r(x, pv), 1 + 1e-3 * np.exp(-x / 0.01) - 2e-3 * np.exp(-x / 0.05), rtol=1e-15)


def nl_mult(x, pv):
    return 1. + pv['amp_V1'] * jnp.sin(2. * jnp.pi * x / 0.05)


def nl_add(x, pv):
    return pv['amp_V1'] * x[:, 0] + pv['off_V1'] * x[:, 1]


@pytest.mark.parametrize('form', ['ramp', 'ramp_mult', 'ramp_add'])
def test_ramp_and_non_linear_forms_against_numpy(form):
    """``(M + lin) * ramp``, ``(M + lin) * ramp * f``, ``(M + lin) * ramp + f``."""
    rng = np.random.default_rng(2)
    t, y, e = _batman_lc()
    X = rng.normal(0, 1, (t.size, 2))
    pri = dict(_sampler_priors(), rampamp1_V1=('uniform', [-0.01, 0.01]), ramptau1_V1=('loguniform', [1e-3, 0.1]),
               rampamp2_V1=('uniform', [-0.01, 0.01]), ramptau2_V1=('loguniform', [1e-3, 0.1]),
               theta0_V1=('uniform', [-1e-3, 1e-3]), theta1_V1=('uniform', [-1e-3, 1e-3]),
               mdilution_V1=('uniform', [0.8, 1.]), mflux_V1=('normal', [0., 1e-3]))
    nlf = None
    N = None
    if form == 'ramp_mult':
        pri['amp_V1'] = ('uniform', [-1e-3, 1e-3])
        nlf = {'V1': {'function': nl_mult, 'multiplicative': True}}
        N = t
    elif form == 'ramp_add':
        pri.update(amp_V1=('uniform', [-1e-3, 1e-3]), off_V1=('uniform', [-1e-3, 1e-3]))
        N = rng.normal(0, 1, (t.size, 2))
        nlf = {'V1': {'function': nl_add, 'regressor': N}}
    ds = _load(priors=pri, linear_regressors_lc={'V1': X}, non_linear_functions=nlf)
    jm = ds.model()
    ps = jm.prior_set
    ramp = ExpRamp('V1', jm.priors)
    for x in ps.sample(np.random.default_rng(4), 10):
        pv = {k: float(v) for k, v in ps.as_dict(x).items()}
        c = jm.evaluate(x, 'V1')
        D, mf = pv['mdilution_V1'], pv['mflux_V1']
        M = (c['planet'] * D + 1. - D) / (1. + D * mf)
        ref = (M + X @ [pv['theta0_V1'], pv['theta1_V1']]) * ramp(t - t.min(), pv)
        if form == 'ramp_mult':
            ref = ref * (1. + pv['amp_V1'] * np.sin(2. * np.pi * N / 0.05))
        elif form == 'ramp_add':
            ref = ref + pv['amp_V1'] * N[:, 0] + pv['off_V1'] * N[:, 1]
        assert np.max(np.abs(c['model'] - ref)) < 1e-14


def np_mult(x, pv):                          # NumPy applied to a parameter: cannot be traced by JAX
    return 1. + np.float64(pv['amp_V1']) * np.sin(x)


def test_non_linear_functions_through_the_front_end(tmp_path):
    """Functions must use jax.numpy (TypeError at the fit); parameters they use without a
    prior are listed with the other missing priors; a fit without out_folder writes nothing."""
    with pytest.raises(MissingPriorError) as err:
        _load(non_linear_functions={'V1': {'function': nl_mult, 'multiplicative': True}})
    assert set(err.value.missing) == {'amp_V1'} and 'non-linear function of V1' in str(err.value)
    pri = dict(_sampler_priors(), amp_V1=('uniform', [-1e-3, 1e-3]))
    ds = _load(priors=pri, non_linear_functions={'V1': {'function': np_mult, 'multiplicative': True}})
    with pytest.raises(TypeError, match='jax.numpy'):
        ds.fit(sampler='blackjax-nuts', nchains=1, nwarmup=20, nsamples=10, progress=False)
    ds = _load(priors=pri, non_linear_functions={'V1': {'function': nl_mult, 'multiplicative': True}})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = ds.fit(sampler='blackjax-nuts', nchains=1, nwarmup=20, nsamples=10, progress=False)
    assert res.out_folder is None and len(res.summary()) > 0 and res.lc.evaluate('V1').shape == (250,)
    assert os.listdir(tmp_path) == []


def test_missing_c2_d2_are_zero():
    t = T0 + np.linspace(-1.6, 1.6, 400)
    base = {'P_p1': ('fixed', 3.), 't0_p1': ('fixed', T0), 'p_p1': ('fixed', 0.1), 'b_p1': ('fixed', 0.3),
            'a_p1': ('fixed', 8.), 'ecc_p1': ('fixed', 0.), 'omega_p1': ('fixed', 90.),
            'q1_V1': ('fixed', 0.3), 'q2_V1': ('fixed', 0.3), 't_secondary_p1': ('fixed', T0 + 1.5),
            'fp_p1': ('uniform', [0., 1e-3]), 'C1_p1': ('uniform', [0., 3e-4]), 'D1_p1': ('uniform', [-1e-4, 1e-4])}
    base.update(_nuisance('V1'))
    lc = (t, np.ones(t.size), np.full(t.size, 1e-4))
    m1 = _load(priors=base, lc=lc).model()
    m2 = _load(priors=dict(base, C2_p1=('fixed', 0.), D2_p1=('fixed', 0.)), lc=lc).model()
    assert m1.prior_set.free == m2.prior_set.free
    for x in m1.prior_set.sample(np.random.default_rng(0), 5):
        assert np.array_equal(m1.evaluate(x, 'V1')['model'], m2.evaluate(x, 'V1')['model'])


def test_fixed_t_secondary_places_the_eclipse():
    """juliet (batman) puts the eclipse of a fixed t_secondary at the time implied by t0 when the
    orbit varies (jstark refused it); osiris puts it at t_secondary."""
    per, tsec = 3., T0 + 1.5 + 0.02
    t = T0 + 1.5 + np.linspace(-0.2, 0.2, 4001)
    pri = {'P_p1': ('fixed', per), 't0_p1': ('fixed', T0), 'p_p1': ('fixed', 0.1),
           'b_p1': ('uniform', [0., 0.7]), 'a_p1': ('uniform', [6., 14.]), 'ecc_p1': ('fixed', 0.),
           'omega_p1': ('fixed', 90.), 'fp_p1': ('fixed', 1e-3), 't_secondary_p1': ('fixed', tsec)}
    pri.update(_nuisance('E'))
    jm = osiris.load(priors=pri, t_lc={'E': t}, y_lc={'E': np.ones(t.size)},
                     yerr_lc={'E': np.full(t.size, 1e-4)}).model()
    for x in jm.prior_set.sample(np.random.default_rng(1), 8):
        m = jm.evaluate(x, 'E')['planet']
        dark = t[m < 1. + 1e-3 - 1e-9]                      # some of the planet is hidden
        assert dark.size > 10
        assert abs(0.5 * (dark.min() + dark.max()) - tsec) < 1e-4, (x, dark.min(), dark.max())


# ----------------------------------------------------------------------
# load: inputs, checks, files
# ----------------------------------------------------------------------
def test_load_inputs_and_checks(tmp_path):
    rng = np.random.default_rng(0)
    t, y, e = _batman_lc()
    y = y.copy()
    y[[5, 17]] = np.nan
    g = rng.permutation(t)                         # an unsorted GP regressor
    pri = dict(_sampler_priors(), GP_sigma_V1=('loguniform', [1e-5, 1e-2]), GP_rho_V1=('loguniform', [1e-3, 1.]))
    with pytest.warns(UserWarning, match='2 of 250 points'):
        ds = _load(priors=pri, lc=(t, y, e), GP_regressors_lc={'V1': g})
    d = ds.data['V1']
    assert d['t'].size == 248 and np.all(np.diff(d['G']) >= 0)
    idx = ds.index_lc['V1']
    assert np.array_equal(d['G'], g[idx]) and np.array_equal(d['t'], t[idx]) and 5 not in idx
    # no normalisation, no standardisation (decision D3); standardise_lm is opt-in
    X = rng.normal(3., 2., (t.size, 1))
    pri1 = dict(_sampler_priors(), theta0_V1=('uniform', [-1, 1]))
    ds = _load(priors=pri1, linear_regressors_lc={'V1': X})
    assert np.array_equal(ds.data['V1']['X'], X) and np.array_equal(ds.data['V1']['y'], _batman_lc()[1])
    ds = _load(priors=pri1, linear_regressors_lc={'V1': X}, standardise_lm=True)
    assert abs(ds.data['V1']['X'].mean()) < 1e-12 and abs(ds.data['V1']['X'].std() - 1.) < 1e-12
    # errors
    for kw in (dict(matern_eps=0.01), dict(starting_point={}), dict(george_hodlr=True), dict(nope=1)):
        with pytest.raises(TypeError):
            _load(**kw)
    with pytest.raises(ValueError, match='unknown instrument'):
        _load(linear_regressors_lc={'V2': X})
    with pytest.raises(ValueError, match='letters and digits'):
        osiris.load(priors=_sampler_priors(), t_lc={'V_1': t}, y_lc={'V_1': y}, yerr_lc={'V_1': e})
    with pytest.raises(ValueError, match='linear regressor'):
        _load(priors=dict(pri1, theta1_V1=('uniform', [-1, 1])), linear_regressors_lc={'V1': X})
    rvp = {'K_p1': ('uniform', [0., 10.]), 'P_p1': ('fixed', 3.), 't0_p1': ('fixed', T0), 'mu_H': ('fixed', 0.),
           'sigma_w_H': ('fixed', 1.), 'ecc_p1': ('fixed', 0.), 'omega_p1': ('fixed', 90.)}
    with pytest.raises(ValueError, match='GP_regressors_rv'):
        osiris.load(priors=dict(rvp, GP_sigma_H=('loguniform', [0.1, 10.]), GP_rho_H=('loguniform', [1., 10.])),
                    t_rv={'H': t}, y_rv={'H': y}, yerr_rv={'H': e})
    with pytest.raises(osiris.MissingPriorError, match='GP_sigma_H'):
        osiris.load(priors=rvp, t_rv={'H': t}, y_rv={'H': y}, yerr_rv={'H': e}, GP_regressors_rv={'H': t})
    with pytest.warns(UserWarning, match='not supersampled'):
        tl = T0 + np.arange(-0.2, 0.2, 0.01)
        _load(lc=(tl, np.ones(tl.size), np.full(tl.size, 1e-3)))
    with pytest.warns(UserWarning, match='not in this fit'):
        _load(priors=dict(_sampler_priors(), q1_V9=('uniform', [0, 1])))
    # groups: a shared parameter and options per group; limb-darkening laws per instrument
    lc2 = _batman_lc(seed=2)
    pri = _sampler_priors('W')                    # limb darkening, offset, jitter shared by the group
    ds = osiris.load(priors=pri, t_lc={'V1': t, 'V2': lc2[0]}, y_lc={'V1': _batman_lc()[1], 'V2': lc2[1]},
                     yerr_lc={'V1': e, 'V2': lc2[2]}, groups={'W': ['V1', 'V2']},
                     ld_laws={'W': 'squareroot'}, lc_instrument_supersamp=['W'], lc_n_supersamp=[3],
                     lc_exptime_supersamp=[0.001])
    assert 'q1_V1_V2' in ds.priors and ds.aliases['q1_W'] == 'q1_V1_V2'
    assert ds._ld_string() == 'V1-squareroot,V2-squareroot'
    assert ds.supersample == {'V1': (3, 0.001), 'V2': (3, 0.001)}
    assert ds.model().config['V2']['law'] == 'squareroot'


def test_input_files_round_trip(tmp_path):
    """The text files of out_folder rebuild the same dataset (osiris.load(input_folder=...)),
    and juliet's own files are read (lc.dat with linear regressors in extra columns)."""
    rng = np.random.default_rng(1)
    t, y, e = _batman_lc()
    X = rng.normal(0, 1, (t.size, 2)) * np.pi
    G = np.sort(rng.uniform(0, 1, t.size)) * 1e-3 + 1. / 3.
    pri = dict(_sampler_priors(), theta0_V1=('uniform', [-1, 1]), theta1_V1=('normal', [0., 1. / 3.]),
               GP_sigma_V1=('loguniform', [1e-5, 1e-2]), GP_rho_V1=('loguniform', [1e-3, 1.]),
               K_p1=('uniform', [0., 100.]), mu_H=('uniform', [-10, 10]), sigma_w_H=('loguniform', [1e-2, 10]))
    rvt = T0 + np.sort(rng.uniform(0, 30, 20))
    rv = dict(t_rv={'H': rvt}, y_rv={'H': rng.normal(0, 3, 20)}, yerr_rv={'H': np.full(20, 2. / 3.)})
    # RV systematics: a linear model and a GP on an unsorted activity index (fitted in its order)
    act = rng.normal(0, 1, 20)
    pri.update(theta0_H=('uniform', [-1, 1]), GP_sigma_H=('loguniform', [0.1, 10.]),
               GP_rho_H=('loguniform', [0.1, 10.]))
    rvx = dict(linear_regressors_rv={'H': rng.normal(0, 1, 20) * np.pi}, GP_regressors_rv={'H': act})
    ds = osiris.load(priors=pri, t_lc={'V1': t}, y_lc={'V1': y}, yerr_lc={'V1': e},
                     linear_regressors_lc={'V1': X}, GP_regressors_lc={'V1': G}, out_folder=str(tmp_path),
                     **rv, **rvx)
    assert np.array_equal(ds.index_rv['H'], np.argsort(act, kind='stable'))
    assert np.array_equal(ds.rvs['H']['t'], rvt[ds.index_rv['H']]) and np.all(np.diff(ds.rvs['H']['G']) >= 0)
    assert ds.model().rv_inst_config['H']['gp'] == 'CeleriteMaternKernel'
    for f in ('lc.txt', 'rvs.txt', 'priors.txt', 'LM_lc_regressors.txt', 'GP_lc_regressors.txt',
              'LM_rv_regressors.txt', 'GP_rv_regressors.txt'):
        assert os.path.isfile(tmp_path / f), f
    back = osiris.load(input_folder=str(tmp_path))
    assert back.fingerprint() == ds.fingerprint()
    assert back.priors == {k: {'distribution': v['distribution'],
                               'hyperparameters': (float(v['hyperparameters']) if v['distribution'] == 'fixed'
                                                   else [float(h) for h in v['hyperparameters']])}
                           for k, v in ds.priors.items()}
    for k in ('t', 'y', 'e', 'X', 'G'):
        assert np.array_equal(back.data['V1'][k], ds.data['V1'][k]), k
    for k in ('t', 'rv', 'err', 'X', 'G'):
        assert np.array_equal(back.rvs['H'][k], ds.rvs['H'][k]), k
    # juliet's lc.dat format: linear regressors in the columns after the instrument
    with open(tmp_path / 'juliet_lc.dat', 'w') as f:
        for i in range(t.size):
            f.write(f'{t[i]:.10f} {y[i]:.10f} {e[i]:.10f} V1 {X[i, 0]:.10f} {X[i, 1]:.10f}\n')
    jd = osiris.load(priors=str(tmp_path / 'priors.txt'), lcfilename=str(tmp_path / 'juliet_lc.dat'),
                     GPlceparamfile=str(tmp_path / 'GP_lc_regressors.txt'), **rv, **rvx)
    assert np.allclose(jd.data['V1']['X'], X, rtol=0, atol=1e-10) and jd.data['V1']['G'].ndim == 1


@pytest.mark.reference
def test_posteriors_text_r1r2():
    """juliet's posteriors.dat rows, incl. the derived p, b, inc of r1/r2 (needs pl, pu),
    and the same numbers as juliet's writepp for the same draws."""
    from osiris.io import posteriors_to_text
    rng = np.random.default_rng(1)
    post = {'t0_p1': rng.normal(T0, 1e-4, 4001), 'r1_p1': rng.uniform(0.3, 0.6, 4001),
            'r2_p1': rng.uniform(0.05, 0.15, 4001), 'loglike': rng.normal(size=4001)}
    pri = {'P_p1': dict(distribution='fixed', hyperparameters=3.), 'a_p1': dict(distribution='fixed', hyperparameters=10.)}
    txt = posteriors_to_text(post, pri, 0., 1.)
    tab = np.genfromtxt(io.StringIO(txt), dtype=None, encoding=None)
    assert [str(r[0]) for r in tab] == ['t0_p1', 'r1_p1', 'r2_p1', 'p_p1', 'b_p1', 'inc_p1']
    assert abs(tab[0][1] - np.median(post['t0_p1'])) < 1e-5 and tab[0][2] > 0 and tab[0][3] > 0
    juliet = pytest.importorskip('juliet')

    class Buffer(io.StringIO):
        def close(self):                         # writepp closes its file
            pass

    buf = Buffer()
    juliet.utils.writepp(buf, {'posterior_samples': post, 'pl': 0., 'pu': 1.}, pri)
    assert buf.getvalue() == txt
    # rho, secosomega: a_ and ecc_, omega_ rows
    post = {'rho': rng.normal(2000., 50., 3001), 'P_p1': rng.normal(3., 1e-4, 3001),
            'b_p1': rng.uniform(0., 0.5, 3001), 'secosomega_p1': rng.normal(0.1, 0.01, 3001),
            'sesinomega_p1': rng.normal(0.2, 0.01, 3001)}
    txt = posteriors_to_text(post, {}, 0., 1.)
    names = [ln.split()[0] for ln in txt.splitlines()[1:]]
    assert names == ['rho', 'P_p1', 'a_p1', 'b_p1', 'inc_p1', 'secosomega_p1', 'ecc_p1', 'omega_p1', 'sesinomega_p1']
    buf = Buffer()
    juliet.utils.writepp(buf, {'posterior_samples': post}, {})
    ref = {ln.split()[0]: ln for ln in buf.getvalue().splitlines()[1:]}
    for ln in txt.splitlines()[1:]:
        if ln.split()[0] in ref:
            assert ln == ref[ln.split()[0]]
    # too few draws for juliet's order statistics: percentiles
    short = posteriors_to_text({'p_p1': np.array([0.1, 0.11, 0.12])}, {})
    assert 'p_p1' in short


def test_fit_errors_before_the_folder_is_touched(tmp_path):
    ds = _load(tmp_path)
    assert not os.path.isfile(tmp_path / 'fit.json') and os.path.isfile(tmp_path / 'lc.txt')
    with pytest.raises(TypeError, match='Unknown option'):
        ds.fit(sampler='blackjax-nuts', nsample=10)
    with pytest.raises(TypeError, match='Unknown option'):
        ds.fit(sampler='blackjax-nss', nchains=2)
    with pytest.raises(TypeError, match='juliet sampler options'):
        ds.fit(sampler='blackjax-nuts', nthreads=4)
    with pytest.raises(TypeError, match='juliet sampler options'):
        ds.fit(sampler='blackjax-nss', dynesty_bound='multi')
    with pytest.raises(ValueError, match='Unknown sampler'):
        ds.fit(sampler='dynesty')
    with pytest.raises(osiris.MissingPriorError, match='phi_p1 is not used'):   # catwoman angle alone
        _load(priors=dict(_sampler_priors(), phi_p1=('uniform', [0., 90.])))
    with pytest.raises(ValueError, match='one TTV parametrisation'):
        _load(priors=dict(_sampler_priors(), dt_p1_V1_1=('normal', [0., 0.01]),
                          T_p1_V1_2=('normal', [0., 0.01])))
    assert not os.path.isfile(tmp_path / 'fit.json')


# ----------------------------------------------------------------------
# evaluate: juliet's arguments and numbers
# ----------------------------------------------------------------------
@pytest.mark.reference
def test_lc_evaluate_against_juliet(tmp_path):
    """``results.lc.evaluate`` against juliet's ``evaluate_model`` for the same draws: a transit
    with a linear model and a Matern GP, at the data and at other times, with the 68% band,
    the components and the planet model alone."""
    juliet = pytest.importorskip('juliet')
    rng = np.random.default_rng(2)
    t = T0 + np.linspace(-0.12, 0.12, 200)
    x = rng.normal(0, 1, t.size)
    y = (1 + 3e-4 * x + np.cumsum(rng.normal(0, 3e-5, t.size)) + rng.normal(0, 3e-4, t.size)) \
        * (1 - 0.01 * (np.abs(t - T0) < 0.04))
    e = np.full(t.size, 3e-4)
    pri = dict(_sampler_priors(), mflux_V1=('normal', [0, 1e-3]), sigma_w_V1=('loguniform', [1, 1e3]),
               theta0_V1=('uniform', [-1e-3, 1e-3]), GP_sigma_V1=('loguniform', [1e-5, 1e-3]),
               GP_rho_V1=('loguniform', [1e-2, 1.]))
    ds = osiris.load(priors=pri, t_lc={'V1': t}, y_lc={'V1': y}, yerr_lc={'V1': e},
                     linear_regressors_lc={'V1': x}, GP_regressors_lc={'V1': t})
    fo = _draws_fit(ds)
    jd = juliet.load(priors={k: {'distribution': v[0], 'hyperparameters': v[1]} for k, v in pri.items()},
                     t_lc={'V1': t}, y_lc={'V1': y}, yerr_lc={'V1': e}, linear_regressors_lc={'V1': x[:, None]},
                     GP_regressors_lc={'V1': t}, out_folder=str(tmp_path), verbose=False)
    jl = sys.modules['juliet.fit'].model(jd, modeltype='lc', pl=0., pu=1., ecclim=1., log_like_calc=False)
    post = dict(fo.posteriors['posterior_samples'])
    n = len(post['loglike'])
    post.update({k: np.full(n, v[1]) for k, v in pri.items() if v[0] == 'fixed'})
    kw = dict(instrument='V1', parameter_values=post, all_samples=True)
    ref = jl.evaluate_model(return_err=True, return_components=True, **kw)
    out = fo.lc.evaluate(return_err=True, return_components=True, **kw)
    tol = 2e-8                                     # batman's quadratic transits (notes 5.10)
    for a, b in zip(ref[:3], out[:3]):
        assert np.max(np.abs(a - b)) < tol
    assert set(ref[3]) | {'gp'} == set(out[3])
    for k in ref[3]:
        assert np.max(np.abs(np.asarray(ref[3][k]) - out[3][k])) < tol, k
    for k in ('deterministic', 'GP'):
        assert np.max(np.abs(jl.model['V1'][k] - fo.lc.model['V1'][k])) < tol, k
    tt = np.linspace(t.min() - 0.02, t.max() + 0.02, 77)
    xt = rng.normal(0, 1, tt.size)
    a = jl.evaluate_model(t=tt, GPregressors=tt, LMregressors=xt[:, None], **kw)
    assert np.max(np.abs(a - fo.lc.evaluate(t=tt, GPregressors=tt, LMregressors=xt, **kw))) < tol
    a = jl.evaluate_model(evaluate_transit=True, **kw)
    assert np.max(np.abs(a - fo.lc.evaluate(evaluate_transit=True, **kw))) < tol
    # samples first, single parameter values, the posterior draws by default
    s, m = fo.lc.evaluate(return_samples=True, **kw)
    assert s.shape == (n, t.size) and np.array_equal(m, np.nanmedian(s, axis=0))
    one = fo.lc.evaluate('V1', parameter_values={k: v[3] for k, v in post.items()})
    assert np.max(np.abs(one - s[3])) < 1e-12
    assert np.array_equal(fo.lc.evaluate('V1', nsamples=10), fo.lc.evaluate('V1', nsamples=10))
    with pytest.raises(ValueError, match='LMregressors'):
        fo.lc.evaluate('V1', t=tt, GPregressors=tt)


@pytest.mark.reference
def test_rv_evaluate_against_juliet(tmp_path, monkeypatch):
    juliet = pytest.importorskip('juliet')
    import radvel.kepler
    from test_models import _converged_kepler
    monkeypatch.setattr(radvel.kepler, 'kepler', _converged_kepler)
    pri, data, _ = _rv_two_planets()
    pri.update(ecc_p1=('uniform', [0., 0.4]), omega_p1=('uniform', [0., 360.]),
               rv_slope=('uniform', [-0.1, 0.1]), rv_intercept=('fixed', 0.))
    ds = osiris.load(priors=pri, **data)
    fo = _draws_fit(ds)
    jd = juliet.load(priors={k: {'distribution': v[0], 'hyperparameters': v[1]} for k, v in pri.items()},
                     out_folder=str(tmp_path), verbose=False, **data)
    ta = 0.5 * (min(v.min() for v in data['t_rv'].values()) + max(v.max() for v in data['t_rv'].values()))
    fo.model.ta = ta
    jr = sys.modules['juliet.fit'].model(jd, modeltype='rv', pl=0., pu=1., ecclim=1., ta=ta, log_like_calc=False)
    post = dict(fo.posteriors['posterior_samples'])
    n = len(post['loglike'])
    post.update({k: np.full(n, v[1]) for k, v in pri.items() if v[0] == 'fixed'})
    kw = dict(instrument='E', parameter_values=post, all_samples=True)
    ref = jr.evaluate_model(return_err=True, **kw)
    out = fo.rv.evaluate(return_err=True, **kw)
    for a, b in zip(ref, out):
        assert np.max(np.abs(a - b)) < 1e-8
    tt = np.linspace(T0 - 5., T0 + 70., 50)
    assert np.max(np.abs(jr.evaluate_model(t=tt, **kw) - fo.rv.evaluate(t=tt, **kw))) < 1e-8
    # components (juliet 2.2.10 cannot return them with several RV instruments: one here)
    one = {k: {'H': v['H']} for k, v in data.items()}
    pri1 = {k: v for k, v in pri.items() if not k.endswith('_E')}
    fo1 = _draws_fit(osiris.load(priors=pri1, **one))
    jd1 = juliet.load(priors={k: {'distribution': v[0], 'hyperparameters': v[1]} for k, v in pri1.items()},
                      out_folder=str(tmp_path / 'one'), verbose=False, **one)
    jr1 = sys.modules['juliet.fit'].model(jd1, modeltype='rv', pl=0., pu=1., ecclim=1., ta=fo1.model.ta,
                                          log_like_calc=False)
    post = dict(fo1.posteriors['posterior_samples'])
    n = len(post['loglike'])
    post.update({k: np.full(n, v[1]) for k, v in pri1.items() if v[0] == 'fixed'})
    kw = dict(instrument='H', parameter_values=post, all_samples=True, return_components=True)
    ref, out = jr1.evaluate_model(**kw), fo1.rv.evaluate(**kw)
    assert np.max(np.abs(ref[0] - out[0])) < 1e-8
    for k in ('p1', 'p2', 'keplerian', 'trend', 'mu'):
        assert np.max(np.abs(np.asarray(ref[1][k]) - out[1][k])) < 1e-8, k


@pytest.mark.reference
def test_rv_gp_and_linear_evaluate_against_juliet(tmp_path, monkeypatch):
    """``results.rv.evaluate`` of an RV instrument with a linear model and a quasi-periodic GP
    against juliet's ``evaluate_model``: at the data (band, components, juliet's
    deterministic/GP split) and at other times; the residuals and the noise table."""
    juliet = pytest.importorskip('juliet')
    import radvel.kepler
    from test_models import _converged_kepler, _rv_data
    monkeypatch.setattr(radvel.kepler, 'kepler', _converged_kepler)
    rng = np.random.default_rng(4)
    t, rv, err = _rv_data(seed=8, n=50)
    X = rng.normal(0, 1, (t.size, 2))
    rv = rv + 6. * np.sin(2 * np.pi * (t - T0) / 11.) + X @ np.array([1.5, -0.5])
    pri = {'P_p1': ('normal', [3., 0.001]), 't0_p1': ('normal', [T0, 0.01]), 'K_p1': ('uniform', [20., 40.]),
           'ecc_p1': ('uniform', [0., 0.4]), 'omega_p1': ('uniform', [0., 360.]),
           'mu_H': ('uniform', [-10., 20.]), 'sigma_w_H': ('loguniform', [0.1, 10.]),
           'theta0_H': ('uniform', [-5., 5.]), 'theta1_H': ('uniform', [-5., 5.]),
           'GP_B_H': ('loguniform', [1., 100.]), 'GP_L_H': ('loguniform', [2., 50.]),
           'GP_Prot_H': ('loguniform', [5., 30.]), 'GP_C_H': ('loguniform', [0.01, 10.])}
    data = dict(t_rv={'H': t}, y_rv={'H': rv}, yerr_rv={'H': err})
    ds = osiris.load(priors=pri, linear_regressors_rv={'H': X}, GP_regressors_rv={'H': t}, **data)
    fo = _draws_fit(ds)
    jd = juliet.load(priors={k: {'distribution': v[0], 'hyperparameters': v[1]} for k, v in pri.items()},
                     linear_regressors_rv={'H': X}, GP_regressors_rv={'H': t}, out_folder=str(tmp_path),
                     verbose=False, **data)
    jr = sys.modules['juliet.fit'].model(jd, modeltype='rv', pl=0., pu=1., ecclim=1., ta=fo.model.ta,
                                         log_like_calc=False)
    post = dict(fo.posteriors['posterior_samples'])
    n = len(post['loglike'])
    kw = dict(instrument='H', parameter_values=post, all_samples=True)
    ref = jr.evaluate_model(return_err=True, return_components=True, **kw)
    out = fo.rv.evaluate(return_err=True, return_components=True, **kw)
    tol = 1e-8
    for a, b in zip(ref[:3], out[:3]):
        assert np.max(np.abs(a - b)) < tol
    assert set(ref[3]) | {'gp'} == set(out[3])
    for k in ref[3]:
        c = np.asarray(ref[3][k])
        if c.ndim == 2:              # juliet 2.2.10 returns the RV 'lm' of every draw, not the median
            c = np.median(c, axis=0)
        assert np.max(np.abs(c - out[3][k])) < tol, k
    for k in ('deterministic', 'GP'):
        assert np.max(np.abs(jr.model['H'][k] - fo.rv.model['H'][k])) < tol, k
    # other times (juliet 2.2.10 cannot: its RV linear model keeps the size of the data), checked
    # at the data times through the same path
    at_t = fo.rv.evaluate(t=t, GPregressors=t, LMregressors=X, return_components=True, **kw)
    at_d = fo.rv.evaluate(return_components=True, **kw)
    assert np.max(np.abs(at_t[0] - at_d[0])) < 1e-8
    for k in at_d[1]:
        assert np.max(np.abs(at_t[1][k] - at_d[1][k])) < 1e-8, k
    tt = np.linspace(t.min() - 2., t.max() + 2., 60)
    xt = rng.normal(0, 1, (tt.size, 2))
    m, c = fo.rv.evaluate(t=tt, GPregressors=tt, LMregressors=xt, return_components=True, **kw)
    assert m.shape == tt.shape and np.allclose(c['lm'], np.median(
        xt @ np.stack([post['theta0_H'], post['theta1_H']]), axis=1))
    with pytest.raises(ValueError, match='LMregressors'):
        fo.rv.evaluate('H', t=tt, GPregressors=tt)
    with pytest.raises(ValueError, match='GPregressors'):
        fo.rv.evaluate('H', t=tt, LMregressors=xt)
    # residuals: data minus the full model (with the GP), and the noise table
    r = fo.rv_residuals('H', nsamples=None)
    assert np.max(np.abs(r['model'] - fo.rv.evaluate('H', all_samples=True))) < 1e-12
    assert np.allclose(r['resid'], r['rv'] - r['model']) and 'gp' in r and np.all(np.diff(r['t']) >= 0)
    tab = fo.rv_noise(save=False)
    assert tab['n'][0] == t.size and n == 30


def test_divergence_warning_names_parameters_and_the_target_accept_used():
    """The report says in which parameters the divergent draws sit (at the edges of their
    posterior), counts them per chain, and suggests a target_accept above the one used."""
    rng = np.random.default_rng(4)
    x = rng.normal(size=(4, 500, 3))
    div = np.zeros((4, 500), bool)
    # 12 divergences, all in the tails of 'jit', at ordinary values of 'a' and 'b'
    for c, i in [(0, 3), (1, 10), (1, 40), (1, 77), (1, 120), (1, 300), (1, 410), (1, 450),
                 (2, 5), (3, 9), (3, 200), (3, 333)]:
        div[c, i] = True
        x[c, i, 2] = 3.5 * rng.choice([-1., 1.])
        x[c, i, :2] = rng.normal(scale=0.5, size=2)
    st = dict(logdensity=np.zeros((4, 500)), diverging=div, num_steps=np.full((4, 500), 7),
              accept=np.full((4, 500), 0.9), step_size=np.full(4, 0.3))
    names = ['a', 'b', 'sigma_w_X']

    def report(ta, d=div):
        s = dict(st, diverging=d)
        line = [ln for ln in JaxResults('blackjax-nuts', names, x, np.zeros((4, 500)), s,
                                        settings={'target_accept': ta}).report().split('\n')
                if 'divergent' in ln]
        return line[0]

    r = JaxResults('blackjax-nuts', names, x, np.zeros((4, 500)), st)
    assert r.divergence_edges() == [('sigma_w_X', 12)]
    line = report(0.9)
    assert '12 divergent transitions (per chain: 1, 7, 1, 3)' in line
    assert 'sigma_w_X (12 of 12)' in line and 'uniform prior from 0' in line
    assert 'target_accept (0.9 used; try 0.95)' in line and "'a'" not in line and ' a (' not in line
    assert 'target_accept (0.95 used; try 0.99)' in report(0.95)
    assert 'target_accept is already 0.99' in report(0.99)
    # divergences at ordinary values: no parameter named, the generic advice
    rand = np.zeros((4, 500), bool)
    rand[rng.integers(0, 4, 12), rng.integers(0, 500, 12)] = True
    line = report(0.9, rand)
    assert 'edges' not in line and 'try 0.95) or reparametrise.' in line
    # too few to say
    few = np.zeros((4, 500), bool)
    few[1, 10] = few[1, 40] = True
    assert 'edges' not in report(0.9, few)


# ----------------------------------------------------------------------
# Fits
# ----------------------------------------------------------------------
@pytest.mark.parametrize('sampler', ['blackjax_nuts', pytest.param('numpyro-nuts', marks=pytest.mark.slow)])
def test_fit_recovers_and_reloads(tmp_path, monkeypatch, sampler):
    """Two instruments (shared p, separate limb darkening, a linear regressor, a ramp): the truth
    is recovered; fit.load gives the same posteriors and models; the same fit again loads
    instead of running; a changed fit raises; overwrite=True runs again."""
    pri, data, truth = _two_instruments()
    ds = osiris.load(priors=pri, out_folder=str(tmp_path), **data)
    res = ds.fit(sampler=sampler, **SHORT)
    name = sampler.replace('_', '-')
    assert res.sampler == name and res.results.samples.shape == (2, 200, len(res.results.names))
    assert res.results.names == ds.model().prior_set.free
    tab = res.summary()
    _within(tab, truth)
    assert tab.meta['sampler'] == name and os.path.isfile(tmp_path / 'summary.ecsv')
    # the draws of every derived row, aligned with the posterior draws
    with np.load(tmp_path / 'derived_samples.npz') as f:
        der = {k: f[k] for k in f.files}
    assert set(der) == set(tab['name'][tab['kind'] == 'derived']) and der
    for r in tab[tab['kind'] == 'derived']:
        assert np.isclose(np.median(der[r['name']]), r['median'], rtol=1e-12, atol=0.)
    post = res.posteriors['posterior_samples']
    p = next(k for k in post if k.split('_')[0] == 'p')
    np.testing.assert_allclose(der['depth_' + p[2:] + '_ppm'], post[p] ** 2 * 1e6, rtol=1e-12)
    rec = json.load(open(tmp_path / 'fit.json'))
    assert rec['sampler'] == name and rec['lc']['B']['n_fit'] == 250
    # juliet-style text files: every prior; medians and 68% intervals as in the summary
    rows = [ln.split() for ln in open(tmp_path / 'priors.txt') if ln.strip() and not ln.startswith('#')]
    assert [r[0] for r in rows] == list(ds.priors)
    post = np.genfromtxt(tmp_path / 'posteriors.txt', dtype=None, encoding=None, comments='#')
    names = [str(r[0]) for r in post]
    assert [k for k in names if k != 'inc_p1'] == res.results.names
    assert names[names.index('b_p1') + 1] == 'inc_p1'           # derived row after b
    for r in post:
        if str(r[0]) == 'inc_p1':
            continue
        row = tab[tab['name'] == str(r[0])][0]
        assert abs(r[1] - row['median']) < 0.2 * row['err_plus']
        assert np.allclose([r[2], r[3]], [row['err_plus'], row['err_minus']], rtol=0.2)
    diag = res.diagnostics()
    assert np.all(np.isfinite(diag['rhat'])) and diag.meta['nchains'] == 2 and name in res.report()
    # residuals, noise, evaluate
    r = res.residuals('A', nsamples=100, components=True)
    assert np.std(r['resid']) < 1.3 * 3e-4
    assert r['planet'].min() < 0.99 and np.allclose(r['detrended'], r['y'] - r['model'] + r['planet'])
    assert np.all(np.diff(r['t']) >= 0) and np.array_equal(np.sort(r['index']), np.arange(300))
    noise = res.noise(save=False)
    assert np.all((0.7 < noise['p2p_over_total']) & (noise['p2p_over_total'] < 1.3))
    one = {k: v[7] for k, v in res.posteriors['posterior_samples'].items()}
    m, comps = res.lc.evaluate('B', parameter_values=one, return_components=True)
    assert set(comps) == {'p1', 'transit', 'ramp'} and m.shape == (250,)
    pv = res.model.params(jnp.asarray([one[k] for k in res.results.names]))
    assert np.max(np.abs(comps['ramp'] * res.model.dilute(pv, 'B', comps['transit']) - m)) < 1e-14
    # load: same posteriors, same models
    back = osiris.fit.load(str(tmp_path))
    assert back.sampler == name
    for k in res.results.names:
        assert np.array_equal(back.posteriors['posterior_samples'][k], res.posteriors['posterior_samples'][k])
    rb = back.residuals('A', nsamples=100, components=True)
    assert np.allclose(rb['model'], r['model'], rtol=0, atol=1e-12) and np.array_equal(rb['index'], r['index'])
    assert np.array_equal(back.lc.evaluate('B', return_err=True)[1], res.lc.evaluate('B', return_err=True)[1])
    # the same fit again: loaded, not run (another seed changes nothing)
    from osiris import samplers

    def no_run(*a, **k):
        raise AssertionError('the fit ran again')

    with monkeypatch.context() as mp:
        mp.setattr(samplers, 'run_sampler', no_run)
        again = osiris.load(priors=pri, out_folder=str(tmp_path), **data).fit(sampler=sampler, **dict(SHORT, seed=5))
        assert np.array_equal(again.results.samples, res.results.samples)
        # and from the files in the folder
        again = osiris.load(priors=pri, input_folder=str(tmp_path), out_folder=str(tmp_path)).fit(
            sampler=sampler, **SHORT)
        assert np.array_equal(again.results.samples, res.results.samples)
        # a changed fit raises (priors, data or model options)
        with pytest.raises(RuntimeError, match='different fit'):
            osiris.load(priors=dict(pri, a_p1=('uniform', [5, 21])), out_folder=str(tmp_path), **data).fit(
                sampler=sampler, **SHORT)
        with pytest.raises(RuntimeError, match='different fit'):
            ds.fit(sampler=sampler, ecclim=0.5, **SHORT)
    # overwrite=True runs again
    res3 = ds.fit(sampler=sampler, overwrite=True, **dict(SHORT, seed=5))
    assert not np.array_equal(res3.results.samples, res.results.samples)


def _check_recovery_nss(tmp_path, pri, data, truth):
    res = osiris.load(priors=pri, out_folder=str(tmp_path), **data).fit(sampler='blackjax-nss', nlive=200,
                                                                         progress=False)
    _within(res.summary(), truth)
    assert res.results.lnZ is not None and 'lnZ' in res.posteriors
    back = osiris.fit.load(str(tmp_path))
    assert back.posteriors['lnZ'] == res.posteriors['lnZ']
    return res


def test_nss_likelihoods_in_groups():
    """blackjax-nss computes the likelihoods of its starting points in groups: the values of a
    plain vmap (also under a second one, and for incomplete groups), in memory that does not
    grow with the number of points."""
    import jax
    import jax.numpy as jnp
    from osiris.samplers.nss import _in_groups
    x = jnp.linspace(0., 1., 5000)

    def f(z):
        return -0.5 * jnp.sum(jnp.cumsum(jnp.sin(z[0] * x) + z[1]) ** 2) * 1e-6

    g = _in_groups(f, 10)
    z = jnp.asarray(np.random.default_rng(0).normal(size=(95, 2)))
    ref = np.asarray(jax.vmap(f)(z))
    for n in (1, 10, 11, 95):
        assert np.allclose(jax.jit(jax.vmap(g))(z[:n]), ref[:n], rtol=1e-12, atol=0.)
    assert np.allclose(jax.vmap(jax.vmap(g))(z.reshape(5, 19, 2)), ref.reshape(5, 19), rtol=1e-12, atol=0.)
    assert np.isclose(g(z[0]), ref[0], rtol=1e-12)

    def memory(h, n):
        return jax.jit(jax.vmap(h)).lower(jnp.zeros((n, 2))).compile().memory_analysis().temp_size_in_bytes

    assert memory(g, 1000) < 2 * memory(f, 10) < 0.1 * memory(f, 1000)


@pytest.mark.slow
def test_fit_recovers_nested_sampling(tmp_path):
    pri, data, truth = _two_instruments()
    _check_recovery_nss(tmp_path, pri, data, truth)


@pytest.mark.parametrize('sampler', ['blackjax-nuts', 'numpyro-nuts',
                                     pytest.param('blackjax-nss', marks=pytest.mark.slow)])
def test_rv_two_planets_recover(tmp_path, sampler):
    pri, data, truth = _rv_two_planets()
    ds = osiris.load(priors=pri, out_folder=str(tmp_path), **data)
    if sampler == 'blackjax-nss':
        res = _check_recovery_nss(tmp_path / 'n', pri, data, truth)
    else:
        res = ds.fit(sampler=sampler, **SHORT)
        _within(res.summary(), truth)
    assert res.lc is None and set(res.rv.instruments) == {'H', 'E'}
    one = {k: v[3] for k, v in res.posteriors['posterior_samples'].items()}
    m, c = res.rv.evaluate('H', parameter_values=one, return_components=True)
    assert set(c) == {'p1', 'p2', 'keplerian', 'trend', 'mu'}
    assert np.max(np.abs(m - (c['p1'] + c['p2'] + c['trend'] + c['mu']))) < 1e-12
    tab = res.rv_noise(save=False)
    assert np.all((0.3 < tab['chi2_total']) & (tab['chi2_total'] < 2.))


def test_gp_fit_and_residuals(tmp_path):
    """A short NUTS fit with a Matern GP: the residual model includes the GP prediction."""
    rng = np.random.default_rng(4)
    t, y, e = _batman_lc(n=300)
    red = np.cumsum(rng.normal(0, 1e-4, t.size))
    y = y * (1. + red - red.mean())
    pri = dict(_sampler_priors(), GP_sigma_V1=('loguniform', [1e-6, 1e-2]),
               GP_rho_V1=('loguniform', [float(np.median(np.diff(t))), 10. * float(np.ptp(t))]))
    ds = _load(tmp_path, priors=pri, lc=(t, y, e), GP_regressors_lc={'V1': t})
    res = ds.fit(sampler='blackjax-nuts', **SHORT)
    r = res.residuals('V1', nsamples=100, components=True)
    ev = res.evaluator.lc('V1', nsamples=100, components=True)
    assert np.std(ev['gp']) > 2e-4                      # the GP took up the red noise
    assert np.std(r['resid']) < 1.2 * 5e-4 / np.sqrt(2)
    back = osiris.fit.load(str(tmp_path))
    assert np.allclose(back.residuals('V1', nsamples=100)['model'], r['model'], atol=1e-12)
    # the plots of a reloaded fit (Phase 4)
    import matplotlib
    matplotlib.use('Agg')
    pl = back.plots(N=100)
    pl.full_model_lc(save=True)
    pl.plot_gp()
    pl.plot_corner(save=True)
    assert os.path.isfile(tmp_path / 'full_model_V1.png') and os.path.isfile(tmp_path / 'corner_plot.png')
    matplotlib.pyplot.close('all')
    m, c = res.lc.evaluate('V1', return_components=True)
    # juliet's lc.model: medians of the deterministic model and of the GP (their sum is close
    # to, not equal to, the median of the full model)
    assert 'gp' in c and np.allclose(res.lc.model['V1']['deterministic'] + res.lc.model['V1']['GP'], m, atol=1e-4)


def test_joint_transit_and_radial_velocity_fit(tmp_path):
    from test_models import _rv_data
    pri = dict(_sampler_priors(), K_p1=('uniform', [0., 100.]), ecc_p1=('fixed', 0.2), omega_p1=('fixed', 60.),
               mu_HARPS=('uniform', [-100., 100.]), sigma_w_HARPS=('loguniform', [0.01, 100.]))
    t, y, e = _batman_lc(n=200)
    rt, rv, re = _rv_data()
    ds = _load(tmp_path, priors=pri, lc=(t, y, e), t_rv={'HARPS': rt}, y_rv={'HARPS': rv}, yerr_rv={'HARPS': re})
    res = ds.fit(sampler='numpyro-nuts', **SHORT)
    k = res.values('K_p1')
    assert abs(np.median(k) - 30.) < 4 * np.std(k)
    r = res.rv_residuals('HARPS')
    assert np.std(r['resid']) < 5.
    tab = res.rv_noise(save=False)
    assert 0.5 < tab['chi2_total'][0] < 2.
    assert res.record['model_options']['ta'] == pytest.approx(0.5 * (rt.min() + rt.max()))   # decision D6
    back = osiris.fit.load(str(tmp_path))
    assert np.allclose(back.rv_residuals('HARPS')['model'], r['model'])
    assert back.model.ta == res.model.ta


@pytest.mark.slow
def test_joint_fit_with_shared_rv_activity_gp(tmp_path):
    """A transit and the RVs of two instruments with stellar activity (a Matern-3/2 GP whose
    amplitude and timescale the two instruments share, each with its own realisation): one
    posterior column per shared hyperparameter, the truth recovered, converged chains, and
    the reloaded fit gives the same RV models."""
    import jax
    from tinygp import GaussianProcess
    from osiris.models import gp as G, orbit
    rng = np.random.default_rng(12)
    truth = dict(K_p1=30., mu_HARPS=5., mu_ESPR=-3., GP_sigma_HARPS_ESPR=6., GP_rho_HARPS_ESPR=8.)
    kern = G.build_kernel('CeleriteMaternKernel', dict(sigma=truth['GP_sigma_HARPS_ESPR'],
                                                       rho=truth['GP_rho_HARPS_ESPR']))
    rvs = {}
    for i, (n, npts) in enumerate((('HARPS', 60), ('ESPR', 45))):
        t = T0 + np.sort(rng.uniform(0., 60., npts))
        act = np.asarray(GaussianProcess(kern, jnp.asarray(t - T0)).sample(jax.random.PRNGKey(i + 1)))
        kep = np.asarray(orbit.rv_keplerian(jnp.asarray(t), T0, 3., truth['K_p1'], 0., np.pi / 2))
        rvs[n] = (t, kep + truth[f'mu_{n}'] + act + rng.normal(0, 2., npts), np.full(npts, 2.))
    pri = dict(_sampler_priors(), K_p1=('uniform', [0., 100.]),
               GP_sigma_HARPS_ESPR=('loguniform', [0.1, 100.]), GP_rho_HARPS_ESPR=('loguniform', [0.5, 100.]))
    for n in rvs:
        pri.update({f'mu_{n}': ('uniform', [-50., 50.]), f'sigma_w_{n}': ('loguniform', [0.01, 20.])})
    t, y, e = _batman_lc(n=200)
    ds = _load(tmp_path, priors=pri, lc=(t, y, e), t_rv={n: v[0] for n, v in rvs.items()},
               y_rv={n: v[1] for n, v in rvs.items()}, yerr_rv={n: v[2] for n, v in rvs.items()},
               GP_regressors_rv={n: v[0] for n, v in rvs.items()})
    res = ds.fit(sampler='blackjax-nuts', **dict(SHORT, nchains=4, nwarmup=1000, nsamples=1000))
    gp_names = [k for k in res.results.names if k.startswith('GP_')]
    assert gp_names == ['GP_sigma_HARPS_ESPR', 'GP_rho_HARPS_ESPR']
    d = res.diagnostics()
    assert np.max(d['rhat']) < 1.05, d
    tab = res.summary(save=False)
    _within(tab, {k: truth[k] for k in ('K_p1', 'mu_HARPS', 'mu_ESPR')})
    _within(tab, TRUTH)
    for k in gp_names:
        lo, hi = np.percentile(res.values(k), [0.5, 99.5])
        assert lo < truth[k] < hi, (k, lo, hi)
    r = res.rv_residuals('ESPR')
    assert 'gp' in r and np.std(r['resid']) < 3.
    back = osiris.fit.load(str(tmp_path))
    assert np.allclose(back.rv_residuals('ESPR')['model'], r['model'])


def test_fit_resumes_checkpoint(tmp_path, monkeypatch):
    from test_models import CK, _Crash, _crash_after
    from osiris.samplers.checkpoint import CHECKPOINT_FILE
    ck = tmp_path / CHECKPOINT_FILE
    lc = _batman_lc(n=150)
    ref = _load(tmp_path / 'ref', lc=lc).fit(sampler='blackjax-nuts', **dict(CK, checkpoint_every=None))
    ds = _load(tmp_path, lc=lc)
    with monkeypatch.context() as mp:
        _crash_after(mp, 3)
        with pytest.raises(_Crash):
            ds.fit(sampler='blackjax-nuts', **CK)
    assert os.path.isfile(ck) and not os.path.isfile(tmp_path / 'posteriors.npz')
    with pytest.raises(RuntimeError, match='other options'):
        ds.fit(sampler='blackjax-nuts', **dict(CK, seed=3))
    with pytest.raises(RuntimeError, match='unfinished blackjax-nuts'):
        ds.fit(sampler='numpyro-nuts', **CK)
    res = ds.fit(sampler='blackjax-nuts', **CK)
    assert np.array_equal(res.results.samples, ref.results.samples) and not os.path.isfile(ck)
    # overwrite=True discards an unfinished run
    with monkeypatch.context() as mp:
        _crash_after(mp, 1)
        with pytest.raises(_Crash):
            ds.fit(sampler='blackjax-nuts', overwrite=True, **CK)
    assert os.path.isfile(ck)
    ds.fit(sampler='blackjax-nuts', overwrite=True, **dict(CK, checkpoint_every=None))
    assert not os.path.isfile(ck)


def _no_sampling(monkeypatch):
    import osiris.samplers as smp

    def fail(*a, **k):
        raise AssertionError('sampled again')
    monkeypatch.setattr(smp, 'run_sampler', fail)


@pytest.mark.parametrize('sampler', ['blackjax-nuts', 'numpyro-nuts'])
def test_fit_extend(tmp_path, monkeypatch, capsys, sampler):
    """extend=True continues the chains of a finished run up to nsamples draws in total."""
    from test_models import CK
    lc = _batman_lc(n=150)
    ds = _load(tmp_path, lc=lc)
    # without a finished run, an ordinary fit
    first = ds.fit(sampler=sampler, extend=True, target_accept=0.8, **CK).results
    assert first.ndraws == 50 and 'extended_from' not in first.start
    assert os.path.isfile(tmp_path / 'sampler_state.pkl')
    # only nsamples is needed: the other options are the run's
    res = ds.fit(sampler=sampler, extend=True, nsamples=90)
    r = res.results
    assert r.samples.shape == (2, 90, len(r.names)) and r.loglike.shape == (2, 90)
    assert np.array_equal(r.samples[:, :50], first.samples) and np.array_equal(r.loglike[:, :50], first.loglike)
    assert all(r.stats[k].shape == (2, 90) for k in ('logdensity', 'diverging', 'num_steps', 'accept'))
    assert np.allclose(r.stats['step_size'], first.stats['step_size'])    # no new warmup
    assert r.timing['warmup'] == first.timing['warmup'] and r.timing['sampling'] > first.timing['sampling']
    assert r.settings == dict(first.settings, nsamples=90) and r.start['extended_from'] == [50]
    assert res.record['options']['target_accept'] == 0.8 and res.record['options']['nwarmup'] == 60
    assert len(np.unique(r.samples[0, :, 0])) > 70          # new draws, not the old ones again
    # the log-likelihoods belong to the new draws
    assert float(res.model.log_likelihood(r.samples[1, 80])) == pytest.approx(r.loglike[1, 80], abs=1e-6)
    assert res.values('p_p1').size == 180 and not os.path.isfile(tmp_path / 'checkpoint.pkl')
    assert '90 draws' in (tmp_path / 'posteriors.txt').read_text().split('\n')[0]
    # exactly the draws of one longer run, whatever the chunks and checkpoints
    one = _load(tmp_path / 'one', lc=lc).fit(sampler=sampler, target_accept=0.8,
                                             **dict(CK, nsamples=90, checkpoint_every=None)).results
    assert np.array_equal(r.samples, one.samples) and np.array_equal(r.loglike, one.loglike)
    for k in r.stats:
        assert np.array_equal(r.stats[k], one.stats[k]), k
    # again, and from the reloaded folder; then nothing is left to do
    r = _load(tmp_path, lc=lc).fit(sampler=sampler, extend=True, nsamples=100).results
    assert r.ndraws == 100 and r.start['extended_from'] == [50, 90]
    with monkeypatch.context() as mp:
        _no_sampling(mp)
        capsys.readouterr()
        for n in (100, 60):
            back = ds.fit(sampler=sampler, extend=True, nsamples=n)
            assert np.array_equal(back.results.samples, r.samples)
            assert '100 draws per chain already' in capsys.readouterr().out
        assert back.record['options']['nsamples'] == 100
    assert np.array_equal(osiris.fit.load(str(tmp_path)).results.samples, r.samples)


def test_fit_extend_refused(tmp_path, monkeypatch):
    """What extend=True refuses, before the finished run is touched."""
    from test_models import CK
    ds = _load(tmp_path, lc=_batman_lc(n=150))
    ds.fit(**CK)

    def files():
        return {f: (tmp_path / f).read_bytes() for f in ('fit.json', 'posteriors.npz', 'sampler_state.pkl')
                if (tmp_path / f).exists()}

    before = files()
    _no_sampling(monkeypatch)
    for opts, match in ((dict(nsamples=90, nwarmup=500), 'nwarmup was 60'), (dict(nsamples=90, seed=1), 'seed was 0'),
                        (dict(nsamples=90, overwrite=True), 'give one'), ({}, 'needs nsamples'),
                        (dict(nsamples=90, sampler='blackjax-nss'), 'has none')):
        with pytest.raises(ValueError, match=match):
            ds.fit(extend=True, **opts)
    with pytest.raises(ValueError, match='out_folder'):
        _load().fit(extend=True, nsamples=90)
    with pytest.raises(ValueError, match='fit_many does not extend'):
        osiris.fit_many([ds], extend=True, nsamples=90)
    with pytest.raises(RuntimeError, match='finished blackjax-nuts run'):
        ds.fit(sampler='numpyro-nuts', extend=True, nsamples=90)
    with pytest.raises(RuntimeError, match='different fit'):
        ds.fit(extend=True, nsamples=90, ecclim=0.5)
    import osiris.samplers.checkpoint as ckpt
    with monkeypatch.context() as mp:
        mp.setattr(ckpt, 'versions', lambda: {'jax': 'other'})
        with pytest.raises(RuntimeError, match='was written with'):
            ds.fit(extend=True, nsamples=90)
    assert files() == before
    # a run of an earlier osiris has no state
    os.remove(tmp_path / 'sampler_state.pkl')
    with pytest.raises(RuntimeError, match='without its sampler state'):
        ds.fit(extend=True, nsamples=90)


def test_finished_run_and_other_options(tmp_path, monkeypatch):
    """A finished run is loaded only for its own sampler, and its record keeps describing its
    draws: another sampler raises before anything is written, other options warn."""
    from test_models import CK
    lc = _batman_lc(n=150)
    ds = _load(tmp_path, lc=lc)
    first = ds.fit(**CK)
    files = ('fit.json', 'posteriors.npz', 'sampler_state.pkl')
    before = {f: (tmp_path / f).read_bytes() for f in files}
    options = {k: v for k, v in first.results.settings.items()}
    with monkeypatch.context() as mp:
        _no_sampling(mp)
        for other in ('numpyro-nuts', 'blackjax-nss', 'blackjax-smc'):
            with pytest.raises(RuntimeError, match="finished blackjax-nuts run.*'blackjax-nuts'"):
                ds.fit(sampler=other)
        with pytest.raises(RuntimeError, match='finished blackjax-nuts run'):
            osiris.fit_many([ds], sampler='numpyro-nuts')
        assert {f: (tmp_path / f).read_bytes() for f in files} == before
        # other options: the finished draws, a warning, and the run's own options in the record
        with pytest.warns(UserWarning, match=r'nsamples=50 \(not 70\), seed=0 \(not 7\)'):
            back = _load(tmp_path, lc=lc).fit(**dict(CK, nsamples=70, seed=7))
        assert np.array_equal(back.results.samples, first.results.samples)
        assert back.options['nsamples'] == 50 and back.options['seed'] == 0
        assert json.load(open(tmp_path / 'fit.json'))['options'] == json.loads(json.dumps(options))
        # the same options, or none: no such warning
        for opts in (CK, {}, dict(progress=True, checkpoint_every=None)):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter('always')
                ds.fit(**opts)
            assert not [x for x in w if 'run with other options' in str(x.message)]
    # a record that names another sampler (osiris before 0.1.0): the draws decide
    rec = json.load(open(tmp_path / 'fit.json'))
    json.dump(dict(rec, sampler='blackjax-nss'), open(tmp_path / 'fit.json', 'w'))
    assert osiris.fit.load(str(tmp_path)).sampler == 'blackjax-nuts'
    # overwrite=True: the other sampler replaces the run
    new = ds.fit(sampler='numpyro-nuts', overwrite=True, **CK)
    assert new.sampler == 'numpyro-nuts' == json.load(open(tmp_path / 'fit.json'))['sampler']


def test_fit_extend_resumes_checkpoint(tmp_path, monkeypatch):
    """An interrupted extension keeps the finished draws and continues with the same draws."""
    from test_models import CK, _Crash, _crash_after
    lc = _batman_lc(n=150)
    ref, ds = _load(tmp_path / 'ref', lc=lc), _load(tmp_path / 'f', lc=lc)
    first = ref.fit(**CK).results
    ds.fit(**CK)
    want = ref.fit(extend=True, nsamples=90).results.samples
    with monkeypatch.context() as mp:
        _crash_after(mp, 2)
        with pytest.raises(_Crash):
            ds.fit(extend=True, nsamples=90)
    ck = tmp_path / 'f' / 'checkpoint.pkl'
    assert os.path.isfile(ck)
    assert np.array_equal(ds.fit(**CK).results.samples, first.samples)      # the finished run is still there
    with pytest.raises(RuntimeError, match='nsamples.*the finished draws stay'):
        ds.fit(extend=True, nsamples=80)
    r = ds.fit(extend=True, nsamples=90).results
    assert np.array_equal(r.samples, want) and r.start['checkpoint']['resumes'] == 1
    assert not os.path.isfile(ck)


@pytest.mark.slow
@pytest.mark.parametrize('sampler', ['blackjax-nuts', 'numpyro-nuts'])
def test_fit_extend_posterior(tmp_path, sampler):
    """The added draws alone sample the same posterior as an independent run (two planets in
    RVs, jitter fixed: nearly Gaussian, so the limits are tight), and the ESS grows with them."""
    pri, data, _ = _rv_two_planets()
    pri.update(sigma_w_H=('fixed', 0.), sigma_w_E=('fixed', 0.))
    o = dict(sampler=sampler, nchains=4, nwarmup=300, progress=False)
    ds = osiris.load(priors=pri, out_folder=str(tmp_path / 'f'), **data)
    a = ds.fit(nsamples=300, **o).diagnostics()
    ext = ds.fit(sampler=sampler, extend=True, nsamples=2300)
    b = ext.diagnostics()
    assert np.max(b['rhat']) < 1.01 and np.min(b['ess_bulk']) > 4. * np.min(a['ess_bulk'])
    ref = osiris.load(priors=pri, out_folder=str(tmp_path / 'ref'), **data).fit(nsamples=2000, seed=5, **o)
    d = ref.diagnostics()
    new = ext.results.samples[:, 300:]
    m, s = new.mean(axis=(0, 1)), new.std(axis=(0, 1))
    err = np.hypot(s / np.sqrt(b['ess_bulk'] * 2000. / 2300.), d['sd'] / np.sqrt(d['ess_bulk']))
    assert np.all(np.abs(m - d['mean']) < 4. * err), (m - d['mean']) / err
    assert np.all(np.abs(s / d['sd'] - 1.) < 0.1), s / d['sd']


def test_model_comparison(tmp_path):
    res = _load(tmp_path).fit(sampler='blackjax-nuts', **SHORT)
    out = res.model_comparison(nsamples=4000)
    assert {'bic', 'aic', 'k', 'lnZ_is', 'is_pareto_k'} <= set(out)
    assert np.isfinite(out['lnZ_is']) and os.path.isfile(tmp_path / 'model_comparison.json')


@pytest.mark.slow
@pytest.mark.reference
def test_nested_sampling_evidence_against_dynesty(tmp_path):
    """blackjax-nss: posterior and lnZ against juliet's dynesty on the same fit."""
    juliet = pytest.importorskip('juliet')
    pri = dict(_sampler_priors(), t0_p1=('fixed', T0), q1_V1=('fixed', 0.25), q2_V1=('fixed', 0.3))
    t, y, e = _batman_lc(n=200)
    nss = _load(tmp_path / 'nss', priors=pri, lc=(t, y, e))
    res = nss.fit(sampler='blackjax_nss', n_live_points=400, progress=False)
    assert res.sampler == 'blackjax-nss' and res.results.nested and res.results.lnZ is not None
    tab = res.summary()
    assert np.isclose(tab.meta['lnZ'], res.results.lnZ) and tab.meta['lnZerr'] > 0
    d = res.diagnostics()
    assert d.meta['converged'] and d.meta['ess'] > 400
    jd = juliet.load(priors={k: {'distribution': v[0], 'hyperparameters': v[1]} for k, v in pri.items()},
                     t_lc={'V1': t}, y_lc={'V1': y}, yerr_lc={'V1': e}, out_folder=str(tmp_path / 'dyn'),
                     verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        # Seeded: over 5 seeds each, lnZ scattered by 0.49 (NSS) and 0.59 (dynesty) from run
        # to run, twice their stated errors (0.22), so unseeded the test failed now and then
        # (notes 3.10). Means: NSS 1316.49, dynesty 1316.79. With these seeds 1316.77, 1317.57.
        dyn = jd.fit(sampler='dynesty', n_live_points=400, rstate=np.random.default_rng(0))
    lz, lze = dyn.posteriors['lnZ'], dyn.posteriors['lnZerr']
    assert abs(res.results.lnZ - lz) < 4 * np.hypot(res.results.lnZerr, lze) + 0.1, (res.results.lnZ, lz)
    for k in ('p_p1', 'b_p1', 'a_p1'):
        a, b = res.values(k), np.asarray(dyn.posteriors['posterior_samples'][k])
        assert abs(np.median(a) - np.median(b)) < 0.3 * np.std(b), k
        assert 0.8 < np.std(a) / np.std(b) < 1.25, k
    back = osiris.fit.load(str(tmp_path / 'nss'))
    assert np.isclose(back.summary(save=False).meta['lnZ'], res.results.lnZ)
