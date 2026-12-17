"""Forward models: ``osiris.load`` with times only and fixed priors, and
``generate_forward_model``.

The forward model must be the model a fit uses: at the same times it is compared
with ``JaxModel.components`` / ``rv_components`` of an ordinary dataset with the same
priors (the arrays the likelihood sees), to rounding. At other times it is compared
with itself at the load times. GP draws and noise are checked statistically.
"""
import warnings

import numpy as np
import pytest

import jax.numpy as jnp

import osiris
from osiris import EclipseMap

T0 = 2460000.0
PER = 3.0


def _quiet(f, *a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return f(*a, **kw)


def _fit_model(fwd_kwargs, y, kind='lc', **options):
    """The JaxModel of an ordinary dataset with the same inputs as a forward one, with
    fluxes or RVs ``y`` ({inst: array}) and errors equal to the forward errors."""
    kw = dict(fwd_kwargs)
    if kind == 'lc':
        t = kw['t_lc']
        kw['y_lc'] = y
        kw['yerr_lc'] = {n: kw.get('yerr_lc', {}).get(n, np.full(np.size(v), 1e-4)) for n, v in t.items()}
    else:
        t = kw['t_rv']
        kw['y_rv'] = y
        kw['yerr_rv'] = {n: kw.get('yerr_rv', {}).get(n, np.full(np.size(v), 1.)) for n, v in t.items()}
    return _quiet(osiris.load, **kw).model(**options)


def _pv(model):
    return model.params(jnp.zeros(0))


# ----------------------------------------------------------------------
# Light curves
# ----------------------------------------------------------------------
def _nl_mult(x, p):
    return 1. + p['cslope'] * (x - T0)


def _lc_kwargs(n=400, seed=0):
    """Two light curves: one with a linear model, a ramp and a multiplicative function
    of time, the other supersampled; shared radius ratio, a group for the limb darkening,
    two planets."""
    rng = np.random.default_rng(seed)
    ta = np.linspace(T0 + 0.3, T0 + 0.7, n)
    tb = np.linspace(T0 + 3.3, T0 + 3.7, n // 2)
    X = np.c_[rng.normal(size=n), np.linspace(-1, 1, n)]
    pri = {'P_p1': PER, 't0_p1': T0 + 0.5, 'a_p1': 9.5, 'b_p1': 0.35, 'p_p1': 0.11,
           'ecc_p1': 0.1, 'omega_p1': 80.,
           'P_p2': 7.1, 't0_p2': T0 + 0.62, 'a_p2': 17., 'b_p2': 0.2, 'p_p2': 0.05,
           'ecc_p2': ('fixed', 0.), 'omega_p2': ('fixed', 90.),
           'q1_G': 0.35, 'q2_G': 0.28,
           'mdilution_A': 1., 'mdilution_B': 0.95, 'mflux_A': 2e-4, 'mflux_B': -1e-4,
           'sigma_w_A': 150., 'sigma_w_B': 300.,
           'theta0_A': 3e-4, 'theta1_A': -6e-4, 'rampamp_A': 2e-3, 'ramptau_A': 0.05, 'cslope': 0.02}
    return dict(priors=pri, t_lc={'A': ta, 'B': tb}, linear_regressors_lc={'A': X},
                groups={'G': ['A', 'B']}, standardise_lm=True,
                non_linear_functions={'A': {'function': _nl_mult, 'multiplicative': True}},
                lc_instrument_supersamp=['B'], lc_n_supersamp=[7], lc_exptime_supersamp=[0.0204],
                yerr_lc={'A': np.full(n, 3e-4)})


def test_light_curve_model_is_the_fit_model():
    kw = _lc_kwargs()
    ds = _quiet(osiris.load, **kw)
    assert ds.forward and set(ds.models) == {'A', 'B'}
    out = ds.generate_forward_model(return_components=True)
    m = _fit_model(kw, {n: v['model'] for n, v in out.items()})
    pv = _pv(m)
    for n in ('A', 'B'):
        c = m.components(pv, n)
        np.testing.assert_allclose(out[n]['model'], np.asarray(c['model']), rtol=0, atol=1e-15)
        np.testing.assert_array_equal(out[n]['model'], out[n]['deterministic'])     # no GP, no noise
        assert not np.allclose(out[n]['p1'], 1.)
        np.testing.assert_allclose(out[n]['transit'], out[n]['p1'] + out[n]['p2'] - 1., atol=1e-15)
    a = out['A']
    assert not np.allclose(a['p2'], 1.) and np.allclose(out['B']['p2'], 1.)    # p2 transits in A only
    assert {'lm', 'ramp', 'function'} <= set(a) and 'lm' not in out['B']
    # the composition, by hand: ((D M + 1 - D) / (1 + D mflux) + lm) * ramp * f
    dil = (a['transit'] + 0.) / (1. + 2e-4)
    np.testing.assert_allclose(a['model'], (dil + a['lm']) * a['ramp'] * a['function'], rtol=1e-14)
    ta = kw['t_lc']['A']
    np.testing.assert_allclose(a['ramp'], 1. + 2e-3 * np.exp(-(ta - ta[0]) / 0.05), rtol=1e-14)
    np.testing.assert_allclose(a['function'], 1. + 0.02 * (ta - T0), rtol=1e-14)
    X = kw['linear_regressors_lc']['A']
    Xs = (X - X.mean(0)) / X.std(0)                     # standardise_lm
    np.testing.assert_allclose(a['lm'], Xs @ [3e-4, -6e-4], atol=1e-18)
    # without return_components: the models alone
    plain = ds.generate_forward_model()
    assert set(plain) == {'A', 'B'}
    np.testing.assert_array_equal(plain['A'], a['model'])


def test_new_times_match_the_load_times():
    kw = _lc_kwargs()
    ds = _quiet(osiris.load, **kw)
    full = ds.generate_forward_model(return_components=True)
    idx = np.arange(5, 400, 3)[::-1]                    # a subset, in reverse order
    X = kw['linear_regressors_lc']['A'][idx]            # the regressors as given to load
    new = ds.generate_forward_model(times={'A': kw['t_lc']['A'][idx]}, linear_regressors={'A': X},
                                    return_components=True)
    for k in ('model', 'transit', 'p1', 'lm', 'ramp', 'function'):
        np.testing.assert_allclose(new['A'][k], full['A'][k][idx], rtol=0, atol=1e-15, err_msg=k)
    np.testing.assert_array_equal(new['B']['model'], full['B']['model'])      # not given: unchanged
    # supersampled instrument at a finer grid: the same function of time
    tb = np.linspace(T0 + 3.3, T0 + 3.7, 2000)
    fine = ds.generate_forward_model(times={'B': tb})['B']
    np.testing.assert_allclose(np.interp(kw['t_lc']['B'], tb, fine), full['B']['model'], atol=2e-6)


def test_eclipse_phase_curve_options_and_t_secondary():
    t = np.linspace(T0 + 1.0, T0 + 2.0, 300)
    pri = {'P_p1': PER, 't0_p1': T0, 'a_p1': 6., 'b_p1': 0.3, 'p_p1': 0.1, 'ecc_p1': 0., 'omega_p1': 90.,
           'q1_M': 0.2, 'q2_M': 0.3, 'fp_p1': 1e-3, 'C1_p1': 4e-4, 'D1_p1': 1e-4,
           'mdilution_M': 1., 'mflux_M': 0., 'sigma_w_M': 0.}
    ds = _quiet(osiris.load, priors=pri, t_lc={'M': t})
    with pytest.raises(osiris.MissingPriorError) as e:
        ds.generate_forward_model()
    assert e.value.suggested['t_secondary_p1'] == ('fixed', pytest.approx(T0 + PER / 2, abs=1e-9))
    out = ds.generate_forward_model(light_travel_delay=True, stellar_radius=1.)
    m = _quiet(osiris.load, priors=pri, t_lc={'M': t}, y_lc={'M': out['M']},
               yerr_lc={'M': np.full(t.size, 1e-4)}).model(light_travel_delay=True, stellar_radius=1.)
    np.testing.assert_allclose(out['M'], np.asarray(m.components(_pv(m), 'M')['model']), atol=1e-15)
    ds2 = _quiet(osiris.load, priors=dict(pri, t_secondary_p1=T0 + PER / 2), t_lc={'M': t})
    o2 = ds2.generate_forward_model()['M']
    assert np.ptp(o2) > 1e-3 and abs(np.max(o2) - np.max(out['M'])) < 1e-5     # delay of ~20 s only


def test_eclipse_map_at_new_times():
    t = np.linspace(T0 + 0.33, T0 + 0.48, 300)
    pri = {'P_p1': 0.813474, 't0_p1': T0, 'a_p1': 4.86, 'b_p1': 0.67, 'p_p1': 0.158, 'ecc_p1': 0.,
           'omega_p1': 90., 'pix_p1': 2e-3, 'mdilution_LRS': 1., 'mflux_LRS': 0., 'sigma_w_LRS': 0.}
    em = EclipseMap(lmax=1, npix=4)
    ds = _quiet(osiris.load, priors=pri, t_lc={'LRS': t}, planet_map=em)
    full = ds.generate_forward_model()['LRS']
    m = _quiet(osiris.load, priors=pri, t_lc={'LRS': t}, y_lc={'LRS': full}, yerr_lc={'LRS': np.full(t.size, 1e-4)},
               planet_map=em).model()
    np.testing.assert_allclose(full, np.asarray(m.components(_pv(m), 'LRS')['model']), atol=1e-15)
    assert np.ptp(full) > 1e-3                          # the eclipse is there
    sub = ds.generate_forward_model(times={'LRS': t[::4]})['LRS']
    np.testing.assert_allclose(sub, full[::4], atol=1e-15)


# ----------------------------------------------------------------------
# Radial velocities
# ----------------------------------------------------------------------
def _nl_add(x, p):
    return p['cact_H'] * x


def _rv_kwargs(seed=0):
    rng = np.random.default_rng(seed)
    th = np.sort(T0 + rng.uniform(0., 80., 40))
    te = np.sort(T0 + rng.uniform(20., 100., 30))
    act = rng.normal(size=40)
    pri = {'P_p1': PER, 't0_p1': T0 + 0.5, 'K_p1': 12., 'ecc_p1': 0.2, 'omega_p1': 40.,
           'P_p2': 21., 't0_p2': T0 + 3., 'K_p2': 7., 'secosomega_p2': 0.1, 'sesinomega_p2': -0.2,
           'mu_H': 3., 'mu_E': -4., 'sigma_w_H': 1.5, 'sigma_w_E': 0.5,
           'rv_intercept': 0., 'rv_slope': 0.05, 'rv_quad': -1e-3, 'theta0_E': 2., 'cact_H': 1.2}
    return dict(priors=pri, t_rv={'H': th, 'E': te}, linear_regressors_rv={'E': np.linspace(-1, 1, 30)},
                non_linear_functions={'H': {'function': _nl_add, 'regressor': act}},
                yerr_rv={'H': np.full(40, 2.)})


def test_rv_model_is_the_fit_model():
    kw = _rv_kwargs()
    ds = _quiet(osiris.load, **kw)
    out = ds.generate_forward_model(return_components=True)
    m = _fit_model(kw, {n: v['model'] for n, v in out.items()}, kind='rv')
    pv = _pv(m)
    tall = np.r_[kw['t_rv']['H'], kw['t_rv']['E']]
    ta = 0.5 * (tall.min() + tall.max())
    assert m.ta == ta                                   # as fit's default (middle of the RV times)
    for n in ('H', 'E'):
        np.testing.assert_allclose(out[n]['model'], np.asarray(m.rv_components(pv, n)['model']), atol=1e-12)
        o = out[n]
        s = o['keplerian'] + o['trend'] + o['mu'] + o.get('lm', 0.) + o.get('function', 0.)
        np.testing.assert_allclose(o['model'], s, atol=1e-12)
        np.testing.assert_allclose(o['keplerian'], o['p1'] + o['p2'], atol=1e-12)
        dt = kw['t_rv'][n] - ta
        np.testing.assert_allclose(o['trend'], 0.05 * dt - 1e-3 * dt ** 2, atol=1e-12)
    # new times: a non-linear function of another regressor needs it; the linear model too
    idx = np.arange(0, 40, 2)
    with pytest.raises(ValueError, match='non_linear_regressors'):
        ds.generate_forward_model(times={'H': kw['t_rv']['H'][idx]})
    new = ds.generate_forward_model(times={'H': kw['t_rv']['H'][idx]},
                                    non_linear_regressors={'H': kw['non_linear_functions']['H']['regressor'][idx]})
    np.testing.assert_allclose(new['H'], out['H']['model'][idx], atol=1e-12)
    with pytest.raises(ValueError, match='linear_regressors'):
        ds.generate_forward_model(times={'E': kw['t_rv']['E'][:5]})


# ----------------------------------------------------------------------
# GPs and noise
# ----------------------------------------------------------------------
def _gp_kwargs():
    rng = np.random.default_rng(3)
    t = np.linspace(T0, T0 + 2., 60)
    G = rng.uniform(0., 5., 60)                         # not sorted, not the time
    pri = {'mu_R': 0., 'sigma_w_R': 0.3, 'K_p1': 0., 'P_p1': PER, 't0_p1': T0, 'ecc_p1': 0., 'omega_p1': 90.,
           'GP_sigma_R': 2., 'GP_rho_R': 0.8}
    return dict(priors=pri, t_rv={'R': t}, GP_regressors_rv={'R': G}, yerr_rv={'R': np.full(60, 0.4)})


def test_gp_draws_and_order():
    kw = _gp_kwargs()
    ds = _quiet(osiris.load, **kw)
    assert not np.array_equal(ds.index_rv['R'], np.arange(60))     # sorted by the GP regressor inside
    o = ds.generate_forward_model(return_components=True, seed=4)['R']
    np.testing.assert_array_equal(o['model'], o['deterministic'] + o['gp'])
    o2 = ds.generate_forward_model(return_components=True, seed=4)['R']
    np.testing.assert_array_equal(o['gp'], o2['gp'])                    # seeded
    assert not np.allclose(ds.generate_forward_model(seed=5)['R'], o['model'])
    assert np.array_equal(ds.generate_forward_model(gp=False)['R'], o['deterministic'])
    # in the order given: the draw at the load inputs equals the draw at the same inputs
    # given (sorted) as new times; permuting them permutes the draw
    t, G = kw['t_rv']['R'], kw['GP_regressors_rv']['R']
    s = np.argsort(G)
    a = ds.generate_forward_model(times={'R': t[s]}, GP_regressors={'R': G[s]}, seed=4,
                                  return_components=True)['R']['gp']
    np.testing.assert_allclose(a, o['gp'][s], atol=1e-12)
    # covariance of the draws: the Matern-3/2 kernel of the GP inputs
    draws = np.array([ds.generate_forward_model(return_components=True, seed=k)['R']['gp'] for k in range(3000)])
    r = np.abs(G[:, None] - G[None, :]) * np.sqrt(3.) / 0.8
    K = 4. * (1. + r) * np.exp(-r)
    C = np.cov(draws.T)
    assert np.max(np.abs(C - K)) < 0.25 * 4.            # Monte Carlo: sd ~ 4 sqrt(2/3000) = 0.1
    assert abs(np.mean(np.diag(C)) - 4.) < 0.3
    assert np.abs(draws.mean()) < 0.1


def test_light_curve_gp_ppm_and_noise():
    t = np.linspace(T0, T0 + 1., 20000)
    rng = np.random.default_rng(0)
    Gm = rng.normal(size=(t.size, 2))                   # george squared exponential on two inputs
    pri = {'mdilution_W': 1., 'mflux_W': 0., 'sigma_w_W': 300., 'GP_sigma_W': 500.,
           'GP_alpha0_W': 1., 'GP_alpha1_W': 1.}
    ds = _quiet(osiris.load, priors=pri, t_lc={'W': t[:300]}, GP_regressors_lc={'W': Gm[:300]},
                yerr_lc={'W': np.full(300, 4e-4)})
    o = ds.generate_forward_model(return_components=True, noise=True)['W']
    np.testing.assert_array_equal(o['deterministic'], 1.)                # nothing but the level
    assert 2e-4 < np.std(o['gp']) < 9e-4                               # 500 ppm
    np.testing.assert_allclose(o['model'], 1. + o['gp'] + o['noise'], atol=1e-15)
    # white noise: yerr and sigma_w (ppm) in quadrature
    ds2 = _quiet(osiris.load, priors={'mdilution_W': 1., 'mflux_W': 0., 'sigma_w_W': 300.}, t_lc={'W': t},
                 yerr_lc={'W': np.full(t.size, 4e-4)})
    n = ds2.generate_forward_model(noise=True, return_components=True)['W']['noise']
    assert abs(np.std(n) / 5e-4 - 1.) < 0.02 and abs(np.mean(n)) < 2e-5
    ds3 = _quiet(osiris.load, priors={'mdilution_W': 1., 'mflux_W': 0., 'sigma_w_W': 300.}, t_lc={'W': t})
    n3 = ds3.generate_forward_model(noise=True, return_components=True)['W']['noise']
    assert abs(np.std(n3) / 3e-4 - 1.) < 0.02                         # no yerr: the jitter alone
    # at new times, errors given to load must be given again
    with pytest.raises(ValueError, match='yerr'):
        ds2.generate_forward_model(times={'W': t[:10]}, noise=True)
    n4 = ds2.generate_forward_model(times={'W': t[:10]}, yerr={'W': np.zeros(10)}, noise=True,
                                    return_components=True)['W']['noise']
    assert n4.shape == (10,)


# ----------------------------------------------------------------------
# Inputs and errors
# ----------------------------------------------------------------------
def test_forward_dataset_errors(tmp_path):
    kw = _lc_kwargs()
    pri = kw['priors']
    with pytest.raises(ValueError, match=r"every parameter fixed.*\['b_p1', 'p_p1'\]"):
        _quiet(osiris.load, **dict(kw, priors=dict(pri, p_p1=('uniform', [0.1, 0.2]), b_p1=('normal', [0.3, 0.1]))))
    # missing priors: fixed suggestions
    less = {k: v for k, v in pri.items() if k not in ('sigma_w_B', 'mflux_B', 'theta1_A')}
    with pytest.raises(osiris.MissingPriorError) as e:
        _quiet(osiris.load, **dict(kw, priors=less))
    assert e.value.suggested == {'sigma_w_B': ('fixed', 0.), 'mflux_B': ('fixed', 0.),
                                 'theta1_A': ('fixed', 0.)}
    with pytest.raises(ValueError, match='out_folder'):
        _quiet(osiris.load, **dict(kw, out_folder=str(tmp_path / 'f')))
    ds = _quiet(osiris.load, **kw)
    with pytest.raises(ValueError, match='generate_forward_model'):
        ds.fit()
    with pytest.raises(ValueError, match='no data to save'):
        ds.save(str(tmp_path))
    with pytest.raises(TypeError, match='nchains'):
        ds.generate_forward_model(nchains=2)
    with pytest.raises(ValueError, match='only for instruments given new times'):
        ds.generate_forward_model(linear_regressors={'A': np.zeros((400, 2))})
    with pytest.raises(ValueError, match='has a linear model'):
        ds.generate_forward_model(times={'A': kw['t_lc']['A'][:5]})
    with pytest.raises(ValueError, match='shape'):
        ds.generate_forward_model(times={'A': kw['t_lc']['A'][:5]}, linear_regressors={'A': np.zeros((5, 3))})
    with pytest.raises(ValueError, match='no linear model'):
        ds.generate_forward_model(times={'B': kw['t_lc']['B'][:5]}, linear_regressors={'B': np.zeros(5)})
    with pytest.raises(ValueError, match='unknown instrument'):
        ds.generate_forward_model(times={'C': np.zeros(3)})
    with pytest.raises(ValueError, match='non-finite'):
        ds.generate_forward_model(times={'B': np.array([T0, np.nan])})
    t = kw['t_lc']['A'].copy()
    t[3] = np.nan
    with pytest.raises(ValueError, match='non-finite'):
        _quiet(osiris.load, **dict(kw, t_lc={'A': t, 'B': kw['t_lc']['B']}))
    with pytest.raises(ValueError, match='yerr_lc'):
        _quiet(osiris.load, **dict(kw, yerr_lc={'Z': np.ones(3)}))
    # parameters a fit would reject
    bad = _quiet(osiris.load, **dict(kw, priors=dict(pri, b_p1=1.2)))
    with pytest.raises(ValueError, match=r"outside the model of \['A', 'B'\]"):
        bad.generate_forward_model()
    # an ordinary dataset has no forward model
    rng = np.random.default_rng(0)
    real = _quiet(osiris.load, priors=pri, t_lc=kw['t_lc'], linear_regressors_lc=kw['linear_regressors_lc'],
                  y_lc={n: 1. + 1e-4 * rng.normal(size=np.size(v)) for n, v in kw['t_lc'].items()},
                  yerr_lc={n: np.full(np.size(v), 1e-4) for n, v in kw['t_lc'].items()},
                  groups=kw['groups'], non_linear_functions=kw['non_linear_functions'])
    assert not real.forward
    with pytest.raises(ValueError, match='forward-model datasets'):
        real.generate_forward_model()


def test_numbers_are_fixed_priors():
    from osiris.priors import normalise_priors
    assert normalise_priors({'a': 2, 'b': np.float64(0.5), 'c': ('fixed', 1.)}) == {
        'a': {'distribution': 'fixed', 'hyperparameters': 2.},
        'b': {'distribution': 'fixed', 'hyperparameters': 0.5},
        'c': {'distribution': 'fixed', 'hyperparameters': 1.}}
    with pytest.raises(ValueError, match='not understood'):
        normalise_priors({'a': True})


# ----------------------------------------------------------------------
# Injection and recovery
# ----------------------------------------------------------------------
@pytest.mark.slow
def test_injection_recovery():
    t = np.linspace(T0 + 0.35, T0 + 0.65, 600)
    truth = {'P_p1': PER, 't0_p1': T0 + 0.5, 'a_p1': 9.5, 'b_p1': 0.3, 'p_p1': 0.11, 'ecc_p1': 0.,
             'omega_p1': 90., 'q1_TS': 0.35, 'q2_TS': 0.3, 'mdilution_TS': 1., 'mflux_TS': 1e-4,
             'sigma_w_TS': 200., 'theta0_TS': 5e-4}
    x = np.linspace(-1., 1., t.size)
    sim = _quiet(osiris.load, priors=truth, t_lc={'TS': t}, linear_regressors_lc={'TS': x},
                 yerr_lc={'TS': np.full(t.size, 300e-6)})
    y = sim.generate_forward_model(noise=True, seed=11)['TS']
    pri = dict(truth, p_p1=('uniform', [0.05, 0.2]), b_p1=('uniform', [0., 1.]), a_p1=('uniform', [5., 15.]),
               mflux_TS=('normal', [0., 0.01]), sigma_w_TS=('loguniform', [1., 2000.]),
               theta0_TS=('normal', [0., 0.01]), t0_p1=('normal', [T0 + 0.5, 0.01]))
    ds = _quiet(osiris.load, priors=pri, t_lc={'TS': t}, y_lc={'TS': y}, yerr_lc={'TS': np.full(t.size, 300e-6)},
                linear_regressors_lc={'TS': x})
    res = ds.fit(nchains=2, nwarmup=300, nsamples=300, progress=False)
    post = res.posteriors['posterior_samples']
    for k in ('p_p1', 'b_p1', 'a_p1', 't0_p1', 'theta0_TS', 'mflux_TS'):
        assert abs(np.median(post[k]) - truth[k]) < 4. * np.std(post[k]), k


# ----------------------------------------------------------------------
# results.lc / results.rv evaluate at new times: the same model (JaxModel.inputs)
# ----------------------------------------------------------------------
def _results(ds):
    """``results.lc``, ``results.rv`` of a dataset without a fit (for ``parameter_values``)."""
    from types import SimpleNamespace
    from osiris.evaluate import LCModel, RVModel
    fit = SimpleNamespace(model=ds.model(), dataset=ds, evaluator=SimpleNamespace(seed=0))
    return fit.model, (LCModel(fit) if fit.model.names else None), (RVModel(fit) if fit.model.rv_names else None)


def test_evaluate_at_new_times_is_the_fit_model():
    kw = _lc_kwargs()
    fwd = _quiet(osiris.load, **kw)
    truth = fwd.generate_forward_model(return_components=True)
    pri = dict(kw['priors'], p_p1=('uniform', [0.05, 0.2]))           # one free parameter
    ds = _quiet(osiris.load, **dict(kw, priors=pri, y_lc={n: v['model'] for n, v in truth.items()},
                                    yerr_lc={n: np.full(np.size(v), 1e-4) for n, v in kw['t_lc'].items()}))
    m, lc, _ = _results(ds)
    idx = np.arange(7, 400, 5)
    tA, XA = kw['t_lc']['A'][idx], kw['linear_regressors_lc']['A'][idx]
    pv = {'p_p1': 0.11}
    mod, comps = lc.evaluate('A', parameter_values=pv, t=tA, LMregressors=XA, return_components=True)
    np.testing.assert_allclose(mod, truth['A']['model'][idx], atol=1e-15)
    for k in ('transit', 'p1', 'p2', 'lm', 'ramp', 'function'):
        np.testing.assert_allclose(comps[k], truth['A'][k][idx], atol=1e-15, err_msg=k)
    # = components on JaxModel.inputs, directly
    d = m.inputs('A', tA, X=(XA - ds.lm_stats['A'][:, 0]) / ds.lm_stats['A'][:, 1], N=tA)
    np.testing.assert_allclose(mod, np.asarray(m.components(m.params(jnp.array([0.11])), 'A', d)['model']),
                               atol=1e-15)
    # planet only (dilution and offset, no systematics): no regressors needed
    tr = lc.evaluate('A', parameter_values=pv, t=tA, evaluate_transit=True)
    np.testing.assert_allclose(tr, truth['A']['transit'][idx] / (1. + 2e-4), atol=1e-15)
    # supersampled instrument
    tB = kw['t_lc']['B'][::3]
    np.testing.assert_allclose(lc.evaluate('B', parameter_values=pv, t=tB), truth['B']['model'][::3], atol=1e-15)


def test_evaluate_new_times_of_the_same_length():
    """A second evaluate at other times of the same number of points gives the model there
    (the compiled function once kept the first times)."""
    kw = _rv_kwargs()
    fwd = _quiet(osiris.load, **kw)
    truth = fwd.generate_forward_model()
    pri = dict(kw['priors'], K_p1=('uniform', [0., 50.]))
    ds = _quiet(osiris.load, **dict(kw, priors=pri, y_rv=truth,
                                    yerr_rv={n: np.ones(np.size(v)) for n, v in kw['t_rv'].items()}))
    _, _, rv = _results(ds)
    act = kw['non_linear_functions']['H']['regressor']
    first = rv.evaluate('H', parameter_values={'K_p1': 12.}, t=kw['t_rv']['H'][:20], NLregressors=act[:20])
    second = rv.evaluate('H', parameter_values={'K_p1': 12.}, t=kw['t_rv']['H'][20:], NLregressors=act[20:])
    np.testing.assert_allclose(first, truth['H'][:20], atol=1e-12)
    np.testing.assert_allclose(second, truth['H'][20:], atol=1e-12)
    np.testing.assert_allclose(rv.evaluate('H', parameter_values={'K_p1': 12.}), truth['H'], atol=1e-12)
    kl = _lc_kwargs()
    tl = _quiet(osiris.load, **kl).generate_forward_model()
    dl = _quiet(osiris.load, **dict(kl, priors=dict(kl['priors'], p_p1=('uniform', [0.05, 0.2])), y_lc=tl,
                                    yerr_lc={n: np.full(np.size(v), 1e-4) for n, v in kl['t_lc'].items()}))
    _, lc, _ = _results(dl)
    tb = kl['t_lc']['B']
    a = lc.evaluate('B', parameter_values={'p_p1': 0.11}, t=tb[:100])
    b = lc.evaluate('B', parameter_values={'p_p1': 0.11}, t=tb[100:])
    np.testing.assert_allclose(a, tl['B'][:100], atol=1e-15)
    np.testing.assert_allclose(b, tl['B'][100:], atol=1e-15)


def test_evaluate_map_outside_the_fit_windows():
    """``parameter_values`` whose eclipse leaves the fit's windows: computed without windows."""
    t = np.linspace(T0 + 0.33, T0 + 0.48, 300)
    pri = {'P_p1': 0.813474, 't0_p1': ('normal', [T0, 0.0005]), 'a_p1': 4.86, 'b_p1': 0.67, 'p_p1': 0.158,
           'ecc_p1': 0., 'omega_p1': 90., 'pix_p1': 2e-3, 'mdilution_LRS': 1., 'mflux_LRS': 0., 'sigma_w_LRS': 0.}
    em = EclipseMap(lmax=1, npix=4)
    ds = _quiet(osiris.load, priors=pri, t_lc={'LRS': t}, y_lc={'LRS': np.ones_like(t)},
                yerr_lc={'LRS': np.full(t.size, 1e-4)}, planet_map=em)
    m, lc, _ = _results(ds)
    tn = np.linspace(T0 + 0.25, T0 + 0.56, 400)
    for t0 in (T0, T0 + 0.04):                           # inside the windows, and far outside
        got = lc.evaluate('LRS', parameter_values={'t0_p1': t0}, t=tn)
        pv = m.params(jnp.array([t0]))
        exact = np.asarray(m.dilute(pv, 'LRS', m.planet_model(pv, 'LRS', jnp.asarray(tn))))     # no windows
        np.testing.assert_allclose(got, exact, atol=1e-12)
    windowed = np.asarray(m.components(pv, 'LRS', m.inputs('LRS', tn))['model'])
    assert np.max(np.abs(windowed - exact)) > 1e-4                   # the windows alone would be wrong there
