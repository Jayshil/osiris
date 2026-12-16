"""Phase 6: transit-timing variations, ``extra_loglikelihood`` and non-linear functions of
radial velocities.

The TTV models are compared with juliet in ``test_models.py``
(``test_ttvs_*_against_juliet``); here a fit recovers injected shifts, and the two
other features are checked against NumPy.
"""
import os
import warnings

import numpy as np
import pytest

import jax.numpy as jnp

import osiris

T0 = 2460000.0
PER = 3.0


def _quiet(f, *a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return f(*a, **kw)


def _load(**kw):
    """``osiris.load`` with the suggested nuisance priors added."""
    try:
        return _quiet(osiris.load, **kw)
    except osiris.MissingPriorError as err:
        if err.problems or len(err.suggested) < len(err.missing):
            raise
        return _quiet(osiris.load, **dict(kw, priors=dict(kw['priors'], **err.suggested)))


# ----------------------------------------------------------------------
# Radial velocities: non-linear functions
# ----------------------------------------------------------------------
def _activity(x, p):
    return p['cact_HARPS'] * x


def _scale(x, p):
    return 1. + p['cscale_HARPS'] * jnp.sin(2. * np.pi * x / 11.)


def _rv_data(seed=0, n=40):
    rng = np.random.default_rng(seed)
    t = np.sort(T0 + rng.uniform(0., 60., n))
    s = rng.normal(0., 1., n)                         # an activity indicator
    return t, s


def _rv_priors():
    return {'P_p1': ('normal', [PER, 1e-4]), 't0_p1': ('normal', [T0, 1e-3]),
            'K_p1': ('uniform', [0., 50.]), 'ecc_p1': ('fixed', 0.), 'omega_p1': ('fixed', 90.),
            'mu_HARPS': ('uniform', [-50., 50.]), 'sigma_w_HARPS': ('loguniform', [0.01, 10.]),
            'cact_HARPS': ('normal', [0., 10.]), 'cscale_HARPS': ('uniform', [-0.5, 0.5])}


def test_rv_non_linear_functions_against_numpy():
    t, s = _rv_data()
    pri = _rv_priors()
    rv = 3. + 20. * np.sin(2 * np.pi * (t - T0) / PER) + np.random.default_rng(1).normal(0, 2., t.size)
    err = np.full(t.size, 2.)
    for f, mult, reg in ((_activity, False, s), (_scale, True, None)):
        nlf = {'HARPS': dict(function=f, multiplicative=mult,
                             **({} if reg is None else {'regressor': reg}))}
        ds = _load(priors=pri, t_rv={'HARPS': t}, y_rv={'HARPS': rv}, yerr_rv={'HARPS': err},
                   non_linear_functions=nlf)
        jm = ds.model()
        x = jm.prior_set.sample(np.random.default_rng(2), 1)[0]
        pv = {k: float(v) for k, v in jm.params(x).items()}
        kep = -pv['K_p1'] * np.sin(2 * np.pi * (t - pv['t0_p1']) / pv['P_p1'])  # circular orbit
        det = kep + pv['mu_HARPS']
        if mult:
            fn = 1. + pv['cscale_HARPS'] * np.sin(2 * np.pi * t / 11.)
            ref = det * fn
        else:
            fn = pv['cact_HARPS'] * s
            ref = det + fn
        c = jm.rv_components(jm.params(x), 'HARPS')
        assert np.allclose(np.asarray(c['function']), fn, atol=1e-12)
        assert np.allclose(np.asarray(c['model']), ref, atol=1e-9)
        var = err ** 2 + pv['sigma_w_HARPS'] ** 2
        ll = -0.5 * np.sum(np.log(2 * np.pi * var) + (rv - ref) ** 2 / var)
        assert np.isclose(float(jm.log_likelihood(x)), ll, rtol=0, atol=1e-8)
    # a function of the wrong length is reported when the dataset is loaded
    with pytest.raises(ValueError, match='HARPS'):
        _load(priors=pri, t_rv={'HARPS': t}, y_rv={'HARPS': rv}, yerr_rv={'HARPS': err},
              non_linear_functions={'HARPS': dict(function=lambda x, p: jnp.ones(3) * p['cact_HARPS'])})


def test_rv_non_linear_function_fit_evaluate_reload(tmp_path):
    t, s = _rv_data(seed=3, n=50)
    rng = np.random.default_rng(4)
    rv = 5. + 15. * -np.sin(2 * np.pi * (t - T0) / PER) + 4. * s + rng.normal(0, 1.5, t.size)
    err = np.full(t.size, 1.5)
    pri = {k: v for k, v in _rv_priors().items() if k != 'cscale_HARPS'}
    nlf = {'HARPS': dict(function=_activity, regressor=s)}
    ds = _load(priors=pri, t_rv={'HARPS': t}, y_rv={'HARPS': rv}, yerr_rv={'HARPS': err},
               non_linear_functions=nlf, out_folder=str(tmp_path))
    res = _quiet(ds.fit, sampler='blackjax-nuts', nchains=2, nwarmup=300, nsamples=300, progress=False)
    c = res.values('cact_HARPS')
    assert abs(np.median(c) - 4.) < 4 * np.std(c)
    # at the data the evaluated model includes the function
    one = {k: float(np.median(res.values(k))) for k in res.model.prior_set.free}
    m1, comp = res.rv.evaluate('HARPS', parameter_values=one, return_components=True)
    assert np.allclose(comp['function'], one['cact_HARPS'] * s, atol=1e-12)
    assert np.allclose(m1, comp['keplerian'] + comp['mu'] + comp['function'], atol=1e-9)
    m = res.rv.evaluate('HARPS', nsamples=100)
    # at new times the function needs its regressor
    tn = np.linspace(t.min(), t.max(), 7)
    with pytest.raises(ValueError, match='NLregressors'):
        res.rv.evaluate('HARPS', t=tn)
    mn, kep = res.rv.evaluate('HARPS', parameter_values=one, t=tn, NLregressors=np.full(7, 2.),
                              return_components=True)
    assert np.allclose(mn, kep['keplerian'] + kep['mu'] + 2. * one['cact_HARPS'], atol=1e-9)
    # plots: the grid needs the regressor, so the model is drawn at the data
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pl = res.plots(N=100)
    pl.full_model_rv()
    pl.plot_rv()
    with pytest.raises(ValueError, match='time grid'):
        pl.full_model_rv(highres=True)
    plt.close('all')
    # reload: the function is needed again
    with pytest.raises(ValueError, match='non-linear functions'):
        osiris.fit.load(str(tmp_path))
    again = osiris.fit.load(str(tmp_path), non_linear_functions={'HARPS': _activity})
    assert np.allclose(again.rv.evaluate('HARPS', nsamples=100), m)


# ----------------------------------------------------------------------
# extra_loglikelihood
# ----------------------------------------------------------------------
def _gaussian_on_k(p):
    """A Gaussian constraint on K (e.g. from another analysis)."""
    return -0.5 * ((p['K_p1'] - 12.) / 0.5) ** 2


def test_extra_loglikelihood(tmp_path):
    t, _ = _rv_data(seed=5, n=30)
    rv = 2. + 12. * -np.sin(2 * np.pi * (t - T0) / PER) + np.random.default_rng(6).normal(0, 3., t.size)
    err = np.full(t.size, 3.)
    pri = {k: v for k, v in _rv_priors().items() if k[:2] != 'cs' and k[:2] != 'ca'}
    data = dict(t_rv={'HARPS': t}, y_rv={'HARPS': rv}, yerr_rv={'HARPS': err})
    plain = _load(priors=pri, **data).model()
    for extra in (_gaussian_on_k, {'loglikelihood': _gaussian_on_k}):
        jm = _load(priors=pri, extra_loglikelihood=extra, **data).model()
        for x in jm.prior_set.sample(np.random.default_rng(7), 5):
            pv = {k: float(v) for k, v in jm.params(x).items()}
            assert np.isclose(float(jm.log_likelihood(x)),
                              float(plain.log_likelihood(x)) + _gaussian_on_k(pv), rtol=0, atol=1e-9)
    with pytest.raises(ValueError, match="'loglikelihood'"):
        _load(priors=pri, extra_loglikelihood={'f': _gaussian_on_k}, **data)
    with pytest.raises(TypeError, match='function'):
        _load(priors=pri, extra_loglikelihood=3., **data)
    with pytest.raises(ValueError, match='scalar'):
        _load(priors=pri, extra_loglikelihood=lambda p: jnp.ones(2) * p['K_p1'], **data)
    with pytest.raises(osiris.MissingPriorError, match='K_p2'):
        _load(priors=pri, extra_loglikelihood=lambda p: p['K_p2'], **data)
    # NumPy code cannot be traced: a clear error before sampling, for every sampler
    from osiris.samplers import run_sampler
    jm = _load(priors=pri, extra_loglikelihood=lambda p: float(np.log(p['K_p1'])), **data).model()
    for sampler in ('blackjax-nuts', 'blackjax-nss'):
        with pytest.raises(TypeError, match='jax.numpy'):
            run_sampler(jm, sampler, progress=False, checkpoint_every=None)
    # a fit: the constraint pulls K; reload needs the function again
    ds = _load(priors=pri, extra_loglikelihood=_gaussian_on_k, out_folder=str(tmp_path), **data)
    res = _quiet(ds.fit, sampler='blackjax-nuts', nchains=2, nwarmup=200, nsamples=200, progress=False)
    k = res.values('K_p1')
    assert abs(np.median(k) - 12.) < 0.5 and np.std(k) < 0.6
    with pytest.raises(ValueError, match='extra_loglikelihood'):
        osiris.fit.load(str(tmp_path))
    again = osiris.fit.load(str(tmp_path), extra_loglikelihood=_gaussian_on_k)
    assert np.allclose(again.values('K_p1'), k)
    with pytest.warns(UserWarning, match='differs'):
        osiris.fit.load(str(tmp_path), extra_loglikelihood=lambda p: 0. * p['K_p1'])
    # another function is another fit
    other = _load(priors=pri, extra_loglikelihood=lambda p: 0. * p['K_p1'], **data)
    assert other.fingerprint() != ds.fingerprint()


# ----------------------------------------------------------------------
# TTVs
# ----------------------------------------------------------------------
TRUE_DT = {0: 0.0020, 1: -0.0030, 2: 0.0012}


def _ttv_times():
    cad = 2. / 1440.
    win = np.arange(-0.15, 0.15, cad)
    return {'V1': T0 + np.concatenate([win, PER + win]), 'V2': T0 + 2 * PER + win}


def _ttv_priors(kind):
    pri = {'p_p1': ('uniform', [0.05, 0.15]), 'b_p1': ('uniform', [0., 0.9]),
           'a_p1': ('uniform', [5., 15.]), 'ecc_p1': ('fixed', 0.), 'omega_p1': ('fixed', 90.),
           'q1_V1_V2': ('uniform', [0., 1.]), 'q2_V1_V2': ('uniform', [0., 1.]),
           'mdilution_V1': ('fixed', 1.), 'mdilution_V2': ('fixed', 1.),
           'mflux_V1': ('normal', [0., 1e-3]), 'mflux_V2': ('normal', [0., 1e-3]),
           'sigma_w_V1': ('fixed', 0.), 'sigma_w_V2': ('fixed', 0.)}
    entries = (('V1', 0), ('V1', 1), ('V2', 2))
    if kind == 'dt':
        pri.update(P_p1=('fixed', PER), t0_p1=('fixed', T0))
        pri.update({f'dt_p1_{i}_{n}': ('uniform', [-0.01, 0.01]) for i, n in entries})
    else:
        pri.update({f'T_p1_{i}_{n}': ('uniform', [T0 + n * PER - 0.01, T0 + n * PER + 0.01])
                    for i, n in entries})
    return pri


def _ttv_dataset(kind, folder=None, sigma=3e-4):
    """Light curves simulated from the osiris model with the shifts ``TRUE_DT``."""
    tt = _ttv_times()
    pri = _ttv_priors(kind)
    flat = {n: np.ones_like(t) for n, t in tt.items()}
    err = {n: np.full_like(t, sigma) for n, t in tt.items()}
    dsim = _load(priors=_ttv_priors('dt'), t_lc=tt, y_lc=flat, yerr_lc=err)
    jm = dsim.model()
    truth = {'p_p1': 0.1, 'b_p1': 0.3, 'a_p1': 9., 'q1_V1_V2': 0.4, 'q2_V1_V2': 0.3,
             'mflux_V1': 0., 'mflux_V2': 0.}
    truth.update({f'dt_p1_{i}_{n}': TRUE_DT[n] for i, n in (('V1', 0), ('V1', 1), ('V2', 2))})
    x = np.array([truth[k] for k in jm.prior_set.free])
    rng = np.random.default_rng(11)
    y = {n: jm.evaluate(x, n)['model'] + rng.normal(0, sigma, tt[n].size) for n in tt}
    return _load(priors=pri, t_lc=tt, y_lc=y, yerr_lc=err, out_folder=folder)


@pytest.mark.parametrize('kind', ['dt', 'T'])
def test_ttv_fit_recovers_shifts(tmp_path, kind):
    ds = _ttv_dataset(kind, folder=str(tmp_path))
    res = _quiet(ds.fit, sampler='blackjax-nuts', nchains=2, nwarmup=300, nsamples=300, progress=False)
    post = res.posteriors['posterior_samples']
    tab = res.summary(save=False)
    rows = {r['name']: r for r in tab}
    for i, n in (('V1', 0), ('V1', 1), ('V2', 2)):
        Tn = np.asarray(post[f'T_p1_{i}_{n}'])
        truth = T0 + n * PER + TRUE_DT[n]
        assert abs(np.median(Tn) - truth) < 4. * np.std(Tn) + 1e-5, (kind, n)
        assert np.std(Tn) < 5e-4
        assert rows[f'T_p1_{i}_{n}']['kind'] == ('derived' if kind == 'dt' else 'fitted')
    if kind == 'T':
        # P and t0: the least-squares line through the transit times of every draw
        Ts = np.stack([np.asarray(post[f'T_p1_{i}_{n}']) for i, n in (('V1', 0), ('V1', 1), ('V2', 2))])
        slope = np.polyfit([0., 1., 2.], Ts, 1)[0]
        assert np.allclose(post['P_p1'], slope, atol=1e-9)
        assert rows['P_p1']['kind'] == 'derived' and rows['t0_p1']['kind'] == 'derived'
        assert np.allclose(res.values('P_p1'), post['P_p1'])
    # posteriors.txt has the derived rows, as juliet's posteriors.dat
    with open(os.path.join(str(tmp_path), 'posteriors.txt')) as f:
        text = f.read()
    assert 'T_p1_V2_2' in text and ('P_p1' in text if kind == 'T' else True)
    # plots and a reload work with the shifted transits
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pl = res.plots(N=100)
    pl.full_model_lc()
    plt.close('all')
    again = osiris.fit.load(str(tmp_path))
    assert np.allclose(again.posteriors['posterior_samples']['T_p1_V1_1'], post['T_p1_V1_1'])


def test_ttv_options_that_raise():
    tt = _ttv_times()
    flat = {n: np.ones_like(t) for n, t in tt.items()}
    err = {n: np.full_like(t, 3e-4) for n, t in tt.items()}
    ds = _load(priors=_ttv_priors('dt'), t_lc=tt, y_lc=flat, yerr_lc=err)
    with pytest.raises(NotImplementedError, match='light_travel_delay'):
        ds.model(light_travel_delay=True, stellar_radius=1.)
    pri = dict(_ttv_priors('dt'), dt_p1_V1_x=('normal', [0., 0.01]))
    with pytest.raises(ValueError, match='transit number'):
        _load(priors=pri, t_lc=tt, y_lc=flat, yerr_lc=err)
