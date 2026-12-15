"""Phase 0 checks of the moved modules (until the jstark tests are ported):
imports, priors, the model of two light curves, gradients, batman, a short NUTS run."""
import numpy as np
import pytest

import jax
import jax.numpy as jnp

import osiris
from osiris import JaxModel, PriorSet, run_sampler
from osiris.io import read_prior_file
from osiris.priors import check_name, normalise_priors, priors_to_text
from osiris.samplers import sampler_name, check_run


def test_float64():
    assert jax.config.jax_enable_x64
    assert jnp.asarray(2459000.123456789).dtype == jnp.float64


def test_prior_transforms_against_scipy():
    from scipy import stats
    pri = normalise_priors({
        'a': ('uniform', [-1., 3.]), 'b': ('loguniform', [1e-3, 10.]), 'c': ('normal', [2., 0.5]),
        'd': ('beta', [2., 5.]), 'e': ('truncatednormal', [0., 1., -0.5, 2.]),
        'f': ('lognormal', [3., 1.]), 'g': ('fixed', 4.2)})
    ps = PriorSet(pri)
    assert ps.free == list('abcdef') and ps.fixed == {'g': 4.2}
    s2 = np.log1p((1. / 3.) ** 2)
    ref = [stats.uniform(-1., 4.), stats.loguniform(1e-3, 10.), stats.norm(2., 0.5), stats.beta(2., 5.),
           stats.truncnorm(-0.5, 2.), stats.lognorm(np.sqrt(s2), scale=np.exp(np.log(3.) - 0.5 * s2))]
    rng = np.random.default_rng(1)
    for x in ps.sample(rng, 20):
        lp = float(ps.log_prior(jnp.asarray(x)))
        assert lp == pytest.approx(sum(r.logpdf(v) for r, v in zip(ref, x)), rel=1e-10, abs=1e-10)
        z = ps.unconstrain(x)
        np.testing.assert_allclose(np.asarray(ps.constrain(jnp.asarray(z))[0]), x, rtol=1e-10, atol=1e-12)


def test_prior_file_round_trip(tmp_path):
    pri = normalise_priors({'P_p1': ('fixed', 3.5), 't0_p1': ('normal', [2459000.1, 1e-3]),
                            'q1_A': ('uniform', [0., 1.]), 'sigma_w_A': ('loguniform', [0.1, 1e4]),
                            'e1': ('truncatednormal', [0., 1., -1., 1.]), 'e2': ('exponential', [2.])})
    path = tmp_path / 'priors.txt'
    path.write_text('# comment\n\n' + priors_to_text(pri) + 'sigma_w_rv_HARPS loguniform 0.1,10\n')
    back = read_prior_file(path)
    assert list(back) == list(pri) + ['sigma_w_HARPS']
    for k, v in pri.items():
        assert back[k]['distribution'] == v['distribution']
        np.testing.assert_allclose(np.atleast_1d(back[k]['hyperparameters']),
                                   np.atleast_1d(v['hyperparameters']), rtol=1e-15)
    assert normalise_priors(str(path)) == back


def test_instrument_names():
    for ok in ('TESS', 'NRS1', 'V4a'):
        assert check_name(ok) == ok
    for bad in ('NRS_1', 'NRS-1', '1V', 'p1', 'q1', 'theta0', 'mu', ''):
        with pytest.raises(ValueError):
            check_name(bad)


def test_sampler_names():
    assert sampler_name('BlackJAX_NUTS') == 'blackjax-nuts'
    assert sampler_name('numpyro_nuts') == 'numpyro-nuts'
    assert sampler_name('blackjax-nss') == 'blackjax-nss'
    assert sampler_name('dynesty') is None
    with pytest.raises(ValueError):
        check_run('dynesty', {})
    with pytest.raises(TypeError):
        check_run('blackjax-nuts', {'nlive': 100})


# ----------------------------------------------------------------------
P, T0, A, B, RP = 3.5, 2459000.2, 9., 0.3, 0.1
Q1, Q2 = 0.4, 0.3


def _two_instruments(seed=0, noise=200e-6):
    """Instrument A: transit with a linear regressor; B: transit with a ramp. Shared p and P."""
    rng = np.random.default_rng(seed)
    pri = normalise_priors({
        'P_p1': ('fixed', P), 't0_p1': ('normal', [T0, 0.01]), 'a_p1': ('uniform', [5., 15.]),
        'b_p1': ('uniform', [0., 1.]), 'p_p1_A_B': ('uniform', [0.05, 0.2]),
        'ecc_p1': ('fixed', 0.), 'omega_p1': ('fixed', 90.),
        'q1_A_B': ('uniform', [0., 1.]), 'q2_A_B': ('uniform', [0., 1.]),
        'mdilution_A': ('fixed', 1.), 'mdilution_B': ('fixed', 1.),
        'mflux_A': ('normal', [0., 0.1]), 'mflux_B': ('normal', [0., 0.1]),
        'sigma_w_A': ('loguniform', [0.1, 1e4]), 'sigma_w_B': ('loguniform', [0.1, 1e4]),
        'theta0_A': ('uniform', [-0.01, 0.01]),
        'rampamp_B': ('uniform', [-0.01, 0.01]), 'ramptau_B': ('loguniform', [1e-3, 0.1])})
    data = {}
    for n, t0 in (('A', T0), ('B', T0 + 2 * P)):
        t = np.linspace(t0 - 0.15, t0 + 0.15, 300)
        data[n] = dict(t=t, y=np.ones_like(t), e=np.full_like(t, noise))
    data['A']['X'] = rng.standard_normal((300, 1))
    model = JaxModel(data, pri, ld_laws='quadratic')
    truth = dict(t0_p1=T0, a_p1=A, b_p1=B, p_p1_A_B=RP, q1_A_B=Q1, q2_A_B=Q2, mflux_A=0., mflux_B=0.,
                 sigma_w_A=10., sigma_w_B=10., theta0_A=1e-3, rampamp_B=2e-3, ramptau_B=0.02)
    x = np.array([truth[k] for k in model.prior_set.free])
    for n in data:
        data[n]['y'] = np.asarray(model.evaluate(x, n)['model']) + noise * rng.standard_normal(300)
    return JaxModel(data, pri, ld_laws='quadratic'), x


def test_model_of_two_instruments():
    model, x = _two_instruments()
    assert model.config['A']['transit'] and model.config['B']['transit']
    assert model.config['A']['planets'][0]['p'] == 'p_p1_A_B'
    assert model.config['B']['ramp'] == ['rampamp_B', 'ramptau_B']
    pv = model.params(jnp.asarray(x))
    ll = 0.
    for n in ('A', 'B'):
        c = {k: np.asarray(v) for k, v in model.components(pv, n).items()}
        d = model.data[n]
        y, X, t = (np.asarray(d[k]) for k in ('y', 'X', 't'))
        expect = c['planet'] + (X @ [1e-3] if n == 'A' else 0.)
        if n == 'B':
            expect = expect * (1. + 2e-3 * np.exp(-(t - t.min()) / 0.02))
        np.testing.assert_allclose(c['model'], expect, rtol=0, atol=1e-15)
        var = np.asarray(d['e']) ** 2 + 1e-10
        ll += -0.5 * np.sum(np.log(2 * np.pi * var) + (y - c['model']) ** 2 / var)
    assert float(model.log_likelihood(x)) == pytest.approx(ll, rel=1e-12)
    # juliet's rejections: b > 1 + p
    xb = x.copy()
    xb[model.prior_set.free.index('b_p1')] = 1.2
    assert float(model.log_likelihood(xb)) == -np.inf


def test_gradient_against_finite_differences():
    model, x = _two_instruments()
    z = jnp.asarray(model.prior_set.unconstrain(x))
    g = np.asarray(jax.grad(model.log_density)(z))
    # not smaller: t0 is a full BJD (resolution ~5e-10 d), and its step is eps x 0.01 d
    eps = 1e-4
    for i in range(z.size):
        dz = np.zeros(z.size)
        dz[i] = eps
        fd = (float(model.log_density(z + dz)) - float(model.log_density(z - dz))) / (2 * eps)
        assert g[i] == pytest.approx(fd, rel=2e-3, abs=1e-3), model.prior_set.free[i]


@pytest.mark.reference
def test_quadratic_transit_against_batman():
    batman = pytest.importorskip('batman')
    model, x = _two_instruments()
    t = np.linspace(T0 - 0.15, T0 + 0.15, 2000)
    m = np.asarray(model.planet_model(model.params(jnp.asarray(x)), 'A', t))
    bp = batman.TransitParams()
    bp.t0, bp.per, bp.rp, bp.a, bp.ecc, bp.w = T0, P, RP, A, 0., 90.
    bp.inc = np.degrees(np.arccos(B / A))
    bp.limb_dark = 'quadratic'
    bp.u = [2. * np.sqrt(Q1) * Q2, np.sqrt(Q1) * (1. - 2. * Q2)]
    ref = batman.TransitModel(bp, t).light_curve(bp)
    assert np.max(np.abs(m - ref)) < 0.1e-6


@pytest.mark.slow
def test_nuts_recovers_the_radius_ratio():
    model, x = _two_instruments(seed=3)
    res = run_sampler(model, 'blackjax-nuts', nchains=2, nwarmup=300, nsamples=300, progress=False,
                      checkpoint_every=None)
    post = res.posteriors['posterior_samples']
    p = post['p_p1_A_B']
    assert abs(np.median(p) - RP) < 4. * np.std(p)
    tab = res.diagnostics()
    assert np.max(tab['rhat']) < 1.05 and tab.meta['divergences'] == 0
    assert set(post) == set(model.prior_set.free) | {'loglike'}
