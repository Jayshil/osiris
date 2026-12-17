"""Asymmetric (catwoman) transits: the two-semicircle flux, the front end, and the
model against catwoman (Jones & Espinoza 2020) and juliet's catwoman models.
"""
import os
import warnings

import numpy as np
import pytest

import jax
import jax.numpy as jnp

import osiris
from osiris.models import orbit, planet
from _juliet_ref import juliet_model, juliet_values

T0 = 2460000.0
LAWS = [('quadratic', (0.3, 0.2)), ('linear', (0.6,)), ('squareroot', (0.3, 0.3)),
        ('logarithmic', (0.4, 0.2)), ('exponential', (0.2, 0.1)), ('power2', (0.6, 0.5)),
        ('nonlinear', (0.5, -0.2, 0.4, -0.15))]
# (p1, p2, phi deg, inc deg, ecc, omega deg)
GEOMETRIES = [(0.12, 0.08, 90., 90., 0., 90.), (0.12, 0.08, 37., 87., 0., 90.),
              (0.08, 0.12, -45., 85., 0.3, 40.), (0.12, 0.08, 0., 84.2, 0., 90.),
              (0.05, 0.2, 80., 88., 0., 90.), (0.15, 0.1, -89., 83.5, 0.1, 200.)]


def _position(t, inc, ecc=0., w=90., a=9., per=3.):
    return orbit.catwoman_position(jnp.asarray(t), 0., per, a, np.cos(np.radians(inc)), ecc, np.radians(w))


def _flux(law, u, t, p1, p2, phi, inc, ecc=0., w=90.):
    X, Y, front, psi = _position(t, inc, ecc, w)
    return np.asarray(planet.catwoman_flux(law, jnp.asarray(u, float), X, Y, p1, p2,
                                           np.radians(phi) + psi, front))


def _area_reference(X, Y, p1, p2, angle):
    """Area of the two semicircles inside the unit disk, by scipy quadrature over the
    chords along the dividing line (independent of osiris's arc integral)."""
    from scipy.integrate import quad
    e = np.array([np.cos(angle), np.sin(angle)])
    n = np.array([-e[1], e[0]])                    # towards the p1 side
    C = np.array([X, Y])

    def chord(v, R):
        # points C + x e + v n, |x| <= sqrt(R^2 - v^2), inside the unit disk
        if R ** 2 <= v ** 2:
            return 0.
        h = np.sqrt(R ** 2 - v ** 2)
        c0 = C + v * n
        # |c0 + x e|^2 <= 1  ->  x^2 + 2 x (c0.e) + |c0|^2 - 1 <= 0
        bb, cc = c0 @ e, c0 @ c0 - 1.
        disc = bb ** 2 - cc
        if disc <= 0:
            return 0.
        lo, hi = max(-bb - np.sqrt(disc), -h), min(-bb + np.sqrt(disc), h)
        return max(hi - lo, 0.)

    with warnings.catch_warnings():         # roundoff warnings at the requested 1e-13
        warnings.simplefilter("ignore")
        a1 = quad(lambda v: chord(v, p1), 0., p1, epsabs=1e-13, epsrel=1e-12, limit=400)[0]
        a2 = quad(lambda v: chord(-v, p2), 0., p2, epsabs=1e-13, epsrel=1e-12, limit=400)[0]
    return a1 + a2


# ----------------------------------------------------------------------
# The flux
# ----------------------------------------------------------------------
@pytest.mark.parametrize('law,u', LAWS)
def test_equal_radii_is_the_circular_transit(law, u):
    t = np.linspace(-0.09, 0.09, 401)
    for inc in (90., 86., 84.):
        for phi in (90., 25., -70.):
            f = _flux(law, u, t, 0.1, 0.1, phi, inc)
            z, _ = orbit.sky_separation(jnp.asarray(t), 0., 3., 9., np.cos(np.radians(inc)), 0., np.pi / 2)
            g = np.asarray(planet.transit_flux(law, jnp.asarray(u, float), z, 0.1))
            if law == 'exponential':          # singular at the limb: both are approximate there
                on = np.asarray(z) < 0.9
                if not on.any():
                    continue
                f, g = f[on], g[on]
            assert np.max(np.abs(f - g)) < 2e-8, (law, inc, phi)


def test_uniform_star_is_the_occulted_area():
    rng = np.random.default_rng(3)
    for _ in range(40):
        p1, p2 = rng.uniform(0.02, 0.3, 2)
        d = rng.uniform(0., 1. + max(p1, p2))
        th = rng.uniform(0, 2 * np.pi)
        X, Y, ang = d * np.cos(th), d * np.sin(th), rng.uniform(-np.pi, np.pi)
        f = float(planet.catwoman_flux('uniform', jnp.zeros(0), X, Y, p1, p2, ang))
        assert abs((1. - f) - _area_reference(X, Y, p1, p2, ang) / np.pi) < 1e-8, (X, Y, p1, p2, ang)
    # fully on the disk: half of each circle
    f = float(planet.catwoman_flux('uniform', jnp.zeros(0), 0.3, -0.2, 0.12, 0.07, 0.4))
    assert abs((1. - f) - 0.5 * (0.12 ** 2 + 0.07 ** 2)) < 1e-12


def test_symmetries_and_behind_the_star():
    t = np.linspace(-0.09, 0.09, 301)
    u = (0.4, 0.25)
    # (p1, p2, phi) and (p2, p1, phi - 180) are the same planet
    X, Y, front, psi = _position(t, 86.)
    a = planet.catwoman_flux('quadratic', jnp.asarray(u), X, Y, 0.12, 0.08, np.radians(40.) + psi, front)
    b = planet.catwoman_flux('quadratic', jnp.asarray(u), X, Y, 0.08, 0.12, np.radians(-140.) + psi, front)
    assert np.max(np.abs(np.asarray(a) - np.asarray(b))) < 1e-12
    # with phi = 90, p1 trails: the larger p1, the later the last contact
    f = _flux('quadratic', u, t, 0.12, 0.08, 90., 90.)
    inside = np.flatnonzero(f < 1.)
    assert t[inside[-1]] > -t[inside[0]] + 0.001
    # no transit with the planet behind the star (at the eclipse)
    X, Y, front, psi = _position(np.array([1.5]), 90.)
    assert float(planet.catwoman_flux('quadratic', jnp.asarray(u), X, Y, 0.1, 0.1, psi, front)[0]) == 1.


def test_gradients_are_finite_at_special_points():
    u = jnp.array([0.3, 0.2])

    def f(x, y, p1, p2, a):
        return planet.catwoman_flux('quadratic', u, x, y, p1, p2, a)
    for X, Y, ang in ((0., 0., 0.3), (0., -0.3, np.pi / 2), (1.12, 0., np.pi / 2), (0.92, 0., 0.),
                      (0.08, 0., np.pi / 2), (1.08, 0., 0.), (0.5, 0.5, np.pi / 4)):
        g = jax.grad(f, argnums=(0, 1, 2, 3, 4))(X, Y, 0.12, 0.08, ang)
        assert all(np.isfinite(np.asarray(v)) for v in g), (X, Y, ang)
    # against finite differences, inside the transit
    args = (0.3, -0.25, 0.12, 0.08, 0.7)
    g = jax.grad(f, argnums=(0, 1, 2, 3, 4))(*args)
    for i in range(5):
        dx = [0.] * 5
        dx[i] = 1e-6
        num = (float(f(*[a + b for a, b in zip(args, dx)])) - float(f(*[a - b for a, b in zip(args, dx)]))) / 2e-6
        assert np.isclose(float(g[i]), num, rtol=1e-5, atol=1e-9), (i, float(g[i]), num)


@pytest.mark.reference
@pytest.mark.parametrize('law,u', LAWS)
def test_against_catwoman(law, u):
    catwoman = pytest.importorskip('catwoman')
    # no time at mid-transit itself: catwoman 1.1.0 is wrong there for b > 0 and phi != 90
    # (by ~500 ppm within |X| < 1e-7 of the conjunction; osiris agrees with the area there)
    t = np.linspace(-0.09, 0.09, 1200)
    for p1, p2, phi, inc, ecc, w in GEOMETRIES:
        prm = catwoman.TransitParams()
        prm.t0, prm.per, prm.rp, prm.rp2, prm.a, prm.inc = 0., 3., p1, p2, 9., inc
        prm.ecc, prm.w, prm.u, prm.limb_dark, prm.phi = ecc, w, list(u), law, phi
        ref = catwoman.TransitModel(prm, t, fac=5e-4).light_curve(prm)
        f = _flux(law, u, t, p1, p2, phi, inc, ecc, w)
        if law == 'exponential':
            # catwoman (as batman) stops this law's integral short of the limb, where its
            # intensity diverges: compared with the planet entirely on the disk (as osiris's
            # exponential transits are checked against batman)
            X, Y, _, _ = _position(t, inc, ecc, w)
            on = np.asarray(np.hypot(X, Y)) < 1. - max(p1, p2)
            if not on.any():
                continue
            f, ref = f[on], ref[on]
        # catwoman's integration step (fac = 5e-4) is good to ~0.01 ppm; power-2 0.05
        assert np.max(np.abs(f - ref)) < 1e-7, (law, p1, p2, phi, inc, ecc, w)


# ----------------------------------------------------------------------
# Front end
# ----------------------------------------------------------------------
def _cw_priors(insts=('A',), p1='p1_p1', p2='p2_p1'):
    pri = {'P_p1': ('fixed', 3.0), 't0_p1': ('normal', [T0, 0.002]), p1: ('uniform', [0.08, 0.14]),
           p2: ('uniform', [0.08, 0.14]), 'phi_p1': ('uniform', [-90., 90.]),
           'b_p1': ('uniform', [0., 0.7]), 'a_p1': ('uniform', [8., 12.]),
           'ecc_p1': ('fixed', 0.), 'omega_p1': ('fixed', 90.)}
    for n in insts:
        pri.update({f'q1_{n}': ('uniform', [0., 1.]), f'q2_{n}': ('uniform', [0., 1.]),
                    f'mflux_{n}': ('normal', [0., 1e-3]), f'sigma_w_{n}': ('loguniform', [1., 1e4]),
                    f'mdilution_{n}': ('fixed', 1.)})
    return pri


def _data(insts=('A',), n=400, span=0.12, noise=3e-4, seed=0):
    rng = np.random.default_rng(seed)
    t = T0 + np.linspace(-span, span, n) + 1.234e-5      # not on t0 exactly
    return ({k: t + 3. * i for i, k in enumerate(insts)},
            {k: 1. + rng.normal(0, noise, n) for k in insts}, {k: np.full(n, noise) for k in insts})


def _load(priors, insts=('A',), **kw):
    t, y, e = _data(insts)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return osiris.load(priors=priors, t_lc=t, y_lc=y, yerr_lc=e, **kw)


def test_priors_and_errors():
    pri = _cw_priors()
    del pri['phi_p1']
    with pytest.raises(osiris.MissingPriorError) as err:
        _load(pri)
    assert err.value.suggested['phi_p1'] == ('fixed', 90.)
    # p2 is looked up with the suffix of p1 (juliet)
    pri = _cw_priors(p1='p1_p1_A')
    del pri['p2_p1']
    pri['p2_p1'] = ('uniform', [0.08, 0.14])
    with pytest.raises(osiris.MissingPriorError, match='p2_p1_A'):
        _load(pri)
    problems = [
        (dict(_cw_priors(), p_p1=('uniform', [0.08, 0.14])), 'one or the other'),
        (dict({k: v for k, v in _cw_priors().items() if k != 'b_p1'}, r1_p1=('uniform', [0., 1.]),
              r2_p1=('uniform', [0., 1.])), 'r1/r2'),
        (dict(_cw_priors(), phi_p1=('uniform', [-180., 180.])), r'\[-90, 90\]'),
        (dict(_cw_priors(), phi_p1=('fixed', 120.)), r'\[-90, 90\]'),
        (dict({k: v for k, v in _cw_priors().items() if k not in ('p1_p1', 'p2_p1')},
              p_p1=('uniform', [0.08, 0.14])), 'phi_p1 is not used'),
    ]
    for pri, match in problems:
        with pytest.raises(osiris.MissingPriorError, match=match):
            _load(pri)
    with pytest.raises(ValueError, match='clashes'):
        osiris.priors.check_name('phi')


def test_model_through_load_against_flux_function():
    pri = _cw_priors(('A', 'B'), p1='p1_p1_A_B', p2='p2_p1_A_B')
    ds = _load(pri, ('A', 'B'), lc_instrument_supersamp=['B'], lc_n_supersamp=[7],
               lc_exptime_supersamp=[0.02])
    jm = ds.model()
    pp = jm.config['A']['planets'][0]
    assert pp['catwoman'] and (pp['p1'], pp['p2'], pp['phi']) == ('p1_p1_A_B', 'p2_p1_A_B', 'phi_p1')
    pv = dict(P_p1=3., t0_p1=T0, p1_p1_A_B=0.13, p2_p1_A_B=0.09, phi_p1=60., b_p1=0.4, a_p1=10.,
              ecc_p1=0., omega_p1=90.)
    q1, q2 = 0.36, 0.3
    u = (2 * np.sqrt(q1) * q2, np.sqrt(q1) * (1 - 2 * q2))
    x = np.array([dict(pv, q1_A=q1, q2_A=q2, q1_B=q1, q2_B=q2, mflux_A=0., mflux_B=0.,
                       sigma_w_A=10., sigma_w_B=10.)[k] for k in jm.prior_set.free])
    cosi = 0.4 / 10.
    for n in ('A', 'B'):
        t = np.asarray(jm.data[n]['t'])
        tt = t if n == 'A' else t[:, None] + np.linspace(-0.01, 0.01, 7)[None, :]
        X, Y, front, psi = orbit.catwoman_position(jnp.asarray(tt), T0, 3., 10., cosi, 0., np.pi / 2)
        ref = np.asarray(planet.catwoman_flux('quadratic', jnp.asarray(u), X, Y, 0.13, 0.09,
                                              np.radians(60.) + psi, front))
        ref = ref if n == 'A' else ref.mean(axis=1)
        assert np.max(np.abs(np.asarray(jm.evaluate(x, n)['planet']) - ref)) < 1e-12
    g = jm.geometry(jm.params(jnp.asarray(x)), 'A', 1)
    assert float(g['p']) == pytest.approx(np.sqrt(0.5 * (0.13 ** 2 + 0.09 ** 2)))
    assert float(g['p1']) == 0.13 and float(g['phi']) == 60.
    # juliet's rejection with the smaller radius; phi outside [-90, 90] and negative radii
    for k, v in (('b_p1', 1.095), ('phi_p1', 95.), ('p2_p1_A_B', -0.01)):
        x2 = x.copy()
        x2[jm.prior_set.index[k]] = v
        assert float(jm.log_likelihood(x2)) == -np.inf, k
    x2 = x.copy()
    x2[jm.prior_set.index['b_p1']] = 1.085
    assert np.isfinite(float(jm.log_likelihood(x2)))
    # gradient of the log density
    z = jnp.asarray(jm.prior_set.unconstrain(x))
    gz = jax.grad(jm._log_density)(z)
    assert np.all(np.isfinite(np.asarray(gz)))


def test_eclipse_and_phase_curve_use_the_area_equivalent_circle():
    pri = dict(_cw_priors(), t_secondary_p1=('normal', [T0 + 1.5, 0.003]), fp_p1=('uniform', [0., 2e-3]),
               C1_p1=('uniform', [0., 1e-3]), D1_p1=('uniform', [-1e-3, 1e-3]))
    rng = np.random.default_rng(1)
    t = T0 + np.linspace(-0.3, 3.3, 3000) + 1.234e-5
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        ds = osiris.load(priors=pri, t_lc={'A': t}, y_lc={'A': 1. + rng.normal(0, 3e-4, t.size)},
                         yerr_lc={'A': np.full(t.size, 3e-4)})
    jm = ds.model()
    sym = {k: v for k, v in pri.items() if k not in ('p1_p1', 'p2_p1', 'phi_p1')}
    sym['p_p1'] = ('uniform', [0.08, 0.14])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        js = osiris.load(priors=sym, t_lc={'A': t}, y_lc={'A': ds.data['A']['y']},
                         yerr_lc={'A': ds.data['A']['e']}).model()
    vals = dict(t0_p1=T0, p1_p1=0.13, p2_p1=0.09, phi_p1=90., b_p1=0.3, a_p1=10., q1_A=0.4, q2_A=0.3,
                mflux_A=0., sigma_w_A=10., t_secondary_p1=T0 + 1.5, fp_p1=1e-3, C1_p1=4e-4, D1_p1=1e-4)
    vals['p_p1'] = np.sqrt(0.5 * (0.13 ** 2 + 0.09 ** 2))
    x = np.array([vals[k] for k in jm.prior_set.free])
    xs = np.array([vals[k] for k in js.prior_set.free])
    m, ms = np.asarray(jm.evaluate(x, 'A')['planet']), np.asarray(js.evaluate(xs, 'A')['planet'])
    ph = (t - T0) % 3.
    tr = np.minimum(ph, 3. - ph) < 0.2                   # the two transits
    assert np.max(np.abs(m - ms)[~tr]) < 1e-14          # eclipse and phase curve identical
    assert np.max(np.abs(m - ms)[tr]) > 1e-4            # the transit is not


@pytest.mark.reference
def test_against_juliet(tmp_path):
    pytest.importorskip('juliet')
    catwoman = pytest.importorskip('catwoman')
    insts = ('A', 'B')
    pri = _cw_priors(insts, p1='p1_p1_A_B', p2='p2_p1_A_B')
    pri['phi_p1'] = ('uniform', [-90., 90.])
    ds = _load(pri, insts, lc_instrument_supersamp=['B'], lc_n_supersamp=[5], lc_exptime_supersamp=[0.01])
    jm = ds.model()
    jl = juliet_model(ds, os.path.join(str(tmp_path), 'juliet'))
    ps = jm.prior_set
    nvalid, worst = 0, 0.
    for x in ps.sample(np.random.default_rng(4), 30):
        pv = juliet_values(ds, {k: float(v) for k, v in ps.as_dict(x).items()})
        jl.generate(dict(pv))
        ll_x = float(jm.log_likelihood(x))
        assert jl.modelOK == np.isfinite(ll_x)
        if not jl.modelOK:
            continue
        nvalid += 1
        bound = 1e-6
        for n in insts:
            c = jm.evaluate(x, n)
            # juliet's catwoman fixes its integration step at its initial parameters (~1 ppm)
            mj, vj = np.asarray(jl.model[n]['deterministic']), np.asarray(jl.model[n]['deterministic_variances'])
            dm = np.abs(mj - c['model'])
            worst = max(worst, float(dm.max()))
            bound += np.sum((np.abs(np.asarray(jl.data[n]) - mj) * dm + dm ** 2) / vj)
            # catwoman itself with an accurate step, at juliet's parameters of this draw
            prm = jl.model[n]['params']
            kw = dict(supersample_factor=5, exp_time=0.01) if n == 'B' else {}
            ref = catwoman.TransitModel(prm, np.asarray(jl.times[n]), fac=5e-4, **kw).light_curve(prm)
            assert np.max(np.abs(ref - np.asarray(c['planet']))) < 1e-7, n
        assert abs(jl.get_log_likelihood(dict(pv)) - ll_x) <= 1.01 * bound
    assert nvalid >= 10
    assert worst < 1e-5, worst


# ----------------------------------------------------------------------
# A fit
# ----------------------------------------------------------------------
def test_fit_recovers_limbs_summary_reload_and_plots(tmp_path):
    truth = dict(p1=0.13, p2=0.10, b=0.3, a=10., q1=0.36, q2=0.3)
    t = T0 + np.linspace(-0.11, 0.11, 600) + 1.234e-5
    X, Y, front, psi = orbit.catwoman_position(jnp.asarray(t), T0, 3., truth['a'], truth['b'] / truth['a'],
                                               0., np.pi / 2)
    u = (2 * np.sqrt(truth['q1']) * truth['q2'], np.sqrt(truth['q1']) * (1 - 2 * truth['q2']))
    f = np.asarray(planet.catwoman_flux('quadratic', jnp.asarray(u), X, Y, truth['p1'], truth['p2'],
                                        np.pi / 2 + psi, front))
    noise = 1.5e-4
    y = f + np.random.default_rng(5).normal(0, noise, t.size)
    pri = {'P_p1': ('fixed', 3.), 't0_p1': ('fixed', T0), 'p1_p1': ('uniform', [0.05, 0.2]),
           'p2_p1': ('uniform', [0.05, 0.2]), 'phi_p1': ('fixed', 90.), 'b_p1': ('uniform', [0., 0.8]),
           'a_p1': ('uniform', [7., 13.]), 'ecc_p1': ('fixed', 0.), 'omega_p1': ('fixed', 90.),
           'q1_A': ('fixed', truth['q1']), 'q2_A': ('fixed', truth['q2']), 'mflux_A': ('fixed', 0.),
           'sigma_w_A': ('fixed', 0.), 'mdilution_A': ('fixed', 1.)}
    ds = osiris.load(priors=pri, t_lc={'A': t}, y_lc={'A': y}, yerr_lc={'A': np.full(t.size, noise)},
                     out_folder=str(tmp_path / 'fit'))
    res = ds.fit(sampler='blackjax-nuts', nchains=2, nwarmup=300, nsamples=300, progress=False)
    post = res.posteriors['posterior_samples']
    for k in ('p1', 'p2'):
        v = post[f'{k}_p1']
        assert abs(np.median(v) - truth[k]) < 4 * np.std(v), (k, np.median(v), np.std(v))
    tab = res.summary()
    rows = {r['name']: r for r in tab}
    p1, p2 = post['p1_p1'], post['p2_p1']
    for name, v in (('depth_p1_ppm', 0.5 * (p1 ** 2 + p2 ** 2) * 1e6), ('depth1_p1_ppm', 0.5 * p1 ** 2 * 1e6),
                    ('depth2_p1_ppm', 0.5 * p2 ** 2 * 1e6), ('ddepth_p1_ppm', 0.5 * (p2 ** 2 - p1 ** 2) * 1e6),
                    ('dp_p1', p1 - p2)):
        assert rows[name]['kind'] == 'derived'
        assert rows[name]['median'] == pytest.approx(np.median(v), rel=1e-12), name
    # the evening (p1, trailing) limb is the larger one here, so Delta delta < 0
    assert rows['ddepth_p1_ppm']['median'] < 0 < rows['dp_p1']['median']
    again = osiris.load(priors=pri, t_lc={'A': t}, y_lc={'A': y}, yerr_lc={'A': np.full(t.size, noise)},
                        out_folder=str(tmp_path / 'fit')).fit(sampler='blackjax-nuts')
    assert np.array_equal(again.posteriors['posterior_samples']['p1_p1'], p1)
    orb = res.evaluator.orbit('p1')
    assert {'p1', 'p2', 'phi'} <= set(orb) and orb['phi'] == 90.
    m = res.lc.evaluate('A')
    assert np.std(y - m) < 1.2 * noise
    pl = res.plots(N=50)
    pl.full_model_lc(save=True)
    pl.phase_folded_lc(highres=True)
    import matplotlib.pyplot as plt
    plt.close('all')
