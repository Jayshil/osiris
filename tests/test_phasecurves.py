"""Physical phase curves: Lambertian, kelp (homogeneous and inhomogeneous reflection,
thermal emission) and Hu et al. (2015).

The functions of :mod:`osiris.models.phasecurves` are compared with kelp's own code
(``_kelp_ref``: a copy of ``kelp/jax/jax.py`` with float64 constants), with scipy and with
direct quadrature; the models of :func:`osiris.load` with juliet's (its Lambertian and kelp
models, with kelp's code from ``_kelp_ref``); the fits recover simulated phase curves
(slow).
"""
import os
import warnings

import numpy as np
import pytest

import jax
import jax.numpy as jnp

import osiris
from osiris.models import phasecurves as pc
import _kelp_ref as kelp

T0 = 2460000.0
PER = 2.72


def _quiet(f, *a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return f(*a, **kw)


def _kelp_unnormalised(phases, w0, wp, x1, x2, ag):
    """kelp's inhomogeneous model before its normalisation (``jnp.max`` replaced by 1):
    ``(F, g)``."""
    import types
    real = kelp.jnp
    kelp.jnp = types.SimpleNamespace(**{n: getattr(jnp, n) for n in dir(jnp) if not n.startswith('__')})
    kelp.jnp.max = lambda x: 1.
    try:
        f, g, _ = kelp.reflected_phase_curve_inhomogeneous(phases, w0, wp, x1, x2, ag, 1.)
    finally:
        kelp.jnp = real
    return np.asarray(f) / 1e6 / ag, float(g)


# ----------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------
PHASES = np.linspace(0.0013, 0.9987, 400)           # avoids 0.5 (full phase), where kelp is NaN
ALPHA = 2. * np.pi * PHASES - np.pi


@pytest.mark.parametrize('omega, g', [(0.5, 0.2), (0.9, -0.3), (0.99, 0.7), (0.05, 0.)])
def test_homogeneous_reflection_against_kelp(omega, g):
    f, ag_k, _ = kelp.reflected_phase_curve(PHASES, omega, g, 10.)
    psi, ag = pc.homogeneous_reflection(jnp.asarray(ALPHA), omega, g)
    assert float(ag) == pytest.approx(float(ag_k), rel=1e-14)
    mine, f = 1e6 * float(ag) * np.asarray(psi) / 100., np.asarray(f)
    far = np.pi - np.abs(ALPHA) > 0.05          # near the transit kelp's Psi_0 cancels
    np.testing.assert_allclose(mine[far], f[far], rtol=1e-9)
    assert np.max(np.abs(mine - f)) < 1e-8 * f.max()


def test_homogeneous_reflection_limits_and_gradients():
    psi, _ = pc.homogeneous_reflection(jnp.array([0., np.pi, -np.pi, 1e-12]), 0.5, 0.2)
    np.testing.assert_allclose(np.asarray(psi), [1., 0., 0., 1.], atol=1e-15)
    a = jnp.array([0., 1e-9, 1e-4, 1., np.pi - 1e-6, np.pi])
    gr = np.asarray(jax.vmap(jax.grad(lambda x: pc.homogeneous_reflection(x, 0.5, 0.2)[0]))(a))
    assert np.all(np.isfinite(gr))
    gp = jax.grad(lambda q: pc.homogeneous_reflection(jnp.asarray(ALPHA), q[0], q[1])[0].sum())
    assert np.all(np.isfinite(np.asarray(gp(jnp.array([0.5, 0.2])))))


CASES = [(0.3, 0.5, -0.4, 0.6, 0.3), (0.1, 0.8, 0.2, 1.2, 0.25), (0.5, 0.3, -1.3, -0.2, 0.35),
         (0.2, 0.6, -1.5, 1.5, 0.2), (0.4, 0.4, 0., 0., 0.3)]


@pytest.mark.parametrize('w0, wp, x1, x2, ag', CASES)
def test_inhomogeneous_reflection_against_kelp(w0, wp, x1, x2, ag):
    """The flux before normalisation equals kelp's (away from the transit, where kelp's
    terms cancel to round-off), and so does ``g``; the normalisation is the maximum over
    the orbit (kelp's over a dense set of phases)."""
    Fk, gk = _kelp_unnormalised(PHASES, w0, wp, x1, x2, ag)
    psi, g, ok = pc.inhomogeneous_reflection(jnp.asarray(ALPHA), w0, wp, x1, x2, ag)
    assert bool(ok) and float(g) == pytest.approx(gk, rel=1e-12)
    F = np.asarray(pc.inhomogeneous_sobolev(jnp.asarray(ALPHA), w0, wp, x1, x2, g))
    far = np.pi - np.abs(ALPHA) > 1e-2
    assert np.max(np.abs(F - Fk)[far]) < 1e-12 * np.max(np.abs(Fk))
    assert np.max(np.abs(F - Fk)) < 1e-8 * np.max(np.abs(Fk))
    dense = (np.arange(200000) + 0.37) / 200000
    fk, _, _ = kelp.reflected_phase_curve_inhomogeneous(np.concatenate([PHASES, dense]), w0, wp, x1, x2, ag, 1.)
    # (the band's edges make kinks: the maximum is found to ~1e-6)
    np.testing.assert_allclose(1e6 * ag * np.asarray(psi), np.asarray(fk)[:PHASES.size], rtol=0,
                               atol=1e-5 * np.max(np.asarray(fk)))


def _six_cases(alpha, x1, x2):
    """The three integrals of the inhomogeneous model written as Heng et al. (2021) Table 1:
    six cases, with an antiderivative at every limit of each (18)."""
    h = 0.5 * np.pi
    ca, cb = alpha >= 0., alpha < 0.
    a, b = alpha + x1, alpha + x2
    cases = [(ca & (a >= h), [alpha - h, h]), (ca & (a < h) & (b >= h), [alpha - h, a]),
             (ca & (b < h), [alpha - h, a, b, h]), (cb & (b <= -h), [-h, alpha + h]),
             (cb & (a <= -h) & (b > -h), [b, alpha + h]), (cb & (a > -h), [-h, a, b, alpha + h])]
    out = np.zeros((3, alpha.size))
    for cond, angles in cases:
        for i, phi in enumerate(angles):
            val = pc._I(jnp.asarray(alpha), jnp.where(cond, phi, 0.))
            out += np.where(cond, (-1.) ** (i + 1) * np.asarray(val), 0.)
    return out


def test_inhomogeneous_reflection_equals_its_six_cases():
    """Four antiderivatives per point (the limits cut to the lit and visible longitudes) give
    the values of the six cases of the paper, on random bands and at their limits."""
    rng = np.random.default_rng(4)
    alpha = np.concatenate([np.linspace(-3.1, 3.1, 301), [0.]])
    bands = [np.sort(np.arcsin(rng.uniform(-1., 1., 2))) for _ in range(60)]
    bands += [np.array(b) for b in ((-0.5 * np.pi, 0.5 * np.pi), (0.3, 0.3), (-0.5 * np.pi, 0.), (0.2, 0.5 * np.pi))]
    h = 0.5 * np.pi
    for x1, x2 in bands:
        lo, hi = np.maximum(alpha - h, -h), np.minimum(alpha + h, h)
        a, b = np.clip(alpha + x1, lo, hi), np.clip(alpha + x2, lo, hi)
        I = [np.asarray(pc._I(jnp.asarray(alpha), jnp.asarray(q))) for q in (lo, hi, a, b)]
        ref = _six_cases(alpha, x1, x2)
        assert np.allclose((I[1] - I[0]) - (I[3] - I[2]), ref, rtol=0., atol=1e-12 * np.max(np.abs(ref)))
        # the flux of the model is linear in them
        w0, wp, g = 0.2, 0.6, 0.1
        Pstar, P0 = pc._henyey_greenstein(g, jnp.cos(jnp.abs(alpha)))
        (RS, _, RL, RC), (RSp, _, RLp, RCp) = pc._rho(w0, P0, Pstar), pc._rho(wp, P0, Pstar)
        psi = pc._sobolev_psi(jnp.abs(jnp.asarray(alpha)))
        F = sum(c * (w0 * R * q + wp * Rp * i) for c, R, Rp, q, i in zip(
            (np.pi / 16., np.pi / 12., 3. * np.pi / 64.), (RS, RL, RC), (RSp, RLp, RCp), psi, ref))
        mine = np.asarray(pc._inhomogeneous_sobolev(jnp.asarray(alpha), w0, wp, x1, x2, g))
        assert np.allclose(mine, np.asarray(F), rtol=0., atol=1e-11 * np.max(np.abs(mine)))


def test_inhomogeneous_reflection_smooth_and_finite():
    """No step at full phase (kelp counts the band twice at alpha = 0), the flux vanishes
    smoothly at the transit, gradients are finite everywhere."""
    def F(x):
        return pc.inhomogeneous_sobolev(x, 0.3, 0.5, -0.4, 0.6, 0.1)

    f0 = float(F(jnp.asarray(0.)))
    for h in (1e-4, 1e-6):
        assert abs(float(F(jnp.asarray(h))) - f0) < 1e-3 * h * 10
        assert abs(float(F(jnp.asarray(-h))) - f0) < 1e-3 * h * 10
    d = np.logspace(-9, -1, 9)
    near = np.asarray(F(jnp.asarray(np.pi - d)))
    np.testing.assert_allclose(near[:-2] / d[:-2] ** 2, near[-3] / d[-3] ** 2, rtol=1e-6)
    a = jnp.asarray(np.concatenate([[0., np.pi, -np.pi], ALPHA, np.pi - d]))
    g = np.asarray(jax.vmap(jax.grad(lambda x: pc.inhomogeneous_reflection(x, 0.3, 0.5, -0.4, 0.6, 0.3)[0]))(a))
    assert np.all(np.isfinite(g))
    gp = jax.grad(lambda q: pc.inhomogeneous_reflection(jnp.asarray(ALPHA), *q)[0].sum())
    assert np.all(np.isfinite(np.asarray(gp(jnp.array([0.3, 0.5, -0.4, 0.6, 0.3])))))
    # not allowed: x1 > x2, w0 + wp > 1, no g for this geometric albedo
    for args in [(0.3, 0.5, 0.6, -0.4, 0.3), (0.6, 0.5, -0.4, 0.6, 0.3), (0.3, 0.5, -0.4, 0.6, 0.01)]:
        assert not bool(pc.inhomogeneous_reflection(jnp.asarray(ALPHA), *args)[2])


def test_band_planck_table():
    for lo, hi in [(0.45, 0.75), (3., 5.), (5., 12.)]:
        wl = np.linspace(lo * 0.9, hi * 1.1, 300) * 1e-6
        tr = np.exp(-0.5 * ((wl * 1e6 - 0.5 * (lo + hi)) / (0.25 * (hi - lo))) ** 2)
        tab = pc.band_planck_table(wl, tr)
        T = np.array([30., 300., 1000., 1234.5, 2500., 6000., 9876., 31000.])
        direct = np.array([np.trapezoid(kelp.blackbody_lambda(wl, t) * tr, wl) for t in T])
        np.testing.assert_allclose(np.asarray(pc.band_planck(tab, jnp.asarray(T))), direct, rtol=1e-9)
        assert float(pc.band_planck(tab, jnp.asarray(0.5))) == 0.
        assert float(pc.band_planck(tab, jnp.asarray(-10.))) == 0.


def test_periodic_interpolation():
    f = lambda a: np.exp(0.5 * np.cos(a - 0.3)) + 0.2 * np.sin(3. * a)
    a = np.linspace(-4., 4., 777)
    # cubic Hermite with spectral derivatives: h^4 f'''' / 384 = 1e-9 for this f
    assert np.max(np.abs(np.asarray(pc.periodic_interp(jnp.asarray(f(pc.PHASE_GRID)), jnp.asarray(a))) - f(a))) < 2e-9
    assert np.max(np.abs(np.asarray(pc.periodic_interp(jnp.asarray(np.cos(pc.PHASE_GRID - 0.3)), jnp.asarray(a)))
                         - np.cos(a - 0.3))) < 1e-10


def _filter(lo=0.45, hi=0.85, n=40):
    wl = np.linspace(lo - 0.05, hi + 0.15, n) * 1e-6
    return wl, ((wl > lo * 1e-6) & (wl < hi * 1e-6)).astype(float)


KELP_THERMAL = dict(hotspot_offset=np.radians(20.), omega_drag=4.5, alpha=0.6, c11=0.18, teff=8000.,
                    a=2.587, p=0.0696, fprime=1. / np.sqrt(2.))


def test_kelp_thermal_against_kelp():
    """kelp's sum over its longitude grid converges to the quadrature of osiris as the grid
    gets finer (juliet's default 75 x 5 grid is off by 1e-3 of the peak)."""
    wl, tr = _filter()
    a = KELP_THERMAL
    Fg = np.asarray(pc.kelp_thermal_grid(**a, table=pc.band_planck_table(wl, tr)))
    sel = np.arange(0, pc.NGRID, 32)
    err = []
    for nphi, nth in [(75, 5), (300, 30), (900, 90)]:
        th2, ph2 = np.meshgrid(np.linspace(0, np.pi, nth), np.linspace(-2 * np.pi, 2 * np.pi, nphi))
        fk, _ = kelp.thermal_phase_curve(pc.PHASE_GRID[sel], a['hotspot_offset'], a['omega_drag'], a['alpha'],
                                         a['c11'], a['teff'], a['a'], a['p'] / a['a'], 0., th2, ph2, wl, tr,
                                         a['fprime'])
        err.append(np.max(np.abs(np.asarray(fk) - Fg[sel])) / Fg.max())
    assert 3e-4 < err[0] < 3e-3
    assert err[2] < 1e-5 and err[2] < err[1] / 5.


def test_kelp_thermal_quadrature_converged():
    wl = np.linspace(4., 6., 60) * 1e-6
    tab = pc.band_planck_table(wl, np.ones_like(wl))
    a = dict(hotspot_offset=np.radians(-30.), omega_drag=1., alpha=1.2, c11=0.35, teff=5000., a=5., p=0.12,
             fprime=1. / np.sqrt(2.))
    F = np.asarray(pc.kelp_thermal_grid(**a, table=tab))
    old = pc.NLON, pc.NLAT, pc._GL_LON, pc._WL_LON, pc._GL_LAT, pc._WL_LAT
    try:
        pc.NLON, pc.NLAT = 64, 40
        pc._GL_LON, pc._WL_LON = np.polynomial.legendre.leggauss(64)
        pc._GL_LAT, pc._WL_LAT = np.polynomial.legendre.leggauss(40)
        F2 = np.asarray(pc.kelp_thermal_grid(**a, table=tab))
    finally:
        pc.NLON, pc.NLAT, pc._GL_LON, pc._WL_LON, pc._GL_LAT, pc._WL_LAT = old
    assert np.max(np.abs(F - F2)) < 1e-7 * F.max()
    # kelp's sign, as juliet calls it: a positive offset peaks after the eclipse
    F = np.asarray(pc.kelp_thermal_grid(**KELP_THERMAL, table=pc.band_planck_table(*_filter())))
    assert 0. < pc.PHASE_GRID[np.argmax(F)] < np.radians(40.)


def test_kelp_albedo_redistribution():
    """kelp's temperature map (h_11 as kelp's h_ml), and its Bond albedo and redistribution
    efficiency: 0 and 1 for a uniform map with f = 2^-1/2; A_B as kelp's albedo_redist and
    epsilon as the area-weighted hemisphere means, both from fine grids."""
    assert np.allclose(pc.kelp_albedo_redistribution(0.3, 4.5, 0.6, 0., 2 ** -0.5), (0., 1.), atol=1e-12)
    a = {k: KELP_THERMAL[k] for k in ('hotspot_offset', 'omega_drag', 'alpha', 'c11')}

    def h_ml(theta, phi):                   # kelp's h_11 (theta: colatitude)
        return np.asarray(kelp.h_ml_sum_theano(a['hotspot_offset'], a['omega_drag'], a['alpha'], theta, phi,
                                               a['c11']))
    th2, ph2 = np.meshgrid(np.linspace(0.01, np.pi - 0.01, 37), np.linspace(-np.pi, np.pi, 73))
    hk = h_ml(th2, ph2)
    assert np.allclose(pc.kelp_h11(np.pi / 2 - th2, ph2, **a), hk, rtol=0, atol=1e-7)   # kelp: float32 pi
    n = 600
    lat = (np.arange(n) + 0.5) / n * np.pi - np.pi / 2
    lon = (np.arange(2 * n) + 0.5) / n * np.pi - np.pi
    LA, LO = np.meshgrid(lat, lon, indexing='ij')
    t4 = (1. + np.asarray(pc.kelp_h11(LA, LO, **a))) ** 4 * np.cos(LA)
    day = np.abs(LO) < np.pi / 2
    for f in (2 ** -0.5, 0.6):
        ab, eps = pc.kelp_albedo_redistribution(**a, fprime=f)
        assert abs(ab - (1. - f ** 4 * t4.sum() * (np.pi / n) ** 2 / np.pi)) < 1e-5
        assert abs(eps - t4[~day].sum() / t4[day].sum()) < 1e-5
        # kelp's albedo_redist (kelp/core.py) on its grid, temperatures in units of T_s a^-1/2
        th = np.linspace(0, np.pi, 400)
        ph = np.linspace(-2 * np.pi, 2 * np.pi, 1600)
        T2, P2 = np.meshgrid(th, ph)
        T = f * (1. + h_ml(T2, P2))
        total = np.trapezoid(np.trapezoid(T ** 4 * np.sin(T2) * (P2 > 0), th, axis=1), ph)
        assert abs(ab - (1. - total / np.pi)) < 2e-5
    # the phase curve is the band flux of this map: its maximum faces the hot spot
    assert np.isclose(float(pc.kelp_temperature(0., 0., **a, teff=5000., a=4., fprime=0.7)),
                      0.7 * 2500. * (1. + float(pc.kelp_h11(0., 0., **a))))


def _hu_reference_profile(eps):
    """Periodic solution of dP/dxi = (max(cos xi, 0) - P^4) / eps with scipy (Radau), as a
    function of xi (any xi; eps < 0: the mirror image; eps = 0: max(cos xi, 0)^1/4)."""
    from scipy.integrate import solve_ivp
    from scipy.optimize import brentq

    if eps == 0:
        return lambda xi: np.maximum(np.cos(xi), 0.) ** 0.25
    e = abs(eps)

    def run(P0):
        return solve_ivp(lambda x, P: (max(np.cos(x), 0.) - P ** 4) / e, (-np.pi, np.pi), [P0],
                         method='Radau', rtol=1e-12, atol=1e-14, dense_output=True)

    P0 = brentq(lambda q: run(q).y[0, -1] - q, 1e-6, 1.5, xtol=1e-15)
    sol = run(P0).sol
    return lambda xi: sol(np.mod(np.sign(eps) * np.asarray(xi) + np.pi, 2. * np.pi) - np.pi)[0]


def _hu_reference(eps, xi):
    return _hu_reference_profile(eps)(xi)


def test_hu_profile_against_scipy():
    pytest.importorskip('scipy')
    xi = -np.pi + 2. * np.pi * np.arange(1024) / 1024
    # below 1e-3 the boundary layers at the terminators are thin: 32 steps per longitude
    # give 4e-5 there (second order; 1e-5 of the peak flux in the infrared at most)
    for e in (1e-5, 4.4e-5, 2.2e-4, 1e-3, 0.0123, 0.3, 1., 7.7, 100., 5e3, 10 ** -1.0125):
        tol = 5e-5 if e < 1e-3 else 5e-6
        ref = _hu_reference(e, xi)
        assert np.max(np.abs(np.asarray(pc.hu_profile(jnp.asarray(e))) - ref)) < tol, e
        mirror = ref[(-np.arange(1024)) % 1024]
        assert np.max(np.abs(np.asarray(pc.hu_profile(jnp.asarray(-e))) - mirror)) < tol, e
    # eps > 0: the photosphere moves east, the hottest longitude is east of the substellar point
    P = np.asarray(pc.hu_profile(jnp.asarray(1.)))
    assert 15. < np.degrees(xi[np.argmax(P)]) < 25.
    np.testing.assert_allclose(np.asarray(pc.hu_profile(jnp.asarray(0.))), np.maximum(np.cos(xi), 0.) ** 0.25)
    np.testing.assert_allclose(np.asarray(pc.hu_profile(jnp.asarray(1e9))), np.pi ** -0.25, atol=1e-8)
    for e in (-3., 1e-4, 0.5, 2e4):
        assert np.isfinite(float(jax.grad(lambda x: pc.hu_profile(x).sum())(e)))


def test_hu_reflection_against_quadrature():
    from scipy.integrate import quad

    def brute(a, x1, x2):
        lo, hi = max(-np.pi / 2, -np.pi / 2 - a), min(np.pi / 2, np.pi / 2 - a)
        tot = 0.
        for l, h in [(-np.pi / 2, x1), (x2, np.pi / 2)]:
            l2, h2 = max(l, lo), min(h, hi)
            if h2 > l2:
                tot += quad(lambda x: np.cos(x) * np.cos(x + a), l2, h2, epsabs=1e-14)[0]
        return 2. / np.pi * tot

    al = np.linspace(-np.pi, np.pi, 151)
    for x1, x2 in [(-0.3, 0.8), (-1.5, -0.2), (0.4, 1.5), (0.2, 0.2)]:
        m = np.asarray(pc.hu_reflection_phase(jnp.asarray(al), x1, x2))
        np.testing.assert_allclose(m, [brute(a, x1, x2) for a in al], atol=1e-14)
        q = quad(lambda a: brute(a, x1, x2) * abs(np.sin(a)), -np.pi, np.pi, limit=200, points=[0.])[0]
        assert float(pc.hu_phase_integral(x1, x2)) == pytest.approx(q, abs=1e-8)
    # an empty band: the Lambert sphere, whose phase integral is 3/2
    lam = pc.lambert_phase_function(jnp.abs(jnp.sin(al)), jnp.cos(al))
    np.testing.assert_allclose(np.asarray(pc.hu_reflection_phase(jnp.asarray(al), 0.3, 0.3)), np.asarray(lam),
                               atol=1e-15)
    assert float(pc.hu_phase_integral(0.3, 0.3)) == pytest.approx(1.5, abs=1e-12)
    # a dark band east of the substellar point: brightest after the eclipse, in Hu's and in kelp's model
    hu = np.asarray(pc.hu_reflection_phase(jnp.asarray(al), 0.2, 1.4))
    kp = np.asarray(pc.inhomogeneous_reflection(jnp.asarray(al), 0.1, 0.8, 0.2, 1.4, 0.3)[0])
    assert al[np.argmax(hu)] > 0 and al[np.argmax(kp)] > 0


def test_hu_boundaries():
    P = pc.hu_profile(jnp.asarray(0.5))
    xi = -np.pi + 2. * np.pi * np.arange(1024) / 1024
    day = np.abs(xi) <= np.pi / 2
    for Tc, expect in ((500., (-90., 90.)), (3000., (0., 0.))):
        np.testing.assert_allclose(np.degrees(np.asarray(pc.hu_boundaries(P, 2000., Tc))), expect)
    for Tc in (1500., 1800.):
        x1, x2 = (float(v) for v in pc.hu_boundaries(P, 2000., Tc))
        hot = xi[day & (2000. * np.asarray(P) > Tc)]
        assert hot.min() - 2 * np.pi / 1024 < x1 <= hot.min()
        assert hot.max() <= x2 < hot.max() + 2 * np.pi / 1024
    g = jax.grad(lambda t: pc.hu_phase_integral(*pc.hu_boundaries(P, 2000., t)))(1500.)
    assert np.isfinite(float(g)) and float(g) > 0


def test_hu_cloud_level():
    """``tcfrac`` in (0, 1) always gives a partial cloud band, the same for every ``T0``
    (``tcond = T0`` times the level), from the coolest to the hottest dayside point."""
    for eps in (-3., 0.5, 5., 50.):
        P = pc.hu_profile(jnp.asarray(eps))
        day = np.asarray(P)[256:769]
        assert float(pc.hu_cloud_level(P, 0.)) == pytest.approx(day.min())
        assert float(pc.hu_cloud_level(P, 1.)) == pytest.approx(day.max())
        last = None
        for u in (0.05, 0.3, 0.7, 0.95):
            lev = pc.hu_cloud_level(P, u)
            x1, x2 = (float(v) for v in pc.hu_boundaries(P, 1., lev))
            assert -np.pi / 2 <= x1 < x2 <= np.pi / 2 and x2 - x1 < np.pi - 1e-6   # partial
            for T0 in (900., 2500.):
                np.testing.assert_allclose(np.asarray(pc.hu_boundaries(P, T0, T0 * lev)), (x1, x2), atol=1e-12)
            if last is not None:
                assert x2 - x1 <= last                   # a higher tcfrac: more clouds
            last = x2 - x1
        g = jax.grad(lambda u: pc.hu_phase_integral(*pc.hu_boundaries(P, 1., pc.hu_cloud_level(P, u))))(0.5)
        assert np.isfinite(float(g))


def test_hu_cloud_reflection_of_two_strips():
    """Any two cloud strips against quadrature; the band of hu_reflection_phase is the
    special case; the whole dayside is the Lambert sphere (q' = 3/2), nothing is 0."""
    from scipy.integrate import quad
    h = np.pi / 2

    def brute(a, c):
        lo, hi = max(-h, -h - a), min(h, h - a)
        tot = 0.
        for l, u in ((c[0], c[1]), (c[2], c[3])):
            l2, u2 = max(l, lo), min(u, hi)
            if u2 > l2:
                tot += quad(lambda x: np.cos(x) * np.cos(x + a), l2, u2, epsabs=1e-14)[0]
        return 2. / np.pi * tot

    al = np.linspace(-np.pi, np.pi, 151)
    for c in ((-1.4, -0.6, 1.0, 1.5), (-1.55, -1.5, -0.3, 0.9), (-0.2, 0.4, 0.4, 0.4)):
        m = np.asarray(pc.hu_cloud_reflection(jnp.asarray(al), jnp.asarray(c)))
        np.testing.assert_allclose(m, [brute(a, c) for a in al], atol=1e-14)
        q = quad(lambda a: brute(a, c) * abs(np.sin(a)), -np.pi, np.pi, limit=200, points=[0.])[0]
        assert float(pc.hu_cloud_phase_integral(jnp.asarray(c))) == pytest.approx(q, abs=1e-8)
    for x1, x2 in ((-0.3, 0.8), (0.2, 0.2)):
        np.testing.assert_array_equal(np.asarray(pc.hu_reflection_phase(jnp.asarray(al), x1, x2)),
                                      np.asarray(pc.hu_cloud_reflection(jnp.asarray(al), pc.hu_band_intervals(x1, x2))))
    lam = pc.lambert_phase_function(jnp.abs(jnp.sin(al)), jnp.cos(al))
    np.testing.assert_allclose(np.asarray(pc.hu_cloud_reflection(jnp.asarray(al), jnp.asarray([-h, h, h, h]))),
                               np.asarray(lam), atol=1e-15)
    assert float(pc.hu_cloud_phase_integral(jnp.asarray([-h, 0.3, 0.3, h]))) == pytest.approx(1.5, abs=1e-12)
    assert float(pc.hu_cloud_phase_integral(jnp.zeros(4))) == 0.


def _cold_runs(P, T0, tcond):
    """The cold dayside runs of a profile on its grid: [(first, last) node longitude]."""
    xi = -np.pi / 2 + 2. * np.pi / 1024 * np.arange(513)
    cold = T0 * np.asarray(P)[256:769] <= tcond
    runs, start = [], None
    for x, c in zip(xi, cold):
        if c and start is None:
            start = x
        if not c and start is not None:
            runs.append((start, prev))
            start = None
        prev = x
    if start is not None:
        runs.append((start, prev))
    return runs


@pytest.mark.parametrize('eps', [-55., -3., 1., 3., 15., 55., 300.])
def test_hu_cloud_intervals(eps):
    """The cloud intervals are the cold dayside to within a grid cell, for all levels
    (at most two strips: also the one inside the morning terminator, beyond a clear strip
    there); the clear band of hu_boundaries is the one around the hottest point."""
    P = pc.hu_profile(jnp.asarray(eps))
    h, cell = np.pi / 2, 2. * np.pi / 1024
    lo, hi = float(pc.hu_cloud_level(P, 0.)), float(pc.hu_cloud_level(P, 1.))
    for u in np.r_[np.linspace(-0.05, 1.05, 88), 0.003, 0.01]:     # (not a node exactly at the level)
        lev = lo + u * (hi - lo)
        runs = _cold_runs(P, 1., lev)
        assert len(runs) <= 2
        c = np.asarray(pc.hu_cloud_intervals(P, 1., lev))
        got = [(c[0], c[1]), (c[2], c[3])]
        got = [g for g in got if g[1] > g[0]]
        assert len(got) == len(runs), (u, runs, c)
        for (s, e), (r0, r1) in zip(got, runs):
            assert (s == -h if r0 == -h else r0 - cell < s <= r0), (u, s, r0)
            assert (e == h if r1 == h else r1 <= e < r1 + cell), (u, e, r1)
        x1, x2 = (float(v) for v in pc.hu_boundaries(P, 1., lev))
        xi = -h + cell * np.arange(513)
        if not runs or runs == [(-h, h)]:
            assert (x1, x2) == ((-h, h) if not runs else (0., 0.))
            continue
        top = xi[np.argmax(np.asarray(P)[256:769])]
        assert x1 <= top <= x2
        # the band is clear and bounded by cold (or a terminator)
        for s, e in got:
            assert e <= x1 + 1e-12 or s >= x2 - 1e-12


@pytest.mark.parametrize('eps', [-55., -15., 3., 15., 55.])
def test_hu_clouds_continuous_at_the_terminator_temperature(eps):
    """tcond across the temperature of the morning terminator (eps > 0: west; eps < 0:
    east), which is warmer than the dayside minimum next to it: a clear strip opens at
    the terminator, and the reflection, q' and the band edge change continuously (they
    jumped when the strip took the whole western cloud with it). Gradients are finite."""
    P = pc.hu_profile(jnp.asarray(eps))
    day = np.asarray(P)[256:769]
    term = day[0] if eps > 0 else day[-1]
    assert term > day.min() + 1e-4                   # the dayside minimum is inside
    al = jnp.linspace(-np.pi, np.pi, 181)
    out = []
    for d in (-1e-9, 1e-9):
        c = pc.hu_cloud_intervals(P, 1., term + d)
        out.append((np.asarray(pc.hu_cloud_reflection(al, c)), float(pc.hu_cloud_phase_integral(c)),
                    np.asarray(pc.hu_boundaries(P, 1., term + d))))
    np.testing.assert_allclose(out[0][0], out[1][0], atol=1e-6)
    assert out[0][1] == pytest.approx(out[1][1], abs=1e-6)
    np.testing.assert_allclose(out[0][2], out[1][2], atol=1e-6)
    # the old single band would have dropped the strip: a big jump
    c = np.asarray(pc.hu_cloud_intervals(P, 1., term - 1e-9))
    assert max(c[1] - c[0], c[3] - c[2]) > np.radians(5.)
    for d in (-1e-4, 1e-4):
        g = jax.grad(lambda t: pc.hu_cloud_phase_integral(pc.hu_cloud_intervals(P, 1., t)))(term + d)
        assert np.isfinite(float(g)) and float(g) != 0.


def test_hu_thermal_against_quadrature():
    """The thermal flux of Hu et al., as a fit computes it (on the phase grid, then
    interpolated), against scipy's adaptive quadrature over longitude (split at the
    terminator) of scipy's profile. At small eps the profile falls to 0 at the terminator
    as distance^1/4: fixed longitude nodes were off by 1e-2 of the peak in the infrared."""
    from scipy.integrate import quad

    par = dict(abond=0.1, fgreen=1., teff=6000., a=2.5, p=0.15)
    x, w = np.polynomial.legendre.leggauss(40)
    lat = 0.5 * np.pi * x
    wlat = 0.5 * np.pi * w * np.cos(lat) ** 2
    T0 = par['fgreen'] * par['teff'] / np.sqrt(par['a']) * (1. - par['abond']) ** 0.25
    alpha = np.array([-2.9, -1.7, -0.6, 0.15, 1.1, 2.3, 3.05])
    # band (um): (eps, tolerance / peak). Below eps = 1e-3 the terminator layers are
    # thinner than the profile's grid (5e-5 - 2e-4 of the peak at 15 um); the linear
    # blend that stood in for the table there was off by 5e-3 at 15 um for eps = 3e-4.
    cases = {(4., 5.): [(0., 1e-5), (0.01, 1e-5), (0.3, 1e-5), (-1., 1e-5)],
             (0.6, 1.): [(0., 1e-5), (0.01, 1e-5), (0.3, 1e-5), (-1., 1e-5)],
             (13., 17.): [(3e-4, 3e-4), (-3e-5, 3e-4)]}
    for (lo, hi), runs in cases.items():
        wl = np.linspace(lo - 0.05, hi + 0.15, 60) * 1e-6
        tab = pc.band_planck_table(wl, ((wl > lo * 1e-6) & (wl < hi * 1e-6)).astype(float))
        star = float(pc.band_planck(tab, par['teff']))
        planck = jax.jit(lambda T: pc.band_planck(tab, T))
        for eps, tol in runs:
            prof = _hu_reference_profile(eps)

            def lon(u, al):
                T = T0 * prof(u - al) * np.cos(lat) ** 0.25
                return np.cos(u) * np.sum(wlat * np.asarray(planck(T)))

            ref = []
            for al in alpha:
                c = np.mod(al, np.pi) - 0.5 * np.pi
                ref.append(sum(quad(lon, l, h, args=(al,), epsabs=0., epsrel=1e-10, limit=200)[0]
                               for l, h in ((-0.5 * np.pi, c), (c, 0.5 * np.pi))))
            ref = par['p'] ** 2 * np.array(ref) / (np.pi * star)
            P = pc.hu_profile(jnp.asarray(eps))
            Fg = pc.hu_thermal_grid(P, **par, table=tab)
            peak = float(jnp.max(Fg))
            fit = np.asarray(pc.periodic_interp(Fg, jnp.asarray(alpha)))
            assert np.max(np.abs(fit - ref)) < tol * peak, (lo, eps)
            # the phase grid: interpolating from it is as good as computing at the phases
            direct = np.asarray(pc.hu_thermal(alpha, P, **par, table=tab))
            assert np.max(np.abs(fit - direct)) < 1e-6 * peak, (lo, eps)


def test_lambert_sphere_against_disk_integration():
    """``[sin a + (pi - a) cos a] / pi`` is the reflection of a Lambert sphere: the
    integral of cos(incidence) cos(emission) over the lit, visible surface, normalised at
    full phase."""
    lat, wlat = np.polynomial.legendre.leggauss(200)
    lat, wlat = 0.5 * np.pi * lat, 0.5 * np.pi * wlat
    for a in (0., 0.4, 1.3, 2.5, 3.):
        lo, hi = max(-np.pi / 2, a - np.pi / 2), np.pi / 2      # observer longitudes, lit
        x, w = np.polynomial.legendre.leggauss(200)
        phi = lo + (hi - lo) * 0.5 * (x + 1.)
        wphi = (hi - lo) * 0.5 * w
        I = np.sum(wphi * np.cos(phi) * np.cos(phi - a)) * np.sum(wlat * np.cos(lat) ** 3)
        assert I / (np.pi * 4. / 3. / 2.) == pytest.approx(float(pc.lambert_phase_function(np.sin(a), np.cos(a))),
                                                          abs=1e-12)


# ----------------------------------------------------------------------
# Models through the front end
# ----------------------------------------------------------------------
def _lc(t, seed=0, sigma=1e-4):
    rng = np.random.default_rng(seed)
    return t, 1. + rng.normal(0., sigma, t.size), np.full(t.size, sigma)


def _base(insts=('CH',), per=PER):
    pri = {'P_p1': ('fixed', per), 't0_p1': ('normal', [T0, 0.001]), 'p_p1': ('uniform', [0.06, 0.08]),
           'b_p1': ('uniform', [0., 0.6]), 'a_p1': ('uniform', [2.4, 2.8]), 'ecc_p1': ('fixed', 0.),
           'omega_p1': ('fixed', 90.), 't_secondary_p1': ('normal', [T0 + per / 2, 0.003])}
    for n in insts:
        pri.update({f'q1_{n}': ('uniform', [0., 1.]), f'q2_{n}': ('uniform', [0., 1.])})
    return pri


MODELS = {
    'lambert': {'aglambert_p1': ('uniform', [0., 1.])},
    'kelp_reflection': {'singlescat_p1': ('uniform', [0., 1.]), 'g_p1': ('uniform', [-0.9, 0.9])},
    'kelp_inhomogeneous': {'agkelp_p1': ('uniform', [0., 0.5]), 'w0_p1': ('uniform', [0., 0.5]),
                           'wp_p1': ('uniform', [0., 0.5]), 'x1_p1': ('uniform', [-90., 0.]),
                           'x2_p1': ('uniform', [0., 90.])},
    'kelp_thermal': {'cml11_p1': ('uniform', [0., 0.3]), 'hotspotoff_p1': ('uniform', [-40., 40.]),
                     'wdrag_p1': ('fixed', 4.5), 'alpha_p1': ('fixed', 0.6), 'fprime_p1': ('uniform', [0.5, 1.]),
                     'teff': ('normal', [8000., 100.])},
    'hu': {'abond_p1': ('uniform', [0., 0.9]), 'epsilon_p1': ('uniform', [-10., 10.]),
           'fgreen_p1': ('uniform', [1., 2.]), 'tcond_p1': ('uniform', [1000., 3000.]),
           'kappa_p1': ('uniform', [0., 3.]), 'teff': ('normal', [8000., 100.])},
    'hu_reflection': {'refl0_p1': ('uniform', [0., 0.5]), 'refl1_p1': ('uniform', [0., 0.5]),
                      'xi1_p1': ('uniform', [-90., 0.]), 'xi2_p1': ('uniform', [0., 90.])},
}


def _dataset(kinds, t=None, nuisance=True, **kw):
    t = T0 + np.linspace(-0.2, PER + 0.2, 800) if t is None else t
    pri = _base()
    for k in kinds:
        pri.update(MODELS[k])
    if nuisance:
        pri.update({'mdilution_CH': ('fixed', 1.), 'mflux_CH': ('normal', [0., 1e-3]),
                    'sigma_w_CH': ('loguniform', [1., 1e4])})
    tt, y, e = _lc(t)
    kw.setdefault('filters', {'CH': _filter()})
    return _quiet(osiris.load, priors=pri, t_lc={'CH': tt}, y_lc={'CH': y}, yerr_lc={'CH': e}, **kw)


def _direct(kind, pv, alpha, model, cosi):
    """The planet flux of one model at phase angles ``alpha`` (circular orbit) from the
    functions."""
    a, p = float(pv['a_p1']), float(pv['p_p1'])
    pa2 = (p / a) ** 2
    if kind == 'lambert':                       # cos(phase angle) = cos(alpha) sin i
        c = jnp.cos(alpha) * jnp.sqrt(1. - cosi ** 2)
        return pv['aglambert_p1'] * pa2 * pc.lambert_phase_function(jnp.sqrt(1. - c ** 2), c)
    if kind == 'kelp_reflection':
        psi, ag = pc.homogeneous_reflection(alpha, pv['singlescat_p1'], pv['g_p1'])
        return ag * psi * pa2
    if kind == 'kelp_inhomogeneous':
        psi, _, _ = pc.inhomogeneous_reflection(alpha, pv['w0_p1'], pv['wp_p1'], jnp.radians(pv['x1_p1']),
                                                jnp.radians(pv['x2_p1']), pv['agkelp_p1'])
        return pv['agkelp_p1'] * psi * pa2
    band = model.config['CH']['band']
    if kind == 'kelp_thermal':
        Fg = pc.kelp_thermal_grid(jnp.radians(pv['hotspotoff_p1']), pv['wdrag_p1'], pv['alpha_p1'], pv['cml11_p1'],
                                  pv['teff'], a, p, pv['fprime_p1'], band)
        return pc.periodic_interp(Fg, alpha)
    if kind == 'hu_reflection':
        lam = pc.lambert_phase_function(jnp.abs(jnp.sin(alpha)), jnp.cos(alpha))
        x1, x2 = jnp.radians(pv['xi1_p1']), jnp.radians(pv['xi2_p1'])
        return 2. / 3. * pa2 * (pv['refl0_p1'] * lam + pv['refl1_p1'] * pc.hu_reflection_phase(alpha, x1, x2))
    if kind == 'hu':
        P = pc.hu_profile(pv['epsilon_p1'])
        T0e = pv['teff'] / np.sqrt(a) * (1. - pv['abond_p1']) ** 0.25
        cl = pc.hu_cloud_intervals(P, T0e, pv['tcond_p1'])
        r0 = pv['abond_p1'] / (1. + 2. / 3. * pv['kappa_p1'] * pc.hu_cloud_phase_integral(cl))
        r1 = pv['kappa_p1'] * r0
        lam = pc.lambert_phase_function(jnp.abs(jnp.sin(alpha)), jnp.cos(alpha))
        Fg = pc.hu_thermal_grid(P, pv['abond_p1'], pv['fgreen_p1'], pv['teff'], a, p, band)
        return pc.periodic_interp(Fg, alpha) + 2. / 3. * pa2 * (r0 * lam + r1 * pc.hu_cloud_reflection(alpha, cl))


@pytest.mark.parametrize('kind', list(MODELS))
def test_models_through_load(kind):
    """The phase curve of each model is wired as ``transit x (1 + F_planet x visible)``:
    out of the transit and eclipse the planet model is ``1 + F_planet`` (the functions at
    the circular phase angle), inside the eclipse 1; gradients are finite, also at the
    centres of the transit and the eclipse (points exactly there)."""
    t = T0 + np.concatenate([np.linspace(-0.2, PER + 0.2, 800), [0., PER / 2, PER]])
    ds = _dataset([kind], t=t)
    assert ds.models['CH'] == dict(transit=True, eclipse=True, phasecurve=True, ld=True, map=False)
    m = ds.model()
    ps = m.prior_set
    draws = ps.sample(np.random.default_rng(1), 12)
    nvalid = 0
    for x in draws:
        pv = m.params(jnp.asarray(x))
        if not np.isfinite(float(m.log_likelihood(x))):
            continue
        nvalid += 1
        P, a, p, cosi, ecc, wr, tsec, t0e = m._eclipse_frame(pv, m.config['CH']['planets'][0])
        tt = jnp.asarray(m.data['CH']['t'])
        M = np.asarray(m.planet_model(pv, 'CH', tt))
        ph = ((np.asarray(tt) - float(t0e)) / PER) % 1.
        alpha = jnp.asarray(2. * np.pi * ph - np.pi)
        F = np.asarray(_direct(kind, pv, alpha, m, cosi))
        dur = 0.08                                       # in phase: well outside the events
        out = (np.abs(ph - 0.5) > dur) & (np.minimum(ph, 1. - ph) > dur)
        np.testing.assert_allclose(M[out] - 1., F[out], rtol=0, atol=1e-13)
        # (the phase from the times near 2.46e6 d is rounded to ~1e-10)
        np.testing.assert_allclose(np.asarray(m.planet_phase_curve(pv, 'CH', 'p1', jnp.asarray(ph - 0.5))), F,
                                   rtol=0, atol=1e-8 * np.abs(F).max())
        mid = np.abs(np.asarray(tt) - float(tsec)) < 0.01   # total eclipse
        np.testing.assert_allclose(M[mid], np.asarray(m.planet_model(pv, 'CH', tt, parts=True)[1][0])[mid])
        assert np.all(np.abs(M[mid] - 1.) < 1e-12)
        assert np.all(np.isfinite(np.asarray(jax.grad(m.log_density)(jnp.asarray(x)))))
    assert nvalid >= 4


def test_prior_rules_and_errors():
    # every missing parameter at once, with the teff and filter needs
    pri = _base()
    pri.update({'cml11_p1': ('uniform', [0., 0.3]), 'abond_p1': ('uniform', [0., 1.]),
                'tcond_p1': ('uniform', [1e3, 3e3]), 'x1prime_p1': ('uniform', [-1., 0.]),
                'agkelp_p1': ('uniform', [0., 1.])})
    with pytest.raises(osiris.MissingPriorError) as err:
        _quiet(osiris.load, priors=pri, t_lc={'CH': _lc(T0 + np.linspace(0, 1, 50))[0]},
               y_lc={'CH': np.ones(50)}, yerr_lc={'CH': np.full(50, 1e-4)})
    missing = set(err.value.missing)
    assert {'hotspotoff_p1', 'wdrag_p1', 'alpha_p1', 'fprime_p1', 'epsilon_p1', 'fgreen_p1', 'kappa_p1',
            'w0_p1', 'wp_p1', 'x2prime_p1', 'teff'} <= missing
    assert 'x1_p1' not in missing and 'fp_p1' not in missing
    assert any('filters=' in p for p in err.value.problems)
    # fp is not used by a physical model alone
    with pytest.raises(osiris.MissingPriorError, match='is not used'):
        _quiet(osiris.load, priors=dict(_base(), aglambert_p1=('uniform', [0., 1.]), fp_p1=('uniform', [0., 1e-3]),
                                        **_nuisance()), **_data())
    # but it is with a sinusoidal term, which needs it
    ds = _quiet(osiris.load, priors=dict(_base(), aglambert_p1=('uniform', [0., 1.]), fp_p1=('uniform', [0., 1e-3]),
                                         phaseoffset_p1=('uniform', [-30., 30.]), **_nuisance()), **_data())
    assert ds.model().config['CH']['planets'][0]['fp'] == 'fp_p1'
    # phase curves need a transit model
    pri = {k: v for k, v in _base().items() if k[:2] != 'q1' and k[:2] != 'q2'}
    with pytest.raises(ValueError, match='limb-darkening'):
        _quiet(osiris.load, priors=dict(pri, aglambert_p1=('uniform', [0., 1.]), **_nuisance()), **_data())
    # fprime does not switch on an fp eclipse (names are matched as whole words)
    ds = _dataset(['kelp_thermal'])
    assert 'fp' not in ds.model().config['CH']['planets'][0]
    # filters: metres, and checked
    with pytest.raises(ValueError, match='metres'):
        _dataset(['kelp_thermal'], filters={'CH': (np.linspace(0.4, 1., 10), np.ones(10))})
    with pytest.raises(TypeError, match="prior on 'teff'"):
        _dataset(['kelp_thermal']).fit(stellar_teff=8000.)
    with pytest.raises(ValueError, match='unknown instrument'):
        _dataset(['kelp_thermal'], filters={'XX': _filter()})
    # kelp and Hu et al. assume a circular orbit: a warning for an eccentric one
    pri = dict(_base(), **MODELS['kelp_reflection'], **_nuisance())
    pri.update(ecc_p1=('uniform', [0., 0.1]), omega_p1=('uniform', [0., 360.]))
    with pytest.warns(UserWarning, match='circular'):
        osiris.load(priors=pri, **_data()).model()


def _nuisance():
    return {'mdilution_CH': ('fixed', 1.), 'mflux_CH': ('normal', [0., 1e-3]), 'sigma_w_CH': ('loguniform', [1., 1e4])}


def _data(n=200):
    t, y, e = _lc(T0 + np.linspace(-0.2, PER + 0.2, n))
    return dict(t_lc={'CH': t}, y_lc={'CH': y}, yerr_lc={'CH': e})


def test_kipping_mappings():
    """``wa, wb`` and ``y1, y2`` map to the documented values, and uniform draws are uniform
    over the allowed regions: the triangle ``w0, wp >= 0, w0 + wp <= 1`` (density 2) and
    ``-1 <= sin x1 <= sin x2 <= 1`` (density 1/2)."""
    w0, wp = pc.albedos_from_kipping(0.81, 0.25)
    assert (float(w0), float(wp)) == pytest.approx((0.225, 0.675), abs=1e-15)
    x1, x2 = pc.longitudes_from_kipping(0.5, 0.64)
    assert (np.sin(float(x1)), np.sin(float(x2))) == pytest.approx((-0.2, 0.6), abs=1e-14)
    u = np.random.default_rng(2).uniform(size=(4, 400_000))
    w0, wp = map(np.asarray, pc.albedos_from_kipping(u[0], u[1]))
    assert w0.min() >= 0. and wp.min() >= 0. and (w0 + wp).max() <= 1.
    for frac, area in (((w0 < 0.5) & (wp < 0.5), 0.25), (w0 > 0.5, 0.125), (wp > 0.5, 0.125)):
        assert frac.mean() == pytest.approx(2. * area, abs=4e-3)
    s1, s2 = (np.sin(np.asarray(x)) for x in pc.longitudes_from_kipping(u[2], u[3]))
    assert s1.min() >= -1. and s2.max() <= 1. and np.all(s1 <= s2)
    for frac, area in ((s2 < 0., 0.5), (s1 > 0., 0.5), ((s1 < 0.) & (s2 > 0.), 1.)):
        assert frac.mean() == pytest.approx(0.5 * area, abs=4e-3)


KIPPING = {'agkelp_p1': ('uniform', [0., 0.5]), 'wa_p1': ('uniform', [0., 1.]), 'wb_p1': ('uniform', [0., 1.]),
           'y1_p1': ('uniform', [0., 1.]), 'y2_p1': ('uniform', [0., 1.])}


def test_kelp_inhomogeneous_kipping_through_load():
    """``wa``/``wb`` and ``y1``/``y2`` priors give kelp's inhomogeneous model with the mapped
    ``w0``, ``wp``, ``x1``, ``x2`` (also reported as derived quantities); no prior draw
    breaks ``w0 + wp <= 1`` or ``x1 <= x2``; gradients are finite."""
    ds = _quiet(osiris.load, priors=dict(_base(), **KIPPING, **_nuisance()), **_data())
    m = ds.model()
    names = m.config['CH']['planets'][0]['pc'][0]['names']
    assert set(names) == {'agkelp', 'wa', 'wb', 'y1', 'y2'}
    phase = np.linspace(-0.45, 0.45, 91)              # from the eclipse, away from the transit
    nvalid = 0
    for x in m.prior_set.sample(np.random.default_rng(3), 20):
        pv = m.params(jnp.asarray(x))
        w0, wp = pc.albedos_from_kipping(pv['wa_p1'], pv['wb_p1'])
        x1, x2 = pc.longitudes_from_kipping(pv['y1_p1'], pv['y2_p1'])
        psi, _, ok = pc.inhomogeneous_reflection(jnp.asarray(2. * np.pi * phase), w0, wp, x1, x2, pv['agkelp_p1'])
        assert bool(ok) == np.isfinite(float(m.log_likelihood(x)))
        if not ok:                                    # (no g for this A_g)
            continue
        nvalid += 1
        a, p = float(pv['a_p1']), float(pv['p_p1'])
        F = np.asarray(pv['agkelp_p1'] * psi * (p / a) ** 2)
        # (as above: the phase from the times near 2.46e6 d is rounded to ~1e-10)
        np.testing.assert_allclose(np.asarray(m.planet_phase_curve(pv, 'CH', 'p1', jnp.asarray(phase))), F,
                                   rtol=0, atol=1e-8 * np.abs(F).max())
        der = m.phase_curve_parameters(pv, 'CH', 'p1')
        assert {k: float(der[f'kelpinh_{k}']) for k in ('w0', 'wp', 'x1', 'x2')} == pytest.approx(
            dict(w0=float(w0), wp=float(wp), x1=np.degrees(float(x1)), x2=np.degrees(float(x2))), abs=1e-12)
        assert np.all(np.isfinite(np.asarray(jax.grad(m.log_density)(jnp.asarray(x)))))
    assert nvalid >= 5
    # the usual parametrisation reports no mapped quantities
    ds = _dataset(['kelp_inhomogeneous'])
    m = ds.model()
    pv = m.params(jnp.asarray(m.prior_set.sample(np.random.default_rng(0), 1)[0]))
    assert not {'kelpinh_w0', 'kelpinh_x1'} & set(m.phase_curve_parameters(pv, 'CH', 'p1'))


def test_kelp_inhomogeneous_kipping_prior_rules():
    """A missing partner is asked for with a uniform [0, 1] suggestion; two parametrisations
    of the albedos or of the band, or Kipping-style priors beyond [0, 1], are refused."""
    def problems(**pri):
        with pytest.raises(osiris.MissingPriorError) as err:
            _quiet(osiris.load, priors=dict(_base(), **_nuisance(), **pri), **_data())
        return err.value
    err = problems(**{k: v for k, v in KIPPING.items() if k not in ('wb_p1', 'y1_p1')})
    assert err.missing['wb_p1'][1] == ('uniform', [0., 1.]) and err.missing['y1_p1'][1] == ('uniform', [0., 1.])
    assert 'w0_p1' not in err.missing and 'x1_p1' not in err.missing
    err = problems(**KIPPING, w0_p1=('uniform', [0., 1.]), wp_p1=('uniform', [0., 1.]))
    assert any('wa_p1/wb_p1 and w0_p1/wp_p1' in p for p in err.problems)
    err = problems(**KIPPING, x1prime_p1=('uniform', [-1., 0.]), x2prime_p1=('uniform', [0., 1.]))
    assert any('y1_p1/y2_p1 and x1prime_p1/x2prime_p1' in p for p in err.problems)
    err = problems(**dict(KIPPING, wa_p1=('uniform', [0., 2.]), y2_p1=('normal', [0.5, 0.1])))
    assert sum('must lie in [0, 1]' in p for p in err.problems) == 2
    # within [0, 1] is fine (e.g. a fixed value or a beta prior)
    _quiet(osiris.load, priors=dict(_base(), **_nuisance(), **dict(KIPPING, wb_p1=('fixed', 0.),
                                                                   y1_p1=('beta', [2., 2.]))), **_data()).model()


def test_ag_from_g_inverts_g_from_ag():
    """``ag_from_g`` and ``g_from_ag`` are inverses, every ``g`` in (-1, 1) gives an allowed
    albedo, and the model from ``g`` is the model from its albedo."""
    rng = np.random.default_rng(4)
    n = 5000
    g = rng.uniform(-0.99, 0.99, n)
    w0 = rng.uniform(0., 0.5, n) * rng.integers(0, 2, n)
    wp = rng.uniform(0.01, 1., n) * (1. - w0)
    x1, x2 = np.sort(np.arcsin(rng.uniform(-1., 1., (2, n))), axis=0)
    ag = np.asarray(jax.vmap(pc.ag_from_g)(g, w0, wp, x1, x2))
    gb, ok = jax.vmap(pc.g_from_ag)(ag, w0, wp, x1, x2)
    assert np.all(np.asarray(ok))
    np.testing.assert_allclose(np.asarray(gb), g, rtol=0, atol=1e-11)
    for i in range(5):
        psi_g, ag_g, ok_g = pc.inhomogeneous_reflection_g(ALPHA, w0[i], wp[i], x1[i], x2[i], g[i])
        psi_a, g_a, ok_a = pc.inhomogeneous_reflection(ALPHA, w0[i], wp[i], x1[i], x2[i], ag[i])
        assert bool(ok_g) and bool(ok_a) and float(ag_g) == pytest.approx(ag[i], rel=1e-13)
        np.testing.assert_allclose(np.asarray(psi_g), np.asarray(psi_a), rtol=0, atol=1e-10)
    assert not bool(pc.inhomogeneous_reflection_g(ALPHA, 0., 0.9, -0.2, 0.5, 1.)[2])


GKELP = {'gkelp_p1': ('uniform', [-1., 1.]), 'wa_p1': ('uniform', [0., 1.]), 'wb_p1': ('uniform', [0., 1.]),
         'y1_p1': ('uniform', [0., 1.]), 'y2_p1': ('uniform', [0., 1.])}


def test_kelp_inhomogeneous_gkelp_through_load():
    """A ``gkelp`` prior instead of ``agkelp`` switches kelp's inhomogeneous model on, with
    the albedo from :func:`ag_from_g` (reported as ``kelpinh_Ag``); with ``wa``/``wb`` and
    ``y1``/``y2`` every prior draw is allowed (no -inf region left); gradients are finite."""
    pri = dict(_base(), **GKELP, **_nuisance())
    assert osiris.priors.model_report(pri, ['CH'])['CH']['phasecurve']
    m = _quiet(osiris.load, priors=pri, **_data()).model()
    assert set(m.config['CH']['planets'][0]['pc'][0]['names']) == {'gkelp', 'wa', 'wb', 'y1', 'y2'}
    phase = np.linspace(-0.45, 0.45, 91)
    for x in m.prior_set.sample(np.random.default_rng(5), 20):
        assert np.isfinite(float(m.log_likelihood(x)))
        pv = m.params(jnp.asarray(x))
        w0, wp = pc.albedos_from_kipping(pv['wa_p1'], pv['wb_p1'])
        x1, x2 = pc.longitudes_from_kipping(pv['y1_p1'], pv['y2_p1'])
        ag = pc.ag_from_g(pv['gkelp_p1'], w0, wp, x1, x2)
        psi = pc.inhomogeneous_reflection(jnp.asarray(2. * np.pi * phase), w0, wp, x1, x2, ag)[0]
        a, p = float(pv['a_p1']), float(pv['p_p1'])
        F = np.asarray(ag * psi * (p / a) ** 2)
        # (the phase from the times near 2.46e6 d is rounded to ~1e-10)
        np.testing.assert_allclose(np.asarray(m.planet_phase_curve(pv, 'CH', 'p1', jnp.asarray(phase))), F,
                                   rtol=0, atol=1e-8 * np.abs(F).max())
        der = m.phase_curve_parameters(pv, 'CH', 'p1')
        assert float(der['kelpinh_Ag']) == pytest.approx(float(ag), rel=1e-12)
        assert 'kelpinh_g' not in der
        assert np.all(np.isfinite(np.asarray(jax.grad(m.log_density)(jnp.asarray(m.prior_set.unconstrain(x))))))


def test_kelp_inhomogeneous_gkelp_prior_rules():
    """``agkelp`` and ``gkelp`` together, or ``gkelp`` beyond (-1, 1), are refused; Hu et al.'s
    model with a ``gkelp`` one names it."""
    def problems(**pri):
        with pytest.raises(osiris.MissingPriorError) as err:
            _quiet(osiris.load, priors=dict(_base(), **_nuisance(), **pri), **_data())
        return err.value.problems
    assert any('gkelp_p1 and agkelp_p1' in p for p in problems(**GKELP, agkelp_p1=('uniform', [0., 0.6])))
    for bad in (('uniform', [-2., 1.]), ('normal', [0., 0.2]), ('fixed', 1.)):
        assert any('gkelp_p1: the asymmetry factor' in p for p in problems(**dict(GKELP, gkelp_p1=bad)))
    # a truncated normal within (-1, 1) (e.g. Heng et al. 2021's g prior) is fine
    _quiet(osiris.load, priors=dict(_base(), **_nuisance(), **dict(GKELP, gkelp_p1=(
        'truncatednormal', [0., 0.2, -1., 1.]))), **_data()).model()
    pri = dict(_base(), **MODELS['hu'], **GKELP, **_nuisance())
    with pytest.raises(osiris.MissingPriorError, match='counted twice') as err:
        _quiet(osiris.load, priors=pri, filters={'CH': _filter()}, **_data())
    assert any('abond_p1' in p and 'gkelp_p1' in p for p in err.value.problems)


HU_COMMON = {'epsilon_p1': ('uniform', [-10., 10.]), 'fgreen_p1': ('uniform', [1., 2.]),
             'teff': ('normal', [8000., 100.])}
HU_FRAC = dict(HU_COMMON, abond_p1=('uniform', [0., 0.9]), kappa_p1=('uniform', [0., 3.]),
               tcfrac_p1=('uniform', [0., 1.]))
HU_R = dict(HU_COMMON, ra_p1=('uniform', [0., 1.]), rb_p1=('uniform', [0., 1.]), tcfrac_p1=('uniform', [0., 1.]))


def _hu_direct(pv, alpha, band):
    """Hu et al.'s model with ``tcfrac`` (and ``ra``/``rb`` or ``abond``/``kappa``) from the
    functions: (flux, A_B, r0, r1, xi1, xi2, tcond)."""
    a, p = float(pv['a_p1']), float(pv['p_p1'])
    P = pc.hu_profile(pv['epsilon_p1'])
    lev = pc.hu_cloud_level(P, pv['tcfrac_p1'])
    x1, x2 = pc.hu_boundaries(P, 1., lev)
    cl = pc.hu_cloud_intervals(P, 1., lev)
    qp = pc.hu_cloud_phase_integral(cl)
    if 'ra_p1' in pv:
        r0, r1 = pc.albedos_from_kipping(pv['ra_p1'], pv['rb_p1'])
        ab = r0 + 2. / 3. * r1 * qp
    else:
        ab = pv['abond_p1']
        r0 = ab / (1. + 2. / 3. * pv['kappa_p1'] * qp)
        r1 = pv['kappa_p1'] * r0
    lam = pc.lambert_phase_function(jnp.abs(jnp.sin(alpha)), jnp.cos(alpha))
    Fg = pc.hu_thermal_grid(P, ab, pv['fgreen_p1'], pv['teff'], a, p, band)
    F = pc.periodic_interp(Fg, alpha) + 2. / 3. * (p / a) ** 2 * (r0 * lam + r1 * pc.hu_cloud_reflection(alpha, cl))
    tc = pv['teff'] / np.sqrt(a) * (1. - ab) ** 0.25 * lev
    return F, ab, r0, r1, x1, x2, tc


@pytest.mark.parametrize('setup', ['ra', 'abond'])
def test_hu_tcfrac_through_load(setup):
    """Hu et al.'s model with ``tcfrac`` (and ``ra``, ``rb`` or ``abond``, ``kappa``) agrees with
    the functions; the derived ``hu_tcond`` puts the band where ``tcond`` would. With ``ra``,
    ``rb`` every prior draw is allowed (no -inf region), A_B and kappa are derived; gradients
    are finite."""
    pri = dict(_base(), **(HU_R if setup == 'ra' else HU_FRAC), **_nuisance())
    assert osiris.priors.model_report(pri, ['CH'])['CH']['phasecurve']
    m = _quiet(osiris.load, priors=pri, filters={'CH': _filter()}, **_data()).model()
    names = set(m.config['CH']['planets'][0]['pc'][0]['names'])
    assert names == ({'ra', 'rb', 'epsilon', 'fgreen', 'tcfrac', 'teff'} if setup == 'ra'
                     else {'abond', 'epsilon', 'fgreen', 'tcfrac', 'kappa', 'teff'})
    band = m.config['CH']['band']
    phase = np.linspace(-0.45, 0.45, 91)
    alpha = jnp.asarray(2. * np.pi * phase)
    ok = 0
    for x in m.prior_set.sample(np.random.default_rng(7), 20):
        pv = m.params(jnp.asarray(x))
        F, ab, r0, r1, x1, x2, tc = _hu_direct(pv, alpha, band)
        lnl = float(m.log_likelihood(x))
        if setup == 'abond' and not float(r0 + r1) <= 1.:
            assert lnl == -np.inf
            continue
        assert np.isfinite(lnl)
        ok += 1
        F = np.asarray(F)
        np.testing.assert_allclose(np.asarray(m.planet_phase_curve(pv, 'CH', 'p1', jnp.asarray(phase))), F,
                                   rtol=0, atol=1e-8 * np.abs(F).max())
        der = m.phase_curve_parameters(pv, 'CH', 'p1')
        for k, v in dict(r0=r0, r1=r1, xi1=jnp.degrees(x1), xi2=jnp.degrees(x2), tcond=tc).items():
            assert float(der[f'hu_{k}']) == pytest.approx(float(v), rel=1e-10, abs=1e-12)
        # the band from tcond = hu_tcond is the same
        T0e = pv['teff'] / np.sqrt(float(pv['a_p1'])) * (1. - ab) ** 0.25
        np.testing.assert_allclose(np.asarray(pc.hu_boundaries(pc.hu_profile(pv['epsilon_p1']), T0e, tc)),
                                   np.asarray((x1, x2)), atol=1e-10)
        if setup == 'ra':
            assert float(der['hu_abond']) == pytest.approx(float(ab), rel=1e-12)
            assert float(der['hu_kappa']) == pytest.approx(float(r1 / r0), rel=1e-12)
            assert 0. <= float(ab) < 1. and float(r0 + r1) <= 1. + 1e-12
        else:
            assert 'hu_abond' not in der and 'hu_kappa' not in der
        assert np.all(np.isfinite(np.asarray(jax.grad(m.log_density)(jnp.asarray(m.prior_set.unconstrain(x))))))
    assert ok == 20 if setup == 'ra' else ok > 0


def test_hu_reparametrisation_prior_rules():
    """``ra``/``rb`` with ``tcond`` (A_B would have several solutions), with ``abond``/``kappa``,
    ``tcond`` with ``tcfrac``, and ``ra``, ``rb``, ``tcfrac`` beyond [0, 1] are refused; a
    missing one is asked for with a uniform [0, 1] suggestion; Hu et al.'s model with ``ra``
    combined with another physical model names ``ra``."""
    def problems(pri, filters=True):
        with pytest.raises(osiris.MissingPriorError) as err:
            _quiet(osiris.load, priors=dict(_base(), **_nuisance(), **pri),
                   filters={'CH': _filter()} if filters else None, **_data())
        return err.value.problems + [str(err.value)]
    tcond = ('uniform', [1000., 3000.])
    no_frac = {k: v for k, v in HU_R.items() if k != 'tcfrac_p1'}
    assert any('several solutions' in p for p in problems(dict(no_frac, tcond_p1=tcond)))
    assert any('several solutions' in p for p in problems(dict(HU_R, tcond_p1=tcond)))
    assert any('tcond_p1 and tcfrac_p1' in p for p in problems(dict(HU_FRAC, tcond_p1=tcond)))
    for extra in ({'abond_p1': ('uniform', [0., 1.])}, {'kappa_p1': ('uniform', [0., 3.])}):
        assert any('give one parametrisation' in p for p in problems(dict(HU_R, **extra)))
    for q in ('ra_p1', 'rb_p1', 'tcfrac_p1'):
        for bad in (('uniform', [0., 1.2]), ('normal', [0.5, 0.1])):
            assert any(p.startswith(f'{q}:') and 'prior support' in p for p in problems(dict(HU_R, **{q: bad})))
    # a missing rb / tcfrac (also with abond and kappa) is asked for
    for pri, miss in ((no_frac, 'tcfrac_p1'), ({k: v for k, v in HU_R.items() if k != 'rb_p1'}, 'rb_p1'),
                      ({k: v for k, v in HU_FRAC.items() if k != 'tcfrac_p1'}, 'tcfrac_p1')):
        if miss == 'tcfrac_p1' and 'abond_p1' in pri:     # abond + kappa alone ask for tcond
            assert any('tcond_p1' in p for p in problems(pri))
        else:
            assert any(miss in p for p in problems(pri))
    # without the abond/kappa/tcond setup's -inf: the Hu combination names ra
    with pytest.raises(osiris.MissingPriorError, match='counted twice') as err:
        _quiet(osiris.load, priors=dict(_base(), **_nuisance(), **HU_R, **MODELS['lambert']),
               filters={'CH': _filter()}, **_data())
    assert any('ra_p1' in p and 'aglambert_p1' in p for p in err.value.problems)


def test_hu_is_not_combined_with_other_physical_models():
    """Hu et al.'s model has reflection and thermal emission: with another physical model
    for the same planet and instrument one would be counted twice (an error naming both);
    on different instruments they are fine, and so are the other models together."""
    for other in ('hu_reflection', 'lambert', 'kelp_reflection', 'kelp_thermal'):
        with pytest.raises(osiris.MissingPriorError, match='counted twice') as err:
            _dataset(['hu', other])
        key = osiris.priors.PHASE_CURVE_MODELS[other][0]
        assert any('abond_p1' in p and f'{key}_p1' in p for p in err.value.problems)
    # with the cloud parameters as well (the case of the guide)
    with pytest.raises(osiris.MissingPriorError, match='refl0_p1'):
        _dataset(['hu', 'hu_reflection'])
    # per instrument: Hu et al. for CH, Hu et al.'s reflection for another instrument
    pri = dict(_base(insts=('CH', 'CX')), teff=('normal', [8000., 100.]))
    pri.update({k + '_CH': v for k, v in MODELS['hu'].items() if k != 'teff'})
    pri.update({k + '_CX': v for k, v in MODELS['hu_reflection'].items()})
    for n in ('CH', 'CX'):
        pri.update({f'mdilution_{n}': ('fixed', 1.), f'mflux_{n}': ('normal', [0., 1e-3]),
                    f'sigma_w_{n}': ('loguniform', [1., 1e4])})
    tt, y, e = _lc(T0 + np.linspace(-0.2, PER + 0.2, 200))
    ds = _quiet(osiris.load, priors=pri, t_lc={'CH': tt, 'CX': tt}, y_lc={'CH': y, 'CX': y},
                yerr_lc={'CH': e, 'CX': e}, filters={'CH': _filter(), 'CX': _filter()})
    cfg = ds.model().config
    assert [c['kind'] for c in cfg['CH']['planets'][0]['pc']] == ['hu']
    assert [c['kind'] for c in cfg['CX']['planets'][0]['pc']] == ['hu_reflection']
    # the other models still add
    assert len(_dataset(['lambert', 'kelp_thermal']).model().config['CH']['planets'][0]['pc']) == 2


def test_filters_change_the_fingerprint_and_the_batch_key():
    from osiris.batch import structure
    a = _dataset(['kelp_thermal'])
    b = _dataset(['kelp_thermal'], filters={'CH': _filter(0.5, 0.9)})
    assert a.fingerprint() != b.fingerprint()
    assert structure(a.model()) != structure(b.model())
    assert structure(a.model()) == structure(_dataset(['kelp_thermal']).model())


# ----------------------------------------------------------------------
# Against juliet
# ----------------------------------------------------------------------
def _juliet_with_kelp():
    """juliet with its physical phase curves, kelp's functions from ``_kelp_ref``."""
    juliet = pytest.importorskip('juliet')
    with open(os.path.join(os.path.dirname(juliet.__file__), 'fit.py')) as f:
        has = 'LambertPCFit' in f.read()
    if not has:
        pytest.skip('this juliet has no Lambertian or kelp phase curves')
    import juliet.utils as ju
    from scipy.interpolate import interp1d
    ju.jitted_homo_refl_pc = jax.jit(kelp.reflected_phase_curve)
    ju.jitted_inhomo_refl_pc = kelp.reflected_phase_curve_inhomogeneous
    ju.interp1d = interp1d
    return juliet


@pytest.mark.reference
def test_lambertian_and_kelp_reflection_against_juliet(tmp_path):
    """juliet's Lambertian (eccentric orbit, with a sinusoidal term, per instrument) and kelp
    homogeneous reflection (alone, with a Cowan & Agol term, with light-travel delay):
    the models agree to batman's precision. (juliet's kelp inhomogeneous model is
    normalised over the data's phases and its thermal model sums kelp's coarse grid: those
    are compared with kelp above.)"""
    _juliet_with_kelp()
    import test_models as tm
    per = 1.5
    t = tm.T0 + np.linspace(-0.2, per + 0.2, 700)
    lcs = {'PC': tm._lc(t, 6, nch=2, depth=0.01, fp=3e-4, per=per),
           'PS': tm._lc(t, 7, nch=2, depth=0.01, fp=3e-4, per=per)}
    base = {'P_p1': ('fixed', per), 't0_p1': ('normal', [tm.T0, 0.001]), 'p_p1': ('uniform', [0.09, 0.11]),
            'b_p1': ('uniform', [0., 0.6]), 'a_p1': ('uniform', [4.5, 5.5]),
            'q1_PC': ('uniform', [0., 1.]), 'q2_PC': ('uniform', [0., 1.]),
            'q1_PS': ('uniform', [0., 1.]), 'q2_PS': ('uniform', [0., 1.]),
            't_secondary_p1': ('normal', [tm.T0 + per / 2, 0.003])}
    circ = {'ecc_p1': ('fixed', 0.), 'omega_p1': ('fixed', 90.)}
    cases = [
        dict(base, secosomega_p1=('uniform', [-0.2, 0.2]), sesinomega_p1=('uniform', [-0.2, 0.2]),
             aglambert_p1=('uniform', [0., 1.])),
        dict(base, **circ, aglambert_p1_PC=('uniform', [0., 1.]), aglambert_p1_PS=('uniform', [0., 1.]),
             fp_p1_PS=('uniform', [1e-4, 5e-4]), phaseoffset_p1_PS=('uniform', [-30., 30.])),
        dict(base, **circ, singlescat_p1=('uniform', [0., 1.]), g_p1=('uniform', [-0.9, 0.9])),
        dict(base, **circ, singlescat_p1_PC=('uniform', [0., 1.]), g_p1_PC=('uniform', [-0.9, 0.9]),
             fp_p1=('uniform', [1e-4, 5e-4]), C1_p1=('uniform', [0, 1e-4]), D1_p1=('uniform', [-5e-5, 5e-5])),
    ]
    for i, pri in enumerate(cases):
        ds = tm._load(lcs, pri, tmp_path / str(i))
        assert tm._compare(ds) < 5e-8
    pri = {k: v for k, v in cases[2].items() if k != 't_secondary_p1'}
    ds = tm._load(lcs, pri, tmp_path / 'ltt')
    assert tm._compare(ds, light_travel_delay=True, stellar_radius=1.2) < 5e-8


# ----------------------------------------------------------------------
# Fits
# ----------------------------------------------------------------------
SHORT = dict(nchains=2, nwarmup=100, nsamples=100, progress=False)


def _simulate(kinds, truth, n=1500, sigma=40e-6, seed=5):
    """Light curve from the osiris model itself at ``truth`` (and its dataset to fit)."""
    t = T0 + np.linspace(-0.15, PER + 0.15, n)
    ds = _dataset(kinds, t=t)
    m = ds.model()
    pv = {k: jnp.asarray(float(truth.get(k, np.atleast_1d(v['hyperparameters'])[0])))
          for k, v in ds.priors.items()}
    y = np.asarray(m.planet_model(pv, 'CH', jnp.asarray(t)))
    y = y + np.random.default_rng(seed).normal(0., sigma, n)
    return t, y, np.full(n, sigma)


TRUTH = {'t0_p1': T0, 'p_p1': 0.07, 'b_p1': 0.3, 'a_p1': 2.6, 'q1_CH': 0.3, 'q2_CH': 0.3,
         't_secondary_p1': T0 + PER / 2, 'mflux_CH': 0., 'sigma_w_CH': 10., 'teff': 8000.}


def test_fit_summary_and_reload(tmp_path):
    """A short fit of a Lambertian + kelp thermal phase curve: the summary has the phase-curve
    rows, the filters come back with ``fit.load`` and give the same models."""
    truth = dict(TRUTH, aglambert_p1=0.3, cml11_p1=0.15, hotspotoff_p1=20., fprime_p1=0.7)
    t, y, e = _simulate(['lambert', 'kelp_thermal'], truth, n=400)
    pri = dict(_base(), **MODELS['lambert'], **MODELS['kelp_thermal'], **_nuisance())
    for k in ('t0_p1', 'p_p1', 'b_p1', 'a_p1', 'q1_CH', 'q2_CH', 'teff', 'fprime_p1', 'hotspotoff_p1',
              't_secondary_p1'):
        pri[k] = ('fixed', truth[k])
    ds = _quiet(osiris.load, priors=pri, t_lc={'CH': t}, y_lc={'CH': y}, yerr_lc={'CH': e},
                filters={'CH': _filter()}, out_folder=str(tmp_path / 'fit'))
    res = _quiet(ds.fit, **SHORT)
    tab = res.summary()
    rows = set(tab['name'])
    for k in ('fday', 'fnight', 'fmax', 'fmin', 'pcamp'):
        assert f'{k}_p1_CH_ppm' in rows
    assert {'pcoffset_p1_CH_deg', 'pcoffmin_p1_CH_deg', 'lambert_Ab_p1_CH'} <= rows
    # kelp thermal: Bond albedo and redistribution efficiency of the temperature map, per draw
    assert {'kelpth_Ab_p1_CH', 'kelpth_eps_p1_CH'} <= rows
    v = {k: res.values(f'{k}_p1') for k in ('hotspotoff', 'wdrag', 'alpha', 'cml11', 'fprime')}
    assert v['cml11'].size == res.results.nkept and v['wdrag'].size == 1
    ab, eps = pc.kelp_albedo_redistribution(np.radians(v['hotspotoff']), v['wdrag'], v['alpha'], v['cml11'],
                                            v['fprime'])
    with np.load(tmp_path / 'fit' / 'derived_samples.npz') as f:
        np.testing.assert_allclose(f['kelpth_Ab_p1_CH'], ab, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(f['kelpth_eps_p1_CH'], eps, rtol=1e-10)
    # its temperature map: the draws of the evaluator; the hot spot on the side of the
    # phase-curve maximum (kelp's positive offset: west, after the eclipse)
    tm = res.temperature_map(nsamples=50)
    assert tm.maps.shape == (50, 90, 180) and res.temperature_map(nsamples=50) is tm
    np.testing.assert_allclose(tm.quantities['Ab'], ab[res.evaluator.draw_index(50)], rtol=1e-10, atol=1e-12)
    lon = np.median(tm.quantities['hotspot_lon'])
    assert lon < 0 and np.median(tab[tab['name'] == 'pcoffset_p1_CH_deg']['median']) < 0
    assert np.all(tm.quantities['tmax'] >= tm.maps.max(axis=(1, 2)) - 1e-9)
    with pytest.raises(ValueError, match='no kelp thermal'):
        res.temperature_map('p2')
    s = res.phase_curve_samples('p1', 'CH', nsamples=50)
    assert s['flux'].shape == (720, 50) and np.all(s['fmax'] >= s['fday'])
    # derived_samples.npz: the draws of the derived rows; a subset of the draws has its index
    with np.load(tmp_path / 'fit' / 'derived_samples.npz') as f:
        der = {k: f[k] for k in f.files}
    for r in tab[tab['kind'] == 'derived']:
        assert np.isclose(np.median(der[r['name']]), r['median'], rtol=1e-12, atol=0.)
    idx = res.evaluator.draw_index(50)
    assert idx.shape == (50,) and np.all(np.diff(idx) > 0) and res.evaluator.draw_index(None) is None
    np.testing.assert_array_equal(res.evaluator.draws(50), res.results.flat()[0][idx])
    n = res.results.nkept
    sub = res._phase_curve_draws(nsamples=n // 2)
    assert all(len(r) == 3 and np.size(r[1]) == n // 2 and r[2].shape == (n // 2,) for r in sub)
    np.testing.assert_allclose(sub[0][1], res.phase_curve_samples('p1', 'CH', nsamples=n // 2)['fday'] * 1e6)
    # the corner plot with the derived quantities: every panel on the plots' 50 draws
    import matplotlib
    matplotlib.use('Agg')
    der = res.derived_samples(nsamples=50)
    np.testing.assert_array_equal(der['index__fday_p1_CH_ppm'], idx)
    nfit = sum(np.ndim(v) == 1 for k, v in res.results.posteriors['posterior_samples'].items()
               if k != 'loglike')
    nder = sum(not k.startswith('index__') for k in der)
    pl = res.plots(N=50)
    fig = pl.plot_corner(derived=True, save=False)
    assert len(fig.axes) == (nfit + nder) ** 2
    # the map plots of the kelp temperature map
    fig = pl.plot_map_summary(save=True)
    assert os.path.isfile(tmp_path / 'fit' / 'map_summary_p1.png') and len(fig.axes) == 6   # 3 maps, 3 colorbars
    assert pl.map_posterior('p1') is res.temperature_map(nsamples=50)
    ax = pl.plot_map(what='sd', projection='rect')
    assert ax.collections[0].get_array().max() > 0.
    with pytest.raises(ValueError, match='needs an eclipse map'):
        pl.plot_disk()
    with pytest.raises(ValueError, match='temperature map already'):
        pl.plot_map_summary(wave=np.linspace(0.5, 0.8, 20), teff_star=6000.)
    matplotlib.pyplot.close('all')
    back = _quiet(osiris.fit.load, str(tmp_path / 'fit'))
    assert set(back.dataset.filters) == {'CH'}
    np.testing.assert_array_equal(back.dataset.filters['CH'][0], _filter()[0])
    m1, m2 = res.lc.evaluate('CH'), back.lc.evaluate('CH')
    np.testing.assert_allclose(m1, m2, rtol=0, atol=1e-14)
    with pytest.raises(RuntimeError, match='different fit'):
        _quiet(osiris.load, priors=pri, t_lc={'CH': t}, y_lc={'CH': y}, yerr_lc={'CH': e},
               filters={'CH': _filter(0.5, 0.9)}, out_folder=str(tmp_path / 'fit')).fit(**SHORT)


@pytest.mark.slow
@pytest.mark.parametrize('kinds, truth, check', [
    (['lambert'], {'aglambert_p1': 0.4}, ['aglambert_p1']),
    (['kelp_reflection'], {'singlescat_p1': 0.9, 'g_p1': 0.2}, ['singlescat_p1']),
    (['kelp_thermal'], {'cml11_p1': 0.15, 'hotspotoff_p1': 20., 'fprime_p1': 0.7},
     ['cml11_p1', 'hotspotoff_p1', 'fprime_p1']),
    (['hu'], {'abond_p1': 0.3, 'epsilon_p1': 1.5, 'fgreen_p1': 1.2, 'tcond_p1': 2600., 'kappa_p1': 1.},
     ['epsilon_p1']),
])
def test_fits_recover_phase_curves(tmp_path, kinds, truth, check):
    truth = dict(TRUTH, **truth)
    t, y, e = _simulate(kinds, truth)
    pri = dict(_base(), **_nuisance())
    for k in kinds:
        pri.update(MODELS[k])
    for k in ('b_p1', 'a_p1', 'q1_CH', 'q2_CH', 'teff'):
        pri[k] = ('fixed', truth[k])
    if 'hu' in kinds:
        pri.update(tcond_p1=('fixed', truth['tcond_p1']), kappa_p1=('fixed', truth['kappa_p1']))
    ds = _quiet(osiris.load, priors=pri, t_lc={'CH': t}, y_lc={'CH': y}, yerr_lc={'CH': e},
                filters={'CH': _filter()})
    res = _quiet(ds.fit, nchains=2, nwarmup=500, nsamples=500, progress=False)
    post = res.posteriors['posterior_samples']
    for k in check:
        v = np.asarray(post[k])
        assert abs(np.median(v) - truth[k]) < 4. * np.std(v) + 1e-12, (k, np.median(v), np.std(v), truth[k])
