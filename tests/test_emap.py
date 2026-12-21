"""Eclipse mapping (planet maps with jaxoplanet.starry): model accuracy, conventions,
pixel basis, eigenmaps, priors, and fits with maps (reload, summary, plots, model
comparison, eigenmap reference and selection, positivity by rejection).

Ported from jstark ``jstark/tests/test_emap.py`` (commit 4b13bd2), keeping the numbers and
tolerances; the datasets are now made by ``osiris.load``. The spectroscopic tests
(``MapCube``) are not ported; the batched-bins test is in ``test_batch.py``.
"""
import io
import json
import os
import warnings

import numpy as np
import pytest

import jax
import jax.numpy as jnp

import osiris
from osiris.maps import EclipseMap, lognormal_prior, MapPosterior, expand_pixel_priors, brightness_temperature
from osiris.models import emap, orbit, planet
from osiris.distributions import PriorSet

P, A, P_RAT = 0.813474, 4.86, 0.158
INC = np.radians(82.1)
COSI = np.cos(INC)
T0 = 2459772.0


def _dataset(lc, priors, folder=None, planet_map=None):
    """``osiris.load`` of the light curve ``lc`` (``t, y, e``) as instrument LRS, with the
    suggested nuisance priors (offset, jitter, no dilution) added."""
    def load(pri):
        return osiris.load(priors=pri, t_lc={'LRS': lc['t']}, y_lc={'LRS': lc['y']}, yerr_lc={'LRS': lc['e']},
                           planet_map=planet_map, out_folder=None if folder is None else str(folder))
    pri = {k: (v if isinstance(v, dict) else {'distribution': v[0], 'hyperparameters': v[1]})
           for k, v in priors.items()}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            return load(pri)
        except osiris.MissingPriorError as err:
            assert not err.problems and len(err.suggested) == len(err.missing), err
            return load(dict(pri, **err.suggested))


def _model(lc, priors, planet_map=None, **opts):
    return _dataset(lc, priors, planet_map=planet_map).model(**opts)

def _random_y(lmax, seed=1, y00=5e-3):
    rng = np.random.default_rng(seed)
    return jnp.asarray(np.r_[y00, 1e-3 * rng.normal(size=(lmax + 1) ** 2 - 1)])


def _brute(y, inc, xo, yo, zo, theta, r, N=1600):
    """Flux of the map on a sky grid (starry's own intensity), minus the occulted part."""
    g = (np.arange(N) + 0.5) / N * 2 - 1
    X, Y = np.meshgrid(g, g)
    ok = X ** 2 + Y ** 2 < 1
    Z = np.sqrt(np.clip(1 - X ** 2 - Y ** 2, 0, None))
    surf = emap._surface(y, inc)
    I = np.asarray(surf._intensity(jnp.asarray(X[ok]), jnp.asarray(Y[ok]), jnp.asarray(Z[ok]), theta=theta))
    cov = ((X[ok] - xo) ** 2 + (Y[ok] - yo) ** 2 < r ** 2) & (zo > 0)
    return float(np.sum(I[~cov]) * (2 / N) ** 2)


def test_uniform_map_is_the_uniform_disk_eclipse():
    t = jnp.linspace(0.5 * P - 0.06, 0.5 * P + 0.06, 401)
    y = jnp.zeros(9).at[0].set(5e-3)
    f, ok = emap.planet_flux(y, t, 0., P, A, COSI, 0., np.pi / 2, P_RAT, 2)
    z, _ = orbit.sky_separation(t, 0., P, A, COSI, 0., np.pi / 2, secondary=True)
    assert bool(ok)
    assert float(jnp.max(jnp.abs(f - 5e-3 * planet.eclipse_visible(z, P_RAT)))) < 1e-12


def test_rotational_flux_is_exact():
    _, _, slc = emap._starry()
    for lmax in (1, 2, 3):
        y = _random_y(lmax, seed=lmax)
        th = jnp.linspace(0, 2 * np.pi, 37)
        direct = jax.vmap(lambda q: slc(emap._surface(y, INC), theta=q))(th)
        assert float(jnp.max(jnp.abs(direct - emap.rotational_flux(y, INC, th, lmax)))) < 1e-15


def test_occultation_against_brute_force():
    _, _, slc = emap._starry()
    y = _random_y(2, seed=4)
    r = 1. / P_RAT
    for tt in (0.5 * P - 0.026, 0.5 * P - 0.019, 0.5 * P + 0.004, 0.5 * P + 0.022):
        xs, ys, zs = (float(q) for q in emap._star_from_planet(jnp.asarray(tt), 0., P, A, COSI, 0., np.pi / 2, P_RAT))
        th = float(emap.rotation_angle(tt, 0., P))
        an = float(slc(emap._surface(y, INC), r=r, x=xs, y=ys, z=zs, theta=th))
        assert abs(an - _brute(y, INC, xs, ys, zs, th, r)) < 0.1e-6       # < 0.1 ppm of 5000


def test_map_frame_substellar_north_east():
    """Longitude 0 faces the star, latitude 90 is the orbit normal, longitude +90 is
    east (n x s) at every phase."""
    y = _random_y(2, seed=7)
    m = EclipseMap(lmax=2)
    v00, vn, ve = (float(m.basis(*c)[0] @ y) for c in ((0., 0.), (90., 0.), (0., 90.)))
    for tt in (0.05, 0.3, 0.5 * P, 0.71):
        s = np.array([float(q) for q in emap._star_from_planet(jnp.asarray(tt), 0., P, A, COSI, 0., np.pi / 2, P_RAT)])
        s /= np.linalg.norm(s)
        n = np.array([0., np.sin(INC), np.cos(INC)])
        th = emap.rotation_angle(tt, 0., P)
        surf = emap._surface(y, INC)
        for vec, ref in ((s, v00), (n, vn), (np.cross(n, s), ve)):
            val = np.pi * float(surf._intensity(*[jnp.atleast_1d(c) for c in vec], theta=th)[0])
            assert abs(val - ref) < 1e-14


def test_east_hot_spot_peaks_before_the_eclipse():
    m = EclipseMap(lmax=1, npix=4)
    lat, lon = np.meshgrid(np.linspace(-89, 89, 40), np.linspace(-179, 179, 80), indexing='ij')
    for lon0 in (30., -20.):
        target = 1 + np.cos(np.radians(lat)) * np.cos(np.radians(lon - lon0))
        y = np.linalg.lstsq(m.basis(lat.ravel(), lon.ravel()), target.ravel(), rcond=None)[0]
        ph = np.linspace(0, 1, 3601)
        pc = np.asarray(emap.phase_curve(jnp.asarray(y), INC, ph))
        assert abs(ph[np.argmax(pc)] - (0.5 - lon0 / 360.)) < 1e-3


def test_gradients_finite_at_contact_points():
    y = _random_y(2, seed=2)
    tt = jnp.linspace(0.5 * P - 0.04, 0.5 * P + 0.04, 20001)
    z, _ = orbit.sky_separation(tt, 0., P, A, COSI, 0., np.pi / 2, secondary=True)
    tc = tt[jnp.array([int(jnp.argmin(jnp.abs(z - (1 + P_RAT)))), int(jnp.argmin(jnp.abs(z - (1 - P_RAT))))])]
    g = jax.grad(lambda q: emap.planet_flux(q, tc, 0., P, A, COSI, 0., np.pi / 2, P_RAT, 2)[0].sum())(y)
    gc = jax.grad(lambda c: emap.planet_flux(y, tc, 0., P, A, c, 0., np.pi / 2, P_RAT, 2)[0].sum())(COSI)
    assert bool(jnp.all(jnp.isfinite(g))) and bool(jnp.isfinite(gc))


def test_hessian_finite_through_the_eclipse():
    """starry's second derivatives are NaN inside total occultation; planet_flux guards them
    (the Laplace whitening of NUTS needs a finite Hessian)."""
    y = _random_y(2, seed=4)
    tt = jnp.linspace(0.5 * P - 0.04, 0.5 * P + 0.04, 41)

    def f(q):
        t0, a, c, p = q
        return emap.planet_flux(y, tt, t0, P, a, c, 0., np.pi / 2, p, 2)[0].sum()
    H = jax.hessian(f)(jnp.asarray([0., A, COSI, P_RAT]))
    assert bool(jnp.all(jnp.isfinite(H)))
    # the guard does not change the flux: total occultation is exactly 0
    fl, _ = emap.planet_flux(y, jnp.asarray([0.5 * P]), 0., P, A, COSI, 0., np.pi / 2, P_RAT, 2)
    assert float(fl[0]) == 0.


def test_windows_equal_full_computation_and_reject_outside():
    y = _random_y(2, seed=3)
    t = jnp.linspace(-0.2, 0.9, 3000)
    full, _ = emap.planet_flux(y, t, 0., P, A, COSI, 0., np.pi / 2, P_RAT, 2)
    win = np.flatnonzero(emap.window_mask(np.asarray(t), 0., P, A, COSI, 0., np.pi / 2, P_RAT, 30 / 1440))
    f, ok = emap.planet_flux(y, t, 0., P, A, COSI, 0., np.pi / 2, P_RAT, 2, window=win)
    assert bool(ok) and float(jnp.max(jnp.abs(f - full))) < 1e-15
    # an eclipse 2 h later than the windows: rejected
    _, ok2 = emap.planet_flux(y, t, 2. / 24, P, A, COSI, 0., np.pi / 2, P_RAT, 2, window=win)
    assert not bool(ok2)


@pytest.mark.parametrize('lmax', [0, 1, 2, 3, 4])
def test_polynomial_basis_matches_jaxoplanet(lmax):
    rng = np.random.default_rng(lmax)
    lat, lon = np.degrees(np.arcsin(rng.uniform(-1, 1, 300))), rng.uniform(-180, 180, 300)
    m = EclipseMap(lmax=lmax, npix=max(4, (lmax + 1) ** 2) if lmax < 2 else None)
    assert np.max(np.abs(m.basis(lat, lon) - emap.basis_matrix(lmax, lat, lon))) < 1e-12


def test_pixel_basis():
    m = EclipseMap(lmax=2)
    assert m.npix == 16 and m.ncoef == 9 and EclipseMap(lmax=3).npix == 29
    assert np.linalg.cond(m.Y2P) < 2.
    y = m.coefficients(np.full(16, 4e-3))                  # uniform pixels -> uniform map
    assert abs(y[0] - 4e-3) < 1e-15 and np.max(np.abs(y[1:])) < 1e-15
    # a map in the span of the harmonics is reproduced exactly through its pixels
    y0 = np.asarray(_random_y(2))
    assert np.max(np.abs(m.coefficients(m.Y2P @ y0) - y0)) < 1e-15
    assert np.allclose(m.values(y0, m.lat, m.lon), m.Y2P @ y0)
    m2 = EclipseMap.from_spec(json.loads(json.dumps(m.spec())))
    assert np.allclose(m2.P2Y, m.P2Y)
    with pytest.raises(ValueError):
        EclipseMap(lmax=2, npix=8)


def test_lognormal_prior():
    """('lognormal', [mean, sd]): mean and standard deviation of the value itself, like the
    other priors; lognormal_prior gives the same tuple."""
    from scipy import stats
    from osiris.priors import lognormal_log_parameters, lognormal_mean_sd
    assert lognormal_prior(6e-3, 3e-3) == ('lognormal', [6e-3, 3e-3])
    mu, sig = lognormal_log_parameters(6e-3, 3e-3)
    assert np.allclose(lognormal_mean_sd(mu, sig), (6e-3, 3e-3), rtol=1e-12, atol=0)
    d = stats.lognorm(s=sig, scale=np.exp(mu))
    assert abs(d.mean() - 6e-3) < 1e-12 and abs(d.std() - 3e-3) < 1e-12
    ps = PriorSet({'x': {'distribution': 'lognormal', 'hyperparameters': [6e-3, 3e-3]}})
    for v in (1e-3, 6e-3, 2e-2):
        assert abs(float(ps.log_prior(jnp.asarray([v]))) - d.logpdf(v)) < 1e-10
        z = ps.unconstrain([v])
        assert abs(float(ps.constrain(jnp.asarray(z))[0][0]) - v) < 1e-15
        # density in z: standard normal
        assert abs(float(ps.log_density(jnp.asarray(z))[0]) - stats.norm.logpdf(z[0])) < 1e-10
    s = ps.sample(np.random.default_rng(0), 20000)[:, 0]
    assert abs(np.mean(s) / 6e-3 - 1) < 0.02 and abs(np.std(s) / 3e-3 - 1) < 0.05
    # mu, sigma of ln x (the old meaning) are refused, not misread
    with pytest.raises(ValueError, match='positive mean'):
        PriorSet({'x': {'distribution': 'lognormal', 'hyperparameters': [mu, sig]}})
    with pytest.raises(ValueError, match='positive mean'):
        lognormal_prior(-1., 1.)


@pytest.mark.parametrize('kind,h,scale', [('lognormal', list(lognormal_prior(6e-3, 3e-3)[1]), 1.3e-3),
                                          ('loguniform', [1e-6, 3e-3], 4e-5)])
def test_softplus_transform(kind, h, scale):
    """Same prior, other coordinate: round trip, normalised density in z, linear for x >> scale."""
    pri = {'x': {'distribution': kind, 'hyperparameters': h}}
    ps = PriorSet(pri, softplus={'x': scale})
    lo = h[0] if kind == 'loguniform' else 0.
    for v in (2e-4, 1e-3, 2.5e-3):
        z = ps.unconstrain([v])
        assert abs(float(ps.constrain(jnp.asarray(z))[0][0]) - v) < 1e-15
        assert float(ps.log_prior(jnp.asarray([v]))) == float(PriorSet(pri).log_prior(jnp.asarray([v])))
    zz = np.linspace(-60, 200, 400001)
    lp = np.array([float(ps.log_density(jnp.asarray([q]))[0]) for q in zz[::400]])
    assert abs(np.trapezoid(np.exp(lp), zz[::400]) - 1) < 2e-3
    v = lo + 20 * scale
    x1 = float(ps.constrain(jnp.asarray(ps.unconstrain([v]) + 1))[0][0])
    assert abs(x1 - v - scale) < 1e-6 * scale
    # model: pixels get the softplus transform by default, the log transform on request
    m = EclipseMap(lmax=1)
    pp = expand_pixel_priors({'pix_p1': (kind, h)}, {'p1': m})
    assert set(m.softplus_scales(pp)) == set(m.pixel_names('p1'))
    assert EclipseMap(lmax=1, transform='log').softplus_scales(pp) == {}
    assert EclipseMap.from_spec(EclipseMap(lmax=1, scale=2e-3).spec()).scale == 2e-3
    with pytest.raises(ValueError, match='softplus'):
        PriorSet({'x': {'distribution': 'uniform', 'hyperparameters': [0, 1]}}, softplus={'x': 1.})


def test_expand_pixel_priors():
    m = EclipseMap(lmax=2)
    out = expand_pixel_priors({'a_p1': 1, 'pix_p1': ('loguniform', [1e-6, 1e-2])}, {'p1': m})
    assert [k for k in out if k.startswith('pix')] == m.pixel_names('p1')
    out = expand_pixel_priors({'pix_p1_V1': 1}, {'p1': m})
    assert 'pix15_p1_V1' in out
    with pytest.raises(ValueError, match='missing'):
        expand_pixel_priors({f'pix{k}_p1': 1 for k in range(15)}, {'p1': m})
    with pytest.raises(ValueError, match='no pixel priors'):
        expand_pixel_priors({'a_p1': 1}, {'p1': m})
    with pytest.raises(ValueError, match='no planet_map'):
        expand_pixel_priors({'pix_p2': 1}, {'p1': m})


def _lc(n=1500, seed=0, start=-0.05, cadence=10.34 / 86400):
    t = T0 + 0.5 * P + start + np.arange(n) * cadence
    rng = np.random.default_rng(seed)
    return dict(t=t, y=1 + rng.normal(0, 2e-4, n), e=np.full(n, 2e-4))


def _priors(transit=True, pix=('loguniform', [1e-6, 3e-2])):
    pri = {'P_p1': ('fixed', P), 't0_p1': ('normal', [T0, 0.001]), 'a_p1': ('uniform', [4., 6.]),
           'b_p1': ('uniform', [0., 1.]), 'ecc_p1': ('fixed', 0.), 'omega_p1': ('fixed', 90.),
           'p_p1': ('uniform', [0.1, 0.2]), 'pix_p1': pix}
    if transit:
        pri.update({'q1_LRS': ('uniform', [0., 1.]), 'q2_LRS': ('uniform', [0., 1.])})
    return pri



def test_front_end_and_errors(tmp_path):
    ds = _dataset(_lc(), _priors(), planet_map=EclipseMap(lmax=2))
    assert sum(k.startswith('pix') for k in ds.priors) == 16
    assert ds.models['LRS']['map'] and ds.models['LRS']['eclipse'] and ds.models['LRS']['phasecurve']
    ds2 = _dataset(_lc(), _priors(), planet_map=EclipseMap(lmax=1, npix=8))
    assert ds2.fingerprint() != ds.fingerprint()
    bad = _priors() | {'fp_p1': ('uniform', [0, 0.01])}
    with pytest.raises(ValueError, match='planet map'):
        _model(_lc(), bad, planet_map=EclipseMap())
    with pytest.raises(ValueError, match='planet tags'):
        _dataset(_lc(), _priors(), planet_map={'b': EclipseMap()})


def test_uniform_map_model_equals_fp_eclipse_with_light_travel_delay(tmp_path):
    """A uniform map on an eclipse-only dataset is juliet's eclipse ``1 + fp vis``, also with
    the light-travel delay; the windows cover the delayed eclipse."""
    lc = _lc(n=1200)
    m = EclipseMap(lmax=2)
    pmap = _priors(transit=False, pix=('fixed', 0.))
    del pmap['pix_p1']
    pmap.update({f'pix{k}_p1': ('uniform', [0., 0.01]) for k in range(16)})
    pfp = _priors(transit=False)
    del pfp['pix_p1']
    pfp['fp_p1'] = ('uniform', [0., 0.01])
    opts = dict(light_travel_delay=True, stellar_radius=0.667)
    jm, jf = _model(lc, pmap, planet_map=m, **opts), _model(lc, pfp, **opts)
    rng = np.random.default_rng(0)
    for _ in range(5):
        fp = rng.uniform(1e-3, 8e-3)
        common = {'t0_p1': T0 + rng.normal(0, 5e-4), 'a_p1': rng.uniform(4.5, 5.5), 'b_p1': rng.uniform(0, 0.8),
                  'p_p1': rng.uniform(0.12, 0.18), 'mflux_LRS': 0., 'sigma_w_LRS': 10.}
        xm = np.array([(common | {f'pix{k}_p1': fp for k in range(16)})[k] for k in jm.prior_set.free])
        xf = np.array([(common | {'fp_p1': fp})[k] for k in jf.prior_set.free])
        cm, cf = jm.evaluate(xm, 'LRS'), jf.evaluate(xf, 'LRS')
        assert cm['valid'] and np.max(np.abs(cm['planet'] - cf['planet'])) < 1e-12


def test_map_posterior_quantities_of_a_dipole():
    """A constant + dipole map has its maximum exactly at the dipole's direction; seen
    edge-on its phase-curve offset is the hot-spot longitude."""
    m = EclipseMap(lmax=2)
    lat0, lon0 = -12., 9.
    la, lo = np.radians(m.lat), np.radians(m.lon)
    d = np.array([np.cos(np.radians(lat0)) * np.sin(np.radians(lon0)), np.sin(np.radians(lat0)),
                  np.cos(np.radians(lat0)) * np.cos(np.radians(lon0))])
    v = np.stack([np.cos(la) * np.sin(lo), np.sin(la), np.cos(la) * np.cos(lo)], axis=1) @ d
    pix = 3e-3 + 2e-3 * v
    mp = MapPosterior(m, pix[None], [90.], [0.158])
    q = {k: float(v[0]) for k, v in mp.quantities.items()}
    assert abs(q['hotspot_lat'] - lat0) <= 0.05 and abs(q['hotspot_lon'] - lon0) <= 0.05
    assert abs(q['hotspot_lonmean'] - lon0) <= 0.05
    assert abs(q['offset'] - lon0) < 0.05
    assert q['map_min'] > 0 and q['map_negfrac'] == 0.
    # disk-integrated: Fday at the eclipse, Fnight at the transit, amplitude
    assert abs(q['fday'] - float(mp.phase_curve([0.5])[0, 0])) < 1e-15
    assert q['amp'] == pytest.approx(q['fmax'] - q['fmin'])


def test_brightness_temperature_inverts_planck():
    from osiris.maps import _planck
    wave = np.linspace(5., 10.5, 200)
    for T in (800., 1500., 2200.):
        ratio = np.trapezoid(_planck(wave, T) * wave, wave) / np.trapezoid(_planck(wave, 4400.) * wave, wave)
        assert abs(brightness_temperature(ratio, wave, teff_star=4400.) - T) < 0.5
    assert np.isnan(brightness_temperature(-1e-3, wave, teff_star=4400.))


def test_disk_image_matches_starry_sky_intensity():
    from osiris.mapplots import _disk_image
    m = EclipseMap(lmax=2)
    y = np.asarray(_random_y(2, seed=11))
    mp = MapPosterior(m, (m.Y2P @ y)[None], [82.1], [0.158], step=10.)
    for ph in (0.3, 0.5, 0.8):
        img = _disk_image(mp, y, 82.1, ph, res=40)
        g = (np.arange(40) + 0.5) / 40 * 2 - 1
        X, Y = np.meshgrid(g, g)
        ok = X ** 2 + Y ** 2 < 1
        Z = np.sqrt(np.clip(1 - X ** 2 - Y ** 2, 0, None))
        th = float(emap.rotation_angle(ph * P, 0., P))
        ref = np.pi * np.asarray(emap._surface(jnp.asarray(y), INC)._intensity(
            jnp.asarray(X[ok]), jnp.asarray(Y[ok]), jnp.asarray(Z[ok]), theta=th))
        assert np.max(np.abs(img[ok] - ref)) < 1e-12


def test_uniform_eclipse_control_model(tmp_path):
    """``uniform_eclipse=True``: same phase curve, uniform-disk eclipse (= map_parts['uniform'])."""
    lc = _lc(n=1000)
    out = {}
    for u in (False, True):
        ds = _dataset(lc, _priors(transit=False), planet_map=EclipseMap(lmax=2, uniform_eclipse=u))
        assert ('uniform_eclipse' in repr(ds.planet_maps['p1'])) == u
        jm = ds.model()
        x = jm.prior_set.centre()
        x[[i for i, k in enumerate(jm.prior_set.free) if k.startswith('pix')]] = \
            np.asarray(EclipseMap(lmax=2).Y2P @ np.asarray(_random_y(2, seed=8)))
        out[u] = (jm, x, jm.evaluate(x, 'LRS')['planet'])
    jm, x, _ = out[False]
    parts = jm.map_parts(jm.params(jnp.asarray(x)), 'LRS', jnp.asarray(np.sort(lc['t'])))
    assert np.max(np.abs(np.asarray(parts['planet']) + 1 - out[False][2])) < 1e-12
    assert np.max(np.abs(np.asarray(parts['uniform']) + 1 - out[True][2])) < 1e-12
    assert np.max(np.abs(out[True][2] - out[False][2])) > 1e-6


def test_positive_grid_penalises_negative_maps(tmp_path):
    lc = _lc(n=600)
    ds = _dataset(lc, _priors(transit=False), planet_map=EclipseMap(lmax=2, positive='grid'))
    assert "positive='grid'" in repr(ds.planet_maps['p1'])
    jm = ds.model()
    m = ds.planet_maps['p1']
    ip = [i for i, k in enumerate(jm.prior_set.free) if k.startswith('pix')]
    x = jm.prior_set.centre()
    y = np.zeros(9)
    y[0], y[2] = 2e-3, 3e-3                         # strong dipole: negative on one side
    x[ip] = m.Y2P @ y
    l_neg = float(jm.log_likelihood(x))
    g = np.asarray(jax.grad(lambda q: jm.log_likelihood(q))(jnp.asarray(x)))
    y[2] = 1e-3
    x[ip] = m.Y2P @ y
    l_pos = float(jm.log_likelihood(x))
    # soft wall: finite, far below, with a gradient pushing back; no penalty for a positive map
    assert np.isfinite(l_neg) and l_pos - l_neg > 1e6 and np.all(np.isfinite(g)) and np.any(g[ip] != 0)
    jm2 = _model(lc, _priors(transit=False), planet_map=EclipseMap(lmax=2))
    assert abs(float(jm2.log_likelihood(x)) - l_pos) < 1e-9


def _eig_priors(transit=False, eig=('normal', [0., 3e-3])):
    pri = _priors(transit=transit)
    del pri['pix_p1']
    pri.update({'fmap_p1': ('uniform', [0., 0.02]), 'eig_p1': eig})
    return pri


def test_eigen_basis_orthogonal_scaled_and_signed():
    from osiris.maps import eigen_basis
    t = T0 + 0.5 * P + np.linspace(-0.3, 0.3, 2500)
    V, rms, frac = eigen_basis(2, t, T0, P, A, COSI, 0., np.pi / 2, P_RAT)
    assert V.shape[0] == 8 and V.shape[1] >= 7 and np.all(np.diff(frac) <= 1e-15) and abs(frac.sum() - 1) < 1e-12
    f = jax.vmap(lambda y: emap.planet_flux(y, jnp.asarray(t), T0, P, A, COSI, 0., np.pi / 2, P_RAT, 2)[0])
    Y = np.vstack([np.zeros(V.shape[1]), V]).T                     # (K, 9): Y00 = 0
    L = np.asarray(f(jnp.asarray(Y)))
    L = L - L.mean(axis=1, keepdims=True)
    G = L @ L.T / t.size
    assert np.allclose(np.diag(G), 1., atol=1e-6) and np.max(np.abs(G - np.diag(np.diag(G)))) < 1e-6
    big = np.argmax(np.abs(V), axis=0)
    assert np.all(V[big, np.arange(V.shape[1])] > 0)
    Ve, _, _ = eigen_basis(2, t, T0, P, A, COSI, 0., np.pi / 2, P_RAT, points='eclipse')
    assert Ve.shape[0] == 8 and not np.allclose(np.abs(Ve[:, 0]), np.abs(V[:, 0]))


def test_eigenmap_settings_priors_and_spec():
    from osiris.maps import EigenMap, expand_map_priors
    m = EigenMap(lmax=2, ncomp=4)
    assert m.param_names('p1') == ['fmap_p1', 'eig1_p1', 'eig2_p1', 'eig3_p1', 'eig4_p1'] and m.nparam == 5
    out = expand_map_priors({'a_p1': 1, 'fmap_p1': 2, 'eig_p1': 3}, {'p1': m})
    assert [k for k in out if k.startswith(('eig', 'fmap'))] == ['fmap_p1', 'eig1_p1', 'eig2_p1', 'eig3_p1', 'eig4_p1']
    with pytest.raises(ValueError, match='fmap_p1'):
        expand_map_priors({'eig_p1': 3}, {'p1': m})
    with pytest.raises(ValueError, match='group prior'):
        expand_map_priors({'fmap_p1': 2, 'pix_p1': 3}, {'p1': m})
    with pytest.raises(ValueError, match='does not have'):
        expand_map_priors({'fmap_p1': 2, 'eig_p1': 3, 'eig7_p1': 1}, {'p1': m})
    with pytest.raises(ValueError, match='ncomp'):
        EigenMap(lmax=1, ncomp=4)
    with pytest.raises(RuntimeError, match='not computed'):
        m.matrix
    V = np.linalg.qr(np.random.default_rng(0).normal(size=(8, 8)))[0]
    m.set_basis(V, np.ones(8), np.full(8, 1 / 8), reference={'t0': T0})
    M = m.matrix
    assert M.shape == (9, 5) and M[0, 0] == 1 and np.all(M[0, 1:] == 0) and np.allclose(M[1:, 1:], V[:, :4])
    m2 = EclipseMap.from_spec(json.loads(json.dumps(m.spec())))
    assert isinstance(m2, EigenMap) and np.allclose(m2.matrix, M) and m2.eigenbasis['reference'] == {'t0': T0}
    assert 'basis' not in m.spec(fingerprint=True)
    with pytest.raises(ValueError, match='too many'):
        EigenMap(lmax=2, ncomp=8).set_basis(V[:, :5])
    # positivity: drop negative draws by default; the wall and no constraint as options
    assert EigenMap(lmax=2).positive == 'reject' and 'positive' not in repr(EigenMap(lmax=2))
    assert "positive='grid'" in repr(EigenMap(lmax=2, positive='grid'))
    assert EclipseMap(lmax=1, npix=8, positive='reject').positive == 'reject'
    with pytest.raises(ValueError, match="'reject'"):
        EigenMap(lmax=2, positive='pixels')


def test_results_keep_mask_filters_posteriors_and_round_trips(tmp_path):
    """Draws dropped after sampling leave the posteriors, not the chains or diagnostics."""
    from osiris.results import JaxResults
    rng = np.random.default_rng(1)
    x = rng.normal(size=(2, 300, 2))
    keep = x[:, :, 0] > -0.5
    st = dict(logdensity=np.zeros((2, 300)), diverging=np.zeros((2, 300), bool), num_steps=np.full((2, 300), 3),
              accept=np.full((2, 300), 0.9), step_size=np.array([0.5, 0.5]))
    r = JaxResults('blackjax-nuts', ['a', 'b'], x, -x[:, :, 1] ** 2, st, keep=keep)
    post = r.posteriors['posterior_samples']
    assert post['a'].size == keep.sum() == r.nkept and np.all(post['a'] > -0.5)
    assert np.allclose(r.flat()[1], post['loglike'])
    assert r.diagnostics().meta['kept'] == keep.sum() and r.diagnostics().meta['ndraws'] == 300
    assert f'{keep.sum()} of 600 draws kept' in r.report()
    r.save(str(tmp_path))
    r2 = JaxResults.load(str(tmp_path))
    assert np.array_equal(r2.keep, keep) and np.allclose(r2.posteriors['posterior_samples']['b'], post['b'])
    few = JaxResults('blackjax-nuts', ['a', 'b'], x, -x[:, :, 1] ** 2, st, keep=x[:, :, 0] > 2.5)
    assert 'run longer chains' in few.report()


def test_eigenmap_with_all_components_is_the_harmonic_model(tmp_path):
    """With every eigenmap kept, the eigenmap model reproduces any harmonic map exactly."""
    from osiris.maps import EigenMap, eigen_basis
    lc = _lc(n=1200)
    m = EigenMap(lmax=2, positive='none')
    V, rms, frac = eigen_basis(2, lc['t'], T0, P, A, COSI, 0., np.pi / 2, P_RAT)
    m.set_basis(V, rms, frac)
    jm = _model(lc, _eig_priors(), planet_map=m)
    y = np.asarray(_random_y(2, seed=3))
    w = np.linalg.solve(V, y[1:])
    vals = {'fmap_p1': y[0], 't0_p1': T0, 'a_p1': A, 'b_p1': A * COSI, 'p_p1': P_RAT, 'mflux_LRS': 0., 'sigma_w_LRS': 10.}
    vals.update({f'eig{k + 1}_p1': w[k] for k in range(8)})
    x = np.array([vals[k] for k in jm.prior_set.free])
    got = np.asarray(jm.evaluate(x, 'LRS')['planet']) - 1.
    ref = np.asarray(emap.planet_flux(jnp.asarray(y), jnp.asarray(np.sort(lc['t'])), T0, P, A, COSI, 0., np.pi / 2,
                                      P_RAT, 2)[0])
    assert np.max(np.abs(got - ref)) < 1e-12


def test_scale_map_priors():
    from osiris.maps import scale_map_priors
    pri = {'fmap_p1': ('uniform', [0., 0.02]), 'eig_p1': ('normal', [0., 2e-3]), 'eig3_p1_LRS': ('fixed', 1e-4),
           'pix_p1': {'distribution': 'lognormal', 'hyperparameters': [6e-3, 3e-3]},
           'p_p1': ('uniform', [0., 0.2]), 'fmap_p2': ('uniform', [0., 1.]), 'mflux_LRS': ('normal', [0., 0.1])}
    out = scale_map_priors(pri, 0.5)
    assert out['fmap_p1'] == ('uniform', [0., 0.01]) and out['eig_p1'] == ('normal', [0., 1e-3])
    assert out['eig3_p1_LRS'] == ('fixed', 5e-5)
    assert out['pix_p1'] == {'distribution': 'lognormal', 'hyperparameters': [3e-3, 1.5e-3]}
    for k in ('p_p1', 'fmap_p2', 'mflux_LRS'):
        assert out[k] is pri[k]
    with pytest.raises(ValueError, match='positive'):
        scale_map_priors(pri, 0.)
    with pytest.raises(ValueError, match='cannot scale'):
        scale_map_priors({'eig_p1': ('beta', [1., 1.])}, 2.)



# ----------------------------------------------------------------------------
# Fits with maps (osiris.load / fit)
# ----------------------------------------------------------------------------
GEO = {'b_p1': ('fixed', 0.66), 'a_p1': ('fixed', A), 'p_p1': ('fixed', P_RAT), 't0_p1': ('fixed', T0)}
SHORT_MAP = dict(sampler='blackjax-nuts', nwarmup=200, nsamples=200, nchains=2, checkpoint_every=None,
                 progress=False)


def _dipole_lc(lon0=25., level=4e-3, amp=3e-3, seed=5):
    """A synthetic eclipse of a constant + dipole map (pixel map, lmax 1), hot spot at
    longitude ``lon0``, 100 ppm noise."""
    lc0 = _lc(n=900, start=-0.065)
    em = EclipseMap(lmax=1, npix=8)
    jm0 = _model(lc0, _priors(transit=False, pix=('uniform', [0., 0.012])) | GEO, planet_map=em)
    v = np.cos(np.radians(em.lat)) * np.cos(np.radians(em.lon - lon0))
    truth = {f'pix{k}_p1': level + amp * v[k] for k in range(em.npix)} | {'mflux_LRS': 0., 'sigma_w_LRS': 1.}
    model = np.asarray(jm0.evaluate(np.array([truth[k] for k in jm0.prior_set.free]), 'LRS')['planet'])
    rng = np.random.default_rng(seed)
    return dict(t=lc0['t'], y=model * (1 + rng.normal(0, 1e-4, model.size)), e=np.full(model.size, 1e-4))


def _quiet_fit(ds, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return ds.fit(**kw)


def _draw(fig_or_ax):
    """Draw a figure (Mollweide contours once failed only when drawn)."""
    import matplotlib.pyplot as plt
    plt.savefig(io.BytesIO(), format='png')
    plt.close('all')


def test_map_fit_reload_summary_plots_and_comparison(tmp_path):
    """A short NUTS fit of a small synthetic eclipse with a dipole map: runs end to end,
    reloads to the same summary, plots (each figure drawn and saved), and gives BIC / IS
    evidence."""
    import matplotlib
    matplotlib.use('Agg')
    lon0 = 25.
    pri = _priors(transit=False, pix=('uniform', [0., 0.012])) | GEO
    ds = _dataset(_dipole_lc(lon0), pri, folder=tmp_path / 'f', planet_map=EclipseMap(lmax=1, npix=8))
    fit = _quiet_fit(ds, **SHORT_MAP)
    s = fit.summary()
    row = {r['name']: r for r in s}
    assert 'hotspot_lon_p1_deg' in row and 'fday_p1_ppm' in row
    with np.load(tmp_path / 'f' / 'derived_samples.npz') as f:
        der = {k: f[k] for k in f.files}
    for r in s[s['kind'] == 'derived']:
        assert np.isclose(np.median(der[r['name']]), r['median'], rtol=1e-12, atol=0.)
    # the eclipse alone constrains the dayside longitude structure
    assert abs(row['hotspot_lon_p1_deg']['median'] - lon0) < 4 * max(row['hotspot_lon_p1_deg']['err_plus'], 2.)
    re = osiris.fit.load(str(tmp_path / 'f'))
    assert np.allclose(re.summary(save=False)['median'], s['median'])
    assert re.planet_map().maps.shape[1:] == (90, 180)
    pl = re.plots(N=300)
    for f in (lambda: pl.plot_map_summary(wave=np.linspace(5, 10.5, 50), teff_star=4400., save=True),
              lambda: pl.plot_map(save=True), lambda: pl.plot_map(what='snr', projection='rect'),
              lambda: pl.plot_disk(save=True), lambda: pl.plot_hotspot(save=True),
              lambda: pl.plot_lon_profile(save=True), lambda: pl.plot_eclipse_signal('LRS', save=True),
              lambda: pl.phase_folded_lc(), lambda: pl.full_model_lc(save=True)):
        _draw(f())
    for name in ('map_summary_p1', 'map_median_p1', 'map_disk_p1', 'map_hotspot_p1', 'map_lon_profile_p1',
                 'map_eclipse_signal_LRS', 'full_model_LRS'):
        assert os.path.isfile(tmp_path / 'f' / f'{name}.png'), name
    with pytest.raises(ValueError, match='no planet map'):
        pl.plot_map(planet='p2')
    mc = re.model_comparison(nsamples=4000)
    assert np.isfinite(mc['bic']) and np.isfinite(mc['lnZ_is']) and mc['k'] == re.model.prior_set.ndim
    assert os.path.isfile(tmp_path / 'f' / 'model_comparison.json')


def test_eigenmap_fit_reference_reload_and_selection(tmp_path, monkeypatch):
    """Automatic reference orbit, a short NUTS fit of a synthetic dipole eclipse with
    positive='reject', reload with the stored basis, the stored basis reused by the same
    fit, and BIC selection of lmax and N."""
    from osiris.maps import EigenMap
    lon0 = 25.
    pri = _eig_priors() | GEO
    lc = _dipole_lc(lon0)
    fit = _quiet_fit(_dataset(lc, pri, folder=tmp_path / 'f', planet_map=EigenMap(lmax=1)), **SHORT_MAP)
    b = fit.planet_maps['p1'].eigenbasis
    assert b is not None and abs(b['reference']['b'] - 0.66) < 1e-9
    # positive='reject' (default): only draws with positive maps remain, the chains stay whole
    keep = fit.results.keep
    assert keep is not None and keep.shape == (2, 200) and 0 < keep.sum() <= keep.size
    assert fit.values('fmap_p1').size == keep.sum()
    assert np.min(fit.planet_map().quantities['map_min']) > 0.
    assert fit.summary(save=False).meta['positive_kept'] == keep.mean()
    mc = fit.model_comparison(save=False, nsamples=4000)
    assert 0. < mc['is_prior_positive'] <= 1. and mc['positive_kept'] == keep.mean()
    assert abs(mc['lnZ_is'] - (mc['is_lnZ_restricted'] - np.log(mc['is_prior_positive']))) < 1e-9
    assert np.isfinite(mc['lnZ_is']) and mc['lnl_max'] >= np.max(fit.results.flat()[1]) - 1e-9
    row = {r['name']: r for r in fit.summary()}
    assert abs(row['hotspot_lon_p1_deg']['median'] - lon0) < 4 * max(row['hotspot_lon_p1_deg']['err_plus'], 2.)
    re = osiris.fit.load(str(tmp_path / 'f'))
    assert isinstance(re.planet_maps['p1'], EigenMap)
    assert np.allclose(re.planet_maps['p1'].matrix, fit.planet_maps['p1'].matrix)
    assert np.array_equal(re.results.keep, keep)
    assert np.allclose(re.summary(save=False)['median'], fit.summary()['median'])
    # a freshly loaded fit: the positivity wall is first built inside the jitted objective
    mc2 = osiris.fit.load(str(tmp_path / 'f')).model_comparison(evidence=False, save=False)
    assert abs(mc2['lnl_max'] - mc['lnl_max']) < 0.5
    # the same fit again: the stored basis is used (no new reference), the results load
    monkeypatch.setattr(osiris.fit, 'eigen_reference', lambda *a, **k: pytest.fail('basis recomputed'))
    again = _quiet_fit(_dataset(lc, pri, folder=tmp_path / 'f', planet_map=EigenMap(lmax=1)), **SHORT_MAP)
    assert np.allclose(again.planet_maps['p1'].matrix, fit.planet_maps['p1'].matrix)
    assert np.array_equal(again.results.keep, keep)
    monkeypatch.undo()
    tab = fit.select_eigenmap(lmax=(1, 2), nstart=2)
    assert tab['dbic'][0] == 0 and np.all(np.diff(tab['bic']) >= 0) and tab['lmax'][0] == 1
    with pytest.raises(ValueError, match='EigenMap'):
        osiris.fit.load(str(tmp_path / 'f')).select_eigenmap(planet='p2')


@pytest.mark.slow
def test_reject_nested_sampling_lnz_matches_nuts_importance_sampling(tmp_path):
    """positive='reject' with blackjax-nss: its lnZ, corrected for the dropped draws and the
    positive prior fraction, agrees with NUTS + importance sampling on the same constrained
    posterior (a dipole whose darkest point is near zero, so many draws are dropped).

    The jitter is fixed: with a log-uniform sigma_w prior reaching far below the noise,
    blackjax-nss underestimates lnZ (jstark notes 5.18, the "needle" of the jitter
    plateau); on these un-normalised data by 2 nats (0.5 on jstark's normalised ones),
    which would hide what this test checks, the positivity correction."""
    from osiris.maps import EigenMap
    pri = _eig_priors() | GEO | {'sigma_w_LRS': ('fixed', 1.)}
    lc = _dipole_lc(level=2.5e-3, amp=2.5e-3, seed=11)
    ref = {'t0_p1': T0, 'b_p1': 0.66, 'a_p1': A, 'p_p1': P_RAT}
    fits = {}
    for name, opts in (('nuts', dict(nwarmup=300, nsamples=1500, nchains=2)), ('nss', dict(nlive=300))):
        ds = _dataset(lc, pri, folder=tmp_path / name, planet_map=EigenMap(lmax=1, reference=ref))
        fits[name] = _quiet_fit(ds, sampler=f'blackjax-{name}', checkpoint_every=None, progress=False, **opts)
    nuts, nss = fits['nuts'].results, fits['nss'].results
    for r in (nuts, nss):
        assert 0.1 < r.nkept / r.keep.size < 0.9            # the correction matters
    pos = nss.start['positive']
    assert abs(pos['kept'] - nuts.nkept / nuts.keep.size) < 0.1
    assert abs(nss.lnZ - (pos['lnZ_unconstrained'] + np.log(pos['kept']) - np.log(pos['prior_positive']))) < 1e-9
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        mc = fits['nuts'].model_comparison(save=False)
    assert mc['is_prior_positive'] == pos['prior_positive']       # same prior draws
    err = np.hypot(nss.lnZerr, mc['is_lnZerr'])
    assert abs(nss.lnZ - mc['lnZ_is']) < 0.5 + 3 * err, (nss.lnZ, mc['lnZ_is'], err)
    # reload: the corrected lnZ and the mask are stored, not applied twice
    re = osiris.fit.load(str(tmp_path / 'nss'))
    assert re.results.lnZ == nss.lnZ and np.array_equal(re.results.keep, nss.keep)
    print(f"NSS lnZ {nss.lnZ:.3f} +- {nss.lnZerr:.3f} (kept {pos['kept']:.3f}, unconstrained "
          f"{pos['lnZ_unconstrained']:.3f}); NUTS+IS {mc['lnZ_is']:.3f} +- {mc['is_lnZerr']:.3f} "
          f"(kept {nuts.nkept / nuts.keep.size:.3f}, restricted {mc['is_lnZ_restricted']:.3f}); "
          f"prior positive {pos['prior_positive']:.4f}")
