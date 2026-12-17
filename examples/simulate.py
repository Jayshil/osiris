"""Synthetic data for the osiris examples, made with osiris's own model functions.

These helpers exist only so the examples need no data files; with real data
you start from your own arrays (or juliet-format text files).
"""
import numpy as np

import osiris  # noqa: F401  (switches JAX to double precision first)
from osiris.models import orbit, planet


def _cosi(a, b, ecc=0., w=90.):
    wr = np.radians(w)
    return b / a * (1. + ecc * np.sin(wr)) / (1. - ecc ** 2)


def transit(t, t0, per, p, a, b, q1, q2, ecc=0., w=90.):
    """Transit light curve (quadratic limb darkening, Kipping's q1, q2)."""
    z, _ = orbit.sky_separation(np.asarray(t, float), t0, per, a, _cosi(a, b, ecc, w), ecc, np.radians(w))
    u = planet.ld_coefficients('quadratic', [q1, q2], 'kipping2013')
    return np.asarray(planet.transit_flux('quadratic', u, z, p))


def asymmetric_transit(t, t0, per, p1, p2, phi, a, b, q1, q2, ecc=0., w=90.):
    """Transit of a planet with two semicircles (catwoman): ``p1`` and ``p2`` the radii,
    ``phi`` (degrees) catwoman's angle (90: ``p1`` trailing / evening limb)."""
    X, Y, front, psi = orbit.catwoman_position(np.asarray(t, float), t0, per, a, _cosi(a, b, ecc, w),
                                               ecc, np.radians(w))
    u = planet.ld_coefficients('quadratic', [q1, q2], 'kipping2013')
    return np.asarray(planet.catwoman_flux('quadratic', u, X, Y, p1, p2, np.radians(phi) + psi, front))


def eclipse_visible(t, t0, per, p, a, b, ecc=0., w=90.):
    """Visible fraction of the planet's disk (1 out of eclipse, 0 in full eclipse)."""
    wr = np.radians(w)
    tsec = float(orbit.t_secondary_from_t0(t0, per, ecc, wr))
    z, _ = orbit.sky_separation(np.asarray(t, float), orbit.t0_from_t_secondary(tsec, per, ecc, wr),
                                per, a, _cosi(a, b, ecc, w), ecc, wr, secondary=True)
    return np.asarray(planet.eclipse_visible(z, p)), tsec


def phase_curve(t, t0, per, p, a, b, q1, q2, fp, C1, D1):
    """Transit, eclipse and a Cowan & Agol phase curve (juliet's convention: the planet
    flux is ``fp`` at the eclipse)."""
    vis, tsec = eclipse_visible(t, t0, per, p, a, b)
    pc = np.asarray(planet.cowan_agol(np.asarray(t, float), tsec, per, fp, C1, D1, 0., 0.))
    return transit(t, t0, per, p, a, b, q1, q2) * (1. + pc * vis)


def keplerian(t, t0, per, K, ecc=0., w=90.):
    """Stellar radial velocity of one planet (``t0``: time of transit; ``w`` in degrees)."""
    return np.asarray(orbit.rv_keplerian(np.asarray(t, float), t0, per, K, ecc, np.radians(w)))


def red_noise(t, sigma, tau, seed=0):
    """A smooth random signal (squared-exponential correlation of timescale ``tau``)."""
    rng = np.random.default_rng(seed)
    t = np.asarray(t, float)
    knots = np.arange(t.min() - 3 * tau, t.max() + 3 * tau, tau / 3.)
    w = rng.normal(0., 1., knots.size)
    k = np.exp(-0.5 * ((t[:, None] - knots[None, :]) / tau) ** 2)
    s = k @ w
    return sigma * s / np.std(s)


def dipole_map_eclipse(t, t0, per, p, a, b, level, amp, lon0):
    """Eclipse of a planet whose map is ``level + amp cos(lat) cos(lon - lon0)`` (planet flux
    in units of the stellar flux; hot spot at longitude ``lon0``, east positive),
    computed with osiris's starry-based map model."""
    import jax.numpy as jnp
    from osiris import EclipseMap
    from osiris.models import emap
    em = EclipseMap(lmax=1, npix=8)
    pix = level + amp * np.cos(np.radians(em.lat)) * np.cos(np.radians(em.lon - lon0))
    y = jnp.asarray(em.coefficients(pix))
    f, _ = emap.planet_flux(y, jnp.asarray(t, float), t0, per, a, _cosi(a, b), 0., np.pi / 2., p, 1)
    return 1. + np.asarray(f)


def model_light_curve(t, values, instrument='CH', filters=None):
    """Light curve of osiris's model with all parameters fixed at ``values`` (a dict of
    prior names), for an instrument ``instrument`` observed at times ``t``: e.g. the
    physical phase curves, which have no closed form."""
    import jax.numpy as jnp
    t = np.asarray(t, float)
    priors = {k: ('fixed', float(v)) for k, v in values.items()}
    ds = osiris.load(priors=priors, t_lc={instrument: t}, y_lc={instrument: np.ones_like(t)},
                     yerr_lc={instrument: np.full(t.size, 1e-4)},
                     filters=None if filters is None else {instrument: filters})
    m = ds.model()
    pv = {k: jnp.asarray(float(v)) for k, v in values.items()}
    return np.asarray(m.planet_model(pv, instrument, jnp.asarray(t)))
