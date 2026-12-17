"""Transit, eclipse and phase-curve models in JAX, matching batman and juliet.

* Quadratic and linear limb darkening: Agol et al. (2020), via
  ``jaxoplanet.core.limb_dark`` (to 1e-4 ppm), as batman's analytic Mandel &
  Agol model.
* Other laws (``squareroot``, ``logarithmic``, ``exponential``, ``power2``,
  ``nonlinear``): the occulted flux is integrated over the stellar radius
  with Gauss-Legendre quadrature (batman integrates numerically too, to
  1 ppm by default).
* Asymmetric transits (catwoman; Jones & Espinoza 2020, Espinoza & Jones 2021):
  a planet of two semicircles of different radii, integrated over the stellar
  radius in closed-form arcs (:func:`catwoman_flux`).
* Eclipses: the uniform planet disk occulted by the star (batman
  ``secondary``): ``1 + fp * visible fraction``.

Ported from jstark ``fitting/jaxfit/planet.py`` (commit 4b13bd2).
"""
import numpy as np

import jax.numpy as jnp
from jaxoplanet.core.limb_dark import light_curve as _poly_ld

__all__ = ['LD_LAWS', 'ld_coefficients', 'transit_flux', 'catwoman_flux', 'eclipse_visible',
           'overlap_area', 'cowan_agol', 'sine_phase_curve']

# law -> number of coefficients (batman names; 'power-2' is accepted as 'power2')
LD_LAWS = {'linear': 1, 'quadratic': 2, 'squareroot': 2, 'logarithmic': 2, 'exponential': 2,
           'power2': 2, 'nonlinear': 4, 'uniform': 0}
_KIPPING = ('quadratic', 'squareroot', 'logarithmic', 'linear')
_NQ = 32            # quadrature nodes per stellar-radius integral (error < 1e-3 ppm)
_NNORM = 256        # nodes for the disk-integrated intensity
# Gauss-Legendre order of jaxoplanet's linear-term integral: <= 1e-4 ppm from the exact value
# (batman's own quadratic model is good to ~0.01 ppm); order 40 (jaxoplanet's default) is 30% slower
_POLY_ORDER = 20


def ld_coefficients(law, values, parametrization):
    """batman coefficients from juliet's parameters.

    ``values`` are (q1, q2) for ``parametrization='kipping2013'`` (Kipping
    2013, as juliet's ``reverse_ld_coeffs``), (u1, u2) or (c1, ..., c4) for
    ``'normal'``; one value for the linear law.
    """
    if law == 'linear':
        return [values[0]]
    if parametrization == 'kipping2013':
        q1, q2 = values
        s = jnp.sqrt(q1)
        if law == 'quadratic':
            return [2. * s * q2, s * (1. - 2. * q2)]
        if law == 'squareroot':
            return [s * (1. - 2. * q2), 2. * s * q2]
        if law == 'logarithmic':
            return [1. - s * q2, 1. - s]
        raise ValueError(f'juliet has no q1/q2 parametrisation of the {law} law; give u1, u2 priors.')
    return list(values)


def intensity(law, u, mu):
    """Normalised intensity profile I(mu) / I(1) of batman's laws."""
    if law in ('quadratic', 'linear'):
        u1 = u[0]
        u2 = u[1] if law == 'quadratic' else 0.
        return 1. - u1 * (1. - mu) - u2 * (1. - mu) ** 2
    if law == 'squareroot':
        return 1. - u[0] * (1. - mu) - u[1] * (1. - jnp.sqrt(mu))
    if law == 'logarithmic':
        mus = jnp.where(mu > 0, mu, 1.)
        return 1. - u[0] * (1. - mu) - u[1] * jnp.where(mu > 0, mus * jnp.log(mus), 0.)
    if law == 'exponential':
        return 1. - u[0] * (1. - mu) - u[1] / (1. - jnp.exp(mu))
    if law == 'power2':
        return 1. - u[0] * (1. - mu ** u[1])
    if law == 'nonlinear':
        return (1. - u[0] * (1. - mu ** 0.5) - u[1] * (1. - mu) - u[2] * (1. - mu ** 1.5)
                - u[3] * (1. - mu ** 2))
    if law == 'uniform':
        return jnp.ones_like(mu)
    raise ValueError(f'Unknown limb-darkening law {law!r}.')


def _safe(x, ok, fill):
    return jnp.where(ok, x, fill)


def overlap_area(z, p, r=1.):
    """Overlap area of a disk of radius ``r`` (centre 0) and one of radius ``p`` at distance ``z``."""
    z, p, r = jnp.asarray(z), jnp.abs(p), jnp.asarray(r)
    disjoint = z >= r + p
    inner = z <= jnp.abs(r - p)                      # one disk inside the other
    part = ~(disjoint | inner)
    zs = _safe(z, part, 1.)
    rs = _safe(r, part, 1.)
    ps = _safe(p, part, 0.5)
    k0 = jnp.arccos(jnp.clip((ps ** 2 + zs ** 2 - rs ** 2) / (2. * ps * zs), -1., 1.))
    k1 = jnp.arccos(jnp.clip((rs ** 2 - ps ** 2 + zs ** 2) / (2. * rs * zs), -1., 1.))
    q = 4. * zs ** 2 * rs ** 2 - (rs ** 2 + zs ** 2 - ps ** 2) ** 2
    lens = ps ** 2 * k0 + rs ** 2 * k1 - 0.5 * jnp.sqrt(jnp.where(part & (q > 0), q, 0.))
    small = jnp.pi * jnp.minimum(r, p) ** 2
    return jnp.where(disjoint, 0., jnp.where(inner, small, lens))


def eclipse_visible(z, p):
    """Visible fraction of the planet disk (radius ``p``) at separation ``z`` from the star."""
    p = jnp.abs(p)
    return 1. - overlap_area(z, p) / (jnp.pi * p ** 2)


_GL_X, _GL_W = np.polynomial.legendre.leggauss(_NQ)
_GN_X, _GN_W = np.polynomial.legendre.leggauss(_NNORM)


def _cos_map(lo, hi):
    """Nodes and weights on (lo, hi) after r = lo + (hi - lo)(1 - cos theta) / 2 (square-root ends)."""
    th = 0.5 * np.pi * (_GL_X + 1.)
    w = 0.5 * np.pi * _GL_W
    r = lo[..., None] + (hi - lo)[..., None] * 0.5 * (1. - jnp.cos(th))
    dr = (hi - lo)[..., None] * 0.5 * jnp.sin(th) * w
    return r, dr


def _numeric_deficit(law, u, z, p):
    """Fraction of the stellar flux occulted by a planet of radius ``p`` at separation ``z``."""
    p = jnp.abs(p)
    # disk-integrated intensity: 2 pi int_0^1 I(mu) mu dmu
    mu_n = 0.5 * (_GN_X + 1.)
    total = 2. * jnp.pi * jnp.sum(0.5 * _GN_W * intensity(law, u, mu_n) * mu_n)

    def I_of_r(r):
        return intensity(law, u, jnp.sqrt(jnp.clip(1. - r ** 2, 0., 1.)))

    # annuli fully covered: r < p - z
    full_hi = jnp.clip(p - z, 0., 1.)
    r, dr = _cos_map(jnp.zeros_like(z), full_hi)
    full = jnp.sum(I_of_r(r) * 2. * jnp.pi * r * dr, axis=-1)
    # annuli partly covered: |z - p| < r < min(1, z + p); covered arc 2 r arccos(...)
    lo = jnp.clip(jnp.abs(z - p), 0., 1.)
    hi = jnp.clip(z + p, 0., 1.)
    hi = jnp.maximum(hi, lo)
    r, dr = _cos_map(lo, hi)
    zz = z[..., None]
    ok = (r > 0) & (zz > 0)
    arg = (r ** 2 + zz ** 2 - p ** 2) / (2. * _safe(r, ok, 1.) * _safe(zz, ok, 1.))
    kappa = jnp.where(ok, jnp.arccos(jnp.clip(arg, -1., 1.)), 0.)
    partial = jnp.sum(I_of_r(r) * 2. * r * kappa * dr, axis=-1)
    deficit = (full + partial) / total
    return jnp.where(z >= 1. + p, 0., deficit)


def transit_flux(law, u, z, p):
    """Relative stellar flux during a transit (batman ``primary``; ``p < 0``: inverse transit)."""
    pa = jnp.abs(p)
    if law in ('quadratic', 'linear'):
        uu = jnp.stack([u[0], u[1] if law == 'quadratic' else jnp.zeros_like(u[0])])
        lc = 1. + _poly_ld(uu, z, pa, order=_POLY_ORDER)
    elif law == 'uniform':
        lc = 1. - overlap_area(z, pa) / jnp.pi
    else:
        lc = 1. - _numeric_deficit(law, u, z, pa)
    return jnp.where(p < 0, 2. - lc, lc)


# Gauss-Legendre nodes per sub-interval of the two-semicircle integral (between the radii
# where the covered arc changes form): <= 0.01 ppm from the converged value (0.1 ppm for the
# exponential law, singular at the limb); 12 nodes: 0.03 ppm, 8: 0.3 ppm
_NCW = 16
_CW_X, _CW_W = np.polynomial.legendre.leggauss(_NCW)


def _acos(c):
    """arccos clipped to [-1, 1], with finite gradients at the ends."""
    ok = jnp.abs(c) < 1.
    return jnp.where(ok, jnp.arccos(jnp.where(ok, c, 0.)), jnp.where(c >= 1., 0., jnp.pi))


def _norm(x, y):
    """sqrt(x^2 + y^2) with a finite gradient at 0."""
    q = x ** 2 + y ** 2
    return jnp.where(q > 0., jnp.sqrt(jnp.where(q > 0., q, 1.)), 0.)


def _arc_overlap(w1, delta, w2):
    """Length (radians) of the intersection of two arcs of a circle, half-widths ``w1``,
    ``w2`` in [0, pi], centres ``delta`` apart."""
    delta = jnp.mod(delta + jnp.pi, 2. * jnp.pi) - jnp.pi
    out = 0.
    for k in (-1., 0., 1.):
        c = delta + 2. * jnp.pi * k
        out = out + jnp.maximum(0., jnp.minimum(w1, c + w2) - jnp.maximum(-w1, c - w2))
    return out


def catwoman_flux(law, u, X, Y, p1, p2, angle, front=True):
    """Relative stellar flux occulted by two semicircles (catwoman; Jones & Espinoza 2020).

    The planet, centred at ``(X, Y)`` (stellar radii, sky plane), is two half-disks of
    radii ``p1`` and ``p2`` on either side of a line through its centre at ``angle``
    (radians, from the X axis; catwoman's ``phi + psi``). ``p1`` is on the side of the
    normal ``(-sin angle, cos angle)``: with catwoman's ``phi = 90`` deg, the side away
    from the direction of motion (the trailing limb). ``front``: False where the planet
    is behind the star (flux 1).

    For each circle of radius ``r`` about the star's centre, the covered arc is the
    overlap of the arc inside the planet's disk and the arc inside the half-plane, in
    closed form; the stellar intensity times that arc is integrated over ``r`` with
    Gauss-Legendre quadrature between the radii where the covered arc changes form
    (tangencies with the disks and the line, and the ends of the diameter), each
    sub-interval with nodes clustered at its ends. All of batman's limb-darkening laws.
    Equal radii give :func:`transit_flux` (to 0.02 ppm).
    """
    X, Y, angle, front = jnp.broadcast_arrays(jnp.asarray(X, float), jnp.asarray(Y, float),
                                              jnp.asarray(angle, float), jnp.asarray(front))
    d = _norm(X, Y)
    beta = jnp.arctan2(Y, jnp.where(d > 0., X, 1.))  # direction of the planet
    e = (jnp.cos(angle), jnp.sin(angle))              # the dividing line
    gamma = angle + 0.5 * jnp.pi                      # its normal, towards the p1 side
    s = X * (-e[1]) + Y * e[0]                        # n . C, the line's signed distance
    # radii where the covered arc changes form
    corners = [_norm(X + sg * R * e[0], Y + sg * R * e[1]) for R in (p1, p2) for sg in (1., -1.)]
    # all within the planet's reach [d - max(p), d + max(p)] on the disk, whose ends are
    # among them (the first: 0 when the planet covers the centre)
    r_lo = jnp.maximum(d - jnp.maximum(p1, p2), 0.)
    r_hi = jnp.minimum(d + jnp.maximum(p1, p2), 1.)
    br = jnp.stack([r_lo, jnp.abs(d - p1), d + p1, jnp.abs(d - p2), d + p2, jnp.abs(s)]
                   + corners, axis=-1)
    br = jnp.sort(jnp.clip(br, r_lo[..., None], r_hi[..., None]), axis=-1)
    lo, hi = br[..., :-1], br[..., 1:]
    th = 0.5 * np.pi * (_CW_X + 1.)                   # r = lo + (hi - lo)(1 - cos th) / 2
    r = lo[..., None] + (hi - lo)[..., None] * 0.5 * (1. - jnp.cos(th))
    dr = (hi - lo)[..., None] * 0.5 * jnp.sin(th) * (0.5 * np.pi * _CW_W)
    ex = (Ellipsis, None, None)
    dd, bb, gg, ss = d[ex], beta[ex], gamma[ex], s[ex]
    rs = jnp.where(r > 0., r, 1.)
    ds = jnp.where(dd > 0., dd, 1.)

    def disk(R):                                       # half-width of the arc inside a disk
        c = (rs ** 2 + dd ** 2 - R ** 2) / (2. * rs * ds)
        return jnp.where(dd > 0., _acos(c), jnp.where(r < R, jnp.pi, 0.))

    lam = _acos(ss / rs)                               # half-width of the arc on the p1 side
    cover = (_arc_overlap(disk(p1), gg - bb, lam)
             + _arc_overlap(disk(p2), gg + jnp.pi - bb, jnp.pi - lam))
    mu_n = 0.5 * (_GN_X + 1.)
    total = 2. * jnp.pi * jnp.sum(0.5 * _GN_W * intensity(law, u, mu_n) * mu_n)
    # nodes of empty sub-intervals (r = 1 there for a planet off the disk) get a harmless
    # radius: sqrt(1 - r^2) and some laws are singular at r = 1
    used = (hi > lo)[..., None] & (r < 1.)
    I = intensity(law, u, jnp.sqrt(jnp.where(used, 1. - r ** 2, 0.5)))
    deficit = jnp.sum(jnp.where(used, I * r * cover * dr, 0.), axis=(-2, -1)) / total
    return jnp.where(front, 1. - deficit, 1.)


def cowan_agol(t, t_secondary, per, fp, C1, D1, C2, D2):
    """juliet's Cowan & Agol (2008) planet flux (equal to ``fp`` at the eclipse)."""
    wt = 2. * jnp.pi * (t - t_secondary) / per
    return fp + C1 * (jnp.cos(wt) - 1.) + D1 * jnp.sin(wt) + C2 * (jnp.cos(2 * wt) - 1.) + D2 * jnp.sin(2 * wt)


def sine_phase_curve(t, t0, per, fp, offset_deg):
    """juliet's sinusoidal phase curve (``phaseoffset``): 0 at the transit, ``fp`` at the eclipse."""
    phase = ((t - t0) / per) % 1.
    return fp * 0.5 * (jnp.sin(2. * jnp.pi * phase - jnp.pi / 2. + jnp.radians(offset_deg)) + 1.)
