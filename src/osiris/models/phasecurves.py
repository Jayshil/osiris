"""Physical phase-curve models of the planet's flux, in JAX.

Every function returns the planet's flux relative to the star (before the
occultation by the star, which :class:`~osiris.models.JaxModel` applies), as
a function of the phase angle ``alpha``: 0 at the eclipse (full phase), +-pi
at the transit, negative before the eclipse. Before the eclipse the observer
sees the planet's eastern (evening) hemisphere, so a hot or dark region east of
the substellar point shows up before the eclipse.

* :func:`lambertian`: a Lambert sphere of geometric albedo ``A_g`` (Hu et al.
  2015 Eq. 2; Deline et al. 2022, Sect. 4.4.3; juliet's ``aglambert``), with the
  phase angle and the star-planet distance of the (eccentric, inclined) orbit.
* :func:`homogeneous_reflection`, :func:`inhomogeneous_reflection`: reflection by a
  homogeneous or a two-region sphere (Heng, Morris & Kitzmann 2021), as in kelp
  (``kelp.jax.reflected_phase_curve`` and ``reflected_phase_curve_inhomogeneous``).
* :func:`kelp_thermal_grid`: kelp's thermal phase curve (``thermal_phase_curve``:
  the temperature map of Morris et al. 2022, :func:`kelp_temperature`, integrated over
  the band); :func:`kelp_albedo_redistribution`: the Bond albedo and heat redistribution
  efficiency of that map (kelp ``Model.albedo_redist``).
* :func:`hu_reflection_phase`, :func:`hu_thermal_grid`, :func:`hu_boundaries`: Hu
  et al. (2015): a Lambert sphere with a darker longitude band, and the
  Cowan & Agol (2011) rotating photosphere for the thermal emission;
  :func:`hu_cloud_intervals`, :func:`hu_cloud_reflection` and
  :func:`hu_cloud_phase_integral` for the clouds that follow its temperatures.

Differences from kelp (whose code these functions follow):

* Everything is float64 and pure JAX (kelp's constants are float32, and its
  inhomogeneous model sorts the phases with NumPy, so it cannot be traced).
* The removable singularities of the reflection models at full phase and at the
  transit (kelp returns NaN at ``alpha = 0`` and ``+-pi``) are evaluated by their
  limits, with finite gradients.
* The inhomogeneous model is normalised by its maximum over a fixed dense grid of
  phases (kelp: over the phases of the data, which makes the model depend on which
  phases were observed).
* The thermal flux is integrated with Gauss-Legendre quadrature over the visible
  hemisphere (kelp: a trapezoidal sum over a masked longitude grid, which jumps as
  the phase moves across grid points), on a fixed grid of phases from which the
  flux at the data is interpolated (cubic Hermite with spectral derivatives).
* The band-integrated Planck function is interpolated from a table in
  temperature, built once per filter (:func:`band_planck_table`).
* The Bond albedo and the redistribution efficiency are integrals over the sphere by
  Gauss-Legendre quadrature, and the efficiency is the ratio of the area-weighted mean
  ``T^4`` of the night and day hemispheres (kelp: of the means over its grid points,
  which are uniform in colatitude, so that the poles count as much as the equator).

kelp: Copyright (c) 2020, Brett M. Morris, BSD 3-clause licence
(https://github.com/bmorris3/kelp, ``kelp/jax/jax.py`` at commit 0b17e73),
whose notice is kept in ``licenses/KELP_LICENSE.rst``.
"""
import functools

import numpy as np

import jax
import jax.numpy as jnp

__all__ = ['phase_angle', 'lambertian', 'lambert_phase_function', 'homogeneous_reflection',
           'inhomogeneous_reflection', 'inhomogeneous_reflection_g', 'inhomogeneous_sobolev', 'g_from_ag',
           'ag_from_g', 'integral_phase',
           'albedos_from_kipping', 'longitudes_from_kipping', 'band_planck_table', 'band_planck', 'kelp_h11', 'kelp_temperature', 'kelp_thermal_grid',
           'kelp_albedo_redistribution', 'periodic_interp',
           'hu_reflection_phase', 'hu_phase_integral', 'hu_profile', 'hu_boundaries', 'hu_cloud_level',
           'hu_cloud_intervals', 'hu_cloud_reflection', 'hu_cloud_phase_integral', 'hu_band_intervals',
           'hu_thermal', 'hu_thermal_grid', 'PHASE_GRID', 'H_PLANCK', 'C_LIGHT', 'K_BOLTZMANN']

H_PLANCK = 6.62607015e-34     # J s (exact, SI 2019)
C_LIGHT = 299792458.0         # m / s
K_BOLTZMANN = 1.380649e-23    # J / K

# Gauss-Legendre nodes over the visible hemisphere: longitude (observer frame) and latitude
NLON, NLAT = 32, 20
_GL_LON, _WL_LON = np.polynomial.legendre.leggauss(NLON)
_GL_LAT, _WL_LAT = np.polynomial.legendre.leggauss(NLAT)
#: phases at which the thermal models are computed (then interpolated to the data)
NGRID = 512
PHASE_GRID = -np.pi + 2. * np.pi * np.arange(NGRID) / NGRID
# grid of the normalisation of the inhomogeneous reflection model
_NNORM = 1440
_NORM_GRID = -np.pi + 2. * np.pi * (np.arange(_NNORM) + 0.5) / _NNORM
# distance from the transit (rad) below which the inhomogeneous model is extrapolated
_NEAR_TRANSIT = 1e-2


def _safe_sqrt(x):
    ok = x > 0
    return jnp.where(ok, jnp.sqrt(jnp.where(ok, x, 1.)), 0.)


def phase_angle(t, t0, per):
    """Phase angle of a circular, edge-on orbit, as kelp and juliet compute it:
    ``2 pi phase - pi`` with ``phase = ((t - t0) mod P) / P`` (``t0``: the time of
    transit). 0 at the eclipse, negative before it."""
    return 2. * jnp.pi * jnp.mod(t - t0, per) / per - jnp.pi


# ----------------------------------------------------------------------
# Lambert sphere
# ----------------------------------------------------------------------
def lambert_phase_function(s, c):
    """``[sin a + (pi - a) cos a] / pi`` of the phase angle ``a`` given as ``sin a`` (>= 0)
    and ``cos a``: smooth at full phase, where ``a = arccos(c)`` has an infinite slope."""
    a = jnp.arctan2(s, c)
    return (s + (jnp.pi - a) * c) / jnp.pi


def lambertian(sin_wf, cos_wf, cosi, dist, a, p, ag):
    """Lambertian reflection of juliet (``aglambert``; Deline et al. 2022):
    ``A_g (Rp / r)^2 [sin a + (pi - a) cos a] / pi`` with ``cos a = -sin(w + f) sin i``
    and ``r = a / dist`` (``dist = (1 + e cos f) / (1 - e^2)``); ``sin_wf``, ``cos_wf``:
    sine and cosine of ``omega + f``; ``a`` in stellar radii, ``p = Rp/R*``."""
    sini = _safe_sqrt(1. - cosi ** 2)
    c = -sin_wf * sini
    s = _safe_sqrt(cos_wf ** 2 + (sin_wf * cosi) ** 2)
    return ag * (p * dist / a) ** 2 * lambert_phase_function(s, c)


# ----------------------------------------------------------------------
# Heng, Morris & Kitzmann (2021) reflection (kelp)
# ----------------------------------------------------------------------
def _sobolev_psi(abs_alpha):
    """Heng et al. (2021) Eq. 11: ``(Psi_S, Psi_L, Psi_C)`` at ``|alpha|``, with their
    limits at full phase (1, 1, 2/3) and at the transit (0, 0, 0).

    kelp's ``Psi_0`` is ``log tan^2(|alpha| / 4)``, so with ``x = |alpha| / 2`` and
    ``R = log tan(x / 2) / cos x``: ``Psi_S = 1 + sin^2 x R`` and
    ``Psi_C = -1 + 5/3 cos^2 x - sin^4 x R``. Towards the transit (``x > pi/4``) ``R`` is
    computed as ``-2 atanh(tan(e/2)) / sin e`` with ``e = (pi - |alpha|) / 2``, without the
    cancellation of both forms (kelp's included) there."""
    x = jnp.clip(0.5 * abs_alpha, 1e-8, 0.5 * jnp.pi)
    e = jnp.maximum(0.5 * (jnp.pi - abs_alpha), 0.)
    big = x >= 0.25 * jnp.pi
    xs = jnp.where(big, 0.5, x)
    r_small = jnp.log(jnp.tan(0.5 * xs)) / jnp.cos(xs)
    tiny = e < 1e-6
    es = jnp.where(big & ~tiny, e, 1.)
    r_big = jnp.where(tiny, -(1. + e ** 2 / 3.), -2. * jnp.arctanh(jnp.tan(0.5 * es)) / jnp.sin(es))
    R = jnp.where(big, r_big, r_small)
    s = jnp.where(big, jnp.cos(e), jnp.sin(x))
    c = jnp.where(big, jnp.sin(e), jnp.cos(x))
    psi_s = 1. + s ** 2 * R
    psi_c = -1. + 5. / 3. * c ** 2 - s ** 4 * R
    psi_l = (jnp.sin(abs_alpha) + (jnp.pi - abs_alpha) * jnp.cos(abs_alpha)) / jnp.pi
    return psi_s, psi_l, psi_c


def _eps(omega):
    gamma = jnp.sqrt(1. - omega)
    return (1. - gamma) / (1. + gamma)


def _rho(omega, P0, Pstar):
    """Heng et al. (2021) Eq. 10 (kelp ``rho``)."""
    eps = _eps(omega)
    k = 0.25 * ((1. + eps) * (2. - eps)) ** 2
    return (Pstar - 1. + k, P0 - 1. + k, 0.5 * eps * (2. - eps) * (1. + eps) ** 2,
            eps ** 2 * (1. + eps) ** 2)


def _henyey_greenstein(g, cos_alpha):
    """``P_star`` (Eq. 34) and ``P_0`` (Eq. 36) of the Henyey-Greenstein function."""
    return ((1. - g ** 2) / (1. + g ** 2 + 2. * g * cos_alpha) ** 1.5,
            (1. - g) / (1. + g) ** 2)


def homogeneous_reflection(alpha, omega, g):
    """Reflection by a homogeneous sphere (kelp ``reflected_phase_curve``): returns
    ``(Psi, A_g)``, the normalised phase function (1 at full phase) and the geometric
    albedo of the single-scattering albedo ``omega`` and asymmetry factor ``g``. The
    flux is ``A_g Psi (Rp/a)^2``."""
    Pstar, P0 = _henyey_greenstein(g, jnp.cos(alpha))
    RS, RS0, RL, RC = _rho(omega, P0, Pstar)
    psi_s, psi_l, psi_c = _sobolev_psi(jnp.abs(alpha))
    eps = _eps(omega)
    ag = omega / 8. * (P0 - 1.) + eps / 2. + eps ** 2 / 6. + eps ** 3 / 24.
    psi = (12. * RS * psi_s + 16. * RL * psi_l + 9. * RC * psi_c) / (12. * RS0 + 16. * RL + 6. * RC)
    return psi, ag


def _ag_terms(w0, wp, x1, x2):
    """``(D, N)`` of kelp's relation between the geometric albedo and the asymmetry factor
    of the inhomogeneous model: ``16 pi A_g = C3 D + N`` with ``C3 = (1 - g) / (1 + g)^2``
    (kelp ``_g_from_ag``)."""
    eps, epsp = _eps(w0), _eps(wp)
    RL = eps / 2. * (1. + eps) ** 2 * (2. - eps)
    RLp = epsp / 2. * (1. + epsp) ** 2 * (2. - epsp)
    RC = eps ** 2 * (1. + eps) ** 2
    RCp = epsp ** 2 * (1. + epsp) ** 2
    C = -1. + 0.25 * (1. + eps) ** 2 * (2. - eps) ** 2
    Cp = -1. + 0.25 * (1. + epsp) ** 2 * (2. - epsp) ** 2
    C2 = 2. + jnp.sin(x1) - jnp.sin(x2)
    C1 = (w0 * RL * jnp.pi / 12. + wp * RLp / 12. * (x1 - x2 + jnp.pi + 0.5 * (jnp.sin(2. * x1) - jnp.sin(2. * x2)))
          + jnp.pi * w0 * RC / 32. + 3. * jnp.pi * wp * RCp / 64.
          * (2. / 3. + 3. / 8. * (jnp.sin(x1) - jnp.sin(x2)) + 1. / 24. * (jnp.sin(3. * x1) - jnp.sin(3. * x2))))
    D = 2. * jnp.pi * w0 + jnp.pi * wp * C2
    N = 32. * C1 + 2. * jnp.pi * w0 * C + jnp.pi * wp * C2 * Cp
    return D, N


def g_from_ag(ag, w0, wp, x1, x2):
    """Asymmetry factor ``g`` of the inhomogeneous model from the geometric albedo (kelp
    ``_g_from_ag``) and whether it exists (``1 + 8 C_3 >= 0`` and ``|g| < 1``)."""
    D, N = _ag_terms(w0, wp, x1, x2)
    C3 = (16. * jnp.pi * ag - N) / D
    disc = 1. + 8. * C3
    small = jnp.abs(C3) < 1e-8
    C3s = jnp.where(small, 1., C3)
    g = jnp.where(small, 1. - 4. * C3 + 16. * C3 ** 2,
                  (_safe_sqrt(disc) - (2. * C3s + 1.)) / (2. * C3s))
    return g, (disc >= 0.) & (jnp.abs(g) < 1.)


def ag_from_g(g, w0, wp, x1, x2):
    """Geometric albedo of the inhomogeneous model from its asymmetry factor ``g`` in
    (-1, 1), the inverse of :func:`g_from_ag`: ``A_g = (C3 D + N) / (16 pi)`` with
    ``C3 = (1 - g) / (1 + g)^2``. Every ``g`` in (-1, 1) gives an allowed ``A_g``, whereas
    ``A_g`` must lie above the value of ``g = 1`` (which depends on the other parameters)."""
    D, N = _ag_terms(w0, wp, x1, x2)
    return ((1. - g) / (1. + g) ** 2 * D + N) / (16. * jnp.pi)


def _I(alpha, phi):
    """Heng et al. (2021) Eq. 39: antiderivatives ``(I_S, I_L, I_C)`` over the longitude
    ``phi`` (kelp ``I``)."""
    ca, ca2 = jnp.cos(alpha), jnp.cos(0.5 * alpha)
    z = jnp.sin(0.5 * alpha - 0.5 * phi) / jnp.cos(0.5 * phi)
    inside = jnp.abs(z) < 1.
    I0 = jnp.where(inside, jnp.arctanh(jnp.where(inside, z, 0.)), 0.)
    IS = -1. / (2. * ca2) * (jnp.sin(0.5 * alpha - phi) + (ca - 1.) * I0)
    IL = (phi * ca - 0.5 * jnp.sin(alpha - 2. * phi)) / jnp.pi
    IC = -1. / (24. * ca2) * (-3. * jnp.sin(0.5 * alpha - phi) + jnp.sin(1.5 * alpha - 3. * phi)
                              + 6. * jnp.sin(1.5 * alpha - phi) - 6. * jnp.sin(0.5 * alpha + phi)
                              + 24. * jnp.sin(0.5 * alpha) ** 4 * I0)
    return IS, IL, IC


def inhomogeneous_sobolev(alpha, w0, wp, x1, x2, g):
    """Unnormalised reflected flux ``F_S + F_L + F_C`` of a sphere whose longitudes
    ``[x1, x2]`` (radians, -pi/2 to pi/2) have the single-scattering albedo ``w0`` and the
    rest ``w0 + wp`` (Heng et al. 2021 Eq. 37 and Table 1; kelp
    ``reflected_phase_curve_inhomogeneous``).

    Within ``_NEAR_TRANSIT`` of the transit the terms with ``1 / cos(alpha / 2)`` cancel
    to round-off; there the flux, which vanishes as ``(pi - |alpha|)^2``, is extrapolated
    from ``|alpha| = pi - _NEAR_TRANSIT`` with that power (error below 1e-8 of the peak)."""
    d = jnp.pi - jnp.abs(alpha)
    near = d < _NEAR_TRANSIT
    scale = jnp.where(near, (jnp.maximum(d, 0.) / _NEAR_TRANSIT) ** 2, 1.)
    alpha = jnp.where(near, jnp.sign(alpha) * (jnp.pi - _NEAR_TRANSIT), alpha)
    return scale * _inhomogeneous_sobolev(alpha, w0, wp, x1, x2, g)


def _inhomogeneous_sobolev(alpha, w0, wp, x1, x2, g):
    abs_a = jnp.abs(alpha)
    Pstar, P0 = _henyey_greenstein(g, jnp.cos(abs_a))
    RS, _, RL, RC = _rho(w0, P0, Pstar)
    RSp, _, RLp, RCp = _rho(wp, P0, Pstar)
    psi_s, psi_l, psi_c = _sobolev_psi(abs_a)
    h = 0.5 * jnp.pi
    ca = -h <= alpha - h
    cb = alpha + h < h          # kelp: <=, which counts alpha = 0 twice (kelp is NaN there)
    conditions = [
        ca & (alpha - h <= h) & (h <= alpha + x1) & (alpha + x1 <= alpha + x2),
        ca & (alpha - h <= alpha + x1) & (alpha + x1 <= h) & (h <= alpha + x2),
        ca & (alpha - h <= alpha + x1) & (alpha + x1 <= alpha + x2) & (alpha + x2 <= h),
        cb & (alpha + x1 <= alpha + x2) & (alpha + x2 <= -h) & (-h <= alpha + h),
        cb & (alpha + x1 <= -h) & (-h <= alpha + x2) & (alpha + x2 <= alpha + h),
        cb & (-h <= alpha + x1) & (alpha + x1 <= alpha + x2) & (alpha + x2 <= alpha + h),
    ]
    angles = [
        [alpha - h, h],
        [alpha - h, alpha + x1],
        [alpha - h, alpha + x1, alpha + x2, h],
        [-h, alpha + h],
        [alpha + x2, alpha + h],
        [-h, alpha + x1, alpha + x2, alpha + h],
    ]
    ps = pl = pc = 0.
    for cond, angs in zip(conditions, angles):
        for i, phi in enumerate(angs):
            sign = (-1.) ** (i + 1)
            IS, IL, IC = _I(alpha, jnp.where(cond, phi, 0.))
            ps = ps + jnp.where(cond, sign * IS, 0.)
            pl = pl + jnp.where(cond, sign * IL, 0.)
            pc = pc + jnp.where(cond, sign * IC, 0.)
    FS = jnp.pi / 16. * (w0 * RS * psi_s + wp * RSp * ps)
    FL = jnp.pi / 12. * (w0 * RL * psi_l + wp * RLp * pl)
    FC = 3. * jnp.pi / 64. * (w0 * RC * psi_c + wp * RCp * pc)
    return FS + FL + FC


def _grid_max(F, grid):
    """Maximum of samples ``F`` on a uniform periodic ``grid``, refined by a parabola
    through the largest sample and its neighbours."""
    n = F.shape[-1]
    i = jnp.argmax(F)
    y0, y1, y2 = F[(i - 1) % n], F[i], F[(i + 1) % n]
    den = y0 - 2. * y1 + y2
    ok = den < 0
    return jnp.where(ok, y1 - 0.125 * (y0 - y2) ** 2 / jnp.where(ok, den, -1.), y1)


def inhomogeneous_reflection(alpha, w0, wp, x1, x2, ag):
    """Reflection by a two-region sphere (kelp ``reflected_phase_curve_inhomogeneous``):
    returns ``(Psi, g, valid)``: the phase function normalised to its maximum over the
    orbit (so the flux is ``A_g Psi (Rp/a)^2`` and ``A_g`` is the peak reflectivity), the
    asymmetry factor that gives the geometric albedo ``ag``, and whether the parameters
    are allowed (``g`` exists, ``x1 <= x2``, ``w0 + wp <= 1``)."""
    g, ok = g_from_ag(ag, w0, wp, x1, x2)
    psi, ok2 = _normalised_inhomogeneous(alpha, w0, wp, x1, x2, jnp.where(ok, g, 0.))
    return psi, jnp.where(ok, g, 0.), ok & ok2


def inhomogeneous_reflection_g(alpha, w0, wp, x1, x2, g):
    """:func:`inhomogeneous_reflection` with the asymmetry factor ``g`` given instead of the
    geometric albedo: returns ``(Psi, A_g, valid)``, with ``A_g`` from :func:`ag_from_g` and
    ``valid`` also requiring ``|g| < 1``."""
    ok = jnp.abs(g) < 1.
    gs = jnp.where(ok, g, 0.)
    psi, ok2 = _normalised_inhomogeneous(alpha, w0, wp, x1, x2, gs)
    return psi, ag_from_g(gs, w0, wp, x1, x2), ok & ok2


def _normalised_inhomogeneous(alpha, w0, wp, x1, x2, g):
    """The inhomogeneous phase function normalised to its maximum over the orbit, and
    whether the parameters are allowed (``x1 <= x2``, ``w0 + wp <= 1``, a positive flux)."""
    F = inhomogeneous_sobolev(alpha, w0, wp, x1, x2, g)
    Fg = inhomogeneous_sobolev(jnp.asarray(_NORM_GRID), w0, wp, x1, x2, g)
    fmax = _grid_max(Fg, _NORM_GRID)
    ok = (x1 <= x2) & (w0 + wp <= 1.) & (fmax > 0.)
    return F / jnp.where(fmax > 0., fmax, 1.), ok


def albedos_from_kipping(wa, wb):
    """``(w0, wp)`` of the inhomogeneous model from ``wa, wb`` in [0, 1] (Kipping 2013's
    triangular sampling, as in kelp's documentation): ``w0 + wp = sqrt(wa)`` and
    ``w0 = sqrt(wa) wb``. Uniform ``wa, wb`` give a uniform prior over the allowed
    triangle ``w0 >= 0, wp >= 0, w0 + wp <= 1``: the prior of independent uniform ``w0``,
    ``wp`` with the constraint, without the region where the likelihood is -inf."""
    s = jnp.sqrt(wa)
    w0 = s * wb
    return w0, s - w0


def longitudes_from_kipping(y1, y2):
    """``(x1, x2)`` (radians) of the inhomogeneous model's darker band from ``y1, y2`` in
    [0, 1]: with ``z2 = sqrt(y2)`` and ``z1 = z2 y1``, ``sin x1 = 2 z1 - 1`` and
    ``sin x2 = 2 z2 - 1``. Uniform ``y1, y2`` give a uniform prior over
    ``-1 <= sin x1 <= sin x2 <= 1`` (uniform in the area projected towards the observer at
    full phase, as Morris et al. 2024's ``x1prime``, ``x2prime``), without fixing a
    longitude that the band must contain."""
    z2 = jnp.sqrt(y2)
    z1 = z2 * y1
    return (jnp.arcsin(jnp.clip(2. * z1 - 1., -1., 1.)),
            jnp.arcsin(jnp.clip(2. * z2 - 1., -1., 1.)))


def integral_phase(psi_of_alpha, n=256):
    """Integral phase function ``q = int_{-pi}^{pi} Psi(alpha) |sin alpha| d alpha`` (3/2 for
    a Lambert sphere) by Gauss-Legendre quadrature on each half of the orbit;
    ``psi_of_alpha``: a function of an array of phase angles."""
    x, w = np.polynomial.legendre.leggauss(n)
    a = 0.5 * np.pi * (x + 1.)
    wa = 0.5 * np.pi * w * np.sin(a)
    return jnp.sum(wa * psi_of_alpha(jnp.asarray(a))) + jnp.sum(wa * psi_of_alpha(jnp.asarray(-a)))


# ----------------------------------------------------------------------
# Band-integrated Planck function
# ----------------------------------------------------------------------
def _trapz_weights(x):
    w = np.zeros_like(x)
    d = np.diff(x)
    w[:-1] += 0.5 * d
    w[1:] += 0.5 * d
    return w


def band_planck_table(wavelength, transmission, tmin=1., tmax=1e5, n=4096):
    """Table of ``ln int B_lambda(T) S(lambda) d lambda`` (the trapezoidal rule over the
    filter's own wavelengths, as kelp integrates it) and its derivative in ``ln T``, on
    ``n`` temperatures log-spaced from ``tmin`` to ``tmax`` (K). ``wavelength`` in metres,
    increasing; ``transmission`` >= 0. Returns a tuple of NumPy arrays for
    :func:`band_planck`."""
    wl = np.asarray(wavelength, float)
    tr = np.asarray(transmission, float)
    eff = _trapz_weights(wl) * tr
    keep = eff > 0
    wl, eff = wl[keep], eff[keep]
    u = np.linspace(np.log(tmin), np.log(tmax), n)
    x = H_PLANCK * C_LIGHT / (wl[None, :] * K_BOLTZMANN * np.exp(u)[:, None])
    # ln(expm1(x)), without overflow
    lexp = np.where(x > 30., x + np.log1p(-np.exp(-np.minimum(x, 700.))), np.log(np.expm1(np.minimum(x, 30.))))
    lnB = np.log(2. * H_PLANCK * C_LIGHT ** 2) - 5. * np.log(wl)[None, :] - lexp
    terms = lnB + np.log(eff)[None, :]
    top = terms.max(axis=1, keepdims=True)
    wts = np.exp(terms - top)
    lnI = top[:, 0] + np.log(wts.sum(axis=1))
    dlnB = x / -np.expm1(-x)                      # d ln B / d ln T
    dlnI = (wts * dlnB).sum(axis=1) / wts.sum(axis=1)
    return (np.array([u[0], u[1] - u[0], tmin, tmax]), lnI, dlnI)


def band_planck(table, T):
    """Band-integrated Planck function of a table from :func:`band_planck_table` at the
    temperatures ``T`` (K): cubic Hermite interpolation of ``ln I`` in ``ln T``; 0 below
    the table (and for T <= 0), clamped above."""
    (u0, du, tmin, tmax), lnI, dlnI = table
    lnI, dlnI = jnp.asarray(lnI), jnp.asarray(dlnI)
    n = lnI.shape[0]
    Tc = jnp.clip(T, tmin, tmax)
    s = (jnp.log(Tc) - u0) / du
    k = jnp.clip(jnp.floor(s), 0, n - 2).astype(int)
    t = s - k
    y0, y1 = lnI[k], lnI[k + 1]
    m0, m1 = dlnI[k] * du, dlnI[k + 1] * du
    t2, t3 = t * t, t * t * t
    val = ((2. * t3 - 3. * t2 + 1.) * y0 + (t3 - 2. * t2 + t) * m0
           + (-2. * t3 + 3. * t2) * y1 + (t3 - t2) * m1)
    return jnp.where(T >= tmin, jnp.exp(val), 0.)


# ----------------------------------------------------------------------
# Interpolation of a model on the phase grid
# ----------------------------------------------------------------------
def periodic_interp(Fg, alpha):
    """Value at ``alpha`` of a periodic function sampled on :data:`PHASE_GRID`: cubic
    Hermite interpolation with the derivatives of its Fourier series (fourth order)."""
    n = Fg.shape[-1]
    k = jnp.fft.rfftfreq(n, 1. / n)
    dF = jnp.fft.irfft(1j * k * jnp.fft.rfft(Fg), n)
    h = 2. * np.pi / n
    s = (jnp.mod(alpha + np.pi, 2. * np.pi)) / h
    i = jnp.clip(jnp.floor(s), 0, n - 1).astype(int)
    t = s - i
    j = (i + 1) % n
    t2, t3 = t * t, t * t * t
    return ((2. * t3 - 3. * t2 + 1.) * Fg[i] + (t3 - 2. * t2 + t) * h * dF[i]
            + (-2. * t3 + 3. * t2) * Fg[j] + (t3 - t2) * h * dF[j])


def _hemisphere_nodes():
    """Gauss-Legendre nodes and weights: observer longitude ``u`` in (-pi/2, pi/2) with
    weight ``cos u``, and latitude in (-pi/2, pi/2) with weight ``cos^2``."""
    u = 0.5 * np.pi * _GL_LON
    wu = 0.5 * np.pi * _WL_LON * np.cos(u)
    lat = 0.5 * np.pi * _GL_LAT
    wlat = 0.5 * np.pi * _WL_LAT * np.cos(lat) ** 2
    return u, wu, lat, wlat


# ----------------------------------------------------------------------
# kelp thermal phase curve (Morris et al. 2022)
# ----------------------------------------------------------------------
def kelp_h11(lat, lon, hotspot_offset, omega_drag, alpha, c11):
    """kelp's ``h_11`` term of the temperature map (``h_ml_sum`` with ``l = m = 1``) at
    latitude ``lat`` and longitude ``lon`` (radians, broadcast together; longitude 0 at
    the substellar point, positive towards the sub-observer point before the eclipse,
    i.e. east). ``hotspot_offset`` in radians, kelp's sign: positive moves the hot spot
    west (the phase curve peaks after the eclipse)."""
    mu = jnp.sin(lat)                             # cos(colatitude)
    tmu = alpha * mu
    pref = c11 / (omega_drag ** 2 * alpha ** 4 + 1.) * jnp.exp(-0.5 * tmu ** 2)
    H1, H2 = 2. * tmu, 4. * tmu ** 2 - 2.
    phi = lon + 0.5 * jnp.pi + hotspot_offset
    return pref * mu * H1 * jnp.cos(phi) + pref * alpha * omega_drag * (tmu * H1 - H2) * jnp.sin(phi)


def kelp_temperature(lat, lon, hotspot_offset, omega_drag, alpha, c11, teff, a, fprime):
    """kelp's temperature map (K): ``T = f T_s a^-1/2 (1 + h_11)`` (:func:`kelp_h11`;
    ``a`` in stellar radii, ``f``: ``fprime``, which holds kelp's greenhouse factor and
    ``(1 - A_B)^1/4``)."""
    return fprime * teff / jnp.sqrt(a) * (1. + kelp_h11(lat, lon, hotspot_offset, omega_drag, alpha, c11))


def kelp_thermal_grid(hotspot_offset, omega_drag, alpha, c11, teff, a, p, fprime, table):
    """kelp's thermal phase curve (``thermal_phase_curve`` with ``A_B = 0``, as juliet
    calls it) on :data:`PHASE_GRID`: the flux of the planet relative to the star.

    The band flux of the temperature map (:func:`kelp_temperature`), weighted by the
    projected area, is integrated over the visible hemisphere. The sub-observer longitude
    at phase angle ``xi`` is ``-xi``."""
    u, wu, lat, wlat = _hemisphere_nodes()
    lon = jnp.asarray(u)[None, :, None] - jnp.asarray(PHASE_GRID)[:, None, None]
    T = kelp_temperature(jnp.asarray(lat)[None, None, :], lon, hotspot_offset, omega_drag, alpha, c11,
                         teff, a, fprime)
    integral = jnp.einsum('gul,u,l->g', band_planck(table, T), jnp.asarray(wu), jnp.asarray(wlat))
    return p ** 2 * integral / (jnp.pi * band_planck(table, teff))


def kelp_albedo_redistribution(hotspot_offset, omega_drag, alpha, c11, fprime, nodes=48):
    """Bond albedo and heat redistribution efficiency of kelp's temperature map (kelp
    ``Model.albedo_redist``), from the energy balance of a planet without internal heat:

    ``A_B = 1 - (a/R*)^2 int T^4 dOmega / (pi T_s^4) = 1 - f^4 int (1 + h_11)^4 dOmega / pi``

    (``f``: ``fprime``; 0 for a uniform map with ``f = 2^-1/2``), and
    ``epsilon = <T^4>_night / <T^4>_day``, the ratio of the area-weighted means over the
    hemispheres centred on the antistellar and substellar points (0: no heat reaches the
    nightside, 1: uniform). Negative temperatures count as 0, as in the phase curve.
    Gauss-Legendre quadrature with ``nodes`` nodes in ``sin(latitude)`` and in longitude
    on each hemisphere. The parameters broadcast together; returns ``(A_B, epsilon)`` of
    their shape."""
    x, w = np.polynomial.legendre.leggauss(nodes)
    lat = jnp.asarray(np.arcsin(x))[:, None]                 # dOmega = d(sin lat) d lon
    lon = jnp.asarray(0.5 * np.pi * x)[None, :]
    wgt = jnp.asarray(np.outer(w, 0.5 * np.pi * w))
    pars = [jnp.asarray(v, float)[..., None, None] for v in (hotspot_offset, omega_drag, alpha, c11)]
    fprime = jnp.asarray(fprime, float)

    def power(lon):
        h = kelp_h11(lat, lon, *pars)
        return jnp.sum(wgt * jnp.maximum(1. + h, 0.) ** 4, axis=(-2, -1))

    day, night = power(lon), power(lon + jnp.pi)
    return 1. - fprime ** 4 * (day + night) / jnp.pi, night / day


# ----------------------------------------------------------------------
# Hu et al. (2015)
# ----------------------------------------------------------------------
def hu_band_intervals(xi1, xi2):
    """The bright longitudes outside the darker band ``[xi1, xi2]`` (radians) as the
    intervals ``(s1, e1, s2, e2) = (-pi/2, xi1, xi2, pi/2)`` of
    :func:`hu_cloud_reflection`."""
    h = 0.5 * jnp.pi
    return jnp.stack(jnp.broadcast_arrays(-h, xi1, xi2, h))


def hu_cloud_reflection(alpha, c):
    """Phase function of the extra reflectivity of Hu et al. (2015) Eq. (A.1)-(A.8):
    ``(2/pi) int cos(xi) cos(xi + alpha) d xi`` over the visible, lit local longitudes
    ``xi`` in the intervals ``c = (s1, e1, s2, e2)`` (radians, ``[s1, e1]`` and ``[s2, e2]``
    within ``[-pi/2, pi/2]``; ``s = e``: an empty one), e.g. from
    :func:`hu_cloud_intervals`. The integral is linear in the region, so any two strips
    are exact; the whole dayside gives the Lambert phase function."""
    h = 0.5 * jnp.pi
    lo_v, hi_v = -h - alpha, h - alpha
    ca = jnp.cos(alpha)

    def G(x):
        return 0.25 * jnp.sin(2. * x + alpha) + 0.5 * x * ca

    def seg(lo, hi):
        lo = jnp.maximum(lo, lo_v)
        hi = jnp.maximum(jnp.minimum(hi, hi_v), lo)
        return G(hi) - G(lo)

    return 2. / jnp.pi * (seg(c[0], c[1]) + seg(c[2], c[3]))


def hu_cloud_phase_integral(c, nodes=12):
    """``q' = int_{-pi}^{pi} Phi'(alpha) |sin alpha| d alpha`` (Hu et al. 2015 Eq. A.9) of
    :func:`hu_cloud_reflection` for the intervals ``c`` (3/2 for the whole dayside):
    Gauss-Legendre on each smooth piece."""
    c = jnp.asarray(c)
    h = 0.5 * jnp.pi
    # kinks: where an interval edge meets a visibility limit, and of |sin alpha|
    br = jnp.clip(jnp.concatenate([-h - c, h - c]), -jnp.pi, jnp.pi)
    br = jnp.sort(jnp.concatenate([br, jnp.array([-jnp.pi, 0., jnp.pi])]))
    x, w = np.polynomial.legendre.leggauss(nodes)
    lo, hi = br[:-1, None], br[1:, None]
    a = lo + (hi - lo) * 0.5 * (jnp.asarray(x) + 1.)
    wa = (hi - lo) * 0.5 * jnp.asarray(w)
    return jnp.sum(wa * hu_cloud_reflection(a, c) * jnp.abs(jnp.sin(a)))


def hu_reflection_phase(alpha, xi1, xi2):
    """Phase function of the extra reflectivity of Hu et al. (2015) Eq. (A.1)-(A.8):
    ``(2/pi) int cos(xi) cos(xi + alpha) d xi`` over the visible, lit local longitudes
    ``xi`` outside the darker band ``[xi1, xi2]`` (radians). Equal to the Lambert phase
    function when the band is empty."""
    return hu_cloud_reflection(alpha, hu_band_intervals(xi1, xi2))


def hu_phase_integral(xi1, xi2, nodes=12):
    """``q'(xi1, xi2) = int_{-pi}^{pi} Phi'(alpha) |sin alpha| d alpha`` (Hu et al. 2015
    Eq. A.9; 3/2 for an empty band): Gauss-Legendre on each smooth piece."""
    return hu_cloud_phase_integral(hu_band_intervals(xi1, xi2), nodes)


# Cowan & Agol (2011) rotating photosphere: dP/dxi = (max(cos xi, 0) - P^4) / eps
_HU_LOGEPS = np.linspace(-5., 4., 361)            # log10 |eps| of the table
_HU_EMIN, _HU_EMAX = 10. ** _HU_LOGEPS[0], 10. ** _HU_LOGEPS[-1]
_HU_NXI = 1024                                     # longitudes of the table, from -pi
_HU_SUB = 32                                       # integration steps per longitude
_HU_NLON = 32                                      # thermal: longitude nodes on each side of the terminator
_HU_NLAT = 12                                      # thermal: latitude nodes


@functools.lru_cache(maxsize=1)
def _hu_table():
    """Periodic solutions ``P(xi)`` for the |eps| of the table, shape ``(neps, nxi)``,
    computed once (implicit trapezoidal rule, 32768 steps per orbit, and Newton's
    method on the periodicity; about a second), also when first needed inside a trace."""
    with jax.ensure_compile_time_eval():
        return _solve_hu_table()


def _solve_hu_table():
    eps = 10. ** _HU_LOGEPS
    h = 2. * np.pi / (_HU_NXI * _HU_SUB)
    kap = h / (2. * eps)

    def step(carry, xi):
        P, S = carry
        g0 = jnp.maximum(jnp.cos(xi), 0.)
        g1 = jnp.maximum(jnp.cos(xi + h), 0.)
        rhs = P + kap * (g0 - P ** 4 + g1)
        y = P
        for _ in range(4):
            y = y - (y + kap * y ** 4 - rhs) / (1. + 4. * kap * y ** 3)
        S = S * (1. - 4. * kap * P ** 3) / (1. + 4. * kap * y ** 3)
        return (y, S), None

    def block(carry, xi0):
        xs = xi0 + h * jnp.arange(_HU_SUB)
        out, _ = jax.lax.scan(step, carry, xs)
        return out, carry[0]

    @jax.jit
    def orbit(P0):
        xi0 = -np.pi + h * _HU_SUB * jnp.arange(_HU_NXI)
        (P, S), rec = jax.lax.scan(block, (P0, jnp.ones_like(P0)), xi0)
        return P, S, rec

    P0 = jnp.full(eps.shape, np.pi ** -0.25) * jnp.minimum(1., eps ** (1. / 3.))
    for _ in range(30):
        P1, S, rec = orbit(P0)
        new = jnp.clip(P0 - (P1 - P0) / (S - 1.), 1e-6, 2.)
        done = float(jnp.max(jnp.abs(new - P0))) < 1e-14
        P0 = new
        if done:
            break
    _, _, rec = orbit(P0)
    return np.asarray(rec).T


def hu_profile(eps):
    """Thermal phase function ``P(xi)`` of the Cowan & Agol (2011) rotating photosphere
    (Hu et al. 2015 Eq. 6) on the longitudes ``-pi + 2 pi j / 1024``, for the heat
    redistribution efficiency ``eps`` (any sign: ``eps < 0`` is the mirror image). Cubic
    interpolation in ``log10 |eps|`` of a table from 1e-5 to 1e4; below, linear in
    ``|eps|`` towards local equilibrium ``max(cos xi, 0)^1/4`` (within 4e-5 of the peak
    flux there); above, linear in ``1/|eps|`` towards the uniform ``pi^-1/4``."""
    tab = jnp.asarray(_hu_table())
    ne = tab.shape[0]
    e = jnp.abs(eps)
    le = jnp.log10(jnp.clip(e, _HU_EMIN, _HU_EMAX))
    s = (le - _HU_LOGEPS[0]) / (_HU_LOGEPS[1] - _HU_LOGEPS[0])
    k = jnp.clip(jnp.floor(s), 0, ne - 2).astype(int)
    t = s - k
    rows = [tab[jnp.clip(k + d, 0, ne - 1)] for d in (-1, 0, 1, 2)]
    # Catmull-Rom (one-sided at the ends of the table)
    m1 = jnp.where(k > 0, 0.5 * (rows[2] - rows[0]), rows[2] - rows[1])
    m2 = jnp.where(k < ne - 2, 0.5 * (rows[3] - rows[1]), rows[2] - rows[1])
    t2, t3 = t * t, t * t * t
    P = ((2. * t3 - 3. * t2 + 1.) * rows[1] + (t3 - 2. * t2 + t) * m1
         + (-2. * t3 + 3. * t2) * rows[2] + (t3 - t2) * m2)
    xi = -np.pi + 2. * np.pi * np.arange(_HU_NXI) / _HU_NXI
    peq = jnp.asarray(np.maximum(np.cos(xi), 0.) ** 0.25)
    P = jnp.where(e < _HU_EMIN, peq + (e / _HU_EMIN) * (tab[0] - peq), P)
    P = jnp.where(e > _HU_EMAX, np.pi ** -0.25 + (_HU_EMAX / jnp.where(e > _HU_EMAX, e, _HU_EMAX))
                  * (tab[-1] - np.pi ** -0.25), P)
    # eps < 0: P(xi) -> P(-xi), i.e. index j -> (-j) mod n
    return jnp.where(eps < 0, jnp.roll(P[::-1], 1), P)


def _profile_at(P, xi):
    """A profile on the longitudes of :func:`hu_profile` at ``xi``: cubic Hermite
    interpolation of ``P^4``, with central differences except at the terminators
    (``xi = +-pi/2``, nodes of the grid), where the derivative is one-sided. The profile
    is not smooth there: at ``eps -> 0``, ``P^4 = max(cos xi, 0)`` has a kink there, which
    this interpolates to ``h^2``, while ``P`` falls to 0 as ``distance^1/4``."""
    n = P.shape[-1]
    h = 2. * np.pi / n
    s = jnp.mod(xi + np.pi, 2. * np.pi) / h
    i = jnp.clip(jnp.floor(s), 0, n - 1).astype(int)
    t = s - i
    q0, q1, q2, q3 = (P[(i + d) % n] ** 4 for d in (-1, 0, 1, 2))
    k1 = (i == n // 4) | (i == 3 * n // 4)                   # node i on a terminator
    k2 = (i + 1 == n // 4) | (i + 1 == 3 * n // 4)           # node i + 1 on a terminator
    m1 = jnp.where(k1, 0.5 * (-3. * q1 + 4. * q2 - q3), 0.5 * (q2 - q0))
    m2 = jnp.where(k2, 0.5 * (q0 - 4. * q1 + 3. * q2), 0.5 * (q3 - q1))
    t2, t3 = t * t, t * t * t
    Q = ((2. * t3 - 3. * t2 + 1.) * q1 + (t3 - 2. * t2 + t) * m1
         + (-2. * t3 + 3. * t2) * q2 + (t3 - t2) * m2)
    ok = Q > 0.
    return jnp.where(ok, jnp.where(ok, Q, 1.) ** 0.25, 0.)


def _hu_dayside(P, T0, tcond):
    """The cold dayside (``T0 P(xi) <= tcond``) of a profile of :func:`hu_profile`: its
    intervals ``(s1, e1, s2, e2)`` and the edges ``(xi1, xi2)`` of the hot band around the
    hottest dayside point (see :func:`hu_cloud_intervals`, :func:`hu_boundaries`)."""
    n = P.shape[-1]
    i0, i1 = n // 4, 3 * n // 4                  # -pi/2 and pi/2
    h = 2. * np.pi / n
    m = i1 - i0 + 1
    xi = -0.5 * np.pi + h * np.arange(m)
    v = T0 * P[i0:i1 + 1] - tcond
    hot = v > 0
    dv = v[1:] - v[:-1]
    frac = -v[:-1] / jnp.where(dv != 0, dv, 1.)
    xc = jnp.asarray(xi[:-1]) + h * frac           # the crossing within each cell
    up = (~hot[:-1]) & hot[1:]                     # cold -> hot (west to east)
    down = hot[:-1] & (~hot[1:])                   # hot -> cold

    def kth(mask, k):                              # the k-th crossing (1-based), and whether there is one
        sel = mask & (jnp.cumsum(mask) == k)
        return jnp.sum(jnp.where(sel, xc, 0.)), jnp.any(sel)
    d1, _ = kth(down, 1)
    d2, _ = kth(down, 2)
    u1, has_u1 = kth(up, 1)
    u2, has_u2 = kth(up, 2)
    cold0, cold1 = ~hot[0], ~hot[-1]
    # the cold intervals start at -pi/2 (if cold there) and at each hot -> cold crossing,
    # and end at each cold -> hot crossing and at pi/2 (if cold there)
    s1 = jnp.where(cold0, -0.5 * np.pi, d1)
    s2 = jnp.where(cold0, d1, d2)
    e1 = jnp.where(has_u1, u1, 0.5 * np.pi)
    e2 = jnp.where(has_u2, u2, 0.5 * np.pi)
    count = cold0.astype(int) + jnp.sum(down)
    s1, e1 = jnp.where(count >= 1, s1, 0.), jnp.where(count >= 1, e1, 0.)
    s2, e2 = jnp.where(count >= 2, s2, e1), jnp.where(count >= 2, e2, e1)
    # the hot band around the hottest dayside point
    jmax = jnp.argmax(v)
    cell = jnp.arange(m - 1)
    iu = jnp.max(jnp.where(up & (cell < jmax), cell, -1))
    idn = jnp.min(jnp.where(down & (cell >= jmax), cell, m))
    xi1 = jnp.where(iu >= 0, xc[jnp.maximum(iu, 0)], -0.5 * np.pi)
    xi2 = jnp.where(idn < m - 1, xc[jnp.minimum(idn, m - 2)], 0.5 * np.pi)
    none = ~jnp.any(hot)
    return jnp.stack([s1, e1, s2, e2]), jnp.where(none, 0., xi1), jnp.where(none, 0., xi2)


def hu_cloud_intervals(P, T0, tcond):
    """The dayside longitudes (radians) where ``T0 P(xi) <= tcond`` (Hu et al. 2015
    Sect. 3.3: clouds), for :func:`hu_cloud_reflection`: at most two intervals
    ``(s1, e1, s2, e2)`` (an empty one has ``s = e``), from the crossings of the profile on
    its grid, linearly interpolated. Usually the clouds are at the terminators,
    ``[-pi/2, xi1]`` and ``[xi2, pi/2]`` (:func:`hu_boundaries`); but the dayside is coldest
    a little downwind of the morning terminator (2 degrees at |eps| = 1, 15-18 for |eps| >=
    15), so a
    ``tcond`` between the temperatures there and at the terminator leaves a clear strip at
    the terminator and a cloud strip inside. Both are kept: the model changes
    continuously with ``tcond`` and ``eps``. A single-peaked profile has no more than two
    cold intervals (a third would be dropped)."""
    return _hu_dayside(P, T0, tcond)[0]


def hu_boundaries(P, T0, tcond):
    """Longitudes ``(xi1, xi2)`` (radians) of the dayside band around the hottest dayside
    point where ``T0 P(xi) > tcond`` (Hu et al. 2015 Sect. 3.3: no clouds, or molten
    surface): the crossings of the profile on its grid, linearly interpolated.
    ``xi1 = xi2 = 0`` (no band) where the whole dayside is colder; ``(-pi/2, pi/2)`` where it
    is all hotter. A clear strip at the morning terminator, beyond a cloud strip (see
    :func:`hu_cloud_intervals`), is not part of the band."""
    _, xi1, xi2 = _hu_dayside(P, T0, tcond)
    return xi1, xi2


def hu_cloud_level(P, tcfrac):
    """The level of the profile ``P`` (of :func:`hu_profile`) at a fraction ``tcfrac`` in [0, 1]
    of its dayside range: ``P_min + tcfrac (P_max - P_min)``. With ``tcond = T0`` times this
    level, the clouds (``T0 P < tcond``) cover part of the dayside for any ``tcfrac`` in
    (0, 1), and their extent (:func:`hu_cloud_intervals` with ``T0 = 1``) depends on ``eps``
    and ``tcfrac`` alone, not on ``T0``."""
    n = P.shape[-1]
    day = P[n // 4:3 * n // 4 + 1]                # -pi/2 to pi/2, as hu_boundaries
    lo, hi = jnp.min(day), jnp.max(day)
    return lo + tcfrac * (hi - lo)


def _hu_lon_nodes(alpha, n=_HU_NLON):
    """Gauss-Legendre nodes and weights (``cos u`` included) in observer longitude ``u``
    over the visible hemisphere at phase angles ``alpha`` (NumPy), shape ``(len(alpha),
    2 n)``. A terminator of the profile, ``xi = u - alpha = +-pi/2``, is inside the
    visible hemisphere at ``c = (alpha mod pi) - pi/2``; the profile is not smooth there
    (at small ``eps`` it falls to 0 as ``distance^1/4``, with boundary layers next to it):
    the integral is split at ``c``, and on each side ``u = c -+ L t^2`` puts more nodes
    near it."""
    alpha = np.asarray(alpha, dtype=float)
    x, w = np.polynomial.legendre.leggauss(n)
    t, wt = 0.5 * (x + 1.), 0.5 * w
    c = (np.mod(alpha, np.pi) - 0.5 * np.pi)[:, None]
    L1, L2 = c + 0.5 * np.pi, 0.5 * np.pi - c
    u = np.concatenate([c - L1 * t ** 2, c + L2 * t ** 2], axis=1)
    wu = np.concatenate([2. * L1 * t * wt, 2. * L2 * t * wt], axis=1) * np.cos(u)
    return u, wu


def hu_thermal(alpha, P, abond, fgreen, teff, a, p, table):
    """Thermal flux of Hu et al. (2015) Eqs. (4), (5), (7) at the phase angles ``alpha``
    (NumPy: constants of the model): ``T = f T_s a^-1/2 (1 - A_B)^1/4 cos^1/4(lat) P(xi)``
    with ``xi = phi - alpha`` (``P``: the profile of :func:`hu_profile`), integrated over
    the visible hemisphere (split at the terminator, :func:`_hu_lon_nodes`; Gauss-Legendre
    in latitude)."""
    x, w = np.polynomial.legendre.leggauss(_HU_NLAT)
    lat = 0.5 * np.pi * x
    wlat = 0.5 * np.pi * w * np.cos(lat) ** 2
    u, wu = _hu_lon_nodes(alpha)
    Pxi = _profile_at(P, jnp.asarray(u - np.asarray(alpha, dtype=float)[:, None]))
    T0 = fgreen * teff / jnp.sqrt(a) * (1. - abond) ** 0.25
    T = T0 * Pxi[..., None] * jnp.asarray(np.cos(lat) ** 0.25)
    integral = jnp.einsum('gul,gu,l->g', band_planck(table, T), jnp.asarray(wu), jnp.asarray(wlat))
    return p ** 2 * integral / (jnp.pi * band_planck(table, teff))


def hu_thermal_grid(P, abond, fgreen, teff, a, p, table):
    """:func:`hu_thermal` on :data:`PHASE_GRID`, from which the flux at the data is
    interpolated (:func:`periodic_interp`)."""
    return hu_thermal(PHASE_GRID, P, abond, fgreen, teff, a, p, table)
