"""The light-curve and radial-velocity model and likelihood of an osiris fit, in JAX.

:class:`JaxModel` takes the data, regressors, complete priors, limb-darkening
laws, ramps, non-linear functions and supersampling of a fit
(:class:`osiris.load`) and evaluates the same model as juliet:

* per planet (``b_p<n>`` or ``r1_p<n>`` priors, in the order of the priors):
  a transit (limb-darkening priors name the dataset), an eclipse (an ``fp``
  prior applies), or both, with juliet's Cowan & Agol or sinusoidal phase
  curve, and the physical phase curves of juliet and kelp (Lambertian,
  kelp reflection and thermal emission) and of Hu et al. (2015)
  (:mod:`.phasecurves`; switched on by their priors,
  :data:`~osiris.priors.PHASE_CURVE_MODELS`), which add up; or a planet map (pixel priors ``pix<k>_p<n>`` and ``maps``: eclipse
  mapping, :mod:`.emap`), added to the star as ``transit + F_planet`` (no
  juliet equivalent); planets add up as ``M = 1 + sum(planet - 1)``;
* dilution and flux offset: ``(M D + 1 - D) / (1 + D mflux)``;
* linear model ``+ sum theta_i x_i``;
* exponential ramp (switched on by its priors, any number of terms), always
  multiplicative, and your non-linear function, multiplicative or additive:
  ``(M + linear) * ramp * f`` or ``(M + linear) * ramp + f``;
* Gaussian likelihood with the jitter ``sigma_w`` (ppm) added to the errors.

Every prior the model needs must be given; :class:`JaxModel` lists all
missing ones in one :class:`~osiris.priors.MissingPriorError`, with
suggestions where a broad default exists (an ``fp`` prior is needed for every
eclipse; juliet would use 100 ppm). A missing ``C2``/``D2`` of a Cowan & Agol
phase curve is 0.

Parameter vectors where juliet rejects the model (``b > 1 + p``, ``cos i >=
1``, eccentricity above ``ecclim``, periods not increasing with the planet
number) get a log-likelihood of -inf (juliet: -1e101).

With GP priors on a dataset, its residuals get juliet's GP (celerite or
george kernels, in tinygp; :mod:`.gp`) instead of the white-noise
likelihood. Radial velocities: offsets, jitters, Keplerian orbits (radvel's
conventions) and the ``rv_slope`` / ``rv_quad`` trends. ``light_travel_delay``
(with ``stellar_radius``) places eclipses and phase curves at the times
delayed by the light travel across the orbit, as juliet does.

Asymmetric (catwoman) transits: ``p1_p<n>`` and ``p2_p<n>`` priors (with
juliet's instrument suffixes, ``p2`` with that of ``p1``) and ``phi_p<n>`` make the
planet two semicircles (:func:`.planet.catwoman_flux`); its eclipse and phase
curves use the circle of the same area, ``sqrt((p1^2 + p2^2) / 2)``.

juliet models that osiris does not have (global models) raise
``NotImplementedError``.

Ported from jstark ``fitting/jaxfit/model.py`` (commit 4b13bd2).
"""
import re

import numpy as np

import jax
import jax.numpy as jnp

from . import gp as _gp, orbit, planet
from . import phasecurves as _pcm
from ..distributions import PriorSet
from ..priors import (DEFAULT_NUISANCE, PHASE_CURVE_MODELS, THERMAL_MODELS, MissingPriorError,
                      phase_curve_keys, _gp_defaults, _ramp_defaults, _rv_defaults, prior_centre)
from .systematics import ramp_terms

#: width of the soft positivity wall of maps with ``positive='grid'`` (stellar-flux units)
POSITIVITY_SCALE = 1e-6

__all__ = ['JaxModel']

_LOG2PI = np.log(2. * np.pi)
# Kipping-style parameters of kelp's inhomogeneous reflection (each in [0, 1])
_KIPPING = ('wa', 'wb', 'y1', 'y2')
# parameters in [0, 1] of the alternative parametrisations (a missing one is suggested uniform [0, 1])
_UNIT = _KIPPING + ('ra', 'rb', 'tcfrac')
# bounded alternative parameters of kelp's and Hu et al.'s models: (lower, upper, what)
_BOUNDS = {**{q: (0., 1., 'the Kipping-style parameters wa, wb, y1, y2 must lie in [0, 1]; '
                          'uniform [0, 1] gives a uniform prior over the allowed region')
              for q in _KIPPING},
           **{q: (0., 1., 'the Kipping-style reflectivities ra, rb must lie in [0, 1]; uniform [0, 1] '
                          'gives a uniform prior over r0, r1 >= 0, r0 + r1 <= 1') for q in ('ra', 'rb')},
           'tcfrac': (0., 1., 'tcfrac, the position of tcond within the dayside temperatures, must lie '
                              'in [0, 1]'),
           'gkelp': (-1., 1., 'the asymmetry factor gkelp must lie in (-1, 1)')}


def _prior_support(prior):
    """``(lo, hi)``: the interval a prior dict (``distribution``, ``hyperparameters``) draws from."""
    kind = str(prior['distribution']).lower()
    h = np.atleast_1d(np.asarray(prior['hyperparameters'], float))
    if kind == 'fixed':
        return float(h[0]), float(h[0])
    if kind in ('uniform', 'loguniform', 'jeffreys'):
        return float(h[0]), float(h[1])
    if kind == 'truncatednormal':
        return float(h[2]), float(h[3])
    if kind == 'beta':
        return 0., 1.
    if kind == 'modjeffreys':
        return 0., float(h[1])
    if kind in ('exponential', 'lognormal'):
        return 0., np.inf
    return -np.inf, np.inf


# variance of padded points in GP likelihoods of batched fits (relative flux^2): they decouple
_PAD_VARIANCE = 1e20


def _extra_function(f):
    """``extra_loglikelihood`` as a function: ``f`` itself, or juliet's
    ``{'loglikelihood': f}``."""
    if f is None:
        return None
    if isinstance(f, dict):
        if 'loglikelihood' not in f:
            raise ValueError("extra_loglikelihood: give a function, or juliet's dict "
                             "{'loglikelihood': function}.")
        f = f['loglikelihood']
    if not callable(f):
        raise TypeError('extra_loglikelihood must be a function of the parameter dict.')
    return f


def _matches(key, prefix, inst):
    """juliet: parameter ``key`` of type ``prefix`` names instrument ``inst``."""
    return key[:len(prefix)] == prefix and inst in key.split('_')


def _planet_suffix(priors, prefix, inst, planet_tag):
    """juliet's ``<prefix>_iname[planet][instrument]`` ('' for a parameter shared by all)."""
    out = None
    for k in priors:
        if k[:len(prefix)] != prefix:
            continue
        vec = k.split('_')
        if vec[0] != prefix.rstrip('_') or len(vec) < 2 or vec[1] != planet_tag:
            continue
        if len(vec) > 2:
            if inst in vec:
                out = '_' + '_'.join(vec[2:])
        else:
            out = ''
    return out


def _dataset_suffix(priors, prefix, inst, skip=1):
    """juliet's ``<prefix>_iname[instrument]``: the last matching name, without its first ``skip`` parts."""
    out = None
    for k in priors:
        if k[:len(prefix)] == prefix and inst in k.split('_'):
            out = '_'.join(k.split('_')[skip:])
    return out


class JaxModel:
    """Light-curve model and log-likelihood of every dataset of a fit.

    Parameters
    ----------
    data : dict
        ``{dataset: {'t', 'y', 'e', 'X', 'G' (optional), 'ramp_x', 'N' (optional)}}``:
        times, fluxes, errors, linear regressors ``X``, GP regressor ``G``, ramp
        time and the regressor of the non-linear function.
    priors : dict
        Complete priors in juliet's dict form (:func:`osiris.priors.normalise_priors`).
    ld_laws : str
        juliet's limb-darkening string (``'quadratic'`` or
        ``'V1-quadratic,V2-squareroot'``).
    non_linear : dict or None
        ``{dataset: {'function': f, 'multiplicative': bool}}``; ``f(x,
        parameters)`` must be written with ``jax.numpy``. Exponential ramps
        come from the priors (``rampamp_<ds>``/``ramptau_<ds>``, or
        ``rampamp1_<ds>``, ``ramptau1_<ds>``, ...).
    supersample : dict or None
        ``{dataset: (n, exposure time in days)}``.
    aliases : dict or None
        Group names of parameters, given to the non-linear functions.
    pl, pu, ecclim, light_travel_delay
        juliet.fit options (radius-ratio limits of the r1/r2
        parametrisation, maximum eccentricity).
    maps : dict or None
        ``{planet tag: EclipseMap or EigenMap (or its spec dict)}``: planets with a map,
        used for every dataset that its priors (``pix<k>_<tag>[_...]``, or
        ``fmap_<tag>[_...]``) apply to.
    extra_loglikelihood : function or dict or None
        ``f(parameters) -> scalar`` (``jax.numpy``) added to the log-likelihood, or
        juliet's ``{'loglikelihood': f}``.
    filters : dict or None
        ``{dataset: (wavelength in metres, transmission)}``: the filters of datasets
        with a thermal phase curve (kelp's or Hu et al.'s).
    strict : bool
        Raise :class:`~osiris.priors.MissingPriorError` for missing priors (default).
        ``False`` records them in ``missing`` and ``problems`` instead (the model
        cannot be evaluated then).
    """

    def __init__(self, data, priors, ld_laws='quadratic', non_linear=None,
                 supersample=None, aliases=None, pl=0., pu=1., ecclim=1., light_travel_delay=False,
                 stellar_radius=None, rvs=None, ta=None, maps=None, extra_loglikelihood=None,
                 filters=None, strict=True):
        self.light_travel_delay = bool(light_travel_delay)
        if self.light_travel_delay and stellar_radius is None:
            raise ValueError('light_travel_delay needs stellar_radius (R*/Rsun), as in juliet.')
        self.stellar_radius = None if stellar_radius is None else float(stellar_radius)
        self.names = list(data)
        self.priors = dict(priors)
        from ..maps import EclipseMap
        self.maps = {k: EclipseMap.from_spec(v) for k, v in (maps or {}).items()}
        soft = {}
        for tag, em in self.maps.items():
            soft.update(em.softplus_scales(self.priors, tag))
        self.prior_set = PriorSet(self.priors, softplus=soft)
        self.aliases = dict(aliases or {})
        self.pl, self.pu, self.ecclim = float(pl), float(pu), float(ecclim)
        self.non_linear = dict(non_linear or {})
        self.supersample = dict(supersample or {})
        self.extra_loglikelihood = _extra_function(extra_loglikelihood)
        self.filters = {k: (np.asarray(w, float), np.asarray(r, float)) for k, (w, r) in (filters or {}).items()}
        self._bands = {}
        self._warned_eccentric = False
        self._check_supported()
        self.ttv = self._ttv_setup()
        self.planets = self._planet_numbering()
        laws = self._ld_laws(ld_laws)
        self._single = laws.pop('__single__', False)
        self.missing, self.problems = {}, []
        # light-curve planets are those with b_ or r1_ priors (juliet): others are ignored
        for i in sorted(set(self._planet_numbering(('p', 'p1', 'p2', 'fp', 'a'))) - set(self.planets)):
            self._need(f'b_p{i}', f'impact parameter of p{i}: light-curve priors of p{i} are only '
                       'used for planets with a b_ (or r1_) prior')
        self.config = {n: self._dataset_config(n, laws.get(n), data[n]) for n in self.names}
        self._check_catwoman()
        self.data = {n: self._dataset_arrays(n, d) for n, d in data.items()}
        self._rv_setup(rvs or {}, ta)
        if not self.missing and not self.problems:
            self._check_functions()
        if self.missing or self.problems:
            if strict:
                raise MissingPriorError(self.missing, self.problems)
        else:
            for n in self.names:
                self._map_windows(n)
        self._loglike = jax.jit(self._log_likelihood)
        self._logdens = jax.jit(self._log_density)

    @classmethod
    def from_fit(cls, fit, data=None, **options):
        """The model of a prepared dataset (:class:`osiris.load`, or any object with the
        attributes ``data``, ``priors``, ``non_linear``, ``supersample``, ``aliases``,
        ``rvs``, ``planet_maps``, ``filters`` and the method ``_ld_string``). ``options``: model options
        such as ``pl``, ``pu``, ``ecclim``; ``data`` replaces ``fit.data``."""
        nl = {n: dict(function=v['function'], multiplicative=v['multiplicative'])
              for n, v in fit.non_linear.items()}
        return cls(fit.data if data is None else data, fit.priors, ld_laws=fit._ld_string(),
                   non_linear=nl, supersample=fit.supersample, aliases=fit.aliases,
                   rvs=getattr(fit, 'rvs', None), maps=getattr(fit, 'planet_maps', None),
                   extra_loglikelihood=getattr(fit, 'extra_loglikelihood', None),
                   filters=getattr(fit, 'filters', None), **options)

    def _need(self, name, why, suggestion=None):
        """Record ``name`` as missing (with a suggested prior) unless it has a prior."""
        if name not in self.priors:
            self.missing.setdefault(name, (why, suggestion))

    def _need_orbit(self, tag, what):
        """Period, time of transit and eccentricity priors of planet ``tag`` (period and
        time of transit come from the transit times ``T_`` of planets with them)."""
        P = self.priors
        if self.ttv.get(tag, {}).get('kind') != 'T':
            self._need(f'P_{tag}', f'period of {tag} ({what})')
            self._need(f't0_{tag}', f'time of transit centre of {tag} ({what})')
        if f'ecosomega_{tag}' in P or f'esinomega_{tag}' in P:
            self._need(f'ecosomega_{tag}', f'eccentricity of {tag}')
            self._need(f'esinomega_{tag}', f'eccentricity of {tag}')
            return 'ecosomega', f'ecosomega_{tag}', f'esinomega_{tag}'
        if f'secosomega_{tag}' in P or f'sesinomega_{tag}' in P:
            self._need(f'secosomega_{tag}', f'eccentricity of {tag}')
            self._need(f'sesinomega_{tag}', f'eccentricity of {tag}')
            return 'secosomega', f'secosomega_{tag}', f'sesinomega_{tag}'
        self._need(f'ecc_{tag}', f'eccentricity of {tag} (fixed 0: circular orbit)', ('fixed', 0.))
        self._need(f'omega_{tag}', f'argument of periastron of {tag} (deg)', ('fixed', 90.))
        return 'ecc', f'ecc_{tag}', f'omega_{tag}'

    # ------------------------------------------------------------------
    # Structure (static)
    # ------------------------------------------------------------------
    def _check_supported(self):
        for k in self.priors:
            head = k.split('_')[0]
            if k.split('_')[-1] in ('lc', 'rv') and head in ('GP', 'sigma'):
                raise NotImplementedError(f'Global juliet models ({k}) are not available in osiris '
                                          '(give each instrument its own GP; hyperparameters '
                                          'can be shared by naming several instruments).')

    def _ttv_setup(self):
        """Transit-timing variations (juliet): ``dt_p<i>_<inst>_<n>`` shifts transit ``n``
        of planet ``p<i>`` in dataset ``inst`` from ``t0 + n P``; ``T_p<i>_<inst>_<n>`` is
        its time, with ``P`` and ``t0`` the least-squares line through all the ``T``'s of the
        planet. Returns ``{tag: {'kind': 'dt' or 'T', 'entries': [(inst, n, name)]}}``."""
        out = {}
        for k in self.priors:
            parts = k.split('_')
            if parts[0] not in ('dt', 'T') or len(parts) < 4 or not re.fullmatch(r'p\d+', parts[1]):
                continue
            try:
                n = int(parts[-1])
            except ValueError:
                raise ValueError(f'TTV prior {k}: the last part must be the transit number '
                                 f'({parts[0]}_{parts[1]}_<instrument>_<n>).') from None
            tag, inst = parts[1], '_'.join(parts[2:-1])
            e = out.setdefault(tag, dict(kind=parts[0], entries=[]))
            if e['kind'] != parts[0]:
                raise ValueError(f'Planet {tag} has dt_ and T_ priors: use one TTV parametrisation '
                                 'per planet (as juliet).')
            e['entries'].append((inst, n, k))
        for tag, e in out.items():
            if e['kind'] != 'T':
                continue
            given = [k for k in (f'P_{tag}', f't0_{tag}') if k in self.priors]
            if given:
                raise ValueError(f'Planet {tag} has T_ priors (transit times) and {given}: with T_ '
                                 'priors the period and time of transit are the least-squares line '
                                 'through the transit times; remove those priors (or use dt_ priors).')
            ns = np.array([n for _, n, _ in e['entries']], float)
            if np.unique(ns).size < 2:
                raise ValueError(f'Planet {tag}: T_ priors of at least two different transits are '
                                 'needed to define its period.')
        if out and self.maps:
            raise NotImplementedError('TTVs of fits with planet maps are not available in osiris.')
        if out and self.light_travel_delay:
            raise NotImplementedError('TTVs with light_travel_delay=True are not available in osiris.')
        return out

    def _derived(self, pv):
        """Parameters that follow from others: ``P_`` and ``t0_`` of planets with ``T_``
        priors (juliet's least-squares line through the transit times)."""
        out = {}
        for tag, e in self.ttv.items():
            if e['kind'] != 'T':
                continue
            ns = jnp.array([float(n) for _, n, _ in e['entries']])
            T = jnp.stack([jnp.asarray(pv[k], float) for _, _, k in e['entries']])
            # juliet's slope (<nT> - <n><T>) / (<n^2> - <n>^2), centred: the same line without
            # the cancellation of products of times near 2.46e6 d
            X, Y = ns.mean(), T.mean(axis=0)
            dn = (ns - X).reshape((-1,) + (1,) * (T.ndim - 1))
            P = jnp.sum(dn * (T - Y), axis=0) / jnp.sum((ns - X) ** 2)
            out[f'P_{tag}'], out[f't0_{tag}'] = P, Y - P * X
        return out

    def derived_samples(self, post):
        """Derived parameters of posterior samples (``{name: array}``, with fixed values
        from the priors), as juliet adds them to its posteriors: the transit times
        ``T_p<i>_<inst>_<n> = t0 + n P + dt`` of ``dt_`` priors, and ``P_`` and ``t0_`` of
        ``T_`` priors."""
        def get(k):
            if k in post:
                return np.asarray(post[k], float)
            return np.asarray(prior_centre(self.priors[k]), float)

        out = {}
        for tag, e in self.ttv.items():
            if e['kind'] == 'dt':
                P, t0 = get(f'P_{tag}'), get(f't0_{tag}')
                for inst, n, k in e['entries']:
                    out[f'T_{tag}_{inst}_{n}'] = t0 + n * P + get(k)
            else:
                d = self._derived({k: get(k) for _, _, k in e['entries']})
                out.update({k: np.asarray(v) for k, v in d.items()})
        return out

    def _ttv_shift(self, pv, inst, tag, t):
        """Time shifts of the points of dataset ``inst`` for planet ``tag`` (zeros
        without TTVs): juliet moves the points within ``P/4`` of each transit by its ``dt``
        (in the order of the priors; the last applies where windows overlap)."""
        e = self.ttv.get(tag)
        shift = jnp.zeros_like(t)
        if e is None:
            return shift
        P, t0 = pv[f'P_{tag}'], pv[f't0_{tag}']
        for i, n, k in e['entries']:
            if i != inst:
                continue
            if e['kind'] == 'dt':
                dt = pv[k]
                tc = t0 + n * P + dt
            else:
                tc = pv[k]
                dt = tc - (t0 + n * P)
            shift = jnp.where(jnp.abs(t - tc) < P / 4., dt, shift)
        return shift

    def _planet_numbering(self, heads=('r1', 'b')):
        """Planets as juliet numbers them: the numbers of the ``b_p<n>`` / ``r1_p<n>`` priors
        (``K_p<n>`` for RVs), sorted."""
        out = []
        for k in self.priors:
            vec = k.split('_')
            if vec[0] in heads and len(vec) > 1 and re.fullmatch(r'p\d+', vec[1]):
                out.append(int(vec[1][1:]))
        return sorted(out)

    def _ld_laws(self, ld_laws):
        items = [s.strip() for s in str(ld_laws).split(',') if s.strip()]
        if len(items) == 1 and '-' not in items[0]:
            return {n: items[0].lower() for n in self.names} | {'__single__': True}
        out = {}
        for s in items:
            inst, law = s.split('-', 1)
            out[inst.split()[0]] = law.split()[0].lower()
        return out

    def _limb_darkening(self, inst, law_given, single):
        """(law, parametrisation, parameter names) of one dataset, as juliet decides them."""
        c1, c2, par, suffix = False, False, 'kipping2013', None
        for k in self.priors:
            head = k[:2]
            if head in ('q1', 'u1', 'c1') and inst in k.split('_')[1:]:
                c1 = True
                par = {'u1': 'normal', 'c1': 'normal-nonlinear'}.get(head, par)
            if head in ('q2', 'u2') and inst in k.split('_')[1:]:
                c2 = True
        if not c1:
            if c2:
                raise ValueError(f'Dataset {inst}: q2/u2 prior without q1/u1.')
            return None, None, []
        suffix = _dataset_suffix(self.priors, 'q1', inst) or _dataset_suffix(self.priors, 'u1', inst) \
            or _dataset_suffix(self.priors, 'c1', inst)
        if par == 'normal-nonlinear':
            law, par = 'nonlinear', 'normal'
        elif c2:
            law = law_given
        else:
            law = 'linear' if single else law_given
        law = {'power-2': 'power2'}.get(law, law)
        if law not in planet.LD_LAWS:
            raise ValueError(f'Dataset {inst}: unknown limb-darkening law {law!r}.')
        if law == 'nonlinear':
            names = [f'c{i}_{suffix}' for i in range(1, 5)]
        elif law == 'linear':
            names = [('q1_' if par == 'kipping2013' else 'u1_') + suffix]
        else:
            q = ('q1', 'q2') if par == 'kipping2013' else ('u1', 'u2')
            names = [f'{q[0]}_{suffix}', f'{q[1]}_{suffix}']
        if par == 'kipping2013' and law not in ('quadratic', 'squareroot', 'logarithmic', 'linear'):
            raise ValueError(f'Dataset {inst}: juliet has no q1/q2 form of the {law} law; give u1/u2 priors.')
        return law, par, names

    def _dataset_config(self, inst, law_given, d):
        P = self.priors
        law_given = law_given or 'quadratic'
        transit = any(k[:2] in ('q1', 'u1', 'c1') and inst in k.split('_') for k in P)

        def applies(head):
            return any(k.split('_')[0] == head and (inst in k.split('_') or len(k.split('_')) == 2)
                       for k in P)

        physical = [kind for kind in PHASE_CURVE_MODELS if any(applies(k) for k in phase_curve_keys(kind))]
        eclipse = applies('fp') or bool(physical)
        sine, ca = applies('phaseoffset'), applies('C1')
        has_map = {tag for tag, em in self.maps.items() if _planet_suffix(P, em.first_param, inst, tag) is not None}
        if has_map and (eclipse or sine or ca):
            raise ValueError(f'Dataset {inst}: a planet map (map priors) and fp / phase-curve priors; '
                             'the map is the eclipse and phase-curve model, give one or the other.')
        cfg = dict(transit=transit and not eclipse, eclipse=eclipse and not transit,
                   traneclipse=transit and eclipse, sine=sine, ca=ca, map=bool(has_map), pc=physical,
                   band=None)
        if physical and not transit:
            self.problems.append(
                f'Dataset {inst}: {[PHASE_CURVE_MODELS[k][2] for k in physical]} but no limb-darkening '
                f'prior names {inst}: phase curves are computed only with a transit model (as in juliet); '
                f'add q1/q2 for {inst} (fixed values are fine if the transit is not covered).')
        if any(k in THERMAL_MODELS for k in physical):
            if inst in self.filters:
                cfg['band'] = self._band(inst)
            else:
                self.problems.append(
                    f'Dataset {inst}: the {[PHASE_CURVE_MODELS[k][2] for k in physical if k in THERMAL_MODELS]} '
                    f'needs the transmission of its filter: load(..., filters={{"{inst}": '
                    '(wavelength_in_metres, transmission)}).')
            self._need('teff', 'stellar effective temperature (K), for the thermal phase curve')
        law, par, ld_names = self._limb_darkening(inst, law_given, self._single)
        cfg.update(law=law, ldpar=par, ld=ld_names)
        for k in ld_names:
            self._need(k, f'limb darkening of {inst}',
                       ('uniform', [0., 1.]) if k[:1] == 'q' else None)
        planets = []
        if transit or eclipse or has_map:
            for i in self.planets:
                tag = f'p{i}'
                pp = dict(n=i, tag=tag, P=f'P_{tag}', t0=f't0_{tag}')
                pp['ttv'] = any(e[0] == inst for e in self.ttv.get(tag, {}).get('entries', ()))
                pp['ecc'] = self._need_orbit(tag, f'light curve of {inst}')
                pp['efficient'] = f'r1_{tag}' in P
                s1, s2 = _planet_suffix(P, 'p1_', inst, tag), _planet_suffix(P, 'p2_', inst, tag)
                pp['catwoman'] = (s1 is not None or s2 is not None) and not pp['efficient']
                if pp['efficient']:
                    pp['r1'], pp['r2'] = f'r1_{tag}', f'r2_{tag}'
                    self._need(pp['r2'], f'r1/r2 parametrisation of {tag}', ('uniform', [0., 1.]))
                    if s1 is not None or s2 is not None:
                        self.problems.append(
                            f'Planet {tag}: catwoman radii (p1_{tag}, p2_{tag}) with the r1/r2 '
                            f'parametrisation are not available (nor in juliet); give b_{tag} instead '
                            f'of r1_{tag}/r2_{tag}.')
                elif pp['catwoman']:
                    # juliet looks p2 up with the suffix of p1
                    sfx = s1 if s1 is not None else s2
                    pp['p1'], pp['p2'] = f'p1_{tag}{sfx}', f'p2_{tag}{sfx}'
                    pp['b'], pp['phi'] = f'b_{tag}', f'phi_{tag}'
                    for k, which in ((pp['p1'], 'first'), (pp['p2'], 'second')):
                        self._need(k, f'radius of the {which} semicircle of {tag} in {inst} '
                                   f'(catwoman; p2 has the instrument suffix of p1, as in juliet)')
                    self._need(pp['b'], f'impact parameter of {tag}')
                    self._need(pp['phi'], f'angle of the limbs of {tag} (catwoman, deg; 90: '
                               'p1 = trailing (evening), p2 = leading (morning) limb)', ('fixed', 90.))
                    sp = _planet_suffix(P, 'p_', inst, tag)
                    if sp is not None:
                        self.problems.append(
                            f'Dataset {inst}: p_{tag}{sp} and catwoman radii {pp["p1"]}/{pp["p2"]} '
                            f'for {tag}: give one or the other.')
                    if has_map and tag in has_map:
                        self.problems.append(f'Dataset {inst}: a planet map and catwoman radii for '
                                             f'{tag} are not available together.')
                else:
                    sp = _planet_suffix(P, 'p_', inst, tag)
                    pp['p'], pp['b'] = f'p_{tag}{sp or ""}', f'b_{tag}'
                    if sp is None:
                        self._need(f'p_{tag}_{inst}', f'radius ratio of {tag} in {inst} '
                                   f'(or one p_{tag} for every dataset)')
                    self._need(pp['b'], f'impact parameter of {tag}')
                pp['a'] = 'rho' if 'rho' in P else f'a_{tag}'
                self._need(pp['a'], f'scaled semi-major axis of {tag} (or one stellar density rho)')
                if cfg['eclipse'] or cfg['traneclipse']:
                    comps = self._phase_curve_config(inst, tag, cfg, pp)
                    kinds = [c['kind'] for c in comps]
                    if 'hu' in kinds and len(kinds) > 1:
                        # Hu et al.'s model already has reflection (with clouds when tcond is
                        # given) and thermal emission: another physical model counts one twice
                        hu = next(v for q, v in comps[kinds.index('hu')]['names'].items()
                                  if q in phase_curve_keys('hu'))
                        others = {PHASE_CURVE_MODELS[k][2]: next(v for q, v in comps[kinds.index(k)]['names'].items()
                                                                 if q in phase_curve_keys(k))
                                  for k in kinds if k != 'hu'}
                        self.problems.append(
                            f'Dataset {inst}: {hu} (Hu et al. (2015) phase curve) with '
                            + ', '.join(f'{v} ({k})' for k, v in others.items())
                            + f' for {tag}: Hu et al.\'s model already includes the reflected light '
                            '(a band of clouds with tcond and kappa) and the thermal emission, so they '
                            'would be counted twice. Use one of them.')
                    sf = _planet_suffix(P, 'fp', inst, tag)
                    if not comps or cfg['sine'] or cfg['ca']:
                        pp['fp'] = f'fp_{tag}{sf}' if sf is not None else f'fp_{tag}'
                        if sf is None:
                            self._need(pp['fp'], f'eclipse depth of {tag} in {inst} (or fp_{tag}_{inst})')
                    elif sf is not None:
                        self.problems.append(
                            f'Dataset {inst}: fp_{tag}{sf} is not used: the eclipse depth of the '
                            f'{[PHASE_CURVE_MODELS[c["kind"]][2] for c in comps]} follows from its parameters '
                            '(remove the fp prior, or add a sinusoidal or Cowan & Agol term, which use it).')
                    pp['t_secondary'] = f't_secondary_{tag}'
                    if not self.light_travel_delay:
                        sug = None
                        if pp['t0'] in P and pp['P'] in P:
                            sug = ('normal', [prior_centre(P[pp['t0']]) + 0.5 * prior_centre(P[pp['P']]),
                                              0.01])
                        self._need(pp['t_secondary'], f'time of eclipse of {tag} (or fit with '
                                   'light_travel_delay=True and stellar_radius: the eclipse time '
                                   'then follows from the orbit)', sug)
                    if cfg['ca']:
                        names = [f'{c}_{tag}{sf or ""}' for c in ('C1', 'D1', 'C2', 'D2')]
                        for k in names[:2]:
                            self._need(k, f'Cowan & Agol phase curve of {tag} in {inst}')
                        pp['ca'] = names[:2] + [k if k in P else None for k in names[2:]]
                    if cfg['sine']:
                        so = _planet_suffix(P, 'phaseoffset', inst, tag)
                        pp['phaseoffset'] = f'phaseoffset_{tag}{so or ""}'
                        self._need(pp['phaseoffset'], f'sinusoidal phase curve of {tag} in {inst}')
                    pp['pc'] = comps
                if tag in has_map:
                    em = self.maps[tag]
                    sf = _planet_suffix(P, em.first_param, inst, tag)
                    names = em.param_names(tag, sf)
                    for k in names:
                        self._need(k, f'map of {tag}')
                    pp['map'] = dict(names=names, M=jnp.asarray(em.matrix), lmax=em.lmax, order=em.order,
                                     margin=em.margin, uniform=em.uniform_eclipse,
                                     Bpos=jnp.asarray(em.positivity_grid()) if em.positive == 'grid' else None)
                planets.append(pp)
        cfg['planets'] = planets
        nuis = DEFAULT_NUISANCE
        cfg['mdilution'] = 'mdilution_' + (_dataset_suffix(P, 'mdilution', inst) or inst)
        cfg['mflux'] = 'mflux_' + (_dataset_suffix(P, 'mflux', inst) or inst)
        cfg['sigma_w'] = 'sigma_w_' + (_dataset_suffix(P, 'sigma_w', inst, skip=2) or inst)
        self._need(cfg['mdilution'], f'dilution of {inst} (fixed 1: no dilution)', nuis['mdilution'])
        self._need(cfg['mflux'], f'flux offset of {inst}', nuis['mflux'])
        self._need(cfg['sigma_w'], f'jitter of {inst}, ppm', nuis['sigma_w'])
        cfg['theta'] = self._theta_config(inst, d.get('X'))
        terms, problems = ramp_terms(P, inst)
        self.problems += problems
        cfg['ramp'] = [k for term in terms for k in term]
        if terms:
            amp, tau = _ramp_defaults(np.asarray(d['t'], float) - np.min(d['t']))
            for a, t in terms:
                self._need(a, f'exponential ramp of {inst}', amp)
                self._need(t, f'exponential ramp of {inst} (days)', tau)
        cfg['non_linear'] = self.non_linear.get(inst)
        # without your function, the neutral non-linear term is a factor 1
        cfg['multiplicative'] = True if cfg['non_linear'] is None else bool(cfg['non_linear']['multiplicative'])
        cfg['supersample'] = self.supersample.get(inst)
        self._gp_config(inst, cfg, d)
        return cfg

    def _check_catwoman(self):
        """``phi_p<n>`` priors: used by a catwoman planet, and within catwoman's range
        [-90, 90] deg (``(p1, p2, phi)`` and ``(p2, p1, phi -+ 180)`` are the same planet)."""
        used = {pp['tag'] for cfg in self.config.values() for pp in cfg['planets'] if pp.get('catwoman')}
        for k, pr in self.priors.items():
            parts = k.split('_')
            if parts[0] != 'phi' or len(parts) != 2 or not re.fullmatch(r'p\d+', parts[1]):
                continue
            if parts[1] not in used:
                self.problems.append(f'{k} is not used: it is the angle of the limbs of a catwoman '
                                     f'planet (p1_{parts[1]} and p2_{parts[1]} priors).')
                continue
            kind = str(pr['distribution']).lower()
            h = np.atleast_1d(np.asarray(pr['hyperparameters'], float))
            if (kind == 'fixed' and abs(h[0]) > 90.) or (kind == 'uniform' and (h[0] < -90. or h[1] > 90.)):
                self.problems.append(f'{k}: catwoman\'s angle must lie in [-90, 90] deg (got {kind} '
                                     f'{list(h)}); beyond it the two semicircles swap (p1, p2, phi) '
                                     '-> (p2, p1, phi -+ 180).')

    def _band(self, inst):
        """Band-integrated Planck table of the filter of ``inst`` (built once)."""
        if inst not in self._bands:
            w, r = self.filters[inst]
            self._bands[inst] = _pcm.band_planck_table(w, r)
        return self._bands[inst]

    def _phase_curve_config(self, inst, tag, cfg, pp):
        """The physical phase curves of planet ``tag`` in dataset ``inst``: a list of
        ``{'kind', 'names'}`` (``names``: parameter -> prior name, all with the suffix of
        the model's first parameter, as juliet looks them up)."""
        P = self.priors
        out = []
        if not cfg['traneclipse']:
            return out
        for kind in cfg['pc']:
            _, params, what = PHASE_CURVE_MODELS[kind]
            sf = next((s for s in (_planet_suffix(P, k, inst, tag) for k in phase_curve_keys(kind))
                       if s is not None), None)
            if sf is None:
                continue
            params = list(params)
            if kind == 'kelp_inhomogeneous':
                params = self._kelp_inhomogeneous_params(tag, sf)
            if kind == 'hu':
                params = self._hu_params(tag, sf)
            names = {q: f'{q}_{tag}{sf}' for q in params}
            for q, k in names.items():
                self._need(k, f'{what} of {tag} in {inst}',
                           ('uniform', [0., 1.]) if q in _UNIT else None)
            if kind in THERMAL_MODELS:
                names['teff'] = 'teff'
            out.append(dict(kind=kind, names=names))
            if kind != 'lambert' and not self._warned_eccentric and self._eccentric(pp['ecc']):
                import warnings
                warnings.warn(f'{what} of {tag}: kelp\'s and Hu et al.\'s phase curves assume a circular '
                              'orbit seen edge-on (as in juliet); with an eccentric orbit their phase '
                              'angle is the circular one, from the times of transit and eclipse.')
                self._warned_eccentric = True
        return out

    def _kelp_inhomogeneous_params(self, tag, sf):
        """Parameters of kelp's inhomogeneous reflection of planet ``tag`` (suffix ``sf``):
        the geometric albedo or the asymmetry factor (``gkelp`` or ``agkelp``), the albedos
        (``wa``, ``wb`` or ``w0``, ``wp``) and the band (``y1``, ``y2``, ``x1prime``,
        ``x2prime`` or ``x1``, ``x2``), the first set with a prior in each group. Priors of two
        sets of one group, and priors of ``wa``, ``wb``, ``y1``, ``y2`` beyond [0, 1] or of
        ``gkelp`` beyond (-1, 1), are problems."""
        P = self.priors
        params = []
        for group in ((('gkelp',), ('agkelp',)), (('wa', 'wb'), ('w0', 'wp')),
                      (('y1', 'y2'), ('x1prime', 'x2prime'), ('x1', 'x2'))):
            given = [s for s in group if any(f'{q}_{tag}{sf}' in P for q in s)]
            if len(given) > 1:
                msg = (f'kelp inhomogeneous reflection of {tag}: priors on ' +
                       ' and '.join('/'.join(f'{q}_{tag}{sf}' for q in s) for s in given) +
                       ': give one parametrisation.')
                if msg not in self.problems:
                    self.problems.append(msg)
            params += list(given[0] if given else group[-1])
        self._check_bounds(params, tag, sf)
        return params

    def _hu_params(self, tag, sf):
        """Parameters of Hu et al.'s model of planet ``tag`` (suffix ``sf``): ``abond``,
        ``epsilon``, ``fgreen``, with clouds also ``kappa`` and ``tcond`` or ``tcfrac``; or
        ``ra``, ``rb``, ``tcfrac`` instead of ``abond``, ``kappa`` (the reflectivities, from
        which A_B follows). Two of ``tcond``/``tcfrac``, ``ra``/``rb`` with ``abond``/``kappa``,
        ``ra``/``rb`` with ``tcond``, and ``ra``, ``rb``, ``tcfrac`` beyond [0, 1], are problems."""
        P = self.priors

        def has(*qs):
            return [q for q in qs if f'{q}_{tag}{sf}' in P]

        def nm(qs):
            return '/'.join(f'{q}_{tag}{sf}' for q in qs)
        problems = []
        if len(has('tcond', 'tcfrac')) == 2:
            problems.append(f'Hu et al.\'s clouds of {tag}: priors on {nm(["tcond"])} and {nm(["tcfrac"])}: '
                            'give one.')
        if has('ra', 'rb'):
            if has('abond', 'kappa'):
                problems.append(f'Hu et al.\'s model of {tag}: priors on {nm(has("ra", "rb"))} and '
                                f'{nm(has("abond", "kappa"))}: give one parametrisation (with ra, rb the '
                                'Bond albedo and kappa follow from the reflectivities).')
            if has('tcond'):
                problems.append(f'Hu et al.\'s model of {tag}: {nm(has("ra", "rb"))} need tcfrac_{tag}{sf} '
                                f'instead of {nm(["tcond"])}: with tcond the cloud band depends on the Bond '
                                'albedo, which follows from the band, and has several solutions.')
            params = ['ra', 'rb', 'epsilon', 'fgreen', 'tcfrac']
        else:
            params = ['abond', 'epsilon', 'fgreen']
            if has('tcond', 'tcfrac', 'kappa'):
                params += ['tcfrac' if has('tcfrac') else 'tcond', 'kappa']
        for msg in problems:
            if msg not in self.problems:
                self.problems.append(msg)
        self._check_bounds(params, tag, sf)
        return params

    def _check_bounds(self, params, tag, sf):
        """Problems for priors of the bounded parameters (:data:`_BOUNDS`) beyond their range."""
        P = self.priors
        for q in params:
            k = f'{q}_{tag}{sf}'
            if q in _BOUNDS and k in P:
                a, b, what = _BOUNDS[q]
                lo, hi = _prior_support(P[k])
                bad = not (lo >= a and hi <= b)
                if q == 'gkelp':                       # |g| = 1 is excluded (a fixed value there)
                    bad = bad or (lo == hi and abs(lo) >= 1.)
                msg = f'{k}: {what} (prior support [{lo}, {hi}]).'
                if bad and msg not in self.problems:
                    self.problems.append(msg)

    def _eccentric(self, ecc):
        """False if the eccentricity priors fix a circular orbit."""
        kind, n1, n2 = ecc
        names = [n1] if kind == 'ecc' else [n1, n2]
        for k in names:
            p = self.priors.get(k)
            if p is None or str(p['distribution']).lower() != 'fixed' or float(
                    np.atleast_1d(p['hyperparameters'])[0]) != 0.:
                return True
        return False

    def _theta_config(self, inst, X):
        """Names of the linear-model coefficients of an instrument: one ``theta<i>`` per
        column of its regressors ``X`` (juliet's names, shared ones included)."""
        ncol = 0 if X is None else (1 if np.ndim(X) == 1 else int(np.shape(X)[1]))
        thetas = {}
        for k in self.priors:
            vec = k.split('_')
            if k[:5] == 'theta' and inst in vec and vec[0][5:].isdigit():
                thetas[int(vec[0][5:])] = k
        extra = sorted(i for i in thetas if i >= ncol)
        if extra:
            self.problems.append(f'{inst}: priors {[thetas[i] for i in extra]} but {ncol} linear '
                                 'regressor(s) (theta0 ... are their coefficients).')
        for i in range(ncol):
            if i not in thetas:
                self._need(f'theta{i}_{inst}', f'linear regressor {i} of {inst}',
                           DEFAULT_NUISANCE['theta'])
        return [thetas.get(i, f'theta{i}_{inst}') for i in range(ncol)]

    def _gp_config(self, inst, cfg, d, kind='lc', amp=None):
        """GP kernel of an instrument (``kind``: ``'lc'`` or ``'rv'``); missing GP priors
        are recorded. ``amp``: suggested prior of a GP amplitude."""
        cfg['gp'], cfg['gp_params'] = None, {}
        # juliet's sigma_factor: the george amplitudes of light curves are in ppm
        cfg['gp_scale'] = 1e-6 if kind == 'lc' else 1.
        G = d.get('G')
        found = {}
        for k in self.priors:
            vec = k.split('_')
            if vec[0] == 'GP' and len(vec) > 2 and inst in vec[2:]:
                found.setdefault(vec[1], k)
        what = 'Dataset' if kind == 'lc' else 'RV instrument'
        if G is None:
            if found:
                raise ValueError(f'{what} {inst}: GP priors {sorted(found.values())} but no GP '
                                 f'regressor (GP_regressors_{kind}).')
            return
        G = np.asarray(G, float)
        nx = G.shape[1] if G.ndim == 2 else 1
        if not found:
            if nx == 1:
                for v, pr in _gp_defaults('matern', G, amp).items():
                    self._need(f'GP_{v}_{inst}', f'GP of {inst} (a Matern-3/2 kernel as an example; '
                               'the names of the GP priors choose the kernel)', pr)
            else:
                self._need(f'GP_sigma_{inst}', f'GP of {inst} (the names of the GP priors choose '
                           'the kernel)')
            return
        variables = _gp._variables(nx)
        kern = next((k for k, var in variables.items() if set(var) == set(found)), None)
        if kern is None:
            fits = sorted((len(set(var) - set(found)), k) for k, var in variables.items()
                          if set(var) >= set(found))
            if fits and (len(fits) == 1 or fits[0][0] < fits[1][0]):
                kern = fits[0][1]
                for v in variables[kern]:
                    if v not in found:
                        self._need(f'GP_{v}_{inst}', f'GP kernel {kern} of {inst}')
                return
            self.problems.append(f'{inst}: GP priors {sorted(found.values())} match none of the '
                                 f'kernels ({ {k: list(v) for k, v in variables.items()} }).')
            return
        cfg['gp'], cfg['gp_params'] = kern, {v: found[v] for v in variables[kern]}

    def _dataset_arrays(self, inst, d):
        out = {k: jnp.asarray(d[k], float) for k in ('t', 'y', 'e')}
        cfg = self.config[inst]
        if cfg['gp'] is not None and d.get('G') is not None:
            G = np.asarray(d['G'], float)
            _gp.check_sorted(cfg['gp'], G, inst)
            out['G'] = jnp.asarray(G)
        X = d.get('X')
        X = np.zeros((len(d['t']), 0)) if X is None else np.asarray(X, float)
        out['X'] = jnp.asarray(X[:, None] if X.ndim == 1 else X)
        out['ramp_x'] = jnp.asarray(d.get('ramp_x', np.asarray(d['t']) - np.min(d['t'])), float)
        if 'N' in d and d['N'] is not None:
            out['N'] = jnp.asarray(d['N'], float)
        ss = cfg['supersample']
        if ss:
            n, exp = ss
            off = np.linspace(-exp / 2., exp / 2., int(n))
            out['t_super'] = jnp.asarray(np.asarray(d['t'], float)[:, None] + off[None, :])
        return out

    def inputs(self, inst, t, X=None, G=None, N=None, err=None):
        """Arrays of a light-curve dataset or RV instrument ``inst`` at times ``t``, in the
        form :attr:`data` (:attr:`rv_data`) holds them for the data, so that
        :meth:`components` (:meth:`rv_components`) give the model there: linear
        regressors ``X`` (``(n,)`` or ``(n, k)``, as the model uses them, i.e. already
        standardised), GP inputs ``G`` (sorted for the celerite kernels; may be left out:
        the deterministic model does not use them), the regressor
        ``N`` of a non-linear function (default ``t``) and errors ``err`` (default 0).
        Fluxes and RVs are placeholders (1 and 0). The ramp counts from the first time
        of the dataset, as at the data; supersampling and eclipse-map windows as at the
        data."""
        t = np.asarray(t, float).ravel()
        e = np.zeros_like(t) if err is None else np.asarray(err, float).ravel()
        X = np.zeros((t.size, 0)) if X is None else np.asarray(X, float)
        X = X[:, None] if X.ndim == 1 else X
        if inst in self.rv_inst_config:
            cfg = self.rv_inst_config[inst]
            d = dict(t=jnp.asarray(t), rv=jnp.zeros(t.size), err=jnp.asarray(e), X=jnp.asarray(X))
            if cfg['non_linear'] is not None:
                d['N'] = jnp.asarray(np.asarray(t if N is None else N, float))
            if cfg['gp'] is not None and G is not None:
                G = np.asarray(G, float)
                _gp.check_sorted(cfg['gp'], G, inst)
                d['G'] = jnp.asarray(G)
            return d
        cfg = self.config[inst]
        t_first = float(np.min(np.asarray(self.data[inst]['t'] - self.data[inst]['ramp_x'])))
        d = dict(t=t, y=np.ones_like(t), e=e, X=X, ramp_x=t - t_first)
        if cfg['gp'] is not None and G is not None:
            d['G'] = G
        if cfg['non_linear'] is not None:
            d['N'] = t if N is None else N
        out = self._dataset_arrays(inst, d)
        for pp in cfg['planets']:
            if 'map' in pp:
                out['win_' + pp['tag']] = jnp.asarray(self._map_window(pp, out.get('t_super', out['t'])))
        return out

    def _map_windows(self, inst):
        """Eclipse windows of the planet maps of a dataset (needs every prior)."""
        out = self.data[inst]
        for pp in self.config[inst]['planets']:
            if 'map' in pp:
                out['win_' + pp['tag']] = jnp.asarray(self._map_window(pp, out.get('t_super', out['t'])))

    def _check_functions(self):
        """Call every non-linear function once at the prior centres: parameters without
        priors are recorded, wrong output shapes raise."""
        if not self.non_linear and self.extra_loglikelihood is None:
            return
        pv = {k: prior_centre(p) for k, p in self.priors.items()}
        pv.update({a: pv[k] for a, k in self.aliases.items() if k in pv})
        pv.update(self._derived({k: jnp.asarray(v) for k, v in pv.items()}))
        if self.extra_loglikelihood is not None:
            try:
                r = np.asarray(self.extra_loglikelihood(pv))
            except KeyError as exc:
                self._need(str(exc.args[0]), 'used by extra_loglikelihood')
            except Exception:                  # e.g. NumPy-only code: reported when traced
                pass
            else:
                if r.shape != ():
                    raise ValueError(f'extra_loglikelihood returned shape {r.shape}; it must return '
                                     'a scalar.')
        for n, nl in self.non_linear.items():
            d = self.data.get(n) or self.rv_data.get(n)
            if d is None:
                continue
            x = np.asarray(d['N'])
            try:
                r = np.asarray(nl['function'](x, pv))
            except KeyError as exc:
                self._need(str(exc.args[0]), f'used by the non-linear function of {n}')
                continue
            except Exception:                  # e.g. NumPy-only code: reported when traced
                continue
            npts = int(d['t'].size)
            if r.shape not in ((), (npts,)):
                raise ValueError(f'The non-linear function of {n} returned shape {r.shape} for '
                                 f'{npts} points.')

    def _prior_width(self, name):
        p = self.priors.get(name)
        if p is None:
            return 0.
        h = np.atleast_1d(np.asarray(p['hyperparameters'], float))
        kind = str(p['distribution']).lower()
        if kind in ('normal', 'truncatednormal'):
            return float(h[1])
        if kind in ('uniform', 'loguniform', 'jeffreys'):
            return 0.5 * float(h[1] - h[0])
        return 0.

    def _map_window(self, pp, t):
        """Indices (into ``t.ravel()``) of the points where the star can occult the map of
        planet ``pp``: within the map's margin (plus three prior widths of ``t0`` and of
        ``P`` times the number of orbits) of an eclipse at the prior centre."""
        from . import emap as _em
        ps = self.prior_set
        pv = {k: jnp.asarray(v) for k, v in ps.as_dict(ps.centre()).items()}
        P, t0, a, b, p, ecc, w = (float(v) for v in self._geometry(pv, pp))
        wr = np.radians(w)
        cosi = float(np.clip((b / a) * (1. + ecc * np.sin(wr)) / (1. - ecc ** 2), -1., 1.))
        tt = np.asarray(t, float)
        norb = float(np.max(np.abs(tt - t0)) / P) + 1.
        margin = pp['map']['margin'] / 1440. + 3. * (self._prior_width(pp['t0'])
                                                     + norb * self._prior_width(pp['P']))
        if self.light_travel_delay:
            margin += 2. * a * self.stellar_radius * orbit.R_SUN / orbit.C_LIGHT / 86400.
        mask = _em.window_mask(tt, t0, P, a, cosi, ecc, wr, p, margin)
        return np.flatnonzero(mask)

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    def _geometry(self, pv, pp):
        P, t0 = pv[pp['P']], pv[pp['t0']]
        if pp['efficient']:
            b, p = orbit.reverse_bp(pv[pp['r1']], pv[pp['r2']], self.pl, self.pu)
        elif pp.get('catwoman'):
            # the circle of the same area (eclipses, phase curves)
            b, p = pv[pp['b']], jnp.sqrt(0.5 * (pv[pp['p1']] ** 2 + pv[pp['p2']] ** 2))
        else:
            b, p = pv[pp['b']], pv[pp['p']]
        a = orbit.a_from_rho(pv['rho'], P) if pp['a'] == 'rho' else pv[pp['a']]
        kind, n1, n2 = pp['ecc']
        if kind == 'ecc':
            ecc, w = pv[n1], pv[n2]
        else:
            c, s = pv[n1], pv[n2]
            e = jnp.sqrt(c ** 2 + s ** 2)
            ecc = e if kind == 'ecosomega' else e ** 2
            w = jnp.degrees(jnp.arctan2(s, c))
        return P, t0, a, b, p, ecc, w

    def geometry(self, pv, inst, n):
        """Orbit of planet number ``n`` in the model of dataset ``inst``: ``P``, ``t0``,
        ``p``, ``a``, ``b``, ``inc`` (deg), ``ecc``, ``w`` (deg), ``t_secondary`` (fitted,
        or from ``t0`` and the orbit as batman computes it); for a catwoman planet also
        ``p1``, ``p2``, ``phi`` (deg), with ``p`` the radius of the same area."""
        pp = next((q for q in self.config[inst]['planets'] if q['n'] == n), None)
        if pp is None:
            raise KeyError(f'Dataset {inst} has no model of planet p{n}.')
        P, t0, a, b, p, ecc, w = self._geometry(pv, pp)
        wr = jnp.radians(w)
        cosi = jnp.clip((b / a) * (1. + ecc * jnp.sin(wr)) / (1. - ecc ** 2), -1., 1.)
        if 't_secondary' in pp and not self.light_travel_delay and pp['t_secondary'] in pv:
            tsec = pv[pp['t_secondary']]
        else:
            tsec = orbit.t_secondary_from_t0(t0, P, ecc, wr)
        out = dict(P=P, t0=t0, p=p, a=a, b=b, inc=jnp.degrees(jnp.arccos(cosi)), ecc=ecc, w=w,
                   t_secondary=tsec)
        if pp.get('catwoman'):
            out.update(p1=pv[pp['p1']], p2=pv[pp['p2']], phi=pv[pp['phi']])
        return out

    def _planet(self, pv, inst, t, tt, win=None, parts=False):
        """``(M, valid)``: the sum of the planet models of a dataset before dilution
        (``1 + sum_i (planet_i - 1)``; 1 without planets) at times ``t`` (``tt``: the
        supersampled times, ``(n, nsuper)``, or ``t``), and False where juliet rejects
        the parameters. ``parts=True``: also the list of the models of each planet
        (juliet's ``p1``, ``p2``, ... components)."""
        cfg = self.config[inst]
        M = jnp.ones_like(t)
        lcs = []
        valid = jnp.asarray(True)
        t_in, tt_in = t, tt
        if cfg['planets']:
            u = None
            if cfg['law'] is not None and (cfg['transit'] or cfg['traneclipse'] or cfg['map']):
                u = planet.ld_coefficients(cfg['law'], [pv[k] for k in cfg['ld']], cfg['ldpar'])
            last_P = None
            for pp in cfg['planets']:
                P, t0, a, b, p, ecc, w = self._geometry(pv, pp)
                if last_P is not None:
                    valid = valid & (P > last_P)
                last_P = P
                t, tt = t_in, tt_in
                if pp['ttv']:
                    shift = self._ttv_shift(pv, inst, pp['tag'], t_in)
                    t = t_in - shift
                    tt = t if tt_in.ndim == 1 else tt_in - shift[:, None]
                wr = jnp.radians(w)
                cosi = (b / a) * (1. + ecc * jnp.sin(wr)) / (1. - ecc ** 2)
                pmin = p
                if pp.get('catwoman'):
                    p1, p2, phi = pv[pp['p1']], pv[pp['p2']], pv[pp['phi']]
                    pmin = jnp.minimum(p1, p2)             # juliet's p for catwoman
                    valid = valid & (pmin >= 0.) & (jnp.abs(phi) <= 90.)
                valid = valid & (ecc <= self.ecclim) & ~((b > 1. + pmin) | (cosi >= 1.))
                cosi = jnp.clip(cosi, -1., 1.)

                def mean_ss(x):
                    return x.mean(axis=-1) if x.ndim == 2 else x

                if (cfg['transit'] or cfg['traneclipse']) and pp.get('catwoman'):
                    X, Y, front, psi = orbit.catwoman_position(tt, t0, P, a, cosi, ecc, wr)
                    tr = mean_ss(planet.catwoman_flux(cfg['law'], u, X, Y, p1, p2,
                                                      jnp.radians(phi) + psi, front))
                elif cfg['transit'] or cfg['traneclipse'] or (cfg['map'] and cfg['law'] is not None):
                    z, _ = orbit.sky_separation(tt, t0, P, a, cosi, ecc, wr, secondary=False)
                    tr = mean_ss(planet.transit_flux(cfg['law'], u, z.ravel(), p).reshape(z.shape))
                if 'map' in pp:
                    lc, ok = self._map_flux(pv, pp, t, tt, t0, P, a, cosi, ecc, wr, p,
                                            None if win is None else win.get(pp['tag']))
                    valid = valid & ok
                    if cfg['law'] is not None:
                        lc = tr + lc
                    else:
                        lc = 1. + lc
                    M = M + lc - 1.
                    lcs.append(lc)
                    continue
                te = t                            # times of the eclipse model (and phase curves)
                if cfg['eclipse'] or cfg['traneclipse']:
                    fp = pv[pp['fp']] if 'fp' in pp else None
                    tte = tt
                    if self.light_travel_delay:
                        # juliet: t_secondary from t0 (batman), eclipse at the delayed times
                        tsec = orbit.t_secondary_from_t0(t0, P, ecc, wr)
                        t0e = t0
                        te = orbit.light_travel_times(t, t0, P, a, jnp.sqrt(1. - cosi ** 2), ecc, wr,
                                                      self.stellar_radius)
                        tte = te if tt.ndim == 1 else te[:, None] + (tt - t[:, None])
                    else:
                        tsec = pv[pp['t_secondary']]
                        t0e = orbit.t0_from_t_secondary(tsec, P, ecc, wr)
                    z2, _ = orbit.sky_separation(tte, t0e, P, a, cosi, ecc, wr, secondary=True)
                    vis = mean_ss(planet.eclipse_visible(z2.ravel(), p).reshape(z2.shape))
                if cfg['transit']:
                    lc = tr
                elif cfg['eclipse']:
                    lc = 1. + fp * vis
                else:
                    if cfg['sine'] or cfg['ca'] or pp['pc']:
                        pc, ok = self._phase_curve(pv, pp, te, t0e, tsec, P, a, cosi, ecc, wr, p, fp,
                                                   cfg['band'])
                        valid = valid & ok
                        lc = tr * (1. + pc * vis)
                    else:
                        lc = tr * (1. + fp * vis - fp)
                M = M + lc - 1.
                lcs.append(lc)
        return (M, valid, lcs) if parts else (M, valid)

    def _phase_curve(self, pv, pp, te, t0e, tsec, P, a, cosi, ecc, wr, p, fp, band):
        """``(flux, valid)``: the sum of the phase curves of planet ``pp`` (relative to the
        star, before the eclipse) at the times ``te`` (delayed with ``light_travel_delay``);
        ``t0e``: the time of transit of the eclipse model (from ``t_secondary``, as batman
        sets it), ``tsec``: the eclipse time. ``valid``: False for parameters a model
        does not allow."""
        out = jnp.zeros_like(te)
        valid = jnp.asarray(True)
        alpha = None
        if 'phaseoffset' in pp:
            out = out + planet.sine_phase_curve(te, t0e, P, fp, pv[pp['phaseoffset']])
        if 'ca' in pp:
            C1, D1, C2, D2 = (0. if k is None else pv[k] for k in pp['ca'])
            out = out + planet.cowan_agol(te, tsec, P, fp, C1, D1, C2, D2)
        for c in pp.get('pc', ()):
            kind, n = c['kind'], {q: pv[k] for q, k in c['names'].items()}
            if kind == 'lambert':
                _, f = orbit.sky_separation(te, t0e, P, a, cosi, ecc, wr, secondary=True)
                wf = wr + f
                dist = (1. + ecc * jnp.cos(f)) / (1. - ecc ** 2)
                out = out + _pcm.lambertian(jnp.sin(wf), jnp.cos(wf), cosi, dist, a, jnp.abs(p), n['aglambert'])
                continue
            if alpha is None:
                alpha = _pcm.phase_angle(te, t0e, P)
            f, ok, _ = self._circular_phase_curve(kind, n, alpha, a, p, band)
            out, valid = out + f, valid & ok
        return out, valid

    @staticmethod
    def _xi(n, which):
        """Longitude (radians) of kelp's ``x1``/``x2`` (degrees), ``x1prime``/``x2prime`` or,
        from ``y1``/``y2``, :func:`~osiris.models.phasecurves.longitudes_from_kipping`."""
        if 'y1' in n:
            return _pcm.longitudes_from_kipping(n['y1'], n['y2'])[which == 'x2']
        if which + 'prime' in n:
            return jnp.arcsin(jnp.clip(n[which + 'prime'], -1., 1.))
        return jnp.radians(n[which])

    @staticmethod
    def _albedos(n):
        """``(w0, wp)`` of kelp's inhomogeneous reflection: given, or from ``wa``/``wb``
        (:func:`~osiris.models.phasecurves.albedos_from_kipping`)."""
        if 'wa' in n:
            return _pcm.albedos_from_kipping(n['wa'], n['wb'])
        return n['w0'], n['wp']

    def _circular_phase_curve(self, kind, n, alpha, a, p, band):
        """``(flux at phase angles alpha, valid, derived)`` of a kelp or Hu et al. model with
        parameter values ``n``; ``alpha=None``: only ``valid`` and ``derived`` (a dict of
        derived quantities of the model)."""
        pa2 = (jnp.abs(p) / a) ** 2
        flux, valid, der = None, jnp.asarray(True), {}
        if kind == 'kelp_reflection':
            om, g = n['singlescat'], n['g']
            valid = (om >= 0.) & (om < 1.) & (jnp.abs(g) < 1.)
            psi0, ag = _pcm.homogeneous_reflection(jnp.zeros(1), om, g)
            if alpha is not None:
                flux = ag * _pcm.homogeneous_reflection(alpha, om, g)[0] * pa2
            else:
                q = _pcm.integral_phase(lambda x: _pcm.homogeneous_reflection(x, om, g)[0])
                der = dict(Ag=ag, q=q, Ab=ag * q)
        elif kind == 'kelp_inhomogeneous':
            x1, x2 = self._xi(n, 'x1'), self._xi(n, 'x2')
            w0, wp = self._albedos(n)
            if 'gkelp' in n:                           # the asymmetry factor, A_g from it
                model = _pcm.inhomogeneous_reflection_g
                args = (w0, wp, x1, x2, n['gkelp'])
                psi, ag, valid = model(jnp.zeros(1) if alpha is None else alpha, *args)
                fitted = {}                            # (g is the fitted gkelp)
            else:
                model = _pcm.inhomogeneous_reflection
                args = (w0, wp, x1, x2, n['agkelp'])
                psi, g, valid = model(jnp.zeros(1) if alpha is None else alpha, *args)
                ag = n['agkelp']
                fitted = dict(g=g)
            valid = valid & (w0 >= 0.) & (wp >= 0.)
            for k in _KIPPING:
                if k in n:
                    valid = valid & (n[k] >= 0.) & (n[k] <= 1.)
            if alpha is not None:
                flux = ag * psi * pa2
            else:
                q = _pcm.integral_phase(lambda x: model(x, *args)[0])
                der = dict(q=q, Ab=ag * q, **fitted)
                if 'gkelp' in n:
                    der['Ag'] = ag
                if 'wa' in n:
                    der.update(w0=w0, wp=wp)
                if 'y1' in n:
                    der.update(x1=jnp.degrees(x1), x2=jnp.degrees(x2))
        elif kind == 'kelp_thermal':
            if alpha is not None:
                Fg = _pcm.kelp_thermal_grid(jnp.radians(n['hotspotoff']), n['wdrag'], n['alpha'], n['cml11'],
                                            n['teff'], a, jnp.abs(p), n['fprime'], band)
                flux = _pcm.periodic_interp(Fg, alpha)
            else:
                ab, eps = _pcm.kelp_albedo_redistribution(jnp.radians(n['hotspotoff']), n['wdrag'], n['alpha'],
                                                          n['cml11'], n['fprime'])
                der = dict(Ab=ab, eps=eps)
        elif kind == 'hu':
            eps = n['epsilon']
            valid = n['fgreen'] > 0.
            prof = _pcm.hu_profile(eps)
            clouds = 'tcond' in n or 'tcfrac' in n
            # the cloudy dayside (intervals of hu_cloud_intervals) and the clear band around
            # the hottest point (xi1, xi2); without clouds r1 = 0
            cl, xi1, xi2 = jnp.zeros(4), jnp.zeros(()), jnp.zeros(())
            if 'tcfrac' in n:          # the clouds from the profile alone: tcond within the dayside range
                level = _pcm.hu_cloud_level(prof, n['tcfrac'])
                cl, xi1, xi2 = _pcm._hu_dayside(prof, 1., level)
                valid = valid & (n['tcfrac'] >= 0.) & (n['tcfrac'] <= 1.)
            if 'ra' in n:              # the reflectivities (r0 + r1 <= 1), and A_B from them (Eq. 11)
                r0, r1 = _pcm.albedos_from_kipping(n['ra'], n['rb'])
                ab = r0 + 2. / 3. * r1 * _pcm.hu_cloud_phase_integral(cl)
                valid = valid & (n['ra'] >= 0.) & (n['ra'] <= 1.) & (n['rb'] >= 0.) & (n['rb'] <= 1.)
            else:
                ab = n['abond']
                r0, r1 = ab, 0. * ab
            T0 = n['teff'] / jnp.sqrt(a) * (1. - jnp.clip(ab, 0., 1.)) ** 0.25
            if 'tcond' in n:
                cl, xi1, xi2 = _pcm._hu_dayside(prof, T0, n['tcond'])
            if clouds and 'ra' not in n:
                qp = _pcm.hu_cloud_phase_integral(cl)
                r0 = ab / (1. + 2. / 3. * n['kappa'] * qp)
                r1 = n['kappa'] * r0
                valid = valid & (n['kappa'] >= 0.) & (r0 + r1 <= 1.)
            valid = valid & (ab >= 0.) & (ab < 1.)
            if alpha is not None:
                Fg = _pcm.hu_thermal_grid(prof, jnp.clip(ab, 0., 1.), n['fgreen'], n['teff'], a,
                                          jnp.abs(p), band)
                flux = _pcm.periodic_interp(Fg, alpha) + self._hu_reflected(alpha, r0, r1, cl, pa2)
            else:
                ag = 2. / 3. * (r0 + r1 * _pcm.hu_cloud_reflection(jnp.zeros(()), cl))
                der = dict(Ag=ag)
                if clouds:                  # the clouds' band and reflectivities
                    der.update(r0=r0, r1=r1, xi1=jnp.degrees(xi1), xi2=jnp.degrees(xi2))
                if 'tcfrac' in n:
                    der['tcond'] = T0 * level
                if 'ra' in n:
                    der.update(abond=ab, kappa=r1 / r0)
        elif kind == 'hu_reflection':
            r0, r1 = n['refl0'], n['refl1']
            xi1, xi2 = jnp.radians(n['xi1']), jnp.radians(n['xi2'])
            valid = (r0 >= 0.) & (r1 >= 0.) & (r0 + r1 <= 1.) & (xi1 <= xi2)
            if alpha is not None:
                flux = self._hu_reflected(alpha, r0, r1, _pcm.hu_band_intervals(xi1, xi2), pa2)
            else:
                qp = _pcm.hu_phase_integral(xi1, xi2)
                ag = 2. / 3. * (r0 + r1 * _pcm.hu_reflection_phase(jnp.zeros(()), xi1, xi2))
                der = dict(Ag=ag, Ab=r0 + 2. / 3. * r1 * qp)
        return flux, valid, der

    @staticmethod
    def _hu_reflected(alpha, r0, r1, cl, pa2):
        """Hu et al. (2015) Eq. (3): ``(2/3) (Rp/a)^2 [r0 Phi_L(alpha) + r1 Phi'(alpha)]``, with
        ``Phi'`` over the bright (cloudy) intervals ``cl`` (:func:`hu_cloud_reflection`)."""
        lam = _pcm.lambert_phase_function(jnp.abs(jnp.sin(alpha)), jnp.cos(alpha))
        return 2. / 3. * pa2 * (r0 * lam + r1 * _pcm.hu_cloud_reflection(alpha, cl))

    def _map_penalty(self, pv):
        """Soft positivity of maps with ``positive='grid'``: ``-1/2 sum (v / 1 ppm)^2`` over the
        negative map values ``v`` on the grid, once per map. 0 for positive maps; a steep but
        smooth wall otherwise, which optimisers and NUTS can follow back (a hard rejection
        left them stuck when most starting points are negative)."""
        out, seen = 0., set()
        for n in self.names:
            for pp in self.config[n].get('planets', []):
                mp = pp.get('map')
                if mp is None or mp['Bpos'] is None or tuple(mp['names']) in seen:
                    continue
                seen.add(tuple(mp['names']))
                y = mp['M'] @ jnp.stack([pv[k] for k in mp['names']])
                v = jnp.minimum(mp['Bpos'] @ y, 0.) / POSITIVITY_SCALE
                out = out - 0.5 * jnp.sum(v ** 2)
        return out

    def _map_flux(self, pv, pp, t, tt, t0, P, a, cosi, ecc, wr, p, win):
        """Planet flux of a map (mean over sub-exposures) and whether its eclipse stays in
        the windows (``win``: indices into the flattened ``tt``; None: no windows)."""
        from . import emap as _em
        mp = pp['map']
        y = mp['M'] @ jnp.stack([pv[k] for k in mp['names']])
        te = tt
        if self.light_travel_delay:
            sini = jnp.sqrt(1. - cosi ** 2)
            te = orbit.light_travel_times(tt.ravel(), t0, P, a, sini, ecc, wr,
                                          self.stellar_radius).reshape(tt.shape)
        if mp['uniform']:
            # control model: the map's phase curve with a uniform-disk eclipse
            rot = _em.rotational_flux(y, jnp.arccos(cosi), _em.rotation_angle(te.ravel(), t0, P), mp['lmax'])
            z, _ = orbit.sky_separation(te.ravel(), t0, P, a, cosi, ecc, wr, secondary=True)
            f, ok = (rot * planet.eclipse_visible(z, p)).reshape(te.shape), jnp.asarray(True)
        else:
            f, ok = _em.planet_flux(y, te, t0, P, a, cosi, ecc, wr, p, mp['lmax'], window=win, order=mp['order'])
        return (f.mean(axis=-1) if f.ndim == 2 else f), ok

    def map_parts(self, pv, inst, t, planet='p1'):
        """Map model of one planet at times ``t`` (no supersampling), in three parts:
        ``planet`` (the map's flux with its occultation), ``rotational`` (the same map
        never occulted) and ``uniform`` (the rotational flux times the visible fraction of
        a uniform disk: the eclipse of a phase-curve model with the same phase curve).
        ``planet - uniform`` is the eclipse-mapping signal."""
        from . import emap as _em
        cfg = self.config[inst]
        pp = next((q for q in cfg['planets'] if q.get('tag') == planet and 'map' in q), None)
        if pp is None:
            raise KeyError(f'Dataset {inst} has no map of {planet}.')
        P, t0, a, b, p, ecc, w = self._geometry(pv, pp)
        wr = jnp.radians(w)
        cosi = jnp.clip((b / a) * (1. + ecc * jnp.sin(wr)) / (1. - ecc ** 2), -1., 1.)
        t = jnp.asarray(t, float)
        te = t
        if self.light_travel_delay:
            te = orbit.light_travel_times(t, t0, P, a, jnp.sqrt(1. - cosi ** 2), ecc, wr, self.stellar_radius)
        mp = pp['map']
        y = mp['M'] @ jnp.stack([pv[k] for k in mp['names']])
        f, _ = _em.planet_flux(y, te, t0, P, a, cosi, ecc, wr, p, mp['lmax'], window=None, order=mp['order'])
        rot = _em.rotational_flux(y, jnp.arccos(cosi), _em.rotation_angle(te, t0, P), mp['lmax'])
        z, _ = orbit.sky_separation(te, t0, P, a, cosi, ecc, wr, secondary=True)
        from . import planet as _pl
        return dict(planet=f, rotational=rot, uniform=rot * _pl.eclipse_visible(z, p))

    def planet_model(self, pv, inst, t, parts=False):
        """Planet model of a dataset (before dilution, as ``components(...)['planet']``) at
        any times ``t`` (supersampled as the dataset); ``parts=True``: ``(M, [model of
        each planet])``."""
        t = jnp.asarray(t, float)
        ss = self.config[inst]['supersample']
        tt = t
        if ss:
            off = jnp.linspace(-ss[1] / 2., ss[1] / 2., int(ss[0]))
            tt = t[:, None] + off[None, :]
        out = self._planet(pv, inst, t, tt, parts=parts)
        return (out[0], out[2]) if parts else out[0]

    def phase_curve_planets(self, inst):
        """Tags of the planets of dataset ``inst`` that have a phase curve (sinusoidal, Cowan
        & Agol or physical)."""
        return [pp['tag'] for pp in self.config[inst]['planets']
                if 'phaseoffset' in pp or 'ca' in pp or pp.get('pc')]

    def _phase_curve_planet(self, inst, planet):
        pp = next((q for q in self.config[inst]['planets'] if q['tag'] == planet), None)
        if pp is None or planet not in self.phase_curve_planets(inst):
            raise KeyError(f'Dataset {inst} has no phase curve of {planet}.')
        return pp

    def _eclipse_frame(self, pv, pp):
        """Orbit of planet ``pp`` as its eclipse and phase-curve models use it:
        ``(P, a, p, cosi, ecc, w_rad, t_secondary, t0e)``."""
        P, t0, a, b, p, ecc, w = self._geometry(pv, pp)
        wr = jnp.radians(w)
        cosi = jnp.clip((b / a) * (1. + ecc * jnp.sin(wr)) / (1. - ecc ** 2), -1., 1.)
        if self.light_travel_delay:
            return P, a, p, cosi, ecc, wr, orbit.t_secondary_from_t0(t0, P, ecc, wr), t0
        tsec = pv[pp['t_secondary']]
        return P, a, p, cosi, ecc, wr, tsec, orbit.t0_from_t_secondary(tsec, P, ecc, wr)

    def planet_phase_curve(self, pv, inst, planet, phase):
        """Flux of the planet ``planet`` relative to the star in dataset ``inst`` (the sum of
        its phase curves, without the eclipse) at the orbital ``phase`` from the eclipse
        (``t = t_secondary + phase P``; 0 at the eclipse, +-0.5 at the transit)."""
        pp = self._phase_curve_planet(inst, planet)
        P, a, p, cosi, ecc, wr, tsec, t0e = self._eclipse_frame(pv, pp)
        fp = pv[pp['fp']] if 'fp' in pp else None
        te = tsec + jnp.asarray(phase, float) * P
        return self._phase_curve(pv, pp, te, t0e, tsec, P, a, cosi, ecc, wr, p, fp,
                                 self.config[inst]['band'])[0]

    def phase_curve_parameters(self, pv, inst, planet):
        """Derived quantities of the kelp and Hu et al. phase curves of ``planet`` in
        ``inst``: ``{'<model>_<quantity>': value}``: kelp's homogeneous reflection
        (``kelp_Ag``, ``kelp_q``, ``kelp_Ab``: geometric albedo, integral phase function and
        spherical albedo), its inhomogeneous reflection (``kelpinh_g``, or ``kelpinh_Ag`` with a
        ``gkelp`` prior, ``kelpinh_q``, ``kelpinh_Ab``; with ``wa``/``wb`` priors also ``kelpinh_w0``, ``kelpinh_wp``, with
        ``y1``/``y2`` priors ``kelpinh_x1``, ``kelpinh_x2`` in degrees), Hu et al.'s model (``hu_Ag``; with clouds ``hu_r0``, ``hu_r1``: reflectivities,
        ``hu_xi1``, ``hu_xi2``: the low-reflectivity band, degrees; with ``tcfrac`` also
        ``hu_tcond``, K; with ``ra``/``rb`` also ``hu_abond``, ``hu_kappa``) and Hu et al.'s
        reflection (``hurefl_Ag``, ``hurefl_Ab``); Lambertian (``lambert_Ab = 3/2 A_g``); kelp's
        thermal emission (``kelpth_Ab``, ``kelpth_eps``: Bond albedo and heat redistribution
        efficiency of its temperature map, :func:`~osiris.models.phasecurves.kelp_albedo_redistribution`)."""
        pp = self._phase_curve_planet(inst, planet)
        P, a, p, *_ = self._eclipse_frame(pv, pp)
        prefix = dict(lambert='lambert', kelp_reflection='kelp', kelp_inhomogeneous='kelpinh', hu='hu',
                      hu_reflection='hurefl', kelp_thermal='kelpth')
        out = {}
        for c in pp.get('pc', ()):
            n = {q: pv[k] for q, k in c['names'].items()}
            if c['kind'] == 'lambert':
                out['lambert_Ab'] = 1.5 * n['aglambert']
                continue
            der = self._circular_phase_curve(c['kind'], n, None, a, p, self.config[inst]['band'])[2]
            out.update({f'{prefix[c["kind"]]}_{k}': v for k, v in der.items()})
        return out

    def dilute(self, pv, inst, M):
        """Dilution and flux offset of a dataset applied to the planet model ``M``."""
        cfg = self.config[inst]
        D, mf = pv[cfg['mdilution']], pv[cfg['mflux']]
        return (M * D + (1. - D)) / (1. + D * mf)

    def components(self, pv, inst, data=None):
        """Model of one dataset for the parameter dict ``pv``.

        Returns a dict with ``planet`` (``M``, the sum of the planet models
        before dilution, 1 without planets), ``linear`` (the linear model,
        zeros without one), ``ramp`` (the exponential ramp, ones without
        one), ``function`` (your non-linear function; 1 or 0 without one, as
        ``multiplicative`` in the dataset's config), ``model`` (the full
        deterministic model, ``(M_diluted + linear) * ramp * f`` or
        ``(M_diluted + linear) * ramp + f``), ``variance`` and ``valid``
        (False where juliet rejects the parameters).
        """
        cfg = self.config[inst]
        d = self.data[inst] if data is None else data
        win = {k[4:]: v for k, v in d.items() if k.startswith('win_')}
        planet_only, valid = self._planet(pv, inst, d['t'], d.get('t_super', d['t']), win)
        M = self.dilute(pv, inst, planet_only)
        linear = jnp.zeros_like(d['t'])
        if cfg['theta']:
            th = jnp.stack([pv[k] for k in cfg['theta']])
            linear = d['X'] @ th
        model = M + linear
        ramp, f = self._non_linear(pv, inst, d)
        if ramp is not None:
            model = model * ramp
        else:
            ramp = jnp.ones_like(d['t'])
        if f is not None:
            model = model * f if cfg['multiplicative'] else model + f
            f = jnp.broadcast_to(f, d['t'].shape)
        else:
            f = jnp.ones_like(d['t'])
        var = d['e'] ** 2 + (pv[cfg['sigma_w']] * 1e-6) ** 2
        return dict(planet=planet_only, linear=linear, ramp=ramp, function=f, model=model,
                    variance=var, valid=valid)

    def ramp(self, pv, inst, x):
        """The exponential ramp of a dataset at times ``x`` since its first point (None
        without a ramp)."""
        n = self.config[inst]['ramp']
        if not n:
            return None
        r = jnp.ones_like(x)
        for k in range(len(n) // 2):
            r = r + pv[n[2 * k]] * jnp.exp(-x / pv[n[2 * k + 1]])
        return r

    def function(self, pv, inst, x):
        """Your non-linear function of a dataset for the regressor ``x`` (None without one)."""
        nl = self.instrument_config(inst)['non_linear']
        if nl is None:
            return None
        return jnp.asarray(nl['function'](x, self._with_aliases(pv)))

    def _with_aliases(self, pv):
        """``pv`` with the group names of shared parameters (``q1_TESS`` for ``q1_T1_T2``)."""
        return dict(pv, **{a: pv[k] for a, k in self.aliases.items() if k in pv}) if self.aliases else pv

    def _non_linear(self, pv, inst, d):
        """``(ramp, function)`` of a dataset at its data (each None if absent)."""
        f = self.function(pv, inst, d['N']) if self.config[inst]['non_linear'] is not None else None
        return self.ramp(pv, inst, d['ramp_x']), f

    # ------------------------------------------------------------------
    # Likelihood
    # ------------------------------------------------------------------
    def params(self, x, fixed=None):
        """Parameter dict (free values ``x`` and the fixed ones; ``fixed``: ``{name: value}``
        replacing the model's fixed values)."""
        pv = self.prior_set.as_dict(x, fixed)
        if self.ttv:
            pv.update(self._derived(pv))
        return pv

    def relabel(self, x, fixed=None):
        """Draws ``x`` (``(..., ndim)`` parameter values) with interchangeable GP terms put
        in a fixed order (:func:`.gp.relabel`: two SHOs with ``rho1 < rho2``); the model and
        likelihood of every draw are unchanged. ``fixed``: fixed values (batched fits)."""
        fx = dict(self.prior_set.fixed, **(fixed or {}))
        for n in self.names + self.rv_names:
            cfg = self.instrument_config(n)
            if cfg['gp'] is not None:
                x = _gp.relabel(cfg['gp'], cfg['gp_params'], self.prior_set.free, fx, x)
        return x

    def instrument_config(self, inst):
        """Configuration of a light-curve dataset or an RV instrument."""
        if inst in self.config:
            return self.config[inst]
        if inst in self.rv_inst_config:
            return self.rv_inst_config[inst]
        raise KeyError(f'No instrument {inst!r} in this model.')

    def _gp(self, pv, inst, d, variance):
        """tinygp GaussianProcess of an instrument (None without a GP)."""
        cfg = self.instrument_config(inst)
        if cfg['gp'] is None:
            return None
        from tinygp import GaussianProcess
        p = {v: pv[k] for v, k in cfg['gp_params'].items()}
        kern = _gp.build_kernel(cfg['gp'], p, cfg['gp_scale'])
        X = _gp.scale_input(cfg['gp'], p, d['G'])
        return GaussianProcess(kern, X, diag=variance)

    def _stackable(self, inst):
        """Whether the GP likelihood of an instrument is computed with those of the others
        (:func:`.gp.stacked_log_likelihoods`): celerite kernels, on accelerators."""
        if self.instrument_config(inst)['gp'] not in _gp.QUASISEP or not _gp.use_stacked():
            return False
        G = np.asarray((self.rv_data if inst in self.rv_inst_config else self.data)[inst]['G'])
        return bool(G[-1] >= G[0])            # decreasing regressors: left to tinygp

    def _stacked_gps(self, pv, stack):
        """Sum of the GP log-likelihoods of ``stack``, a list of ``(instrument, regressor,
        residuals, variance)``, computed together where the kernels are the same."""
        ll, kinds = 0., {}
        for s in stack:
            cfg = self.instrument_config(s[0])
            kinds.setdefault((cfg['gp'], cfg['gp_scale']), []).append(s)
        for (name, scale), items in kinds.items():
            for g in _gp.stack_groups([s[2].shape[0] for s in items]):
                insts, X, r, var = zip(*(items[i] for i in g))
                p = [{v: pv[k] for v, k in self.instrument_config(n)['gp_params'].items()} for n in insts]
                ll = ll + jnp.sum(_gp.stacked_log_likelihoods(name, p, X, r, var, scale))
        return ll

    def gp_prediction(self, pv, inst, data=None, comp=None):
        """GP mean at the data given the residuals of the deterministic model (juliet's
        ``GP.predict(residuals, X)``) of a light-curve dataset or an RV instrument; zeros
        without a GP."""
        rv = inst in self.rv_inst_config
        if rv:
            d = self.rv_data[inst] if data is None else data
            c = self.rv_components(pv, inst, d) if comp is None else comp
        else:
            d = self.data[inst] if data is None else data
            c = self.components(pv, inst, d) if comp is None else comp
        gp = self._gp(pv, inst, d, c['variance'])
        if gp is None:
            return jnp.zeros_like(d['t'])
        # K (K + D)^-1 r = r - D (K + D)^-1 r (tinygp 0.3.1 cannot condition sums of quasisep kernels)
        r = d['rv' if rv else 'y'] - c['model']
        a = gp.solver.solve_triangular(gp.solver.solve_triangular(r), transpose=True)
        return r - c['variance'] * a

    def gp_predict(self, pv, inst, X, r, variance, X_pred, std=True):
        """GP mean and standard deviation at inputs ``X_pred`` given residuals ``r`` at
        inputs ``X`` with white-noise variances ``variance`` (juliet's ``GP.compute(X,
        err); GP.predict(r, X_pred, return_var=True)``) for the kernel of dataset ``inst``
        at the parameters ``pv``. ``X`` must be sorted for the celerite kernels.
        ``std=False``: the mean alone."""
        from tinygp import GaussianProcess
        cfg = self.instrument_config(inst)
        p = {v: pv[k] for v, k in cfg['gp_params'].items()}
        kern = _gp.build_kernel(cfg['gp'], p, cfg['gp_scale'])
        Xs = _gp.scale_input(cfg['gp'], p, jnp.asarray(X, float))
        Xp = _gp.scale_input(cfg['gp'], p, jnp.asarray(X_pred, float))
        gp = GaussianProcess(kern, Xs, diag=variance)
        alpha = gp.solver.solve_triangular(gp.solver.solve_triangular(r), transpose=True)
        Ks = kern(Xp, Xs)                                   # (m, N), dense
        if not std:
            return Ks @ alpha
        v = gp.solver.solve_triangular(Ks.T)
        kxx = jax.vmap(lambda a: kern(a[None], a[None])[0, 0])(Xp)
        return Ks @ alpha, jnp.sqrt(jnp.clip(kxx - jnp.sum(v ** 2, axis=0), 0., None))

    def _log_likelihood(self, x, data=None, rv_data=None, fixed=None):
        """Log-likelihood of the free values ``x``. ``data``: arrays of every dataset (default
        the model's); a ``mask`` array (1: point, 0: padding) leaves padded points out exactly
        (batched fits of datasets of different lengths). ``fixed``: values of the fixed
        parameters replacing the model's (batched fits)."""
        pv = self.params(x, fixed)
        data = self.data if data is None else data
        ll, valid = 0., jnp.asarray(True)
        stack = []                 # datasets whose GP likelihoods are computed together (GPUs)
        for n in self.names:
            d = data[n]
            c = self.components(pv, n, d)
            r = d['y'] - c['model']
            var = c['variance']
            m = d.get('mask')
            if m is not None:
                m = m > 0.5
                r = jnp.where(m, r, 0.)
            if self.config[n]['gp'] is None:
                terms = jnp.log(var) + r ** 2 / var
                if m is None:
                    ll = ll - 0.5 * (r.size * _LOG2PI + jnp.sum(terms))
                else:
                    ll = ll - 0.5 * (jnp.sum(m) * _LOG2PI + jnp.sum(jnp.where(m, terms, 0.)))
            else:
                if m is not None:
                    # padded points: zero residual and a huge variance, so they decouple from the
                    # data; their own log-determinant and normalisation terms are taken off
                    var = jnp.where(m, var, _PAD_VARIANCE)
                if self._stackable(n):
                    stack.append((n, d['G'], r, var))
                else:
                    ll = ll + self._gp(pv, n, d, var).log_probability(r)
                if m is not None:
                    ll = ll + 0.5 * jnp.sum(~m) * (_LOG2PI + np.log(_PAD_VARIANCE))
            valid = valid & c['valid']
        ll = ll + self._map_penalty(pv)
        if self.rv_names:
            rd = self.rv_data if rv_data is None else rv_data
            for n in self.rv_names:
                c = self.rv_components(pv, n, rd[n])
                r = rd[n]['rv'] - c['model']
                var = c['variance']
                m = rd[n].get('mask')              # padded points of batched fits, as for light curves
                if m is not None:
                    m = m > 0.5
                    r = jnp.where(m, r, 0.)
                    var = jnp.where(m, var, _PAD_VARIANCE) if self.rv_inst_config[n]['gp'] is not None else var
                if self.rv_inst_config[n]['gp'] is None:
                    terms = jnp.log(var) + r ** 2 / var
                    if m is None:
                        ll = ll - 0.5 * (r.size * _LOG2PI + jnp.sum(terms))
                    else:
                        ll = ll - 0.5 * (jnp.sum(m) * _LOG2PI + jnp.sum(jnp.where(m, terms, 0.)))
                else:
                    if self._stackable(n):
                        stack.append((n, rd[n]['G'], r, var))
                    else:
                        ll = ll + self._gp(pv, n, rd[n], var).log_probability(r)
                    if m is not None:
                        ll = ll + 0.5 * jnp.sum(~m) * (_LOG2PI + np.log(_PAD_VARIANCE))
                valid = valid & c['valid']
        if stack:
            ll = ll + self._stacked_gps(pv, stack)
        if self.extra_loglikelihood is not None:
            ll = ll + jnp.asarray(self.extra_loglikelihood(self._with_aliases(pv)), float)
        ll = jnp.where(valid, ll, -jnp.inf)
        return jnp.where(jnp.isnan(ll), -jnp.inf, ll)

    # ------------------------------------------------------------------
    # Radial velocities
    # ------------------------------------------------------------------
    def _rv_setup(self, rvs, ta):
        self.rv_names = list(rvs)
        both = set(self.rv_names) & set(self.names)
        if both:
            raise ValueError(f'Instruments {sorted(both)} have light curves and radial velocities: '
                             'use different names.')
        self.rv_planets = self._planet_numbering(('K',)) if rvs else []
        P = self.priors
        if rvs and not self.rv_planets:
            self._need('K_p1', 'semi-amplitude of planet p1: radial velocities need K_p<n> priors')
        self.rv_data, self.rv_inst_config = {}, {}
        for n, v in rvs.items():
            d = {k: jnp.asarray(v[k], float) for k in ('t', 'rv', 'err')}
            mu, sw = _rv_defaults(v['rv'], v['err'])
            cfg = {}
            # offsets and jitters: mu_<inst>, sigma_w_<inst> (juliet), or names of several instruments
            cfg['mu'] = next((k for k in reversed(list(P)) if k.split('_')[0] == 'mu' and n in k.split('_')[1:]),
                             f'mu_{n}')
            cfg['sigma_w'] = 'sigma_w_' + (_dataset_suffix(P, 'sigma_w', n, skip=2) or n)
            self._need(cfg['mu'], f'RV offset of {n}', mu)
            self._need(cfg['sigma_w'], f'RV jitter of {n} (units of the RVs)', sw)
            X = v.get('X')
            X = np.zeros((d['t'].size, 0)) if X is None else np.asarray(X, float)
            X = X[:, None] if X.ndim == 1 else X
            d['X'] = jnp.asarray(X)
            cfg['theta'] = self._theta_config(n, X)
            cfg['non_linear'] = self.non_linear.get(n)
            cfg['multiplicative'] = bool(cfg['non_linear'] and cfg['non_linear']['multiplicative'])
            if cfg['non_linear'] is not None:
                d['N'] = jnp.asarray(np.asarray(v['N'] if v.get('N') is not None else v['t'], float))
            self._gp_config(n, cfg, v, kind='rv', amp=sw)
            if cfg['gp'] is not None:
                G = np.asarray(v['G'], float)
                _gp.check_sorted(cfg['gp'], G, n)
                d['G'] = jnp.asarray(G)
            self.rv_data[n], self.rv_inst_config[n] = d, cfg
        self.rv_config = []
        for i in self.rv_planets:
            tag = f'p{i}'
            pp = dict(n=i, P=f'P_{tag}', t0=f't0_{tag}', K=f'K_{tag}')
            pp['ecc'] = self._need_orbit(tag, 'radial velocities')
            self.rv_config.append(pp)
        self.rv_trend = 'quad' if 'rv_quad' in P and 'rv_slope' in P else ('line' if 'rv_slope' in P else None)
        if 'rv_quad' in P and 'rv_slope' not in P:
            self._need('rv_slope', 'linear term of the RV trend (rv_quad needs it, as in juliet)')
        if self.rv_trend:
            self._need('rv_intercept', 'RV trend at the reference time ta (fixed 0: the offsets mu '
                       'take it)', ('fixed', 0.))
        if self.rv_trend and ta is None:
            tr = np.concatenate([np.asarray(v['t'], float) for v in rvs.values()])
            ta = 0.5 * (tr.min() + tr.max())
        self.ta = None if ta is None else float(ta)

    def rv_parts(self, pv, t):
        """RV model parts at times ``t``: ``planets`` (the Keplerian of each planet),
        ``trend`` (``rv_intercept + rv_slope (t - ta) [+ rv_quad (t - ta)^2]``, zeros
        without) and ``valid`` (juliet: periods increasing with the planet number,
        e <= ecclim)."""
        t = jnp.asarray(t, float)
        planets, valid, last = [], jnp.asarray(True), None
        for pp in self.rv_config:
            P, t0, K = pv[pp['P']], pv[pp['t0']], pv[pp['K']]
            if last is not None:
                valid = valid & (P > last)
            last = P
            kind, n1, n2 = pp['ecc']
            if kind == 'ecc':
                ecc, w = pv[n1], jnp.radians(pv[n2])
            else:
                c, s_ = pv[n1], pv[n2]
                e = jnp.sqrt(c ** 2 + s_ ** 2)
                ecc = e if kind == 'ecosomega' else e ** 2
                w = jnp.arctan2(s_, c)
            valid = valid & (ecc <= self.ecclim)
            planets.append(orbit.rv_keplerian(t, t0, P, K, ecc, w))
        trend = jnp.zeros_like(t)
        if self.rv_trend:
            dt = t - self.ta
            trend = pv['rv_intercept'] + dt * pv['rv_slope']
            if self.rv_trend == 'quad':
                trend = trend + dt ** 2 * pv['rv_quad']
        return dict(planets=planets, trend=trend, valid=valid)

    def rv_components(self, pv, inst, data=None):
        """RV model of one instrument: ``model`` (the deterministic model: offset + trend +
        Keplerians + linear model, then plus or times the non-linear function),
        ``linear`` (zeros without one), ``function`` (with a non-linear function), ``variance``
        (``err^2 + sigma_w^2``), ``valid`` (juliet: periods increasing with the planet
        number, e <= ecclim). A GP is not included (:meth:`gp_prediction`)."""
        d = self.rv_data[inst] if data is None else data
        cfg = self.rv_inst_config[inst]
        r = self.rv_parts(pv, d['t'])
        m = r['trend'] + pv[cfg['mu']]
        for k in r['planets']:
            m = m + k
        linear = jnp.zeros_like(d['t'])
        if cfg['theta']:
            linear = d['X'] @ jnp.stack([pv[k] for k in cfg['theta']])
        model = m + linear
        f = None
        if cfg['non_linear'] is not None:
            f = jnp.broadcast_to(self.function(pv, inst, d['N']), d['t'].shape)
            model = model * f if cfg['multiplicative'] else model + f
        var = d['err'] ** 2 + pv[cfg['sigma_w']] ** 2
        out = dict(model=model, linear=linear, variance=var, valid=r['valid'])
        if f is not None:
            out['function'] = f
        return out

    def log_likelihood(self, x, data=None):
        """Log-likelihood of the free parameter values ``x`` (juliet's order: ``prior_set.free``)."""
        return self._loglike(jnp.asarray(x, float), self.data if data is None else data)

    def _log_density(self, z, data=None):
        lp, x = self.prior_set.log_density(z)
        return lp + self._log_likelihood(x, data)

    def log_density(self, z, data=None):
        """Log posterior density of the unconstrained parameters ``z`` (for samplers)."""
        return self._logdens(jnp.asarray(z, float), self.data if data is None else data)

    def evaluate(self, x, inst):
        """``components`` of one dataset for free parameter values ``x`` (NumPy arrays)."""
        c = self.components(self.params(jnp.asarray(x, float)), inst)
        return {k: np.asarray(v) for k, v in c.items()}
