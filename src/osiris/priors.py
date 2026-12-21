"""Priors of osiris fits: parsing, groups, checks and text.

Prior formats accepted wherever priors are passed: juliet's dict
``{name: {'distribution': ..., 'hyperparameters': ...}}``, the short form
``{name: (distribution, hyperparameters)}``, a number for a fixed value
(``{name: 3.2}`` is ``('fixed', 3.2)``), or the path of a prior file in juliet's
format (:func:`osiris.io.read_prior_file`).

Every prior the model needs must be given: nothing is added for you. A fit
with missing priors stops with a :class:`MissingPriorError` that lists all of
them, with suggested priors where a broad default exists
(:data:`DEFAULT_NUISANCE`, :func:`_gp_defaults`, :func:`_ramp_defaults`,
:func:`_rv_defaults`); ``error.suggested`` holds those, for you to check and
merge into your priors.

Phase curves (juliet's Cowan & Agol 2008 model, :func:`check_phase_curves`)
apply only to datasets that also get a transit model (limb-darkening
priors), and ``C1``-``D2`` are looked up with the instrument suffix of the
``fp`` prior, so ``C1_p1_MIRI`` needs ``fp_p1_MIRI`` (as in juliet).

A dataset gets a transit model only if a ``q1``/``u1``/``c1`` prior names it,
so eclipse-only data need none; :func:`model_report` lists what each dataset
will be fitted with.

Ported from jstark ``jstark/fitting/priors.py`` and ``check_name`` from
``jstark/fitting/lightcurve.py`` (commit 4b13bd2).
"""
import math
import os
import re
import warnings

import numpy as np

__all__ = ['check_name', 'normalise_priors', 'model_report', 'covers', 'priors_to_text', 'gp_variables',
           'check_phase_curves', 'check_groups', 'expand_group_priors', 'expand_group_options',
           'stray_priors', 'lognormal_log_parameters', 'lognormal_mean_sd', 'DEFAULT_NUISANCE',
           'MissingPriorError', 'prior_centre', 'PHASE_CURVE_MODELS', 'PHASE_CURVE_ALT_KEYS',
           'phase_curve_keys', 'THERMAL_MODELS']

# Words that occur as parts of juliet parameter names. juliet splits names on
# '_' and matches instruments against the parts, so a dataset may not be
# called like any of them.
_RESERVED = {'p', 'P', 't0', 'a', 'b', 'rho', 'inc', 'ecc', 'e', 'omega', 'w', 'sigma',
             'q1', 'q2', 'q3', 'q4', 'u1', 'u2', 'c1', 'c2', 'c3', 'c4', 'fp', 'C1', 'C2',
             'D1', 'D2', 'L', 'mflux', 'mdilution', 'GP', 'lc', 'rv', 'phaseoffset', 'dt', 'T',
             'secosomega', 'sesinomega', 'esinomega', 'ecosomega', 'r1', 'r2', 'K', 'mu',
             'aglambert', 'singlescat', 'g', 'agkelp', 'w0', 'wp', 'x1', 'x2', 'x1prime', 'x2prime', 'wa', 'wb', 'y1', 'y2', 'gkelp', 'ra', 'rb', 'tcfrac',
             'cml11', 'hotspotoff', 'wdrag', 'alpha', 'fprime', 'abond', 'epsilon', 'fgreen', 'tcond',
             'kappa', 'refl0', 'refl1', 'xi1', 'xi2', 'teff', 'phi'}


def check_name(name):
    """Raise ``ValueError`` unless ``name`` is usable as an instrument name.

    juliet splits parameter names on ``_`` (and per-instrument limb-darkening
    laws on ``-``), so names must be letters and digits only, start with a
    letter, and must not look like a parameter or planet name (``p1``,
    ``q1``, ``theta0``, ...).
    """
    if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9]*', name):
        raise ValueError(f'Instrument name {name!r}: use letters and digits only, starting with a '
                         'letter (parameter names are split on "_" and limb-darkening laws on "-").')
    if name in _RESERVED or re.fullmatch(r'(p|theta)\d+', name):
        raise ValueError(f'Instrument name {name!r} clashes with a parameter name; '
                         'choose another (e.g. "V1", "NRS1", "PRISM").')
    return name


# Short kernel names of the suggested GP priors (:func:`_gp_defaults`)
GP_KERNELS = {
    'matern': ('sigma', 'rho'),               # CeleriteMaternKernel
    'exp': ('sigma', 'timescale'),            # CeleriteExpKernel
    'matern-exp': ('sigma', 'timescale', 'rho'),
    'sho': ('S0', 'Q', 'omega0'),             # CeleriteSHOKernel
    'sho-rho': ('S0', 'Q', 'rho'),            # SHO with rho = 2 pi / omega0 (JAX samplers only)
    'qp': ('B', 'C', 'L', 'Prot'),            # CeleriteQPKernel (no default priors)
    'two-sho': ('S01', 'Q1', 'rho1', 'S02', 'Q2', 'rho2'),   # two independent SHOs (JAX only;
}                                                           # no default priors)


def gp_variables(priors, ds):
    """Variables of the ``GP_<variable>_..._<ds>`` priors of dataset ``ds`` (global
    ``GP_..._lc`` / ``_rv`` priors left out)."""
    out = set()
    for k in priors:
        parts = k.split('_')
        if parts[0] == 'GP' and len(parts) > 2 and ds in parts[2:]:
            out.add(parts[1])
    return out

#: Physical phase-curve models (:mod:`osiris.models.phasecurves`): kind -> (the parameter
#: whose prior switches it on, its parameters, description). Parameters are named
#: ``<parameter>_p<n>`` (every instrument) or ``<parameter>_p<n>_<instruments>``, all with
#: the suffix of the first one. kelp's inhomogeneous model may take ``x1prime``/``x2prime``
#: (the sines of ``x1``/``x2``) or ``y1``/``y2`` instead of ``x1``/``x2``, and ``wa``/``wb``
#: instead of ``w0``/``wp`` (Kipping-style, each in [0, 1]: see
#: :func:`osiris.models.phasecurves.albedos_from_kipping` and ``longitudes_from_kipping``), and
#: ``gkelp`` instead of ``agkelp`` (:data:`PHASE_CURVE_ALT_KEYS`); Hu et al.'s full model takes ``tcond`` (or
#: ``tcfrac``) and ``kappa`` for clouds (or a molten surface) that follow the temperature map,
#: or ``ra``, ``rb`` and ``tcfrac`` instead of ``abond`` and ``kappa``. The thermal models need
#: a ``teff`` prior (stellar effective temperature, K) and the filter of each instrument.
PHASE_CURVE_MODELS = {
    'lambert': ('aglambert', ('aglambert',), 'Lambertian phase curve'),
    'kelp_reflection': ('singlescat', ('singlescat', 'g'), 'kelp homogeneous reflection'),
    'kelp_inhomogeneous': ('agkelp', ('agkelp', 'w0', 'wp', 'x1', 'x2'), 'kelp inhomogeneous reflection'),
    'kelp_thermal': ('cml11', ('cml11', 'hotspotoff', 'wdrag', 'alpha', 'fprime'), 'kelp thermal phase curve'),
    'hu': ('abond', ('abond', 'epsilon', 'fgreen'), 'Hu et al. (2015) phase curve'),
    'hu_reflection': ('refl0', ('refl0', 'refl1', 'xi1', 'xi2'), 'Hu et al. (2015) reflection'),
}
THERMAL_MODELS = ('kelp_thermal', 'hu')
#: Parameters that switch a physical model on instead of its first one: kelp's inhomogeneous
#: model takes the asymmetry factor ``gkelp`` (in (-1, 1)) instead of the geometric albedo
#: ``agkelp``, which then follows from it (:func:`osiris.models.phasecurves.ag_from_g`); Hu et
#: al.'s model with clouds takes the reflectivities ``ra``, ``rb`` (Kipping-style, with
#: ``tcfrac``) instead of ``abond`` and ``kappa``, which then follow from them.
PHASE_CURVE_ALT_KEYS = {'kelp_inhomogeneous': ('gkelp',), 'hu': ('ra',)}


def phase_curve_keys(kind):
    """The parameters whose prior switches the physical model ``kind`` on."""
    return (PHASE_CURVE_MODELS[kind][0],) + PHASE_CURVE_ALT_KEYS.get(kind, ())


_PC_KEYS = tuple(k for kind in PHASE_CURVE_MODELS for k in phase_curve_keys(kind))

DEFAULT_NUISANCE = {
    'mdilution': ('fixed', 1.0),
    'mflux': ('normal', [0.0, 0.1]),
    'sigma_w': ('loguniform', [0.1, 1e4]),
    'theta': ('uniform', [-1.0, 1.0]),
}


def lognormal_log_parameters(mean, sd):
    """``(mu, sigma)`` of ``ln x`` for a log-normal ``x`` with this ``mean`` and standard
    deviation ``sd`` (the hyperparameters of a ``('lognormal', [mean, sd])`` prior):
    ``sigma^2 = ln(1 + sd^2 / mean^2)``, ``mu = ln(mean) - sigma^2 / 2``."""
    mean, sd = float(mean), float(sd)
    if not (mean > 0 and sd > 0):
        raise ValueError(f'A log-normal prior needs a positive mean and standard deviation, got '
                         f'[{mean}, {sd}] (the hyperparameters are the mean and sd of the value, '
                         'not of its logarithm).')
    s2 = math.log1p((sd / mean) ** 2)
    return math.log(mean) - 0.5 * s2, math.sqrt(s2)


def lognormal_mean_sd(mu, sigma):
    """Inverse of :func:`lognormal_log_parameters`: ``(mean, sd)`` of ``x`` when ``ln x`` is
    normal(``mu``, ``sigma``)."""
    mean = math.exp(float(mu) + 0.5 * float(sigma) ** 2)
    return mean, mean * math.sqrt(math.expm1(float(sigma) ** 2))


def _one(v):
    if isinstance(v, dict):
        return {'distribution': str(v['distribution']).lower(),
                'hyperparameters': v['hyperparameters']}
    if isinstance(v, (tuple, list)) and len(v) == 2 and isinstance(v[0], str):
        return {'distribution': v[0].lower(), 'hyperparameters': v[1]}
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
        return {'distribution': 'fixed', 'hyperparameters': float(v)}      # a bare number: fixed
    raise ValueError(f'Prior {v!r} not understood; use (distribution, hyperparameters), or a number '
                     'for a fixed value.')


def normalise_priors(priors):
    """Convert priors (dict in either form, or a prior-file path) to juliet's dict form."""
    if priors is None:
        return {}
    if isinstance(priors, (str, os.PathLike)):
        from .io import read_prior_file
        return read_prior_file(priors)
    return {k: _one(v) for k, v in priors.items()}


def check_groups(groups, names):
    """Validate dataset groups; returns ``{group: [dataset, ...]}``.

    ``names`` are the datasets of the fit. A group name follows the rules of
    dataset names and must differ from all of them; groups may overlap.
    """
    out = {}
    for g, members in (groups or {}).items():
        check_name(g)
        if g in names:
            raise ValueError(f'Group {g!r} has the name of a dataset.')
        members = [members] if isinstance(members, str) else list(members)
        unknown = [m for m in members if m not in names]
        if unknown:
            raise ValueError(f'Group {g!r}: unknown dataset(s) {unknown}; datasets are {list(names)}.')
        if not members or len(set(members)) < len(members):
            raise ValueError(f'Group {g!r} is empty or names a dataset twice.')
        out[g] = members
    return out


def expand_group_priors(priors, groups, names):
    """Replace group names in parameter names by their datasets.

    A group is one *shared* parameter: ``q1_TESS`` becomes
    ``q1_TESS51_TESS91``. Names without a group are kept as they are.

    Returns
    -------
    priors : dict
    aliases : dict
        ``{name as given: full juliet name}`` of the expanded parameters.
    """
    out, aliases = {}, {}
    for k, v in priors.items():
        parts = k.split('_')
        if not any(x in groups for x in parts[1:]):
            full = k
        else:
            if parts[0] in ('T', 'dt'):
                raise ValueError(f'Prior {k!r}: transit times belong to one dataset, not to a group.')
            new = parts[:1]
            for x in parts[1:]:
                new += [m for m in groups.get(x, [x]) if m not in new[1:] or m not in names]
            full = '_'.join(new)
            aliases[k] = full
        if full in out:
            raise ValueError(f'Prior {k!r} is given twice (as {full!r}).')
        out[full] = v

    def kind(key):
        return tuple(x for x in key.split('_') if x not in names)

    for k, full in aliases.items():
        ds = {x for x in full.split('_') if x in names}
        for other in out:
            both = ds & set(other.split('_')[1:])
            if other != full and both and kind(other) == kind(full):
                raise ValueError(f'Priors {k!r} (= {full!r}) and {other!r} both apply to {sorted(both)}.')
    return out, aliases


def expand_group_options(value, groups):
    """Per-dataset options with group keys: the value of a group goes to each of its datasets.

    A dataset's own key takes precedence. Anything but a dict is returned
    unchanged.
    """
    if not isinstance(value, dict) or not groups:
        return value
    out = {}
    for k, v in value.items():
        for m in groups.get(k, []):
            if m in out and m not in value:
                raise ValueError(f'Dataset {m} gets a value from more than one group.')
            out[m] = value.get(m, v)
        if k not in groups:
            out[k] = v
    return out


_DATASET_PARAMETER = re.compile(r'(q[1-4]|u[12]|c[1-4]|mdilution|mflux|theta\d+|ramp(amp|tau)\d*)')


def stray_priors(priors, names, rv_names=()):
    """Priors that the model ignores because the datasets they name are not in the fit.

    Only parameter names that are tied to datasets are judged
    (limb darkening, offsets, jitters, linear, GP and ramp terms, planet
    parameters with a dataset suffix); parameters of your own non-linear
    functions may have any name.
    """
    names, rv_names = set(names), set(rv_names)
    out = []
    for k in priors:
        known = names
        parts = k.split('_')
        if parts[0] == 'sigma' and parts[1:2] == ['w']:
            ds, known = parts[2:], names | rv_names
        elif parts[0] == 'GP':
            ds, known = parts[2:], names | rv_names
            if ds in (['lc'], ['rv']):            # juliet's global GPs
                continue
        elif re.fullmatch(r'theta\d+', parts[0]):
            ds, known = parts[1:], names | rv_names
        elif parts[0] == 'mu':
            ds, known = parts[1:], rv_names
        elif _DATASET_PARAMETER.fullmatch(parts[0]):
            ds = parts[1:]
        elif len(parts) > 2 and re.fullmatch(r'p\d+', parts[1]):
            ds = parts[2:]
        elif (parts[0] == 'K' and len(parts) == 2) or k in ('rv_slope', 'rv_quad', 'rv_intercept'):
            if not rv_names:                       # these need RV data
                out.append(k)
            continue
        else:
            continue
        if ds and not known & set(ds):
            out.append(k)
    return out


def covers(priors, prefix, name):
    """True if a prior ``<prefix>_..._<name>_...`` exists (``prefix`` may contain ``_``)."""
    n = len(prefix.split('_'))
    for k in priors:
        parts = k.split('_')
        if '_'.join(parts[:n]) == prefix and name in parts[n:]:
            return True
    return False


def _global_or_covers(priors, prefix, name, nplanet_parts=1):
    """Planet parameter (e.g. ``p_p1``) that applies to all datasets or names ``name``."""
    for k in priors:
        parts = k.split('_')
        if parts[0] != prefix:
            continue
        rest = parts[1 + nplanet_parts:]
        if not rest or name in rest:
            return True
    return False


def _gp_defaults(kernel, x, amp=None):
    """Broad priors for a kernel given its 1D regressor ``x`` (suggestions only).
    ``amp``: prior of the amplitude ``sigma`` (default: relative flux, 1e-6 to 1e-2)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    dx = np.nanmedian(np.abs(np.diff(np.sort(x))))
    dx = dx if dx > 0 else np.ptp(x) / max(x.size, 1)
    span = np.ptp(x)
    amp = amp or ('loguniform', [1e-6, 1e-2])
    if kernel == 'matern':
        return {'sigma': amp, 'rho': ('loguniform', [dx, 10. * span])}
    if kernel == 'exp':
        return {'sigma': amp, 'timescale': ('loguniform', [dx, 10. * span])}
    if kernel == 'matern-exp':
        return {'sigma': amp, 'timescale': ('loguniform', [dx, 10. * span]),
                'rho': ('loguniform', [dx, 10. * span])}
    if kernel == 'sho':
        return {'S0': ('loguniform', [1e-16, 1e-4]), 'Q': ('fixed', 1. / np.sqrt(2.)),
                'omega0': ('loguniform', [2. * np.pi / (10. * span), 2. * np.pi / dx])}
    if kernel == 'sho-rho':
        return {'S0': ('loguniform', [1e-16, 1e-4]), 'Q': ('fixed', 1. / np.sqrt(2.)),
                'rho': ('loguniform', [dx, 10. * span])}
    raise ValueError(f'No default priors for GP kernel {kernel!r}; give the GP_ priors yourself.')


def _ramp_defaults(x):
    """Suggested ``(amplitude, timescale)`` priors of an exponential ramp term (``x``:
    time since the first point, days)."""
    x = np.asarray(x, float)
    dt = float(np.nanmedian(np.diff(np.sort(x)))) if x.size > 1 else 1e-3
    dt = dt if dt > 0 else 1e-3
    return ('uniform', [-0.1, 0.1]), ('loguniform', [2. * dt, float(max(np.ptp(x), 4. * dt))])


def _rv_defaults(rv, err):
    """Suggested ``(offset, jitter)`` priors of an RV instrument from its data."""
    rv, err = np.asarray(rv, float), np.asarray(err, float)
    lo, hi, e = float(np.min(rv)), float(np.max(rv)), float(np.median(err))
    w = max(hi - lo, 3. * e)
    return (('uniform', [lo - 5. * w, hi + 5. * w]),
            ('loguniform', [0.01 * e, float(10. * max(np.std(rv), e))]))


def prior_centre(p):
    """A typical value of a parameter under its prior (juliet dict form)."""
    h = np.atleast_1d(np.asarray(p['hyperparameters'], float))
    d = str(p['distribution']).lower()
    if d == 'uniform':
        return float(0.5 * (h[0] + h[1]))
    if d in ('loguniform', 'jeffreys'):
        return float(np.sqrt(h[0] * h[1]))
    if d == 'beta':
        return float(h[0] / (h[0] + h[1]))
    return float(h[0])                          # fixed, normal, truncatednormal, lognormal, ...


def _prior_text(prior):
    d, h = prior
    hs = ', '.join(f'{float(x):.6g}' for x in np.atleast_1d(h))
    return f"('{d}', {hs})" if np.ndim(h) == 0 else f"('{d}', [{hs}])"


class MissingPriorError(ValueError):
    """Priors that the model needs and that were not given (osiris adds none).

    Attributes
    ----------
    missing : dict
        ``{name: (reason, suggested prior or None)}``, in the order found.
    problems : list of str
        Other errors in the priors found at the same time (e.g. a ramp amplitude
        without its timescale).
    suggested : dict
        ``{name: (distribution, hyperparameters)}``: the suggestions, to check and
        merge into your priors (``priors.update(error.suggested)``).
    """

    def __init__(self, missing, problems=()):
        self.missing = dict(missing)
        self.problems = list(problems)
        self.suggested = {k: v[1] for k, v in self.missing.items() if v[1] is not None}
        lines = []
        if self.missing:
            lines.append(f'{len(self.missing)} prior(s) missing (osiris adds none; suggestions '
                         'where a broad default exists, also in error.suggested):')
            w = max(len(k) for k in self.missing)
            for k, (why, sug) in self.missing.items():
                hint = _prior_text(sug) if sug is not None else 'no default: choose one'
                lines.append(f'  {k:<{w}s}  {hint}   [{why}]')
        if self.problems:
            lines.append('Errors in the priors:')
            lines += [f'  {p}' for p in self.problems]
        super().__init__('\n'.join(lines))


def model_report(priors, names):
    """What osiris will fit for each dataset, from the priors alone.

    Returns ``{name: {'transit': bool, 'eclipse': bool, 'phasecurve': bool,
    'ld': bool, 'map': bool}}`` (``map``: priors of an eclipse map apply) and
    warns when a radius-ratio prior applies to a dataset
    without limb-darkening priors (no transit is then fitted to it, which
    is right for eclipse-only data and a mistake otherwise).
    """
    rep = {}
    for ds in names:
        ld = any(covers(priors, c, ds) for c in ('q1', 'u1', 'c1'))
        rp = any(_global_or_covers(priors, k, ds) for k in ('p', 'p1', 'p2'))
        emap = _global_or_covers(priors, 'pix0', ds) or _global_or_covers(priors, 'fmap', ds)
        physical = any(_global_or_covers(priors, c, ds) for c in _PC_KEYS)
        fp = _global_or_covers(priors, 'fp', ds) or emap or physical
        pc = any(_global_or_covers(priors, c, ds) for c in ('phaseoffset', 'C1', 'D1')) or emap or physical
        rep[ds] = dict(transit=ld, eclipse=fp, phasecurve=pc, ld=ld, map=emap)
        if rp and not ld:
            warnings.warn(f'Dataset {ds}: an Rp/R* prior applies but no limb-darkening prior names '
                          f'{ds}, so no transit is fitted to it. Add q1_{ds}/q2_{ds} '
                          '(or a shared q1_..._' + ds + ') if it contains a transit.')
        if not (ld or fp or pc):
            warnings.warn(f'Dataset {ds}: no transit, eclipse or phase-curve model (systematics only).')
    check_phase_curves(priors, names, rep)
    return rep


def _applies(key, prefix, ds):
    """Planet parameter ``key`` of type ``prefix`` applies to dataset ``ds``."""
    parts = key.split('_')
    return parts[0] == prefix and (len(parts) == 2 or ds in parts[2:])


def check_phase_curves(priors, names, report=None):
    """Raise if the phase-curve priors would be ignored or are incomplete.

    * A phase curve (``C1``/``D1``, ``phaseoffset`` or a physical model of
      :data:`PHASE_CURVE_MODELS`) on a dataset without limb-darkening priors:
      phase curves are evaluated only together with a transit (as in juliet),
      so a plain eclipse would be fitted.
    * A sinusoidal or Cowan & Agol phase curve needs an eclipse depth ``fp``;
      for Cowan & Agol the ``C1``, ``D1``, ``C2``, ``D2`` names must carry the
      same instrument suffix as that ``fp`` prior (they are looked up that
      way, as in juliet). The physical models need no ``fp``: their flux at the
      eclipse is the eclipse depth.
    """
    report = report or {}
    for ds in names:
        pcs = [k for k in priors if any(_applies(k, c, ds) for c in ('C1', 'D1', 'phaseoffset') + _PC_KEYS)]
        if not pcs:
            continue
        ld = report.get(ds, {}).get('ld')
        if ld is None:
            ld = any(covers(priors, c, ds) for c in ('q1', 'u1', 'c1'))
        if not ld:
            raise ValueError(f'Dataset {ds}: phase-curve priors {pcs} but no limb-darkening prior '
                             f'names {ds}. Phase curves are computed only with a transit model '
                             f'(as in juliet), so a plain eclipse would be fitted; add q1/q2 for {ds} (fixed '
                             'values are fine if the transit is not covered).')
        fp_pcs = [k for k in pcs if k.split('_')[0] in ('C1', 'D1', 'phaseoffset')]
        if not fp_pcs:
            continue
        pcs = fp_pcs
        fps = [k for k in priors if _applies(k, 'fp', ds)]
        if not fps:
            raise ValueError(f'Dataset {ds}: phase-curve priors {pcs} need an eclipse depth '
                             f'prior (fp_p1 or fp_p1_{ds}).')
        for pl in sorted({k.split('_')[1] for k in pcs if k.split('_')[0] in ('C1', 'D1')}):
            fpk = [k for k in fps if k.split('_')[1] == pl]
            if not fpk:
                raise ValueError(f'Dataset {ds}: Cowan & Agol priors for {pl} but no fp_{pl}.')
            sfx = fpk[0][len('fp'):]
            missing = [c + sfx for c in ('C1', 'D1') if c + sfx not in priors]
            if missing:
                raise ValueError(f'Dataset {ds}: the Cowan & Agol terms are read with the '
                                 f'suffix of {fpk[0]}, so it needs {missing} (got '
                                 f'{[k for k in pcs if k.split("_")[1] == pl]}).')


def priors_to_text(priors):
    """Prior-file text in juliet's format (one line per parameter)."""
    lines = []
    for k, v in priors.items():
        h = v['hyperparameters']
        hs = ','.join(repr(float(x)) for x in np.atleast_1d(h))
        lines.append(f'{k:<28s} {v["distribution"]:<14s} {hs}')
    return '\n'.join(lines) + '\n'
