"""Inputs of an osiris fit: :class:`load`, the counterpart of ``juliet.load``.

``osiris.load(priors=..., t_lc=..., y_lc=..., yerr_lc=..., ...)`` takes the
same keywords as ``juliet.load`` (2.2.10) where they apply, checks the
inputs, and returns a dataset whose :meth:`load.fit` runs a sampler.

Differences from juliet:

* Every prior the model needs must be given (as in juliet), and the check
  lists all missing ones at once, with suggested priors
  (:class:`~osiris.priors.MissingPriorError`).
* Points with a non-finite time, value, error or regressor are dropped,
  with a warning.
* An instrument with a 1D GP regressor that is not sorted is sorted by it
  (the celerite kernels need sorted inputs). ``index_lc[inst]`` gives the
  position of each fitted point in the input arrays.
* Exponential ramps are switched on by their priors (``rampamp_<inst>``,
  ``ramptau_<inst>``, or numbered ``rampamp1_<inst>`` ...).
* ``groups`` gives short names to sets of instruments; ``planet_map`` adds
  eclipse maps; ``standardise_lm=True`` standardises the linear regressors.

Fluxes and regressors are used as given (no normalisation, no
standardisation by default).
"""
import hashlib
import json
import os
import warnings

import numpy as np

from .priors import (MissingPriorError, check_groups, check_name, expand_group_options,
                     expand_group_priors, model_report, normalise_priors, priors_to_text, stray_priors)

__all__ = ['load']

# Cadence (days) from which an instrument without supersampling gets a warning (about 10 min)
_LONG_CADENCE = 9.5 / 1440.
# juliet.load keywords osiris does not take
_JULIET_ONLY = {
    'starting_point': 'the samplers find their own start (fit(init=...) takes values)',
    'matern_eps': 'osiris evaluates the exact Matern-3/2 kernel',
    'george_hodlr': 'osiris solves george kernels exactly',
}
# Input files (juliet's column formats), in out_folder or read from input_folder
INPUT_FILES = dict(lc='lc.txt', rv='rvs.txt', priors='priors.txt',
                   LM_lc='LM_lc_regressors.txt', GP_lc='GP_lc_regressors.txt',
                   LM_rv='LM_rv_regressors.txt', GP_rv='GP_rv_regressors.txt')
# the names juliet uses, also read from an input_folder
_JULIET_FILES = dict(lc='lc.dat', rv='rvs.dat', priors='priors.dat',
                     LM_lc='LMlceparamfile.dat', GP_lc='GP_lc_regressors.dat',
                     LM_rv='LMrveparamfile.dat', GP_rv='GP_rv_regressors.dat')


def _per_instrument(value, what, names):
    """``{instrument: array}`` (or None), checked against the instrument names."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TypeError(f'{what}: give a dict {{instrument: array}}.')
    unknown = [k for k in value if k not in names]
    if unknown:
        raise ValueError(f'{what}: unknown instrument(s) {unknown}; instruments are {list(names)}.')
    return dict(value)


def _first_file(folder, key):
    for names in (INPUT_FILES, _JULIET_FILES):
        p = os.path.join(folder, names[key])
        if os.path.isfile(p):
            return p
    return None


class load:
    """Data, regressors, priors and model settings of a fit (``juliet.load``).

    Parameters
    ----------
    priors : dict or str
        ``{name: (distribution, hyperparameters)}`` (or juliet's dict form), or
        the path of a juliet prior file. Every prior the model needs must be
        given; names follow juliet (``P_p1``, ``p_p1_TESS``, ``q1_TESS``,
        ``sigma_w_TESS``, ``mu_HARPS``, ...).
    t_lc, y_lc, yerr_lc : dict
        Light curves, ``{instrument: array}``: times, relative fluxes and errors.
    t_rv, y_rv, yerr_rv : dict
        Radial velocities, ``{instrument: array}``.
    linear_regressors_lc : dict
        ``{instrument: (n,) or (n, k) array}``: regressors of the linear model
        ``sum_i theta<i>_<inst> x_i``.
    GP_regressors_lc : dict
        ``{instrument: array}``: GP inputs, 1D (celerite kernels) or ``(n, k)``
        (george kernels). The names of the ``GP_`` priors choose the kernel.
    linear_regressors_rv, GP_regressors_rv : dict
        The same for radial velocities: ``theta<i>_<inst>`` coefficients (in the units
        of the RVs) and a GP per instrument (``GP_sigma_HARPS``, ...; hyperparameters
        shared by several instruments are named after all of them, e.g.
        ``GP_rho_HARPS_ESPRESSO``). The GP amplitudes of the george kernels are in the
        units of the RVs (in ppm for light curves), as in juliet.
    non_linear_functions : dict
        ``{instrument: {'function': f, 'regressor': x, 'multiplicative': bool}}``, for
        light curves and radial velocities. ``f(x, parameters)`` must use
        ``jax.numpy``; ``parameters`` is the dict of all parameter values.
        ``regressor``: one row per point of the instrument (default: its times).
        Additive by default, as in juliet; applied to the deterministic model after
        the linear model (and the ramp). juliet 2.2.10 reads them for RV instruments
        but does not apply them; osiris applies them as for light curves.
    ld_laws : str or dict
        Limb-darkening law of every instrument (``'quadratic'``), juliet's string
        ``'TESS-quadratic,NRS1-power-2'``, or ``{instrument: law}``.
    lc_instrument_supersamp, lc_n_supersamp, lc_exptime_supersamp : list
        Supersampling (juliet): instruments, number of sub-exposures, exposure
        times (days).
    priorfile, lcfilename, rvfilename, GPlceparamfile, LMlceparamfile, GPrveparamfile, LMrveparamfile : str
        juliet's text files instead of the arguments above.
    input_folder : str
        A folder with the input files of an osiris or juliet fit (``lc.txt`` or
        ``lc.dat``, ``priors.txt``/``priors.dat``, regressor files ...).
        Arguments given explicitly take precedence over its files.
    out_folder : str
        Folder of the fit; the input files are written there (unless it holds
        another fit: then :meth:`fit` decides).
    verbose : bool
    groups : dict
        ``{group: [instrument, ...]}``: in a prior name a group is one parameter
        shared by its instruments (``q1_TESS`` = ``q1_TESS51_TESS91``); in the
        per-instrument options, its value goes to each instrument.
    planet_map : EclipseMap, EigenMap or dict
        Eclipse mapping (:mod:`osiris.maps`): a map for planet ``p1``, or
        ``{'p1': map}``.
    standardise_lm : bool
        Standardise each linear regressor (mean 0, standard deviation 1), of light
        curves and radial velocities; the means and standard deviations are kept in
        ``lm_stats``.
    extra_loglikelihood : function or dict
        A term added to the log-likelihood: ``f(parameters)`` returning a scalar,
        written with ``jax.numpy`` (``parameters``: the dict of all parameter values),
        or juliet's ``{'loglikelihood': f}``. :meth:`osiris.fit.load` needs it again.
    filters : dict
        ``{instrument: (wavelength, transmission)}``, wavelengths in metres (as kelp
        and juliet): the filter of every light curve with a thermal phase curve (kelp's
        ``cml11`` or Hu et al.'s ``abond`` priors); its band-integrated Planck function
        gives the planet's and the star's flux. Groups work.

    Notes
    -----
    **Forward models.** Times without fluxes or RVs (``t_lc`` and/or ``t_rv``, no ``y_lc`` / ``y_rv``) give a
    forward-model dataset: every prior must be fixed (``('fixed', value)`` or a number),
    and :meth:`generate_forward_model` returns the model a fit of these priors would use,
    at these times. Regressors, functions of your own, laws, supersampling, groups, maps
    and filters are given as for a fit; ``yerr_lc`` / ``yerr_rv`` are optional (the errors
    of the simulated noise, 0 if not given). Points with non-finite values raise
    instead of being left out, and ``out_folder`` is refused.
    """

    forward = False        # True: times only, every parameter fixed (generate_forward_model)

    def __init__(self, priors=None, input_folder=None, t_lc=None, y_lc=None, yerr_lc=None,
                 t_rv=None, y_rv=None, yerr_rv=None, GP_regressors_lc=None, linear_regressors_lc=None,
                 GP_regressors_rv=None, linear_regressors_rv=None, out_folder=None,
                 lcfilename=None, rvfilename=None, GPlceparamfile=None, GPrveparamfile=None,
                 LMlceparamfile=None, LMrveparamfile=None, ld_laws='quadratic', priorfile=None,
                 lc_instrument_supersamp=None, lc_n_supersamp=None, lc_exptime_supersamp=None,
                 verbose=False, non_linear_functions=None, groups=None, planet_map=None,
                 standardise_lm=False, extra_loglikelihood=None, filters=None, **kwargs):
        for k in kwargs:
            if k in _JULIET_ONLY:
                raise TypeError(f'load(): {k} is a juliet option that osiris does not take '
                                f'({_JULIET_ONLY[k]}).')
            raise TypeError(f'load() got an unexpected keyword argument {k!r}.')
        self.verbose = bool(verbose)
        self.out_folder = None if out_folder is None else os.path.abspath(str(out_folder))
        self.input_folder = None if input_folder is None else os.path.abspath(str(input_folder))

        # ---- files ------------------------------------------------------------
        from . import io as _io
        folder = self.input_folder
        if folder is not None and not os.path.isdir(folder):
            raise FileNotFoundError(f'input_folder {folder} does not exist.')

        def from_folder(key):
            return None if folder is None else _first_file(folder, key)

        lm_lc_file = {}
        lcfilename = lcfilename or (from_folder('lc') if t_lc is None else None)
        if lcfilename is not None:
            t_lc, y_lc, yerr_lc, lm_lc_file = _io.read_data_file(lcfilename)
        rvfilename = rvfilename or (from_folder('rv') if t_rv is None else None)
        if rvfilename is not None:
            t_rv, y_rv, yerr_rv, lm_rv_file = _io.read_data_file(rvfilename)
            if lm_rv_file:
                linear_regressors_rv = linear_regressors_rv or lm_rv_file
        if linear_regressors_lc is None:
            f = LMlceparamfile or from_folder('LM_lc')
            linear_regressors_lc = (_io.read_regressor_file(f, squeeze=False) if f is not None
                                    else (lm_lc_file or None))
        if GP_regressors_lc is None:
            f = GPlceparamfile or from_folder('GP_lc')
            GP_regressors_lc = _io.read_regressor_file(f) if f is not None else None
        if linear_regressors_rv is None:
            f = LMrveparamfile or from_folder('LM_rv')
            linear_regressors_rv = _io.read_regressor_file(f, squeeze=False) if f is not None else None
        if GP_regressors_rv is None:
            f = GPrveparamfile or from_folder('GP_rv')
            GP_regressors_rv = _io.read_regressor_file(f) if f is not None else None
        if priors is None:
            priors = priorfile or from_folder('priors')
        if priors is None:
            raise ValueError('No priors: give priors= (a dict or a prior file), priorfile= or an '
                             'input_folder with a prior file.')

        # ---- instruments ------------------------------------------------------
        t_lc, y_lc, yerr_lc = (dict(v or {}) for v in (t_lc, y_lc, yerr_lc))
        t_rv, y_rv, yerr_rv = (dict(v or {}) for v in (t_rv, y_rv, yerr_rv))
        # times without fluxes or RVs: a forward-model dataset (generate_forward_model)
        self.forward = bool(t_lc or t_rv) and not y_lc and not y_rv
        self.errors_given = {}
        if self.forward:
            for what, t, e in (('lc', t_lc, yerr_lc), ('rv', t_rv, yerr_rv)):
                extra = sorted(set(e) - set(t))
                if extra:
                    raise ValueError(f'yerr_{what}: instruments {extra} have no times t_{what}.')
            if self.out_folder is not None:
                raise ValueError('out_folder: a forward-model dataset (times without y_lc / y_rv) has no '
                                 'data to fit or save.')
            y_lc = {n: np.ones(np.size(v)) for n, v in t_lc.items()}
            y_rv = {n: np.zeros(np.size(v)) for n, v in t_rv.items()}
            self.errors_given = {n: n in yerr_lc or n in yerr_rv for n in list(t_lc) + list(t_rv)}
            yerr_lc = {n: yerr_lc.get(n, np.zeros(np.size(v))) for n, v in t_lc.items()}
            yerr_rv = {n: yerr_rv.get(n, np.zeros(np.size(v))) for n, v in t_rv.items()}
        if set(t_lc) != set(y_lc) or set(t_lc) != set(yerr_lc):
            raise ValueError('t_lc, y_lc and yerr_lc must have the same instruments.')
        if set(t_rv) != set(y_rv) or set(t_rv) != set(yerr_rv):
            raise ValueError('t_rv, y_rv and yerr_rv must have the same instruments.')
        if not t_lc and not t_rv:
            raise ValueError('No data: give t_lc, y_lc, yerr_lc and/or t_rv, y_rv, yerr_rv '
                             '(or lcfilename, rvfilename, input_folder); for a forward model, the times '
                             't_lc and/or t_rv alone.')
        self.inames_lc, self.inames_rv = list(t_lc), list(t_rv)
        for n in self.inames_lc + self.inames_rv:
            check_name(n)
        both = set(self.inames_lc) & set(self.inames_rv)
        if both:
            raise ValueError(f'Instruments {sorted(both)} have light curves and radial velocities: '
                             'use different names (each name gets one jitter sigma_w).')
        self.groups = check_groups(groups, self.inames_lc + self.inames_rv)
        names_lc = self.inames_lc + [g for g, m in self.groups.items() if set(m) <= set(self.inames_lc)]
        names_rv = self.inames_rv + [g for g, m in self.groups.items() if set(m) <= set(self.inames_rv)]

        def per_lc(value, what):
            return expand_group_options(_per_instrument(value, what, names_lc), self.groups)

        def per_rv(value, what):
            return expand_group_options(_per_instrument(value, what, names_rv), self.groups)

        lin = per_lc(linear_regressors_lc, 'linear_regressors_lc')
        gpr = per_lc(GP_regressors_lc, 'GP_regressors_lc')
        lin_rv = per_rv(linear_regressors_rv, 'linear_regressors_rv')
        gpr_rv = per_rv(GP_regressors_rv, 'GP_regressors_rv')
        self.non_linear = self._check_non_linear(non_linear_functions, names_lc, names_rv)
        from .models.model import _extra_function
        self.extra_loglikelihood = _extra_function(extra_loglikelihood)
        self.supersample = self._check_supersample(lc_instrument_supersamp, lc_n_supersamp,
                                                   lc_exptime_supersamp)
        self.ld_laws = self._check_ld_laws(ld_laws)
        self.standardise_lm = bool(standardise_lm)
        self.filters = self._check_filters(per_lc(filters, 'filters'))

        # ---- data ---------------------------------------------------------------
        self.data, self.index_lc, self.lm_stats = {}, {}, {}
        for n in self.inames_lc:
            self.data[n] = self._light_curve(n, t_lc[n], y_lc[n], yerr_lc[n], lin.get(n), gpr.get(n))
        self.rvs, self.index_rv = {}, {}
        for n in self.inames_rv:
            self.rvs[n] = self._radial_velocities(n, t_rv[n], y_rv[n], yerr_rv[n], lin_rv.get(n),
                                                  gpr_rv.get(n))

        # ---- priors -------------------------------------------------------------
        from .maps import expand_map_priors
        self.planet_maps = self._check_planet_map(planet_map)
        upri = normalise_priors(priors)
        if self.planet_maps:
            upri = expand_map_priors(upri, self.planet_maps)
        if self.forward:
            free = [k for k, p in upri.items() if str(p['distribution']).lower() != 'fixed']
            if free:
                raise ValueError(f'A forward model needs every parameter fixed; {len(free)} prior(s) are not: '
                                 f'{free}. Give ("fixed", value) or a number.')
        self.priors, self.aliases = expand_group_priors(upri, self.groups, self.inames_lc + self.inames_rv)
        stray = stray_priors(self.priors, self.inames_lc, self.inames_rv)
        if stray:
            warnings.warn(f'Priors of instruments that are not in this fit: {stray}. The model '
                          'ignores them (free ones only add unused dimensions); check the names.')
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            self.models = model_report(self.priors, self.inames_lc)
        for w in caught:
            warnings.warn(str(w.message))
        self._check_model()
        for n, r in self.models.items():
            exp = self._cadence(n)
            if exp > _LONG_CADENCE and n not in self.supersample and (r['transit'] or r['eclipse']):
                warnings.warn(f'Instrument {n}: one point covers {exp * 1440:.3g} min and the planet model '
                              'is not supersampled; consider lc_instrument_supersamp=[...], '
                              'lc_n_supersamp=[...], lc_exptime_supersamp=[...].')
        if self.verbose:
            self._print_report()
        if self.out_folder is not None and self._folder_is_free():
            self.save()

    # ------------------------------------------------------------------
    # Checks of the inputs
    # ------------------------------------------------------------------
    def _check_non_linear(self, nlf, names_lc, names_rv):
        if nlf is None:
            return {}
        if not isinstance(nlf, dict) or 'function' in nlf:
            raise TypeError("non_linear_functions: give {instrument: {'function': f, 'regressor': x, "
                            "'multiplicative': bool}}.")
        out = {}
        for n, spec in expand_group_options(_per_instrument(nlf, 'non_linear_functions', names_lc + names_rv),
                                            self.groups).items():
            spec = dict(spec) if isinstance(spec, dict) else {'function': spec}
            unknown = set(spec) - {'function', 'regressor', 'multiplicative'}
            if unknown:
                raise ValueError(f'non_linear_functions of {n}: unknown key(s) {sorted(unknown)}.')
            if not callable(spec.get('function')):
                raise TypeError(f"non_linear_functions of {n}: 'function' must be a function f(x, parameters).")
            reg = spec.get('regressor')
            out[n] = dict(function=spec['function'], multiplicative=bool(spec.get('multiplicative', False)),
                          regressor=None if reg is None else np.asarray(reg, float))
        return out

    @staticmethod
    def _check_filters(filters):
        """``{instrument: (wavelength in metres, transmission)}`` as increasing float arrays."""
        out = {}
        for n, v in (filters or {}).items():
            try:
                w, r = v
            except (TypeError, ValueError):
                raise ValueError(f'filters[{n!r}]: give (wavelength, transmission).') from None
            w, r = np.asarray(w, float).ravel(), np.asarray(r, float).ravel()
            if w.size != r.size or w.size < 2:
                raise ValueError(f'filters[{n!r}]: wavelength and transmission need the same length '
                                 '(at least 2).')
            if not (np.all(np.isfinite(w)) and np.all(np.isfinite(r))):
                raise ValueError(f'filters[{n!r}]: non-finite values.')
            if np.any(r < 0) or not np.any(r > 0):
                raise ValueError(f'filters[{n!r}]: the transmission must be >= 0 and not all 0.')
            if np.any(w <= 1e-8) or np.any(w >= 1e-3):
                raise ValueError(f'filters[{n!r}]: wavelengths from {w.min():.3g} to {w.max():.3g}; give '
                                 'them in metres (e.g. 0.6e-6 for 0.6 micron), as kelp and juliet do.')
            order = np.argsort(w)
            w, r = w[order], r[order]
            if np.any(np.diff(w) <= 0):
                raise ValueError(f'filters[{n!r}]: repeated wavelengths.')
            out[n] = (w, r)
        return out

    def _check_supersample(self, insts, ns, exps):
        if insts is None:
            return {}
        insts = [insts] if isinstance(insts, str) else list(insts)
        ns, exps = np.atleast_1d(ns), np.atleast_1d(exps)
        if not len(insts) == len(ns) == len(exps):
            raise ValueError('lc_instrument_supersamp, lc_n_supersamp and lc_exptime_supersamp must have '
                             'the same length.')
        out = {}
        for i, n, e in zip(insts, ns, exps):
            for m in self.groups.get(i, [i]):
                if m not in self.inames_lc:
                    raise ValueError(f'lc_instrument_supersamp: unknown instrument {m!r}.')
                if not 0 < float(e) < 1:
                    raise ValueError(f'Supersampling of {m}: exposure time {e} (it must be in days).')
                if int(n) > 1:
                    out[m] = (int(n), float(e))
        return out

    def _check_ld_laws(self, ld_laws):
        if isinstance(ld_laws, dict):
            laws = expand_group_options(_per_instrument(ld_laws, 'ld_laws', self.inames_lc + list(self.groups)),
                                        self.groups)
            return {n: str(laws.get(n, 'quadratic')) for n in self.inames_lc}
        items = [s.strip() for s in str(ld_laws).split(',') if s.strip()]
        if len(items) > 1 or (items and '-' in items[0]
                              and items[0].split('-')[0] in self.inames_lc + list(self.groups)):
            out = {}
            for s in items:
                inst, law = s.split('-', 1)
                for m in self.groups.get(inst.strip(), [inst.strip()]):
                    if m not in self.inames_lc:
                        raise ValueError(f'ld_laws: unknown instrument {m!r}.')
                    out[m] = law.strip()
            return {n: out.get(n, 'quadratic') for n in self.inames_lc}
        return str(ld_laws)

    def _ld_string(self):
        """juliet's limb-darkening string."""
        if isinstance(self.ld_laws, dict):
            return ','.join(f'{n}-{law}' for n, law in self.ld_laws.items())
        return self.ld_laws

    @staticmethod
    def _check_planet_map(planet_map):
        import re
        from .maps import EclipseMap
        if planet_map is None:
            return {}
        if isinstance(planet_map, EclipseMap):
            return {'p1': planet_map}
        if isinstance(planet_map, dict):
            out = {}
            for k, v in planet_map.items():
                if not re.fullmatch(r'p\d+', str(k)):
                    raise ValueError(f'planet_map key {k!r}: use planet tags (p1, p2, ...).')
                out[str(k)] = EclipseMap.from_spec(v)
            return out
        raise TypeError('planet_map: an EclipseMap or EigenMap, or {planet: map}.')

    def _rows(self, what, n, t, y, e, X, G, N=None, keys=('t', 'y', 'e'), min_points=2):
        """Data of one instrument: the rows with finite values, sorted by a 1D GP regressor
        (the celerite kernels need it), linear regressors standardised if asked.
        Returns ``(dict, index of the rows kept)``."""
        t, y, e = (np.asarray(v, float).ravel() for v in (t, y, e))
        if not t.size == y.size == e.size:
            raise ValueError(f'{what} {n}: {t.size} times, {y.size} values, {e.size} errors.')
        cols = {}
        if X is not None:
            X = np.asarray(X, float)
            cols['X'] = X[:, None] if X.ndim == 1 else X
        if G is not None:
            G = np.asarray(G, float)
            cols['G'] = G[:, 0] if G.ndim == 2 and G.shape[1] == 1 else G
        if N is not None:
            cols['N'] = N
        for k, v in cols.items():
            if v.shape[0] != t.size:
                raise ValueError(f'{what} {n}: {v.shape[0]} rows of '
                                 f'{dict(X="linear", G="GP", N="non-linear function")[k]} '
                                 f'regressors for {t.size} points.')
        ok = np.isfinite(t) & np.isfinite(y) & np.isfinite(e)
        for v in cols.values():
            ok &= np.all(np.isfinite(v.reshape(t.size, -1)), axis=1)
        if self.forward:
            # the model is computed at every time given: nothing is left out
            if not ok.all():
                raise ValueError(f'{what} {n}: {int((~ok).sum())} of {t.size} points have non-finite times, '
                                 'errors or regressors.')
            if np.any(e < 0):
                raise ValueError(f'{what} {n}: negative errors.')
            min_points = 1
        if not ok.all():
            warnings.warn(f'{what} {n}: {int((~ok).sum())} of {t.size} points have non-finite '
                          'values and are left out.')
        if ok.sum() < min_points:
            raise ValueError(f'{what} {n}: {int(ok.sum())} usable points.')
        idx = np.flatnonzero(ok)
        G = cols.get('G')
        if G is not None and G.ndim == 1 and np.any(np.diff(G[idx]) < 0):
            idx = idx[np.argsort(G[idx], kind='stable')]
            if self.verbose:
                print(f'{n}: sorted by its GP regressor')
        d = dict(zip(keys, (t[idx], y[idx], e[idx])))
        for k, v in cols.items():
            d[k] = v[idx]
        if 'X' in d and self.standardise_lm:
            m, s = d['X'].mean(axis=0), d['X'].std(axis=0)
            s = np.where(s > 0, s, 1.)
            d['X'] = (d['X'] - m) / s
            self.lm_stats[n] = np.stack([m, s], axis=1)
        if 'X' not in d:
            d['X'] = np.zeros((idx.size, 0))
        return d, idx

    def _light_curve(self, n, t, y, e, X, G):
        nl = self.non_linear.get(n)
        N = None
        if nl is not None:
            N = np.asarray(t, float).ravel().copy() if nl['regressor'] is None else nl['regressor']
        d, idx = self._rows('Instrument', n, t, y, e, X, G, N)
        d['ramp_x'] = d['t'] - d['t'].min()
        self.index_lc[n] = idx
        return d

    def _radial_velocities(self, n, t, y, e, X=None, G=None):
        nl = self.non_linear.get(n)
        N = None
        if nl is not None:
            N = np.asarray(t, float).ravel().copy() if nl['regressor'] is None else nl['regressor']
        d, idx = self._rows('RV instrument', n, t, y, e, X, G, N, keys=('t', 'rv', 'err'), min_points=1)
        self.index_rv[n] = idx
        return d

    def _cadence(self, n):
        dt = np.diff(np.sort(self.data[n]['t']))
        dt = dt[dt > 0]
        return float(np.median(dt)) if dt.size else 0.

    def _check_model(self):
        """Build the model once: every missing prior is reported here, before any fit.
        The eclipse time rule (``t_secondary`` unless ``light_travel_delay``) depends on
        a fit option and is checked by :meth:`fit`. Eigenmaps not computed yet (the fit
        computes them) get a placeholder basis here: the priors do not depend on it."""
        from types import SimpleNamespace
        from .maps import EclipseMap
        from .models import JaxModel
        maps = {}
        for k, m in self.planet_maps.items():
            if getattr(m, 'kind', '') == 'eigen' and m.eigenbasis is None:
                m = EclipseMap.from_spec(m.spec())
                m.set_basis(np.eye(m.ncoef - 1))
            maps[k] = m
        proxy = SimpleNamespace(data=self.data, priors=self.priors, non_linear=self.non_linear,
                                supersample=self.supersample, aliases=self.aliases, rvs=self.rvs,
                                planet_maps=maps, _ld_string=self._ld_string,
                                extra_loglikelihood=self.extra_loglikelihood, filters=self.filters)
        model = JaxModel.from_fit(proxy, strict=False)
        missing = {k: v for k, v in model.missing.items() if not k.startswith('t_secondary_')}
        if missing or model.problems:
            err = MissingPriorError(missing, model.problems)
            if self.forward:
                from .forward import fixed_suggestions
                err = fixed_suggestions(err)
            raise err

    def model(self, strict=True, **options):
        """The :class:`~osiris.models.JaxModel` of this dataset (``options``: the model
        options of :meth:`fit`: ``light_travel_delay``, ``stellar_radius``, ``ecclim``,
        ``pl``, ``pu``, ``ta``)."""
        from .models import JaxModel
        return JaxModel.from_fit(self, strict=strict, **options)

    # ------------------------------------------------------------------
    # Report, fingerprint, files
    # ------------------------------------------------------------------
    def _print_report(self):
        from .models.systematics import ramp_terms
        for n, d in self.data.items():
            parts = [f'{d["t"].size} points']
            if d['X'].shape[1]:
                parts.append(f'{d["X"].shape[1]} linear regressor(s)')
            if 'G' in d:
                parts.append('GP')
            nr = len(ramp_terms(self.priors, n)[0])
            if nr:
                parts.append(f'ramp ({nr} term{"s" if nr > 1 else ""})')
            if n in self.non_linear:
                parts.append('non-linear function')
            r = self.models[n]
            kinds = [k for k in ('transit', 'eclipse', 'phasecurve') if r[k]] or ['systematics only']
            print(f'{n}: {", ".join(parts)}; model = {" + ".join(kinds)}')
        for n, v in self.rvs.items():
            parts = [f'{v["t"].size} radial velocities']
            if v['X'].shape[1]:
                parts.append(f'{v["X"].shape[1]} linear regressor(s)')
            if 'G' in v:
                parts.append('GP')
            print(f'{n}: {", ".join(parts)}')

    def fingerprint(self, model_options=None):
        """Hash of the data, regressors, priors and model settings (and ``model_options``)."""
        from .models.systematics import _describe_function
        h = hashlib.sha1()
        for n, d in self.data.items():
            h.update(n.encode())
            for k in ('t', 'y', 'e', 'X', 'G'):
                if k in d:
                    h.update(np.ascontiguousarray(d[k], float).tobytes())
        h.update(priors_to_text(self.priors).encode())
        h.update(str(self._ld_string()).encode())
        h.update(json.dumps(self.supersample, sort_keys=True).encode())
        for n, v in self.rvs.items():
            h.update(f'RV {n}'.encode())
            for k in ('t', 'rv', 'err', 'X', 'G'):
                if k in v:
                    h.update(np.ascontiguousarray(v[k], float).tobytes())
        for n, nl in self.non_linear.items():
            h.update(f"{n} {nl['multiplicative']} {_describe_function(nl['function'])}".encode())
            h.update(np.ascontiguousarray((self.data.get(n) or self.rvs[n])['N'], float).tobytes())
        if getattr(self, 'extra_loglikelihood', None) is not None:
            h.update(f'extra {_describe_function(self.extra_loglikelihood)}'.encode())
        for k, m in sorted(self.planet_maps.items()):
            h.update(f'map {k} {json.dumps(m.spec(fingerprint=True), sort_keys=True)}'.encode())
        for n, (w, r) in sorted(getattr(self, 'filters', {}).items()):
            h.update(f'filter {n}'.encode() + np.ascontiguousarray(w).tobytes() + np.ascontiguousarray(r).tobytes())
        if model_options:
            h.update(json.dumps(model_options, sort_keys=True).encode())
        return h.hexdigest()

    def _folder_is_free(self):
        """True unless ``out_folder`` holds a fit (its record ``fit.json``)."""
        return not os.path.isfile(os.path.join(self.out_folder, 'fit.json'))

    def save(self, folder=None):
        """Write the inputs as text in juliet's formats (``lc.txt``, ``rvs.txt``,
        ``priors.txt``, ``LM_lc_regressors.txt``, ``GP_lc_regressors.txt`` and the
        ``_rv`` regressor files) into
        ``folder`` (default ``out_folder``): ``osiris.load(input_folder=folder)``
        reads them back. Non-linear functions, limb-darkening laws, supersampling,
        groups, maps and filters are not stored in these files (pass them again, as in
        juliet)."""
        from . import io as _io
        if self.forward:
            raise ValueError('A forward-model dataset has no data to save.')
        folder = folder or self.out_folder
        if folder is None:
            raise ValueError('No folder: give out_folder.')
        os.makedirs(folder, exist_ok=True)
        if self.data:
            _io.write_data_file(os.path.join(folder, INPUT_FILES['lc']),
                                {n: (d['t'], d['y'], d['e']) for n, d in self.data.items()})
            lm = {n: d['X'] for n, d in self.data.items() if d['X'].shape[1]}
            if lm:
                _io.write_regressor_file(os.path.join(folder, INPUT_FILES['LM_lc']), lm)
            gp = {n: d['G'] for n, d in self.data.items() if 'G' in d}
            if gp:
                _io.write_regressor_file(os.path.join(folder, INPUT_FILES['GP_lc']), gp)
        if self.rvs:
            _io.write_data_file(os.path.join(folder, INPUT_FILES['rv']),
                                {n: (v['t'], v['rv'], v['err']) for n, v in self.rvs.items()})
            lm = {n: v['X'] for n, v in self.rvs.items() if v['X'].shape[1]}
            if lm:
                _io.write_regressor_file(os.path.join(folder, INPUT_FILES['LM_rv']), lm)
            gp = {n: v['G'] for n, v in self.rvs.items() if 'G' in v}
            if gp:
                _io.write_regressor_file(os.path.join(folder, INPUT_FILES['GP_rv']), gp)
        _io.write_prior_file(os.path.join(folder, INPUT_FILES['priors']), self.priors)

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------
    def fit(self, sampler='blackjax-nuts', overwrite=False, extend=False, **options):
        """Sample the posterior, or load the finished fit from ``out_folder``.

        Parameters
        ----------
        sampler : str
            ``'blackjax-nuts'`` (default) or ``'numpyro-nuts'`` (NUTS),
            ``'blackjax-nss'`` (nested slice sampling, with the evidence ``lnZ``) or
            ``'blackjax-smc'`` (adaptive tempered SMC, with ``lnZ``); underscores
            work too.
        overwrite : bool
            ``False``: an identical earlier fit in ``out_folder`` (same data,
            regressors, priors and model settings) is loaded instead of run again
            (a warning names sampler options that differ from its own); a finished
            run of another sampler raises an error;
            an unfinished one of the same sampler options continues from its
            checkpoint; a different fit raises an error. ``True``: delete the
            files of any earlier fit and fit again.
        extend : bool
            NUTS only. ``True``: continue the finished run in ``out_folder`` until
            every chain has ``nsamples`` draws in total (its earlier draws
            included), without a new warmup. Sampler options that are not given
            are those of the run; the others may not change, except ``progress``
            and ``checkpoint_every``. A run that already has ``nsamples`` draws is
            loaded, and without a finished run this is an ordinary fit.
        **options
            Model options (juliet's): ``light_travel_delay``, ``stellar_radius``
            (R*/Rsun), ``ecclim`` (1), ``pl`` (0), ``pu`` (1) and ``ta`` (reference
            time of RV trends; default the middle of the RV times).
            NUTS (``blackjax-nuts``, ``numpyro-nuts``): ``nchains`` (4),
            ``nwarmup`` (1000), ``nsamples`` (1000 per chain), ``seed`` (0),
            ``target_accept`` (0.9), ``max_tree_depth`` (10), ``dense_mass``
            (None: dense, but diagonal for ``numpyro-nuts`` from 25 free parameters
            on; True or False: your choice), ``chain_method`` (``'vectorized'``, ``'sequential'``),
            ``init`` (``'map'``, ``'prior'`` or ``{name: value}``), ``nstart`` (8),
            ``progress`` (True), ``checkpoint_every`` (600 s; None: off).
            ``blackjax-nss``: ``nlive`` (500; juliet's ``n_live_points`` works),
            ``num_delete``, ``num_inner_steps``, ``dlogz`` (0.01), ``max_steps``,
            ``nsamples``, ``seed``, ``progress``, ``checkpoint_every``.
            ``blackjax-smc``: ``nparticles`` (4000), ``ngroups`` (4 independent
            runs: their spread gives ``lnZerr``), ``target_ess`` (0.9),
            ``inner_kernel`` (``'nuts'``, ``'hmc'``), ``num_mcmc_steps`` (10),
            ``max_tree_depth`` (6, NUTS), ``num_integration_steps`` (10, HMC),
            ``target_accept`` (0.65), ``max_steps`` (1000), ``nsamples``, ``seed``,
            ``progress``, ``checkpoint_every``.
            juliet's sampler options (``nthreads``, ``dynesty_*``, ...) raise a
            ``TypeError``.

        Returns
        -------
        osiris.fit
        """
        from .fit import fit as _fit
        return _fit(self, sampler=sampler, overwrite=overwrite, extend=extend, **options)

    # ------------------------------------------------------------------
    # Forward models
    # ------------------------------------------------------------------
    def generate_forward_model(self, times=None, linear_regressors=None, GP_regressors=None,
                               non_linear_regressors=None, yerr=None, gp=True, noise=False, seed=0,
                               return_components=False, **options):
        """Model of every instrument of a forward-model dataset (times given to ``load``
        without fluxes or RVs, every prior fixed): the model a fit of these priors would
        use, plus a draw of each GP and white noise if asked.

        Parameters
        ----------
        times : dict, optional
            ``{instrument: array}``: other times than those given to ``load``, for some or
            all instruments (the others keep theirs). The model is then computed at these
            times, with the regressors below at them; the ramp still counts from the first
            time given to ``load``.
        linear_regressors, GP_regressors, non_linear_regressors : dict, optional
            ``{instrument: array}`` at the new ``times`` of an instrument with a linear
            model (standardised as in ``load`` with ``standardise_lm=True``), a GP, or a
            non-linear function of a regressor other than the time. At the times given to
            ``load``, the regressors given there are used.
        yerr : dict, optional
            ``{instrument: array}``: errors at the new ``times`` (for ``noise``; needed
            there for instruments with ``yerr_lc`` / ``yerr_rv`` given to ``load``).
        gp : bool
            Add a random draw of each instrument's GP (zero mean, the fixed
            hyperparameters; nothing to condition it on). Default True. A draw at new
            times is a new realisation, not the continuation of one at other times.
        noise : bool
            Add Gaussian white noise of variance ``yerr^2 + sigma_w^2`` (the jitter in ppm
            for light curves, in the units of the RVs for RVs): simulated data.
        seed : int
            Seed of the GP draws and the noise. Each instrument has its own stream (from
            ``seed`` and its position among the instruments given to ``load``), so new
            times for one instrument leave the draws of the others unchanged.
        return_components : bool
            Return ``{instrument: {component: array}}`` instead of ``{instrument: model}``:
            ``model`` (the total), ``deterministic`` (without GP and noise), ``gp``,
            ``noise``, and as in ``results.lc.evaluate``: ``transit`` (the planets before
            dilution), ``p1``, ``p2``, ..., ``lm``, ``ramp``, ``function``; for RVs
            ``keplerian``, ``p1``, ..., ``trend``, ``mu``, ``lm``, ``function``.
        **options
            Model options of :meth:`fit`: ``light_travel_delay``, ``stellar_radius``,
            ``ecclim``, ``pl``, ``pu``, ``ta`` (default: the middle of the RV times given
            to ``load``).

        Returns
        -------
        dict
            ``{instrument: array}`` in the order of the times given, or the components.
        """
        from .forward import generate
        return generate(self, times=times, linear_regressors=linear_regressors, GP_regressors=GP_regressors,
                        non_linear_regressors=non_linear_regressors, yerr=yerr, gp=gp, noise=noise, seed=seed,
                        return_components=return_components, **options)
