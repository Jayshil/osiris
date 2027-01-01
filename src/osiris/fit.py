"""Results of an osiris fit: :class:`fit`, the counterpart of juliet's ``fit`` object.

``results = dataset.fit(sampler=...)`` (:meth:`osiris.load.fit`) runs a
sampler, or loads the finished fit from ``out_folder``, and returns a
:class:`fit`. ``fit.load(out_folder)`` reloads a finished fit without its
dataset object.

``results.posteriors`` is juliet's dict; ``results.lc.evaluate(...)`` and
``results.rv.evaluate(...)`` take juliet's arguments
(:mod:`osiris.evaluate`). The other methods (``summary``, ``derived_samples``, ``diagnostics``,
``report``, ``noise``, ``residuals``, ``rv_residuals``, ``rv_noise``,
``phase_curve``, ``model_comparison``) are osiris's.

Files in ``out_folder`` (:data:`OSIRIS_FILES`): the inputs as juliet text
(``lc.txt``, ``rvs.txt``, ``priors.txt``, regressor files), ``fit.json`` (the
record and fingerprint of the fit), ``inputs.npz`` and ``priors.json`` (the
exact inputs, read by :meth:`fit.load`), ``posteriors.npz`` (the draws),
``posteriors.txt`` (juliet's ``posteriors.dat`` table),
``sampler_diagnostics.ecsv``, ``summary.ecsv``, ``derived_samples.npz`` (the draws
of the derived rows of the summary), ``sampler_state.pkl`` (the final state of
NUTS chains, continued by ``extend=True``), and while a run is unfinished
``checkpoint.pkl``.

Ported from jstark ``jstark/fitting/fit.py`` (``BroadbandFit``, commit 4b13bd2).
"""
import json
import os
import re
import warnings

import numpy as np

from .load import INPUT_FILES, load as _load
from .mapfit import MapFit
from .priors import lognormal_mean_sd
from .results import JaxResults
from .samplers import EVIDENCE_SAMPLERS, SAMPLERS, check_run, options_of, sampler_name
from .utils import b_to_inc, p2p_sigma, phase_curve_quantities, red_noise_beta, rho_to_ar

__all__ = ['fit', 'OSIRIS_FILES', 'osiris_files']

#: every file osiris writes into an output folder (``overwrite=True`` removes them)
OSIRIS_FILES = tuple(INPUT_FILES.values()) + (
    'fit.json', 'inputs.npz', 'priors.json', 'posteriors.npz', 'posteriors.txt',
    'sampler_diagnostics.ecsv', 'summary.ecsv', 'noise.ecsv', 'rv_noise.ecsv', 'checkpoint.pkl',
    'checkpoint.pkl.tmp', 'model_comparison.json', 'residuals.npz', 'derived_samples.npz',
    'sampler_state.pkl', 'sampler_state.pkl.tmp', 'posteriors.npz.tmp')
#: draws of the derived quantities of :meth:`fit.summary`
DERIVED_FILE = 'derived_samples.npz'
RECORD = 'fit.json'
#: fit options that change the model (juliet's)
MODEL_OPTIONS = ('light_travel_delay', 'stellar_radius', 'ecclim', 'pl', 'pu', 'ta')
# juliet.fit options without a meaning here
_JULIET_OPTIONS = ('nthreads', 'use_dynesty', 'dynamic', 'dynesty_bound', 'dynesty_sample',
                   'dynesty_nthreads', 'dynesty_n_effective', 'dynesty_use_stop', 'dynesty_use_pool',
                   'delta_z_lim', 'n_iter', 'nwalkers', 'nburnin', 'emcee_factor', 'ecclim_lc',
                   'bound', 'sample', 'use_ultranest', 'pool', 'maxiter', 'maxcall', 'n_effective',
                   'use_stop', 'dlogz_init', 'nlive_init', 'nlive_batch', 'maxbatch',
                   'flat_posterior', 'nested_sampler')
# juliet.fit options of its kelp phase curves, and what replaces them
_JULIET_KELP = {
    'kelp_filt_wav': "load(filters={instrument: (wavelength_m, transmission)})",
    'kelp_filt_trans': "load(filters={instrument: (wavelength_m, transmission)})",
    'stellar_teff': "a prior on 'teff'",
    'kelp_ntheta': 'nothing: the thermal integral is a fixed Gauss-Legendre quadrature',
    'kelp_nphi': 'nothing: the thermal integral is a fixed Gauss-Legendre quadrature',
    'kelp_refl_interpolation_knots': 'nothing: the models are evaluated on a fixed phase grid',
    'kelp_thm_interpolation_knots': 'nothing: the models are evaluated on a fixed phase grid',
}


def osiris_files(folder):
    """The osiris files present in ``folder`` (paths)."""
    if folder is None or not os.path.isdir(folder):
        return []
    return [os.path.join(folder, f) for f in OSIRIS_FILES if os.path.isfile(os.path.join(folder, f))]


def _jsonable(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, (str, int, float, bool, type(None), list, tuple, dict)):
        return v
    return repr(v)


class fit(MapFit):
    """A finished fit: posterior draws, models and result methods.

    Made by :meth:`osiris.load.fit` or :meth:`fit.load`.

    Attributes
    ----------
    posteriors : dict
        juliet's dict: ``{'posterior_samples': {name: array, 'loglike': array}}``
        and, for nested sampling and SMC, ``lnZ``, ``lnZerr``.
    lc, rv : LCModel, RVModel or None
        ``lc.evaluate(instrument, ...)``, ``rv.evaluate(instrument, ...)``
        (juliet's arguments; :mod:`osiris.evaluate`).
    results : osiris.results.JaxResults
        The chains, sampler statistics and settings.
    model : osiris.models.JaxModel
    dataset : osiris.load
    sampler, out_folder, record
    """

    def __init__(self, dataset, sampler='blackjax-nuts', overwrite=False, extend=False, **options):
        res = self._prepare(dataset, sampler, overwrite, options, extend=extend)
        new = res is None
        if new:
            from .samplers import run_sampler
            earlier, state = self._extends or (None, None)
            res = run_sampler(self.model, self.sampler, checkpoint=self.out_folder, extend=state,
                              **self.options)
            if earlier is not None:
                res = earlier.extended(res)
        self._finish(res, new)

    def _prepare(self, dataset, sampler, overwrite, options, extend=False):
        """Everything before sampling: options, model, folder and inputs. Returns the
        results of an identical finished fit in ``out_folder``, or None."""
        if getattr(dataset, 'forward', False):
            raise ValueError('This dataset has times but no data (a forward-model dataset): use '
                             'generate_forward_model(), or give y_lc / y_rv to fit.')
        name = sampler_name(sampler)
        if name is None:
            raise ValueError(f'Unknown sampler {sampler!r} (available: {list(SAMPLERS)}).')
        options = dict(options)
        juliet = sorted(k for k in options if k in _JULIET_OPTIONS or k.startswith('dynesty_'))
        if juliet:
            raise TypeError(f'{juliet}: juliet sampler options, not used by osiris ({name} takes '
                            f'{sorted(check_run(name, {})[1])}).')
        kelp = sorted(k for k in options if k in _JULIET_KELP)
        if kelp:
            raise TypeError('; '.join(f'{k} is a juliet option; osiris takes {_JULIET_KELP[k]}' for k in kelp)
                            + '.')
        if name == 'blackjax-nss' and 'n_live_points' in options:      # juliet's name
            options.setdefault('nlive', options.pop('n_live_points'))
        model_opts = {k: options.pop(k) for k in MODEL_OPTIONS if k in options}
        if dataset.rvs and model_opts.get('ta') is None:
            tr = np.concatenate([v['t'] for v in dataset.rvs.values()])
            model_opts['ta'] = float(0.5 * (tr.min() + tr.max()))     # decision D6
        model_opts = {k: v for k, v in model_opts.items() if v is not None}
        # errors (unknown options, missing priors) before the folder is touched
        _, full = check_run(name, options)
        if extend:
            if name in EVIDENCE_SAMPLERS:
                raise ValueError(f'extend=True continues NUTS chains; {name} has none (raise nlive or '
                                 'nparticles instead).')
            if overwrite:
                raise ValueError('extend=True keeps the earlier draws, overwrite=True deletes them: give one.')
            if dataset.out_folder is None:
                raise ValueError('extend=True continues the run saved in out_folder: give load() one.')
            if 'nsamples' not in options:
                raise ValueError('extend=True needs nsamples, the total number of draws per chain (the '
                                 'earlier ones included).')
        self._extends = None                   # (results, state) of the finished run to continue
        self.dataset, self.sampler, self.record = dataset, name, None
        self.out_folder, self.verbose = dataset.out_folder, dataset.verbose
        self.model_options = model_opts
        self.options = options
        fingerprint = dataset.fingerprint(model_opts)
        self._setup_eigenmaps(model_opts, fingerprint)      # the eigenmaps are part of the model
        self.model = dataset.model(**model_opts)
        res = None
        if self.out_folder is not None:
            self._check_folder(overwrite, fingerprint)
            if extend and JaxResults.exists(self.out_folder):
                res = self._extension(full['nsamples'])
                self._write_inputs(fingerprint)
                return res
            _, full = check_run(name, options, self.model.prior_set.ndim)
            res = self._existing_results(full)      # its errors before the record is rewritten
            self._write_inputs(fingerprint)
        return res

    # ------------------------------------------------------------------
    # Folder
    # ------------------------------------------------------------------
    def _check_folder(self, overwrite, fingerprint):
        """Refuse a folder that holds a different fit; ``overwrite=True`` removes every
        osiris file of an earlier fit."""
        files = osiris_files(self.out_folder)
        rec = os.path.join(self.out_folder, RECORD)
        if not files:
            return
        if not overwrite:
            if not os.path.isfile(rec):
                return                         # inputs written by load(): no fit yet
            with open(rec) as f:
                same = json.load(f).get('fingerprint') == fingerprint
            if same:
                return
            raise RuntimeError(f'{self.out_folder} holds a different fit (data, regressors, priors or '
                               'model options changed): use another out_folder, or overwrite=True to '
                               'delete it and fit again.')
        for f in files:
            os.remove(f)
        if self.verbose:
            print(f'Removed {len(files)} files of the earlier fit in {self.out_folder}')

    def _write_inputs(self, fingerprint):
        ds = self.dataset
        ds.save(self.out_folder)
        arrays = {}
        for n, d in ds.data.items():
            for k in ('t', 'y', 'e', 'X', 'G', 'N', 'ramp_x'):
                if d.get(k) is not None:
                    arrays[f'{n}__{k}'] = np.asarray(d[k])
            arrays[f'{n}__index'] = ds.index_lc[n]
        for n, v in ds.rvs.items():
            for k in ('t', 'rv', 'err', 'X', 'G', 'N'):
                if v.get(k) is not None:
                    arrays[f'rv:{n}__{k}'] = np.asarray(v[k])
            arrays[f'rv:{n}__index'] = ds.index_rv[n]
        for n, (w, r) in getattr(ds, 'filters', {}).items():
            arrays[f'filter:{n}__wavelength'], arrays[f'filter:{n}__transmission'] = w, r
        np.savez(os.path.join(self.out_folder, 'inputs.npz'), **arrays)
        pri = {k: dict(distribution=p['distribution'],
                       hyperparameters=np.asarray(p['hyperparameters'], float).tolist())
               for k, p in ds.priors.items()}
        with open(os.path.join(self.out_folder, 'priors.json'), 'w') as f:
            json.dump(pri, f, indent=1)
        from . import __version__
        from .models.systematics import _describe_function
        rec = dict(fingerprint=fingerprint, osiris=__version__, sampler=self.sampler,
                   options={k: _jsonable(v) for k, v in self.options.items()},
                   model_options=self.model_options, lognormal_priors='mean_sd',
                   ld_laws=ds._ld_string(), supersample=ds.supersample, groups=ds.groups,
                   aliases=ds.aliases, planet_map={k: m.spec() for k, m in ds.planet_maps.items()},
                   non_linear={n: dict(zip(('function', 'source'), _describe_function(nl['function'])),
                                       multiplicative=nl['multiplicative'],
                                       regressor='time' if nl['regressor'] is None else 'array')
                               for n, nl in ds.non_linear.items()},
                   extra_loglikelihood=None if getattr(ds, 'extra_loglikelihood', None) is None else
                   dict(zip(('function', 'source'), _describe_function(ds.extra_loglikelihood))),
                   lc={n: dict(n_fit=int(d['t'].size), linear=int(d['X'].shape[1]), gp='G' in d,
                               lm_stats=ds.lm_stats[n].tolist() if n in ds.lm_stats else None,
                               model=ds.models[n])
                       for n, d in ds.data.items()},
                   rv={n: dict(n_fit=int(v['t'].size), linear=int(v['X'].shape[1]), gp='G' in v,
                               lm_stats=ds.lm_stats[n].tolist() if n in ds.lm_stats else None)
                       for n, v in ds.rvs.items()})
        with open(os.path.join(self.out_folder, RECORD), 'w') as f:
            json.dump(rec, f, indent=1, default=_jsonable)
        self.record = rec

    def _existing_results(self, full_options):
        """The finished run in ``out_folder``, with its options in ``options`` (a warning names
        the given ones that differ); None without one. Raises for the finished run of another
        sampler and for an unfinished run of other options."""
        from .samplers.checkpoint import Checkpoint, ignored_options
        if JaxResults.exists(self.out_folder):
            res = JaxResults.load(self.out_folder)
            if res.sampler != self.sampler or res.names != self.model.prior_set.free:
                raise RuntimeError(f'{self.out_folder} holds a finished {res.sampler} run: load it with '
                                   f'sampler={res.sampler!r}, use another out_folder for {self.sampler}, or '
                                   'overwrite=True to delete it and fit again.')
            ignored = ignored_options(res.settings, self.options)
            self.options = {k: v for k, v in res.settings.items() if k in options_of(self.sampler)}
            if ignored:
                warnings.warn(f'Loaded the finished {self.sampler} fit from {self.out_folder}, which was run '
                              'with other options: '
                              + ', '.join(f'{k}={res.settings[k]!r} (not {v!r})' for k, v in ignored.items())
                              + '. Nothing was sampled; overwrite=True fits again'
                              + ('' if self.sampler in EVIDENCE_SAMPLERS else ', extend=True adds draws') + '.')
            elif self.verbose:
                print(f'Loaded the finished {self.sampler} fit from {self.out_folder} '
                      '(overwrite=True to fit again)')
            return res
        ck = Checkpoint(self.out_folder, self.sampler, full_options)
        if ck.exists():
            ck.check()                         # an unfinished run of other options: error
            if self.verbose:
                print(f'Continuing the unfinished {self.sampler} run saved in {ck.path}')
        return None

    def _extension(self, nsamples):
        """``extend=True`` on a finished run: its results if every chain has ``nsamples``
        draws already, else None, with the run in ``_extends`` and its options in ``options``.
        Raises, before anything is written, when the run cannot be continued."""
        from .samplers.checkpoint import Checkpoint, changed_options, load_state
        folder, given = self.out_folder, self.options
        talk = self.verbose or given.get('progress', True)
        res = JaxResults.load(folder)
        if res.sampler != self.sampler or res.names != self.model.prior_set.free:
            raise RuntimeError(f'{folder} holds a finished {res.sampler} run: extend it with '
                               f'sampler={res.sampler!r}, or use another out_folder.')
        if res.ndraws >= nsamples:
            self.options = {k: v for k, v in res.settings.items() if k in options_of(self.sampler)}
            if talk:
                print(f'Loaded the finished {self.sampler} fit from {folder}: it has {res.ndraws} draws per '
                      f'chain already (nsamples={nsamples} is the total, earlier draws included)')
            return res
        state = load_state(folder, self.sampler, res.ndraws)
        full = dict(state['options'], **given)
        changed = changed_options(state, check_run(self.sampler, full, self.model.prior_set.ndim)[1])
        if changed:
            raise ValueError(f'extend=True continues the run in {folder} with its own options: '
                             + ', '.join(f'{k} was {state["options"][k]!r}' for k in changed)
                             + '. Leave them out, or fit again in another out_folder.')
        self.options = full
        ck = Checkpoint(folder, self.sampler, check_run(self.sampler, full, self.model.prior_set.ndim)[1])
        if ck.exists():
            ck.check(discard=f'delete {ck.path} (the finished draws stay)')
        if talk:
            print(f'Extending the {self.sampler} run in {folder} from {res.ndraws} to {nsamples} draws per '
                  'chain' + (', from its checkpoint' if ck.exists() else ''))
        self._extends = (res, state)
        return None

    def _finish(self, res, new):
        self._apply_positivity(res)           # positive='reject' maps: drop negative maps (once)
        self.results = res
        self._evaluator = None
        self._map_cache = None
        if new and self.out_folder is not None:
            from .samplers.checkpoint import Checkpoint, save_state
            tab = res.save(self.out_folder)
            save_state(self.out_folder, res.state)
            Checkpoint(self.out_folder, self.sampler, {}).remove()      # the run is saved
        else:
            tab = None
        if new:
            report = res.report(tab).split('\n')
            if self.verbose:
                print(report[0])
            for line in report[1:]:
                warnings.warn(line.replace('WARNING: ', ''))
        from .evaluate import LCModel, RVModel
        self.lc = LCModel(self) if self.model.names else None
        self.rv = RVModel(self) if self.model.rv_names else None
        if self.out_folder is not None:
            try:
                if new or not os.path.isfile(os.path.join(self.out_folder, 'posteriors.txt')):
                    self._write_posteriors_text()
                self.summary(save=True)
            except Exception as exc:           # the fit itself is saved; do not lose it
                warnings.warn(f'Could not write the posterior tables: {exc}')

    def _write_posteriors_text(self):
        from .io import posteriors_to_text
        res = self.results
        head = [f'# {self.sampler}: {res.nchains} chains x {res.ndraws} draws']
        if res.lnZ is not None:
            head.append(f'# lnZ = {res.lnZ:.4f} +- {res.lnZerr:.4f}')
        with open(os.path.join(self.out_folder, 'posteriors.txt'), 'w') as f:
            f.write('\n'.join(head) + '\n' + posteriors_to_text(
                dict(self.posteriors['posterior_samples']), self.priors, self.model.pl, self.model.pu))

    # ------------------------------------------------------------------
    # Reloading
    # ------------------------------------------------------------------
    @classmethod
    def load(cls, out_folder, non_linear_functions=None, extra_loglikelihood=None, verbose=False):
        """Reload a finished fit from its folder (no dataset object needed).

        A fit with non-linear functions needs them again
        (``non_linear_functions={instrument: function}``, or juliet's dicts), and
        a fit with an ``extra_loglikelihood`` needs it again; only their source is
        stored, to warn when a function differs.
        """
        from .models.systematics import _describe_function
        folder = os.path.abspath(str(out_folder))
        rp = os.path.join(folder, RECORD)
        if not os.path.isfile(rp):
            raise FileNotFoundError(f'{folder} holds no osiris fit (no {RECORD}).')
        with open(rp) as f:
            rec = json.load(f)
        if not JaxResults.exists(folder):
            raise FileNotFoundError(f'{folder} holds no finished fit (no posteriors.npz): load() only '
                                    'reads results; use dataset.fit() to run it.')
        with open(os.path.join(folder, 'priors.json')) as f:
            priors = json.load(f)
        if rec.get('lognormal_priors') != 'mean_sd':
            for p in priors.values():
                if str(p['distribution']).lower() == 'lognormal':
                    p['hyperparameters'] = list(lognormal_mean_sd(*p['hyperparameters']))
        stored = rec.get('non_linear') or {}
        given = dict(non_linear_functions or {})
        given = {n: (f['function'] if isinstance(f, dict) else f) for n, f in given.items()}
        if set(given) != set(stored):
            raise ValueError(f'This fit has non-linear functions for {sorted(stored)} (got '
                             f'{sorted(given)}): pass them as fit.load(..., '
                             'non_linear_functions={instrument: function}).')
        for n, f in given.items():
            if list(_describe_function(f)) != [stored[n]['function'], stored[n]['source']]:
                warnings.warn(f'The non-linear function of {n} differs from the one that was fitted '
                              f'(see {RECORD}).')
        from .models.model import _extra_function
        extra, stored_extra = _extra_function(extra_loglikelihood), rec.get('extra_loglikelihood')
        if (extra is None) != (stored_extra is None):
            raise ValueError('This fit ' + ('has an extra_loglikelihood: pass it as fit.load(..., '
                                            'extra_loglikelihood=f).' if extra is None else
                                            'has no extra_loglikelihood.'))
        if extra is not None and list(_describe_function(extra)) != [stored_extra['function'],
                                                                      stored_extra['source']]:
            warnings.warn(f'The extra_loglikelihood differs from the one that was fitted (see {RECORD}).')
        ds = _load.__new__(_load)
        ds.extra_loglikelihood = extra
        ds.verbose, ds.out_folder, ds.input_folder = verbose, folder, None
        ds.priors, ds.aliases = priors, rec.get('aliases') or {}
        ds.groups = rec.get('groups') or {}
        ld = rec.get('ld_laws', 'quadratic')
        ds.ld_laws = ld
        ds.supersample = {k: tuple(v) for k, v in (rec.get('supersample') or {}).items()}
        from .maps import EclipseMap
        ds.planet_maps = {k: EclipseMap.from_spec(v) for k, v in (rec.get('planet_map') or {}).items()}
        insts = dict(rec['lc'], **(rec.get('rv') or {}))
        ds.standardise_lm = any(v.get('lm_stats') is not None for v in insts.values())
        ds.lm_stats = {n: np.asarray(v['lm_stats']) for n, v in insts.items()
                       if v.get('lm_stats') is not None}
        ds.models = {n: v.get('model') for n, v in rec['lc'].items()}
        ds.inames_lc, ds.inames_rv = list(rec['lc']), list(rec.get('rv') or {})
        ds.data = {n: {} for n in ds.inames_lc}
        ds.rvs = {n: {} for n in ds.inames_rv}
        ds.index_lc, ds.index_rv = {}, {}
        filters = {}
        with np.load(os.path.join(folder, 'inputs.npz')) as z:
            for k in z.files:
                n, q = k.split('__', 1)
                if n.startswith('filter:'):
                    filters.setdefault(n[7:], {})[q] = z[k]
                elif n.startswith('rv:'):
                    if q == 'index':
                        ds.index_rv[n[3:]] = z[k]
                    else:
                        ds.rvs[n[3:]][q] = z[k]
                elif q == 'index':
                    ds.index_lc[n] = z[k]
                else:
                    ds.data[n][q] = z[k]
        ds.filters = {n: (v['wavelength'], v['transmission']) for n, v in filters.items()}
        ds.non_linear = {n: dict(function=f, multiplicative=stored[n]['multiplicative'],
                                 regressor=None if stored[n].get('regressor') == 'time'
                                 else (ds.data.get(n) or ds.rvs[n])['N'])
                         for n, f in given.items()}
        self = cls.__new__(cls)
        res = JaxResults.load(folder)          # the sampler of the draws, whatever the record says
        self.dataset, self.sampler, self.record = ds, res.sampler, rec
        self.out_folder, self.verbose = folder, verbose
        self.model_options = dict(rec.get('model_options') or {})
        self.options = dict(rec.get('options') or {})
        self.model = ds.model(**self.model_options)
        self._finish(res, new=False)
        return self

    # ------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------
    @property
    def priors(self):
        return self.dataset.priors

    @property
    def posteriors(self):
        """juliet's posterior dict (``posterior_samples``, and ``lnZ``, ``lnZerr`` for
        nested sampling). With TTVs, ``posterior_samples`` also has juliet's derived
        samples: the transit times ``T_p<i>_<inst>_<n>`` of ``dt_`` priors, ``P_`` and
        ``t0_`` of ``T_`` priors."""
        out = self.results.posteriors
        if self.model.ttv:
            post = out['posterior_samples']
            post.update(self.model.derived_samples(post))
        return out

    def _derived_names(self):
        """Names of the derived samples in :attr:`posteriors` (TTVs)."""
        if not self.model.ttv:
            return set()
        post = {k: np.zeros(1) for k in self.results.names}
        return set(self.model.derived_samples(post))

    @property
    def evaluator(self):
        """Posterior models of the fit (:class:`osiris.evaluate.JaxEvaluator`)."""
        if self._evaluator is None:
            from .evaluate import JaxEvaluator
            self._evaluator = JaxEvaluator(self.model, self.results, index=self.dataset.index_lc)
        return self._evaluator

    @property
    def jax_model(self):
        return self.model

    @property
    def planet_maps(self):
        return self.dataset.planet_maps

    def values(self, name):
        """Posterior samples of ``name`` (group names allowed), its fixed value, or None."""
        post = self.posteriors['posterior_samples']
        name = self.dataset.aliases.get(name, name)
        if name in post:
            return np.asarray(post[name])
        p = self.priors.get(name)
        if p is not None and str(p['distribution']).lower() == 'fixed':
            return np.atleast_1d(float(np.atleast_1d(p['hyperparameters'])[0]))
        return None

    def diagnostics(self):
        """Sampler convergence per parameter (R-hat, ESS; :meth:`JaxResults.diagnostics`)."""
        return self.results.diagnostics()

    def report(self):
        """One paragraph on the run, with warnings where convergence is doubtful."""
        return self.results.report()

    def derived_samples(self, nsamples=None):
        """Posterior draws of the derived quantities of :meth:`summary`, in its units.

        Returns a dict like ``<out_folder>/derived_samples.npz``: ``{name: draws}``,
        each aligned with the posterior draws (``posteriors['posterior_samples']``,
        the kept draws of :meth:`osiris.results.JaxResults.flat`), except the quantities
        of physical phase curves and maps, computed on a subset of the draws: for those
        ``index__<name>`` holds the positions of their draws among the posterior draws.

        Derived: transit times of ``dt_`` TTV priors, period and time of transit of
        ``T_`` TTV priors, transit depth ``(Rp/R*)^2`` and eclipse depth (ppm), for
        catwoman radii the limb depths and their difference (:meth:`_catwoman_draws`), ``a/R*``
        from ``rho``, the inclination, eccentricity and omega from other
        parametrisations, and for a Cowan & Agol phase curve the nightside
        flux, maximum, minimum and peak-to-peak amplitude (ppm) and the phase
        offsets of the maximum and minimum (degrees, positive = eastward;
        :meth:`phase_curve`); for the physical phase curves the same per planet
        and instrument, with the dayside flux and the quantities of each model
        (albedos, phase integrals, ...; :meth:`phase_curve_samples`), and for planet maps
        the quantities of :meth:`osiris.maps.MapPosterior.summary`.

        Parameters
        ----------
        nsamples : int or None
            Draws for the physical phase curves and maps. None: 4000 and 2000 (as in the
            summary); a number gives both the same draws, so one index for all of them
            (:meth:`osiris.evaluate.JaxEvaluator.draw_index`).
        """
        post = self.posteriors['posterior_samples']
        out = {}

        def add(name, v, idx=None):
            out[name] = np.asarray(v, float)
            if idx is not None:
                out[f'index__{name}'] = idx

        ttv = self._derived_names()
        for k in post:
            if k in ttv:
                add(k, post[k])
        planets = sorted({k.split('_')[1] for k in list(post) + list(self.priors)
                          if len(k.split('_')) > 1 and k.split('_')[1][:1] == 'p'
                          and k.split('_')[1][1:].isdigit()}, key=lambda s: int(s[1:]))
        for k in list(post):
            parts = k.split('_')
            if parts[0] == 'p':
                add('depth_' + '_'.join(parts[1:]) + '_ppm', np.asarray(post[k]) ** 2 * 1e6)
            if parts[0] == 'fp':
                add(k + '_ppm', np.asarray(post[k]) * 1e6)
        for row in self._catwoman_draws():
            add(*row)
        for pl in planets:
            per, rho = self.values(f'P_{pl}'), self.values('rho')
            a = self.values(f'a_{pl}')
            if a is None and rho is not None and per is not None:
                a = rho_to_ar(rho, per)
                if np.size(a) > 1:
                    add(f'a_{pl}', a)
            b = self.values(f'b_{pl}')
            if a is not None and b is not None and (np.size(a) > 1 or np.size(b) > 1):
                ecc, om = self._eccentricity(pl)
                inc = b_to_inc(b, a, ecc=0. if ecc is None else ecc, omega=90. if om is None else om)
                add(f'inc_{pl}', inc)
            if self.values(f'ecc_{pl}') is None:
                for k, v in zip(('ecc', 'omega'), self._eccentricity(pl)):
                    if np.size(v) > 1:
                        add(f'{k}_{pl}', v)
        pc = {} if nsamples is None else dict(nsamples=nsamples)
        for row in self._phase_curve_draws(**pc) + self._map_draws(**pc):
            add(*row)
        return out

    def summary(self, save=True):
        """Table of parameters: fitted (median and 68% interval), fixed and derived
        (:meth:`derived_samples`). Saved to ``<out_folder>/summary.ecsv``, and the draws
        of the derived rows to ``<out_folder>/derived_samples.npz`` (the dict of
        :meth:`derived_samples`).
        """
        from astropy.table import Table
        post = self.posteriors['posterior_samples']

        def q(v):
            lo, md, hi = np.percentile(v, [15.865, 50., 84.135])
            return md, hi - md, md - lo

        der = self.derived_samples()
        ttv = self._derived_names()
        rows = [(k, *q(np.asarray(v)), 'fitted') for k, v in post.items()
                if k not in ('unnamed', 'loglike') and k not in ttv]
        rows += [(k, *q(der[k]), 'derived') for k in post if k in ttv]
        for k, p in self.priors.items():
            if str(p['distribution']).lower() == 'fixed' and k not in post:
                rows.append((k, float(np.atleast_1d(p['hyperparameters'])[0]), 0., 0., 'fixed'))
        rows += [(k, *q(v), 'derived') for k, v in der.items()
                 if k not in ttv and not k.startswith('index__')]
        tab = Table(rows=rows, names=('name', 'median', 'err_plus', 'err_minus', 'kind'),
                    dtype=(str, float, float, float, str))
        if self.results.lnZ is not None:
            tab.meta['lnZ'], tab.meta['lnZerr'] = float(self.results.lnZ), float(self.results.lnZerr)
        tab.meta['sampler'] = self.sampler
        if self.results.keep is not None:
            tab.meta['positive_kept'] = self.results.nkept / self.results.keep.size
        if save and self.out_folder is not None:
            tab.write(os.path.join(self.out_folder, 'summary.ecsv'), overwrite=True)
            np.savez(os.path.join(self.out_folder, DERIVED_FILE), **der)
        return tab

    def _catwoman_draws(self):
        """Derived ``(name, draws)`` of catwoman radii ``p1_<sfx>``, ``p2_<sfx>`` (Espinoza & Jones 2021):
        the depth of each limb ``depth1/2 = p1^2/2, p2^2/2``, the total (area-equivalent)
        depth ``depth = depth1 + depth2``, ``ddepth = depth2 - depth1`` (their Delta delta:
        morning minus evening limb for phi = 90) in ppm, and ``dp = p1 - p2``."""
        rows = []
        post = self.posteriors['posterior_samples']
        sfxs = sorted({k[3:] for k in list(post) + list(self.priors) if k[:3] in ('p1_', 'p2_')
                       and re.fullmatch(r'p\d+', k.split('_')[1])})
        for sfx in sfxs:
            if f'p1_{sfx}' not in post and f'p2_{sfx}' not in post:
                continue
            p1, p2 = self.values(f'p1_{sfx}'), self.values(f'p2_{sfx}')
            if p1 is None or p2 is None:
                continue
            n = max(np.size(p1), np.size(p2))
            p1, p2 = np.broadcast_to(p1, (n,)), np.broadcast_to(p2, (n,))
            d1, d2 = 0.5 * p1 ** 2 * 1e6, 0.5 * p2 ** 2 * 1e6
            rows += [(f'depth_{sfx}_ppm', d1 + d2), (f'depth1_{sfx}_ppm', d1),
                     (f'depth2_{sfx}_ppm', d2), (f'ddepth_{sfx}_ppm', d2 - d1),
                     (f'dp_{sfx}', p1 - p2)]
        return rows

    def _eccentricity(self, planet):
        """Eccentricity and omega (degrees) of a planet in any parametrisation, or
        (None, None)."""
        ecc, om = self.values(f'ecc_{planet}'), self.values(f'omega_{planet}')
        if ecc is not None:
            return ecc, om
        for c, s, power in (('secosomega', 'sesinomega', 2), ('ecosomega', 'esinomega', 1)):
            c, s = self.values(f'{c}_{planet}'), self.values(f'{s}_{planet}')
            if c is not None and s is not None:
                return np.sqrt(c ** 2 + s ** 2) ** power, np.degrees(np.arctan2(s, c))
        return None, None

    def phase_curve(self, suffix='_p1'):
        """Posterior samples of the Cowan & Agol phase-curve quantities
        (:func:`osiris.utils.phase_curve_quantities`) for the priors ``C1<suffix>`` ...
        (``'_p1'`` or ``'_p1_MIRI'``), or None if the fit has no such phase curve."""
        vals = [self.values(c + suffix) for c in ('fp', 'C1', 'D1', 'C2', 'D2')]
        if vals[0] is None or vals[1] is None or vals[2] is None:
            return None
        vals = [np.zeros(1) if v is None else v for v in vals]
        n = max(np.size(v) for v in vals)
        vals = [np.broadcast_to(v, (n,)) if np.size(v) in (1, n) else v[:n] for v in vals]
        return phase_curve_quantities(*vals)

    def phase_curve_samples(self, planet='p1', instrument=None, nsamples=4000, ngrid=720):
        """Posterior of the phase curve of ``planet`` in the light curve ``instrument`` (its
        only one with a phase curve if None), for any model (sinusoidal, Cowan & Agol,
        Lambertian, kelp, Hu et al., and their sums): a dict of arrays with
        ``phase`` (orbital phase from the eclipse, :func:`osiris.utils.phase_grid`), ``flux``
        (``(ngrid, n)`` planet flux relative to the star, without the eclipse), the
        quantities of :func:`osiris.utils.curve_quantities` (``fday``, ``fnight``, ``fmax``,
        ``fmin``, ``amp``, ``offset``, ``offset_min``) and the derived quantities of the
        physical models (:meth:`osiris.models.JaxModel.phase_curve_parameters`), for
        ``nsamples`` draws (all if None)."""
        from .utils import curve_quantities
        names = [n for n in self.model.names if planet in self.model.phase_curve_planets(n)]
        if instrument is None:
            if len(names) != 1:
                raise ValueError(f'{planet} has phase curves in {names}: give instrument=.')
            instrument = names[0]
        if instrument not in names:
            raise ValueError(f'No phase curve of {planet} in {instrument!r} (phase curves: {names}).')
        phase, F, der = self.evaluator.phase_curve(instrument, planet, nsamples, ngrid)
        out = curve_quantities(F)
        out.update(der, phase=phase, flux=F)
        return out

    def _phase_curve_draws(self, nsamples=4000):
        """Derived ``(name, draws)`` of the Cowan & Agol phase curves (all draws) and
        ``(name, draws, index)`` of the physical ones (``nsamples`` draws, at ``index``)."""
        rows = []
        names = set(self.posteriors['posterior_samples']) | set(self.priors)
        physical = {(pp['tag'], n) for n in self.model.names for pp in self.model.config[n]['planets']
                    if pp.get('pc')}
        for sfx in sorted({k[len('C1'):] for k in names if k.split('_')[0] == 'C1'}):
            if tuple(sfx.split('_')[1:]) in physical:
                continue                       # reported with the physical model's rows
            pc = self.phase_curve(sfx)
            if pc is None or np.size(pc['fnight']) < 2:
                continue
            for k, label in (('fnight', 'fnight'), ('fmax', 'fmax'), ('fmin', 'fmin'), ('amp', 'pcamp')):
                rows.append((f'{label}{sfx}_ppm', pc[k] * 1e6))
            rows.append((f'pcoffset{sfx}_deg', pc['offset']))
            rows.append((f'pcoffmin{sfx}_deg', pc['offset_min']))
        idx = self.evaluator.draw_index(nsamples) if physical else None
        for tag, n in sorted(physical, key=lambda x: (self.model.names.index(x[1]), x[0])):
            pc = self.phase_curve_samples(tag, n, nsamples=nsamples)
            sfx = f'_{tag}_{n}'
            for k, label in (('fday', 'fday'), ('fnight', 'fnight'), ('fmax', 'fmax'), ('fmin', 'fmin'),
                             ('amp', 'pcamp')):
                rows.append((f'{label}{sfx}_ppm', pc[k] * 1e6, idx))
            rows.append((f'pcoffset{sfx}_deg', pc['offset'], idx))
            rows.append((f'pcoffmin{sfx}_deg', pc['offset_min'], idx))
            for k in sorted(self.model.phase_curve_parameters(
                    self.evaluator.median_params(), n, tag)):
                rows.append((f'{k}{sfx}' + ('_deg' if k.startswith(('hu_xi', 'kelpinh_x')) else ''),
                             pc[k], idx))
        return rows

    def planet_map(self, planet='p1', instrument=None, nsamples=2000, step=2.):
        """Posterior of a fitted planet map (:class:`osiris.maps.MapPosterior`)."""
        from .maps import map_from_fit
        key = (planet, instrument, nsamples, step)
        if self._map_cache is None or self._map_cache[0] is not self.results:
            self._map_cache = (self.results, {})
        if key not in self._map_cache[1]:
            self._map_cache[1][key] = map_from_fit(self, planet=planet, dataset=instrument,
                                                   nsamples=nsamples, step=step)
        return self._map_cache[1][key]

    def thermal_map_datasets(self, planet='p1'):
        """Datasets with a kelp thermal phase curve of ``planet`` (they have a temperature
        map, :meth:`temperature_map`)."""
        return [n for n in self.model.names for pp in self.model.config[n]['planets']
                if pp['tag'] == planet and any(c['kind'] == 'kelp_thermal' for c in pp.get('pc', ()))]

    def temperature_map(self, planet='p1', instrument=None, nsamples=2000, step=2.):
        """Posterior of the temperature map of kelp's thermal phase curve of ``planet`` in
        dataset ``instrument`` (its only dataset with one if None):
        :class:`osiris.maps.TemperatureMapPosterior` of ``nsamples`` draws (the draws of
        :meth:`osiris.evaluate.JaxEvaluator.draws`) on a ``step``-degree grid."""
        import jax
        import jax.numpy as jnp
        from .maps import TemperatureMapPosterior
        names = self.thermal_map_datasets(planet)
        if instrument is None:
            if len(names) != 1:
                raise ValueError(f'{planet} has kelp thermal phase curves in {names}: give instrument=.'
                                 if names else f'This fit has no kelp thermal phase curve of {planet}.')
            instrument = names[0]
        if instrument not in names:
            raise ValueError(f'No kelp thermal phase curve of {planet} in {instrument!r} (they are in {names}).')
        key = ('temperature', planet, instrument, nsamples, step)
        if self._map_cache is None or self._map_cache[0] is not self.results:
            self._map_cache = (self.results, {})
        if key not in self._map_cache[1]:
            m = self.model
            pp = next(q for q in m.config[instrument]['planets'] if q['tag'] == planet)
            c = next(c for c in pp['pc'] if c['kind'] == 'kelp_thermal')

            def args(q):
                pv = m.params(q)
                n = {k: pv[v] for k, v in c['names'].items()}
                a = m._eclipse_frame(pv, pp)[1]
                return jnp.stack([jnp.radians(n['hotspotoff']), n['wdrag'], n['alpha'], n['cml11'], n['teff'],
                                  a, n['fprime']])

            x = jnp.asarray(self.evaluator.draws(nsamples))
            self._map_cache[1][key] = TemperatureMapPosterior(np.asarray(jax.jit(jax.vmap(args))(x)), step=step)
        return self._map_cache[1][key]

    def _map_draws(self, nsamples=2000):
        """Derived ``(name, draws, index)`` of the planet maps (``nsamples`` draws, at
        ``index``), in the units of :meth:`osiris.maps.MapPosterior.summary`."""
        rows = []
        idx = self.evaluator.draw_index(nsamples) if self.planet_maps else None
        for pl in sorted(self.planet_maps):
            s = self.planet_map(pl, nsamples=nsamples).quantities
            for k, label, unit in (('fday', 'fday', 'ppm'), ('fnight', 'fnight', 'ppm'),
                                   ('fmax', 'fmax', 'ppm'), ('fmin', 'fmin', 'ppm'),
                                   ('amp', 'pcamp', 'ppm'), ('offset', 'pcoffset', 'deg'),
                                   ('offset_min', 'pcoffmin', 'deg'), ('hotspot_lon', 'hotspot_lon', 'deg'),
                                   ('hotspot_lat', 'hotspot_lat', 'deg'),
                                   ('hotspot_lonmean', 'hotspot_lonmean', 'deg'),
                                   ('map_min', 'map_min', 'ppm'), ('map_negfrac', 'map_negfrac', '')):
                rows.append((f'{label}_{pl}' + (f'_{unit}' if unit else ''),
                             np.asarray(s[k]) * (1e6 if unit == 'ppm' else 1.), idx))
        return rows

    def plots(self, N=1000):
        """Plots of this fit (:class:`osiris.plots.Plots`), with ``N`` posterior draws for
        the models."""
        from .plots import Plots
        return Plots(self, N)

    def residuals(self, instrument, nsamples=1000, components=False):
        """Data, median model and residuals of one light-curve instrument, sorted in time.

        Returns a dict with ``t``, ``y``, ``err``, ``model`` (full model with the GP
        prediction), ``resid`` and ``index`` (positions in the input arrays). With
        ``components=True`` also ``planet`` (the planet model alone, 1 out of
        transit and eclipse) and ``detrended`` (``y - model + planet``).
        """
        if instrument not in self.model.names:
            raise ValueError(f'No light curve {instrument!r} in this fit ({self.model.names}).')
        ev = self.evaluator
        t, y, e = ev.data(instrument)
        r = ev.lc(instrument, nsamples=nsamples, components=components)
        m = r['model']
        i = np.argsort(t, kind='stable')
        out = dict(t=t[i], y=y[i], err=e[i], model=m[i], resid=(y - m)[i],
                   index=np.asarray(self.dataset.index_lc[instrument])[i])
        if components:
            out['planet'] = r['planet'][i]
            out['detrended'] = (y - m + r['planet'])[i]
        return out

    def noise(self, bins=(8, 16, 32, 64, 128), save=True):
        """Noise of the residuals per light-curve instrument.

        Columns: number of points, point-to-point scatter of the residuals
        (ppm), median error (ppm), fitted jitter ``sigma_w`` (ppm), the ratios
        ``p2p / err`` and ``p2p / sqrt(err^2 + sigma_w^2)``, and the red-noise
        factor beta for each bin size (1 = white noise). Saved to
        ``<out_folder>/noise.ecsv``.
        """
        from astropy.table import Table
        rows = []
        for n in self.model.names:
            r = self.residuals(n)
            p2p = p2p_sigma(r['resid'])
            err = np.median(r['err'])
            sw = self.values(self.model.config[n]['sigma_w'])
            sw = 0. if sw is None else float(np.median(sw)) * 1e-6
            _, beta = red_noise_beta(r['resid'], bins)
            rows.append([n, r['t'].size, p2p * 1e6, err * 1e6, sw * 1e6, p2p / err,
                         p2p / np.sqrt(err ** 2 + sw ** 2)] + list(beta))
        names = ['instrument', 'n', 'p2p_ppm', 'err_ppm', 'sigma_w_ppm', 'p2p_over_err',
                 'p2p_over_total'] + [f'beta_{b}' for b in bins]
        tab = Table(rows=rows, names=names)
        if save and self.out_folder is not None:
            tab.write(os.path.join(self.out_folder, 'noise.ecsv'), overwrite=True)
        return tab

    def rv_residuals(self, instrument, nsamples=1000):
        """Radial velocities, median model and residuals of one RV instrument, sorted in
        time: ``t``, ``rv``, ``err``, ``model`` (offset, trend, Keplerians, linear model and
        the GP prediction), ``resid``, ``index`` (positions in the input arrays); with a GP
        also ``gp`` (its median prediction)."""
        if instrument not in self.model.rv_names:
            raise ValueError(f'No RV instrument {instrument!r} in this fit ({self.model.rv_names}).')
        t, y, e = self.evaluator.rv_data(instrument)
        c = self.evaluator.rv(instrument, nsamples=nsamples, components=True)
        m = c['model']
        i = np.argsort(t, kind='stable')
        out = dict(t=t[i], rv=y[i], err=e[i], model=m[i], resid=(y - m)[i],
                   index=np.asarray(self.dataset.index_rv[instrument])[i])
        if self.model.rv_inst_config[instrument]['gp'] is not None:
            out['gp'] = c['gp'][i]
        return out

    def rv_noise(self, save=True):
        """Residuals of the radial velocities per instrument (in their unit): number of
        points, offset ``mu``, rms of the residuals, median error, jitter ``sigma_w`` and
        the reduced chi2 of the median model with the errors alone and with the jitter.
        Saved to ``<out_folder>/rv_noise.ecsv``."""
        from astropy.table import Table
        if not self.model.rv_names:
            raise ValueError('This fit has no radial velocities.')
        rows = []
        for n in self.model.rv_names:
            r = self.rv_residuals(n)
            cfg = self.model.rv_inst_config[n]
            sw = float(np.median(self.values(cfg['sigma_w'])))
            rows.append([n, r['t'].size, float(np.median(self.values(cfg['mu']))),
                         np.std(r['resid']), np.median(r['err']), sw,
                         np.mean((r['resid'] / r['err']) ** 2),
                         np.mean(r['resid'] ** 2 / (r['err'] ** 2 + sw ** 2))])
        tab = Table(rows=rows, names=['instrument', 'n', 'mu', 'rms', 'err', 'sigma_w',
                                      'chi2_err', 'chi2_total'])
        if save and self.out_folder is not None:
            tab.write(os.path.join(self.out_folder, 'rv_noise.ecsv'), overwrite=True)
        return tab

    def model_comparison(self, evidence=True, save=True, **is_kwargs):
        """BIC, AIC and (``evidence=True``) ``lnZ`` by importance sampling.

        ``bic = k ln n - 2 ln L_max`` with ``ln L_max`` from the best posterior draw
        refined with L-BFGS; ``lnZ`` from :func:`osiris.evidence.importance_lnz`
        (``is_kwargs``: ``nsamples``, ``df``, ``scale``, ``defensive``, ``seed``) with
        its diagnostics (``is_pareto_k`` above 0.7: unreliable). Compare it with the
        ``lnZ`` of a ``blackjax-nss`` or ``blackjax-smc`` fit where you can (also in the
        output of such a fit, as ``lnZ_nss`` or ``lnZ_smc``). Saved to
        ``<out_folder>/model_comparison.json``.

        With ``positive='reject'`` maps, ``ln L_max`` is the best positive map and
        ``lnZ_is`` the evidence with the prior restricted to positive maps
        (``is_lnZ_restricted - ln is_prior_positive``); ``positive_kept`` is the fraction
        of the posterior draws kept.
        """
        import math
        from . import evidence as _ev
        accept = penalty = None
        if self._reject_maps():
            accept, penalty = self._map_positive, self._map_wall
        lnl, _ = _ev.max_loglike(self.model, self.results, penalty=penalty, accept=accept)
        out = _ev.bic(self.model, self.results, lnl_max=lnl)
        out['aic'] = 2. * out['k'] - 2. * lnl
        if evidence:
            r = _ev.importance_lnz(self.model, self.results, accept=accept, **is_kwargs)
            if accept is not None:
                # restricted evidence / prior mass of positive maps = evidence with the prior
                # truncated to positive maps
                fpri, nprior = self._prior_positive_fraction(seed=is_kwargs.get('seed', 0))
                r['lnZ_restricted'] = r['lnZ']
                r['lnZ'] = r['lnZ'] - math.log(fpri) if fpri > 0 else float('nan')
                r['lnZerr'] = math.hypot(r['lnZerr'], math.sqrt((1. - fpri) / max(fpri * nprior, 1e-300)))
                r['prior_positive'] = fpri
            out.update({f'is_{k}' if k != 'lnZ' else 'lnZ_is': v for k, v in r.items()})
        if self.results.keep is not None:
            out['positive_kept'] = self.results.nkept / self.results.keep.size
        if self.results.lnZ is not None:
            tag = self.sampler.split('-')[-1]           # lnZ_nss, lnZ_smc
            out[f'lnZ_{tag}'], out[f'lnZerr_{tag}'] = float(self.results.lnZ), float(self.results.lnZerr)
        if save and self.out_folder is not None:
            with open(os.path.join(self.out_folder, 'model_comparison.json'), 'w') as f:
                json.dump(out, f, indent=1, default=_jsonable)
        return out

    def __repr__(self):
        r = self.results
        lnz = '' if r.lnZ is None else f', lnZ = {r.lnZ:.3f} +- {r.lnZerr:.3f}'
        return (f'<osiris.fit {self.sampler}: {len(r.names)} free parameters, {r.nkept} draws'
                f'{lnz}; {self.out_folder}>')
