"""Posterior samples of an osiris fit, their convergence diagnostics and their files.

:class:`JaxResults` holds the draws behind the result methods of
:class:`osiris.fit`: ``posteriors`` is juliet's
dict (``{'posterior_samples': {name: array, 'loglike': ...}}``, with
``lnZ`` for nested sampling).

Ported from jstark ``fitting/jaxfit/results.py`` (commit 4b13bd2).
"""
import json
import os

import numpy as np

import jax
import jax.numpy as jnp

__all__ = ['JaxResults', 'POSTERIOR_FILE', 'DIAGNOSTICS_FILE']

POSTERIOR_FILE = 'posteriors.npz'
DIAGNOSTICS_FILE = 'sampler_diagnostics.ecsv'
# warning limits (Vehtari et al. 2021)
RHAT_MAX, ESS_MIN = 1.01, 400


def _batched(f, xs, batch):
    return jax.lax.map(f, xs, batch_size=max(1, min(int(batch), xs.shape[0])))


class JaxResults:
    """Posterior draws of a JAX fit (chains of NUTS; one resampled set for nested sampling).

    Attributes
    ----------
    sampler : str
    names : list of str
        Free parameters (juliet's order).
    samples : ndarray
        ``(nchains, ndraws, ndim)`` parameter values.
    loglike : ndarray
        ``(nchains, ndraws)`` log-likelihood of every draw.
    stats : dict
        Per-draw sampler statistics (``logdensity``, ``diverging``,
        ``num_steps``, ``accept``) and ``step_size`` per chain.
    settings, start, timing : dict
        Sampler options, starting point record (``map``: the maximum a
        posteriori parameters) and run times (s).
    keep : ndarray or None
        ``(nchains, ndraws)`` booleans: the draws that are part of the posterior (None:
        all). Set by fits that drop draws after sampling (planet maps with
        ``positive='reject'``). ``posteriors`` and :meth:`flat` return only these;
        ``samples`` and the convergence diagnostics keep the full chains.
    state : dict or None
        After a NUTS run: the final state of its chains, from which ``fit(...,
        extend=True)`` continues (saved as ``sampler_state.pkl``; None for loaded results).
    """

    def __init__(self, sampler, names, samples, loglike, stats, settings=None, start=None,
                 timing=None, lnZ=None, lnZerr=None, keep=None):
        self.sampler, self.names = sampler, list(names)
        self.samples = np.asarray(samples, float)
        self.loglike = np.asarray(loglike, float)
        self.stats = {k: np.asarray(v) for k, v in stats.items()}
        self.settings, self.start, self.timing = dict(settings or {}), dict(start or {}), dict(timing or {})
        self.lnZ, self.lnZerr = lnZ, lnZerr
        self.state = None
        self.keep = None if keep is None else np.asarray(keep, bool).reshape(self.samples.shape[:2])

    @classmethod
    def from_chains(cls, model, sampler, out, settings=None, start=None):
        """Results from the unconstrained chains ``out['z']`` of a sampler run."""
        z = jnp.asarray(out['z'])
        nch, ndraw, ndim = z.shape
        flat = z.reshape(nch * ndraw, ndim)
        x = jax.jit(jax.vmap(lambda q: model.prior_set.constrain(q)[0]))(flat)
        x = jnp.asarray(model.relabel(np.asarray(x)))     # interchangeable GP terms in order
        npts = sum(int(d['t'].size) for d in model.data.values())
        ll = jax.jit(lambda xs: _batched(lambda q: model._log_likelihood(q, model.data), xs,
                                         2e6 // max(npts, 1)))(x)
        stats = {k: out[k] for k in ('logdensity', 'diverging', 'num_steps', 'accept', 'step_size')}
        timing = {k[5:]: float(out[k]) for k in out if k.startswith('time_')}
        st = dict(start or {})
        if 'map' in st:
            st['map'] = dict(zip(model.prior_set.free, np.asarray(st['map'], float).tolist()))
        for k in ('logdensity_start', 'logdensity_end'):
            if k in st:
                st[k] = np.asarray(st[k], float).tolist()
        return cls(sampler, model.prior_set.free, np.asarray(x).reshape(nch, ndraw, ndim),
                   np.asarray(ll).reshape(nch, ndraw), stats, settings=settings, start=st,
                   timing=timing)

    def extended(self, more):
        """These chains followed by the draws of ``more``, their continuation
        (``run_sampler(..., extend=state)``)."""
        if more.names != self.names or more.nchains != self.nchains:
            raise ValueError('extended: the draws are not of the same chains and parameters.')

        def join(a, b):
            return np.concatenate([a, b], axis=1)

        stats = {k: v if k == 'step_size' else join(self.stats[k], v) for k, v in more.stats.items()}
        timing = dict(self.timing)
        timing['sampling'] = timing.get('sampling', 0.) + more.timing['sampling']
        start = dict(self.start, extended_from=list(self.start.get('extended_from', [])) + [self.ndraws])
        if 'checkpoint' in more.start:
            start['checkpoint'] = more.start['checkpoint']
        out = JaxResults(self.sampler, self.names, join(self.samples, more.samples),
                         join(self.loglike, more.loglike), stats,
                         settings=dict(self.settings, **more.settings), start=start, timing=timing)
        out.state = more.state
        return out

    # ------------------------------------------------------------------
    @property
    def nested(self):
        """True for nested sampling (blackjax-nss)."""
        return self.sampler == 'blackjax-nss'

    @property
    def resampled(self):
        """True for the evidence samplers (blackjax-nss, blackjax-smc): one set of
        resampled draws and ``lnZ``; no chains."""
        from .samplers import EVIDENCE_SAMPLERS
        return self.sampler in EVIDENCE_SAMPLERS

    @property
    def nchains(self):
        return self.samples.shape[0]

    @property
    def ndraws(self):
        return self.samples.shape[1]

    @property
    def posteriors(self):
        """juliet's posterior dict: ``posterior_samples`` (flattened chains, kept draws),
        ``lnZ``."""
        x, ll = self.flat()
        post = {n: x[:, i] for i, n in enumerate(self.names)}
        post['loglike'] = ll
        out = {'posterior_samples': post}
        if self.lnZ is not None:
            out['lnZ'], out['lnZerr'] = float(self.lnZ), float(self.lnZerr)
        return out

    def flat(self):
        """``(x, loglike)``: the posterior draws (``(n, ndim)``, only the kept ones) and their
        log-likelihoods."""
        x = self.samples.reshape(-1, self.samples.shape[-1])
        ll = self.loglike.ravel()
        if self.keep is None:
            return x, ll
        k = self.keep.ravel()
        return x[k], ll[k]

    @property
    def nkept(self):
        """Number of posterior draws (after dropping, if any)."""
        return int(self.samples.shape[0] * self.samples.shape[1] if self.keep is None else self.keep.sum())

    def chains(self, name):
        """``(nchains, ndraws)`` samples of one free parameter."""
        return self.samples[:, :, self.names.index(name)]

    # ------------------------------------------------------------------
    def diagnostics(self):
        """Convergence of every free parameter: mean, sd, R-hat, bulk and tail ESS.

        R-hat is the rank-normalised split R-hat and the ESS the bulk and
        tail effective sample sizes of Vehtari et al. (2021); aim for
        R-hat < 1.01 and ESS > 400. The table meta holds the number of
        divergent transitions, of draws at the maximum tree depth, the mean
        acceptance rate, the step sizes and the run times.
        """
        from astropy.table import Table
        if self.resampled:
            tab = Table(dict(name=self.names, mean=self.samples.mean(axis=(0, 1)),
                             sd=self.samples.std(axis=(0, 1))))
            st = self.start
            tab.meta.update(sampler=self.sampler, lnZ=self.lnZ, lnZerr=self.lnZerr,
                            ndraws=self.ndraws, ess=st.get('ess'), steps=st.get('steps'),
                            converged=st.get('converged'),
                            **{f'time_{k}': v for k, v in self.timing.items()})
            if self.nested:
                tab.meta.update(ndead=st.get('ndead'), dlogz=st.get('dlogz'), nlive=self.settings.get('nlive'))
            else:
                acc = st.get('accept') or [float('nan')]
                temps = np.atleast_1d(st.get('temperatures') or [0])
                tab.meta.update(nparticles=self.settings.get('nparticles'), groups=st.get('groups'),
                                temperatures=int(np.max(temps)), lnZ_groups=st.get('lnZ_groups'),
                                unique=st.get('unique'), accept=float(np.mean(acc)), accept_last=float(acc[-1]))
            return tab
        from blackjax import diagnostics as bd
        s = jnp.asarray(self.samples)
        rhat = np.asarray(jax.vmap(bd.rhat, in_axes=2)(s))
        bulk = np.asarray(jax.vmap(bd.ess_bulk, in_axes=2)(s))
        tail = np.asarray(jax.vmap(bd.ess_tail, in_axes=2)(s))
        tab = Table(dict(name=self.names, mean=self.samples.mean(axis=(0, 1)),
                         sd=self.samples.std(axis=(0, 1)), rhat=rhat, ess_bulk=bulk, ess_tail=tail))
        depth = int(self.settings.get('max_tree_depth', 10))
        tab.meta.update(sampler=self.sampler, nchains=self.nchains, ndraws=self.ndraws,
                        divergences=int(np.sum(self.stats['diverging'])),
                        max_tree_depth_hits=int(np.sum(self.stats['num_steps'] >= 2 ** depth - 1)),
                        accept=float(np.mean(self.stats['accept'])),
                        step_size=np.atleast_1d(self.stats['step_size']).tolist(),
                        mean_steps=float(np.mean(self.stats['num_steps'])),
                        **{f'time_{k}': v for k, v in self.timing.items()})
        if self.keep is not None:
            tab.meta['kept'] = self.nkept
        return tab

    def report(self, tab=None):
        """One-paragraph account of the run, with warnings where convergence is doubtful."""
        tab = self.diagnostics() if tab is None else tab
        m = tab.meta
        tt = sum(v for v in self.timing.values() if np.isfinite(v))
        if self.resampled and not self.nested:
            lines = [f'{self.sampler}: lnZ = {m["lnZ"]:.3f} +- {m["lnZerr"]:.3f} ({m["groups"]} groups: '
                     + ', '.join(f'{v:.2f}' for v in m['lnZ_groups']) + f'); {m["nparticles"]} particles, '
                     f'up to {m["temperatures"]} temperatures, {tt:.1f} s; acceptance {m["accept"]:.2f}; '
                     f'{m["unique"]} distinct particles after the last resampling; ESS {m["ess"]:.0f}']
            if not m['converged']:
                lines.append('WARNING: stopped at max_steps before the posterior (beta = 1): the '
                             'evidence and posterior are incomplete; raise max_steps.')
            if not m['ess'] >= min(ESS_MIN, 0.5 * m['nparticles']):
                lines.append(f'WARNING: effective sample size {m["ess"]:.0f}: the groups disagree (one '
                             'dominates the posterior) or few particles survived; raise nparticles.')
            if not 0.2 <= m['accept'] <= 0.95:
                lines.append(f'WARNING: mean acceptance {m["accept"]:.2f}: the moves mix poorly; '
                             'raise num_mcmc_steps or nparticles.')
            self._report_keep(lines)
            return '\n'.join(lines)
        if self.nested:
            lines = [f'{self.sampler}: lnZ = {m["lnZ"]:.3f} +- {m["lnZerr"]:.3f}; {m["nlive"]} live points, '
                     f'{m["ndead"]} dead points in {m["steps"]} steps, {tt:.1f} s; ESS {m["ess"]:.0f}']
            if not m['converged']:
                lines.append(f'WARNING: stopped at max_steps with dlogz = {m["dlogz"]:.3g}: the evidence '
                             'and posterior are incomplete; raise max_steps.')
            if not m['ess'] >= ESS_MIN:
                lines.append(f'WARNING: effective sample size {m["ess"]:.0f} < {ESS_MIN}: raise nlive.')
            self._report_keep(lines)
            return '\n'.join(lines)
        lines = [f'{self.sampler}: {m["nchains"]} chains x {m["ndraws"]} draws in {tt:.1f} s; '
                 f'max R-hat {np.max(tab["rhat"]):.4f}, min ESS bulk {np.min(tab["ess_bulk"]):.0f} / '
                 f'tail {np.min(tab["ess_tail"]):.0f}; {m["divergences"]} divergences; '
                 f'acceptance {m["accept"]:.2f}; {m["mean_steps"]:.0f} steps per draw']
        bad = [str(n) for n, r in zip(tab['name'], tab['rhat']) if not r < RHAT_MAX]
        if bad:
            lines.append(f'WARNING: R-hat >= {RHAT_MAX} for {bad}: the chains disagree (multimodal or '
                         'not converged); run longer (nwarmup, nsamples) or check the priors.')
        low = [str(n) for n, a, b in zip(tab['name'], tab['ess_bulk'], tab['ess_tail'])
               if not min(a, b) >= ESS_MIN]
        if low:
            lines.append(f'WARNING: ESS < {ESS_MIN} for {low}: increase nsamples (fit(..., nsamples=N, '
                         'extend=True) continues this run up to N draws per chain).')
        if m['divergences']:
            lines.append(self._divergence_warning(m['divergences']))
        if m['max_tree_depth_hits']:
            lines.append(f'WARNING: {m["max_tree_depth_hits"]} draws reached the maximum tree depth; '
                         'raise max_tree_depth or try dense_mass=True.')
        self._report_keep(lines)
        return '\n'.join(lines)

    def divergence_edges(self, tail=0.1, alpha=0.01):
        """Free parameters at the edges of whose posterior the divergent draws sit.

        A divergent draw is counted against a parameter when it lies outside the
        central ``1 - 2 tail`` of that parameter's posterior (all draws). A parameter
        is returned when that count is too high to be chance (binomial, probability
        ``2 tail`` per draw, below ``alpha`` divided by the number of parameters).
        Typical cause: a parameter the data do not constrain, whose posterior is flat
        over part of its prior and then falls steeply (e.g. a jitter far below the
        errors on a log-uniform prior). Returns ``[(name, count)]``, most first; empty
        with fewer than 3 divergences (too few to say)."""
        from scipy.stats import binom
        div = np.asarray(self.stats.get('diverging', ()), bool).reshape(-1)
        n = int(div.sum())
        if n < 3 or div.size != self.samples.shape[0] * self.samples.shape[1]:
            return []
        flat = self.samples.reshape(div.size, -1)
        out = []
        for i, name in enumerate(self.names):
            lo, hi = np.percentile(flat[:, i], [100. * tail, 100. * (1. - tail)])
            x = flat[div, i]
            k = int(np.sum((x < lo) | (x > hi)))
            if binom.sf(k - 1, n, 2. * tail) < alpha / len(self.names):
                out.append((name, k))
        return sorted(out, key=lambda e: -e[1])

    def _divergence_warning(self, n):
        """The report's line on ``n`` divergent transitions: per chain, the parameters
        they concentrate in (:meth:`divergence_edges`) and the target_accept to try."""
        per = np.asarray(self.stats['diverging'], bool).reshape(self.samples.shape[0], -1).sum(axis=1)
        text = f'WARNING: {n} divergent transitions'
        if per.size > 1:
            text += ' (per chain: ' + ', '.join(str(int(c)) for c in per) + ')'
        text += ': the posterior has regions the step size cannot follow.'
        edges = self.divergence_edges()
        if edges:
            shown = ', '.join(f'{name} ({k} of {n})' for name, k in edges[:5])
            text += (f' They sit at the edges (outside the central 80%) of {shown}: often a '
                     'parameter the data do not constrain, flat over part of its prior up to a '
                     'steep fall; reparametrise it or change its prior')
            if any(name.startswith('sigma_w') for name, _ in edges):
                text += (' (a jitter far below the errors: a uniform prior from 0 instead of a '
                         'log-uniform one, or fixed)')
            text += '.'
        ta = self.settings.get('target_accept')
        if ta is None:
            text += ' Raise target_accept (e.g. 0.95) or reparametrise.'
        elif float(ta) < 0.99:
            nxt = 0.95 if float(ta) < 0.95 else 0.99
            text += (f' {"Or r" if edges else "R"}aise target_accept ({float(ta):g} used; try '
                     f'{nxt:g})' + ('.' if edges else ' or reparametrise.'))
        else:
            text += (f' target_accept is already {float(ta):g}: '
                     + ('change those priors or parametrisations.' if edges else 'reparametrise.'))
        return text

    def _report_keep(self, lines):
        if self.keep is None:
            return
        n, ntot = self.nkept, self.keep.size
        lines[0] += f'; {n} of {ntot} draws kept ({100. * n / ntot:.0f}%, positive maps)'
        if self.resampled and 'positive' in self.start:
            lines[0] += ' (lnZ for the prior restricted to positive maps)'
        if n < ESS_MIN or n < 0.1 * ntot:
            more = ('raise nlive' if self.nested else 'raise nparticles' if self.resampled
                    else 'run longer chains (nsamples)')
            lines.append(f'WARNING: only {n} of {ntot} draws have positive maps: {more} for a '
                         'well-sampled posterior.')

    # ------------------------------------------------------------------
    def save(self, folder):
        """Write ``posteriors.npz`` and ``sampler_diagnostics.ecsv``."""
        meta = dict(sampler=self.sampler, settings=self.settings, start=self.start,
                    timing=self.timing, lnZ=self.lnZ, lnZerr=self.lnZerr)
        extra = {} if self.keep is None else dict(keep=self.keep)
        path = os.path.join(folder, POSTERIOR_FILE)
        with open(path + '.tmp', 'wb') as f:       # atomic: an extended run replaces its draws
            np.savez(f, samples=self.samples, loglike=self.loglike,
                     names=np.asarray(self.names, dtype=str), **extra,
                     meta=np.asarray(json.dumps(meta, default=_jsonable)),
                     **{f'stats__{k}': v for k, v in self.stats.items()})
        os.replace(path + '.tmp', path)
        tab = self.diagnostics()
        tab.write(os.path.join(folder, DIAGNOSTICS_FILE), overwrite=True)
        return tab

    @classmethod
    def load(cls, folder):
        with np.load(os.path.join(folder, POSTERIOR_FILE)) as f:
            meta = json.loads(str(f['meta']))
            stats = {k[len('stats__'):]: f[k] for k in f.files if k.startswith('stats__')}
            return cls(meta['sampler'], [str(n) for n in f['names']], f['samples'], f['loglike'],
                       stats, settings=meta.get('settings'), start=meta.get('start'),
                       timing=meta.get('timing'), lnZ=meta.get('lnZ'), lnZerr=meta.get('lnZerr'),
                       keep=f['keep'] if 'keep' in f.files else None)

    @staticmethod
    def exists(folder):
        return os.path.isfile(os.path.join(folder, POSTERIOR_FILE))


def _jsonable(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.generic,)):
        return v.item()
    return str(v)
