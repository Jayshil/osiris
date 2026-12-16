"""Planet maps in a fit: eigenmaps and positivity by rejection.

:class:`MapFit` is a mixin of :class:`osiris.fit`. It computes the eigenmaps of an
:class:`~osiris.maps.EigenMap` when the fit starts (at a reference orbit: the map's
``reference``, or the posterior maximum of the same fit with the uniform-eclipse
control map), chooses ``lmax`` and the number of eigenmaps by BIC
(:meth:`MapFit.select_eigenmap`), and handles ``positive='reject'``: the draws whose
map is negative anywhere on a 2-degree grid are dropped after sampling
(``results.keep``), and the nested-sampling ``lnZ`` and the importance-sampling
``lnZ`` of :meth:`osiris.fit.model_comparison` are corrected to the prior restricted to
positive maps.

Ported from jstark ``fitting/fit.py`` (``BroadbandFit``, lines 494-803, commit 4b13bd2).
"""
import json
import math
import os
import warnings

import numpy as np

from .maps import EigenMap, eigen_basis

__all__ = ['MapFit']


def _is_eig(name, tags):
    head, rest = name.split('_')[0], name.split('_')[1:2]
    return head[:3] == 'eig' and head[3:].isdigit() and rest in [[t] for t in tags]


class MapFit:
    """Eigenmaps and map positivity of :class:`osiris.fit` (needs ``self.dataset``,
    ``self.out_folder``, ``self.verbose``; after the fit also ``self.model`` and
    ``self.results``)."""

    # ------------------------------------------------------------------
    # Eigenmaps
    # ------------------------------------------------------------------
    def _jax_model_with(self, priors, maps, **model_opts):
        """A JaxModel of this fit's data with other priors and maps."""
        from .models import JaxModel
        ds = self.dataset
        nl = {n: dict(function=v['function'], multiplicative=v['multiplicative'])
              for n, v in ds.non_linear.items()}
        return JaxModel(ds.data, priors, ld_laws=ds._ld_string(), non_linear=nl, supersample=ds.supersample,
                        aliases=ds.aliases, rvs=ds.rvs, maps=maps,
                        extra_loglikelihood=getattr(ds, 'extra_loglikelihood', None), **model_opts)

    def _stored_eigen_basis(self, tag, fingerprint):
        """The basis saved by an earlier run of the same fit in ``out_folder`` (or None)."""
        from .fit import RECORD
        if self.out_folder is None:
            return None
        rp = os.path.join(self.out_folder, RECORD)
        if not os.path.isfile(rp):
            return None
        with open(rp) as f:
            rec = json.load(f)
        if rec.get('fingerprint') != fingerprint:
            return None
        return ((rec.get('planet_map') or {}).get(tag) or {}).get('basis')

    def _eigen_reference_model(self, tags, **model_opts):
        """Model of this fit with the eigenmaps of ``tags`` replaced by the uniform-eclipse
        control with every harmonic free (weights = coefficients; ``normal(0, 0.01)``)."""
        ds = self.dataset
        pri = {k: v for k, v in ds.priors.items() if not _is_eig(k, tags)}
        maps = dict(ds.planet_maps)
        for tag in tags:
            em = maps[tag]
            idm = EigenMap(em.lmax, margin=em.margin, order=em.order, uniform_eclipse=True, positive='none')
            idm.set_basis(np.eye(em.ncoef - 1))
            maps[tag] = idm
            for k in [k for k in ds.priors if k.split('_')[0] == 'fmap' and k.split('_')[1:2] == [tag]]:
                sfx = '_'.join(k.split('_')[2:])
                for name in idm.group_names(tag, '_' + sfx if sfx else ''):
                    pri[name] = {'distribution': 'normal', 'hyperparameters': [0., 0.01]}
        return self._jax_model_with(pri, maps, **model_opts)

    def eigen_reference(self, planet='p1', nstart=8, seed=0, **model_opts):
        """Reference orbit of the eigenmaps of ``planet``: the map's ``reference`` (other
        parameters at their prior centres), or the posterior maximum of this fit with the
        uniform-eclipse control map (every harmonic free). Returns ``{name: value}`` of
        every parameter (``model_opts``: ``light_travel_delay``, ``stellar_radius``, ...)."""
        import jax.numpy as jnp
        from .samplers.start import find_start
        em = self.dataset.planet_maps[planet]
        model = self._eigen_reference_model([planet], **model_opts)
        ps = model.prior_set
        if em.reference is not None:
            pv = {k: float(v) for k, v in ps.as_dict(ps.centre()).items()}
            unknown = [k for k in em.reference if k not in pv]
            if unknown:
                raise ValueError(f'EigenMap reference: {unknown} are not parameters of this fit.')
            pv.update(em.reference)
            return pv
        if self.verbose:
            print(f'EigenMap {planet}: reference orbit from the uniform-eclipse control '
                  f'({nstart} optimiser starts)', flush=True)
        z, _, _ = find_start(lambda q: model._log_density(q, model.data), ps, np.random.default_rng(seed),
                             nstart=nstart)
        x = np.asarray(ps.constrain(jnp.asarray(z))[0])
        return {k: float(v) for k, v in ps.as_dict(x).items()}

    @staticmethod
    def _eigen_times_geometry(model, planet, pv):
        """Light-travel-delayed times of the datasets with the map of ``planet`` and the
        orbit ``(t0, P, a, cosi, ecc, w_rad, p)`` at the parameters ``pv``."""
        import jax.numpy as jnp
        from .models import orbit
        ts, geo = [], None
        for n in model.names:
            pp = next((q for q in model.config[n].get('planets', []) if q.get('tag') == planet and 'map' in q), None)
            if pp is None:
                continue
            P, t0, a, b, p, ecc, w = (float(v) for v in
                                      model._geometry({k: jnp.asarray(v) for k, v in pv.items()}, pp))
            wr = math.radians(w)
            cosi = float(np.clip((b / a) * (1. + ecc * math.sin(wr)) / (1. - ecc ** 2), -1., 1.))
            t = np.asarray(model.data[n]['t'], float).ravel()
            if model.light_travel_delay:
                t = np.asarray(orbit.light_travel_times(jnp.asarray(t), t0, P, a, math.sqrt(1. - cosi ** 2),
                                                        ecc, wr, model.stellar_radius))
            ts.append(t)
            geo = (t0, P, a, cosi, ecc, wr, p)
        if geo is None:
            raise ValueError(f'No light curve has the map of {planet}.')
        return np.concatenate(ts), geo

    def _setup_eigenmaps(self, model_opts, fingerprint=None):
        """Compute the eigenmaps of every EigenMap without a basis (the basis of an earlier
        run of the same fit in ``out_folder`` is reused)."""
        for tag, em in sorted(self.dataset.planet_maps.items()):
            if getattr(em, 'kind', '') != 'eigen' or em.eigenbasis is not None:
                continue
            stored = None if fingerprint is None else self._stored_eigen_basis(tag, fingerprint)
            if stored is not None:
                em.set_basis(**stored)
                continue
            ref = self.eigen_reference(tag, **model_opts)
            model = self._eigen_reference_model([tag], **model_opts)
            t, (t0, P, a, cosi, ecc, wr, p) = self._eigen_times_geometry(model, tag, ref)
            V, rms, frac = eigen_basis(em.lmax, t, t0, P, a, cosi, ecc, wr, p, points=em.points,
                                       margin=em.margin, order=em.order)
            geo = dict(t0=t0, P=P, a=a, b=a * cosi, p=p, ecc=ecc, w=math.degrees(wr))
            em.set_basis(V, rms, frac, reference=geo)
            if self.verbose:
                print(f'EigenMap {tag}: {V.shape[1]} eigenmaps; signal fractions '
                      + ', '.join(f'{f:.3g}' for f in frac[:em.ncomp]) + f' (ncomp={em.ncomp})', flush=True)

    def select_eigenmap(self, lmax=(1, 2, 3, 4), ncomp=None, planet='p1', nstart=4, seed=0, **model_opts):
        """Choose the degree and number of eigenmaps by BIC (as ThERESA), with the orbit and
        systematics fitted alongside (posterior maximum of each model, no sampling).

        The fit's map must be an :class:`~osiris.maps.EigenMap`; its ``eig1`` prior is used
        for every weight and its reference orbit for every basis. ``ncomp``: list of
        ``N`` to try (default all, ``1 ... (lmax + 1)^2 - 1``). ``model_opts``: the model
        options of the fit (default: those of this fit). Returns an astropy Table
        (``lmax``, ``ncomp``, ``k``, ``lnl``, ``bic``, ``dbic``, ``seconds``) sorted by BIC;
        the best is ``EigenMap(t['lmax'][0], t['ncomp'][0])``.
        """
        import time
        import jax.numpy as jnp
        from astropy.table import Table
        from .samplers.start import find_start
        ds = self.dataset
        model_opts = dict(getattr(self, 'model_options', None) or {}, **model_opts)
        em0 = ds.planet_maps.get(planet)
        if getattr(em0, 'kind', '') != 'eigen':
            raise ValueError(f'select_eigenmap needs planet_map={{{planet!r}: EigenMap(...)}}.')
        tmpl = next((v for k, v in ds.priors.items() if k.split('_')[0] == 'eig1'
                     and k.split('_')[1:2] == [planet]), None)
        ref = self.eigen_reference(planet, **model_opts)
        base = {k: v for k, v in ds.priors.items() if not _is_eig(k, [planet])}
        sfxs = sorted({'_'.join(k.split('_')[2:]) for k in ds.priors
                       if k.split('_')[0] == 'fmap' and k.split('_')[1:2] == [planet]})
        m_ref = self._eigen_reference_model([planet], **model_opts)
        t, (t0, P, a, cosi, ecc, wr, p) = self._eigen_times_geometry(m_ref, planet, ref)
        rows = []
        for L in np.atleast_1d(lmax):
            L = int(L)
            # warm starts: the reference fit (systematics, orbit, fmap) for the first N, then the
            # best parameters of N - 1 with the new weight at 0 (nested: ln L cannot drop)
            prev = {k: v for k, v in ref.items() if not (k.split('_')[0][:3] == 'eig'
                                                        and k.split('_')[0][3:].isdigit())}
            V, rms, frac = eigen_basis(L, t, t0, P, a, cosi, ecc, wr, p, points=em0.points,
                                       margin=em0.margin, order=em0.order)
            Ns = range(1, V.shape[1] + 1) if ncomp is None else [int(n) for n in ncomp if int(n) <= V.shape[1]]
            for N in Ns:
                tic = time.time()
                # the optimiser follows the soft wall well: use it for 'reject' (NUTS does not)
                em = EigenMap(L, N, points=em0.points, margin=em0.margin, order=em0.order,
                              positive='grid' if em0.positive == 'reject' else em0.positive)
                em.set_basis(V, rms, frac)
                pri = dict(base)
                for sf in sfxs:
                    for name in em.group_names(planet, '_' + sf if sf else ''):
                        pri[name] = tmpl
                model = self._jax_model_with(pri, {**ds.planet_maps, planet: em}, **model_opts)
                ps = model.prior_set
                c = ps.as_dict(ps.centre())
                x0 = np.array([prev.get(k, 0. if k.split('_')[0][:3] == 'eig' else float(c[k])) for k in ps.free])
                z, _, _ = find_start(lambda q: model._log_density(q, model.data), ps,
                                     np.random.default_rng(seed), nstart=nstart, extra=[ps.unconstrain(x0)])
                x = ps.constrain(jnp.asarray(z))[0]
                prev = {k: float(v) for k, v in zip(ps.free, np.asarray(x))}
                lnl = float(model._log_likelihood(x, model.data))
                n = sum(int(d['t'].size) for d in model.data.values()) \
                    + sum(int(d['t'].size) for d in model.rv_data.values())
                k = ps.ndim
                rows.append((L, N, k, lnl, k * math.log(n) - 2. * lnl, time.time() - tic))
                if self.verbose:
                    print(f'select_eigenmap: lmax={L} N={N}: k={k}, ln L={lnl:.2f}, '
                          f'BIC={rows[-1][4]:.2f} ({rows[-1][5]:.0f} s)', flush=True)
        tab = Table(rows=rows, names=('lmax', 'ncomp', 'k', 'lnl', 'bic', 'seconds'))
        tab.sort('bic')
        tab['dbic'] = tab['bic'] - tab['bic'][0]
        return tab

    # ------------------------------------------------------------------
    # Positivity by rejection
    # ------------------------------------------------------------------
    def _reject_maps(self):
        """Tags of the planet maps with ``positive='reject'``."""
        return [k for k, m in sorted((self.dataset.planet_maps or {}).items()) if m.positive == 'reject']

    def _positivity_checks(self, step=2., coarse=5):
        """``[(parameter names, grid matrix, coarse matrix)]`` of the ``positive='reject'``
        maps, once per distinct set of map parameters: map values on a ``step``-degree
        grid are ``matrix @ params``; the coarse matrix keeps every ``coarse``-th
        latitude and longitude of the grid (a subset: a map negative there is negative
        on the grid). Evaluated eagerly also while JAX traces a function (``_map_wall``
        in a jitted objective), so the grid is a constant."""
        import jax
        with jax.ensure_compile_time_eval():
            return self._positivity_checks_eager(step, coarse)

    def _positivity_checks_eager(self, step, coarse):
        import jax.numpy as jnp
        from .maps import _grid
        m, out, seen = self.model, [], set()
        tags = set(self._reject_maps())
        nlat, nlon = (len(g) for g in _grid(step))
        sub = np.zeros((nlat, nlon), bool)
        sub[::coarse, ::coarse] = True
        for n in m.names:
            for pp in m.config[n].get('planets', []):
                mp = pp.get('map')
                if mp is None or pp.get('tag') not in tags or tuple(mp['names']) in seen:
                    continue
                seen.add(tuple(mp['names']))
                BM = np.asarray(self.dataset.planet_maps[pp['tag']].positivity_grid(step)) @ np.asarray(mp['M'])
                out.append((list(mp['names']), jnp.asarray(BM), jnp.asarray(BM[sub.ravel()])))
        return out

    def _map_positive(self, x, batch=256):
        """``(n,)`` booleans: the ``positive='reject'`` maps of the draws ``x`` (constrained,
        ``(n, ndim)``) are positive everywhere on the 2-degree grid (a coarse subset of
        the grid first, the full grid for the draws that pass)."""
        import jax
        import jax.numpy as jnp
        m, checks = self.model, self._positivity_checks()
        x = np.asarray(x, float)
        if not checks or not len(x):
            return np.ones(len(x), bool)

        def test(which):
            def one(q):
                pv = m.params(q)
                mins = [jnp.min(c[which] @ jnp.stack([pv[k] for k in c[0]])) for c in checks]
                return jnp.min(jnp.stack(mins)) > 0.
            return one
        ok = np.array(jax.lax.map(test(2), jnp.asarray(x), batch_size=max(1, min(4 * batch, len(x)))))
        idx = np.flatnonzero(ok)
        if idx.size:
            ok[idx] = np.asarray(jax.lax.map(test(1), jnp.asarray(x[idx]), batch_size=max(1, min(batch, idx.size))))
        return ok

    def _map_wall(self, q):
        """The soft positivity wall of ``positive='grid'`` (JAX) for the ``'reject'`` maps:
        steers the maximum-likelihood refinement towards positive maps."""
        import jax.numpy as jnp
        from .models.model import POSITIVITY_SCALE
        pv, out = self.model.params(q), 0.
        for names, BM, _ in self._positivity_checks():
            v = jnp.minimum(BM @ jnp.stack([pv[k] for k in names]), 0.) / POSITIVITY_SCALE
            out = out - 0.5 * jnp.sum(v ** 2)
        return out

    def _positive_draws(self, res):
        """``(nchains, ndraws)`` mask of the draws with positive maps (None without
        ``positive='reject'`` maps)."""
        if not self._reject_maps():
            return None
        x = res.samples.reshape(-1, res.samples.shape[-1])
        keep = self._map_positive(x).reshape(res.samples.shape[:2])
        n = int(keep.sum())
        if n == 0:
            raise RuntimeError("positive='reject': no posterior draw has a positive map. The map "
                               "priors or the model allow only negative maps here; check them, or "
                               "use positive='grid'.")
        if self.verbose:
            print(f"positive='reject': {n} of {keep.size} draws have positive maps "
                  f"({100. * n / keep.size:.0f}%)")
        return keep

    def _apply_positivity(self, res):
        """Drop the draws with negative ``positive='reject'`` maps (``res.keep``), once. For
        nested sampling and SMC also correct ``lnZ`` to the evidence with the prior restricted to
        positive maps: ``lnZ + ln(posterior fraction kept) - ln(prior fraction
        positive)``; the uncorrected values go to ``res.start['positive']``."""
        if not self._reject_maps() or res.keep is not None:
            return
        res.keep = self._positive_draws(res)
        if not res.resampled or res.lnZ is None or 'positive' in res.start:
            return
        n = res.keep.size
        fpost = res.nkept / n
        fpri, nprior = self._prior_positive_fraction()
        rec = dict(lnZ_unconstrained=res.lnZ, lnZerr_unconstrained=res.lnZerr, kept=fpost,
                   prior_positive=fpri, nprior=nprior)
        res.start['positive'] = rec
        if fpri == 0.:
            res.lnZ = res.lnZerr = float('nan')
            return
        res.lnZ = float(res.lnZ + math.log(fpost) - math.log(fpri))
        # binomial errors of both fractions (the nested draws as n independent draws)
        res.lnZerr = float(math.sqrt(res.lnZerr ** 2 + (1. - fpost) / (fpost * n) + (1. - fpri) / (fpri * nprior)))
        if self.verbose:
            print(f"positive='reject': nested-sampling lnZ {rec['lnZ_unconstrained']:.3f} -> {res.lnZ:.3f} "
                  f"(posterior kept {fpost:.3f}, prior positive {fpri:.3g})")

    def _prior_positive_fraction(self, seed=0, chunk=100000, min_hits=200, max_draws=10000000):
        """``(fraction, n)``: the fraction of ``n`` prior draws whose ``positive='reject'``
        maps are positive (the ``lnZ`` correction of dropping negative maps). Draws in
        chunks until ``min_hits`` positive maps are found or ``max_draws`` are used (wide
        weight priors make almost every prior map negative)."""
        ps = self.model.prior_set
        rng = np.random.default_rng(seed)
        n = hits = 0
        while hits < min_hits and n < max_draws:
            hits += int(self._map_positive(ps.sample(rng, chunk)).sum())
            n += chunk
        f = hits / n
        if hits == 0:
            warnings.warn(f"positive='reject': none of {n} prior draws has a positive map; ln Z is "
                          "undefined. The map priors allow almost only negative maps: narrow them.")
        elif hits < min_hits:
            warnings.warn(f"positive='reject': only {hits} of {n} prior draws have positive maps; the "
                          "ln Z correction is uncertain (its error is in lnZerr).")
        return f, n

