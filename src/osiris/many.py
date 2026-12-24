"""Many fits at once: :func:`fit_many`.

Fits of the same model structure (the same instruments, parameters, prior
types and systematics; different data, prior ranges or fixed values: e.g. the
wavelength bins of a spectrum, or the same planet in many sectors) share one
compiled NUTS program (:mod:`osiris.batch`): one compilation instead of one per
fit, and on a GPU several fits vmapped at once.
"""
import os
import warnings

__all__ = ['fit_many']


def _items(datasets):
    if isinstance(datasets, dict):
        return list(datasets), list(datasets.values())
    datasets = list(datasets)
    return list(range(len(datasets))), datasets


def fit_many(datasets, sampler='blackjax-nuts', overwrite=False, batch=None, nproc=1, **options):
    """Fit several datasets; fits of the same structure are sampled together.

    Each dataset is fitted as ``dataset.fit(sampler, overwrite, **options)``
    would fit it: the same folder rules (an identical finished fit is loaded, a
    different one, or one of another sampler, refused unless ``overwrite``),
    files and results. What differs is how the posteriors are sampled.

    Parameters
    ----------
    datasets : list or dict of osiris.load
        The datasets (each with its own ``out_folder``, or None).
    sampler : str
        ``'blackjax-nuts'``: fits of one structure (:func:`osiris.batch.structure`)
        share one compiled program (no checkpoints: every fit is saved as soon as
        its call is done, so an interrupted run loses at most the fits of that
        call). Other samplers run the fits one after the other.
    overwrite : bool
        As :meth:`osiris.load.fit`.
    batch : int or None
        Fits vmapped at once (:func:`osiris.batch.default_batch`: up to 32 on a
        GPU, 1 on a CPU, where fits then run one after the other in one compiled
        program).
    nproc : int
        Worker processes, each with a share of the fits (needs an ``out_folder``
        for every dataset, and functions of your own that can be pickled:
        defined at module level). One JAX process keeps about 2.7 CPU cores busy
        and needs about 1-1.5 GB: a few workers at most on a CPU; 1 on a GPU.
    **options
        Sampler and model options of :meth:`osiris.load.fit`, the same for every
        fit. With blackjax-nuts a fit's random keys come from ``seed`` and its
        position in ``datasets``, so its draws do not depend on which fits run
        with it; other samplers run each fit as ``dataset.fit`` would.

    Returns
    -------
    list or dict
        One :class:`osiris.fit` per dataset (as ``datasets``), or the exception
        that stopped that fit (a warning says which).
    """
    from .fit import fit
    if options.pop('extend', False):
        raise ValueError('fit_many does not extend runs: extend the fits that need more draws one by '
                         'one, with dataset.fit(..., nsamples=N, extend=True).')
    seeds = options.pop('_seeds', None)
    keys, dss = _items(datasets)
    folders = [d.out_folder for d in dss if d.out_folder is not None]
    if len(set(folders)) < len(folders):
        raise ValueError('Two datasets share an out_folder: a folder holds one fit.')
    if nproc > 1 and len(folders) < len(dss):
        raise ValueError('nproc > 1 needs an out_folder for every dataset (the workers save the fits '
                         'there).')
    seeds = list(range(len(dss))) if seeds is None else list(seeds)
    fits, pending = [None] * len(dss), []
    for i, ds in enumerate(dss):
        f = fit.__new__(fit)
        res = f._prepare(ds, sampler, overwrite, dict(options))
        if res is not None:
            f._finish(res, new=False)
        else:
            pending.append(i)
        fits[i] = f
    if pending:
        if nproc > 1:
            _run_workers(fits, [dss[i] for i in pending], pending, [seeds[i] for i in pending],
                         sampler, batch, nproc, options)
        else:
            _run_here(fits, pending, [seeds[i] for i in pending], batch)
    for i, f in enumerate(fits):
        if isinstance(f, Exception):
            warnings.warn(f'Fit {keys[i]!r} failed: {f!r}')
    return dict(zip(keys, fits)) if isinstance(datasets, dict) else fits


def _run_here(fits, pending, seeds, batch):
    """Sample the pending fits in this process."""
    name = fits[pending[0]].sampler
    opts = fits[pending[0]].options

    def done(k, r):
        i = pending[k]
        if isinstance(r, Exception):
            fits[i] = r
        else:
            fits[i]._finish(r, new=True)

    if name == 'blackjax-nuts':
        from .batch import run_batch
        run_batch([fits[i].model for i in pending], name, batch=batch, seeds=seeds, callback=done,
                  **opts)
        return
    from .samplers import run_sampler
    for k, i in enumerate(pending):
        f = fits[i]
        try:
            r = run_sampler(f.model, name, checkpoint=f.out_folder, **f.options)
        except Exception as exc:              # this fit only
            r = exc
        done(k, r)


def _worker(datasets, sampler, batch, seeds, options):
    """A worker process: fit ``datasets`` (they save themselves); returns the errors."""
    out = fit_many(datasets, sampler=sampler, batch=batch, nproc=1, _seeds=seeds, **options)
    return [repr(f) if isinstance(f, Exception) else None for f in out]


def _run_workers(fits, datasets, pending, seeds, sampler, batch, nproc, options):
    """Share the pending fits among ``nproc`` spawned processes, then load their results."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    nproc = min(int(nproc), len(pending))
    ncpu = os.cpu_count() or 1
    if nproc > max(1, ncpu // 2):
        warnings.warn(f'{nproc} JAX worker processes on {ncpu} CPU cores: each keeps about 2.7 cores '
                      'busy; fewer workers are usually faster.')
    parts = [list(range(k, len(pending), nproc)) for k in range(nproc)]
    with ProcessPoolExecutor(nproc, mp_context=mp.get_context('spawn')) as ex:
        jobs = [ex.submit(_worker, [datasets[j] for j in part], sampler, batch, [seeds[j] for j in part],
                          options) for part in parts]
        errors = {}
        for part, job in zip(parts, jobs):
            for j, e in zip(part, job.result()):
                if e is not None:
                    errors[pending[j]] = RuntimeError(e)
    for i in pending:
        if i in errors:
            fits[i] = errors[i]
            continue
        f = fits[i]
        res = f._existing_results(dict(f.options))
        if res is None:
            fits[i] = RuntimeError(f'The worker saved no results in {f.out_folder}.')
        else:
            f._finish(res, new=False)
