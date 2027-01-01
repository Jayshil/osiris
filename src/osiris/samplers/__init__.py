"""Samplers of osiris fits: NUTS from blackjax or numpyro, nested slice sampling
and adaptive tempered SMC from blackjax.

Every sampler works on the unconstrained parameters ``z`` of a
:class:`~osiris.distributions.PriorSet` (``JaxModel.log_density``), so the
chains never hit a prior boundary.

Starting points (``init='map'``, default): the maximum of the posterior from
L-BFGS runs started at the prior centre and at ``nstart - 1`` prior draws, the
best one refined in scaled coordinates; each chain then starts at a draw from
the Laplace approximation around it. The samplers work in coordinates whitened
by that approximation (``u = L^-1 (z - z_map)``, ``L L^T`` the Laplace
covariance), where all scales are about 1. ``init='prior'`` starts the chains
at prior draws instead (whitened with the Hessian at the best of them).

Checkpoints (:mod:`.checkpoint`): with a folder, a run saves its state there
every ``checkpoint_every`` seconds (and on Ctrl-C) and the next run with the
same options continues from it. NUTS draws are then taken in
:data:`NUTS_CHUNKS` chunks (same draws as one piece). A finished NUTS run can be extended
from the last state of its chains (``extend``), without a new warmup: the draws are those
of one longer run.

Modules: :mod:`.start` (L-BFGS maximum and Laplace whitening), :mod:`.nuts`,
:mod:`.nss`, :mod:`.smc`, :mod:`.checkpoint`.

Ported from jstark ``jstark/fitting/jaxfit/samplers.py`` (commit 4b13bd2),
split into modules without changes.
"""
import time

import numpy as np

import jax
import jax.numpy as jnp

from .start import find_start, laplace_covariance, _initial_positions  # noqa: F401
from .nuts import NUTS_CHUNKS, _blackjax_nuts, _numpyro_nuts  # noqa: F401
from .nss import _blackjax_nss
from .smc import _blackjax_smc

__all__ = ['SAMPLERS', 'OPTIONS', 'NSS_OPTIONS', 'SMC_OPTIONS', 'EVIDENCE_SAMPLERS', 'options_of', 'sampler_name', 'check_run',
           'find_start', 'laplace_covariance', 'run_sampler', 'NUTS_CHUNKS']

# Samplers of osiris
SAMPLERS = ('blackjax-nuts', 'numpyro-nuts', 'blackjax-nss', 'blackjax-smc')
# samplers with an evidence and one set of resampled posterior draws (no chains)
EVIDENCE_SAMPLERS = ('blackjax-nss', 'blackjax-smc')
# options of the samplers and their defaults
# (target_accept 0.9 and a dense mass matrix: transit models curve sharply at the contact
# points, and b, a/R*, Rp/R* and the limb darkening are correlated; on a 600-point transit with a
# ramp, 0.8 and a diagonal mass gave 39 divergences and ESS ~120 for b and a, these ESS ~1200)
# dense_mass None: dense, except for numpyro-nuts from DENSE_MAX free parameters on
OPTIONS = dict(nchains=4, nwarmup=1000, nsamples=1000, seed=0, target_accept=0.9,
               max_tree_depth=10, dense_mass=None, chain_method='vectorized', init='map',
               nstart=8, progress=True, checkpoint_every=600.)

# Both NUTS samplers estimate the mass matrix first from 25 warmup draws (Stan's schedule), which
# cannot determine a dense matrix of 25 parameters or more: the other directions get widths of
# ~0.01 instead of ~1, and every trajectory reaches max_tree_depth. blackjax can keep the matrix
# close to the previous one while the draws are few (nuts.window_adaptation); numpyro cannot.
DENSE_MAX = 25


# options of the nested slice sampler (blackjax-nss); None: chosen from nlive and the dimension
NSS_OPTIONS = dict(nlive=500, num_delete=None, num_inner_steps=None, dlogz=0.01, max_steps=200000,
                   nsamples=None, seed=0, progress=True, checkpoint_every=600.)

# options of adaptive tempered SMC (blackjax-smc); nsamples None: nparticles draws
SMC_OPTIONS = dict(nparticles=4000, ngroups=4, target_ess=0.9, inner_kernel='nuts', num_mcmc_steps=10,
                   max_tree_depth=6, num_integration_steps=10, target_accept=0.65, max_steps=1000,
                   nsamples=None, seed=0, progress=True, checkpoint_every=600.)



def sampler_name(name):
    """Standard name of a sampler (``'blackjax_nuts'`` -> ``'blackjax-nuts'``), or None
    for an unknown one."""
    if not isinstance(name, str):
        return None
    s = name.strip().lower().replace('_', '-')
    return s if s in SAMPLERS else None


def options_of(name):
    """Options and defaults of a JAX sampler."""
    return {'blackjax-nss': NSS_OPTIONS, 'blackjax-smc': SMC_OPTIONS}.get(name, OPTIONS)


def _check_options(options, name='blackjax-nuts'):
    defaults = options_of(name)
    out = dict(defaults)
    unknown = set(options) - set(defaults)
    if unknown:
        raise TypeError(f'Unknown option(s) of {name}: {sorted(unknown)} (available: {sorted(defaults)}).')
    out.update(options)
    if out['checkpoint_every'] is not None:
        out['checkpoint_every'] = float(out['checkpoint_every'])
        if not out['checkpoint_every'] > 0:
            raise ValueError('checkpoint_every must be positive (seconds), or None for no checkpoints.')
    if name == 'blackjax-smc':
        for k in ('nparticles', 'ngroups', 'num_mcmc_steps', 'max_tree_depth', 'num_integration_steps',
                  'max_steps', 'nsamples'):
            if out[k] is not None:
                out[k] = int(out[k])
                if out[k] < 1:
                    raise ValueError(f'{k} must be positive.')
        if out['inner_kernel'] not in ('hmc', 'nuts'):
            raise ValueError("inner_kernel must be 'hmc' or 'nuts'.")
        if out['nparticles'] // out['ngroups'] < 10:
            raise ValueError('nparticles / ngroups must be at least 10 (particles per group).')
        for k in ('target_ess', 'target_accept'):
            if not 0 < float(out[k]) < 1:
                raise ValueError(f'{k} must be between 0 and 1.')
        return out
    if name == 'blackjax-nss':
        for k in ('nlive', 'num_delete', 'num_inner_steps', 'max_steps', 'nsamples'):
            if out[k] is not None:
                out[k] = int(out[k])
                if out[k] < 1:
                    raise ValueError(f'{k} must be positive.')
        if out['num_delete'] is not None and out['num_delete'] >= out['nlive']:
            raise ValueError('num_delete must be smaller than nlive.')
        if not float(out['dlogz']) > 0:
            raise ValueError('dlogz must be positive.')
        return out
    for k in ('nchains', 'nwarmup', 'nsamples', 'max_tree_depth', 'nstart'):
        out[k] = int(out[k])
        if out[k] < (0 if k == 'nwarmup' else 1):
            raise ValueError(f'{k} must be positive.')
    if not 0 < float(out['target_accept']) < 1:
        raise ValueError('target_accept must be between 0 and 1.')
    if out['chain_method'] not in ('vectorized', 'sequential'):
        raise ValueError("chain_method must be 'vectorized' (all chains at once) or 'sequential'.")
    return out


def check_run(sampler, options, ndim=None):
    """Standard sampler name and complete options; raises for unknown ones. ``ndim``: the number
    of free parameters, needed to choose ``dense_mass`` for ``numpyro-nuts`` (without it, an
    option that was not given stays None)."""
    name = sampler_name(sampler)
    if name is None:
        raise ValueError(f'Unknown sampler {sampler!r} (available: {list(SAMPLERS)}).')
    opts = _check_options(options, name)
    if 'dense_mass' in opts and opts['dense_mass'] is None:
        if name != 'numpyro-nuts':
            opts['dense_mass'] = True
        elif ndim is not None:
            opts['dense_mass'] = ndim < DENSE_MAX
    return name, opts


def run_sampler(model, sampler, checkpoint=None, extend=None, **options):
    """Sample the posterior of a :class:`~osiris.models.JaxModel`.

    Parameters
    ----------
    model : JaxModel
    sampler : str
        ``'blackjax-nuts'``, ``'numpyro-nuts'`` (NUTS), ``'blackjax-nss'``
        (nested slice sampling: posterior and evidence ``lnZ``) or ``'blackjax-smc'``
        (adaptive tempered sequential Monte Carlo: posterior and ``lnZ``).
    **options
        ``nchains`` (4), ``nwarmup`` (1000), ``nsamples`` (1000 per chain),
        ``seed`` (0), ``target_accept`` (0.9), ``max_tree_depth`` (10),
        ``dense_mass`` (None: a dense mass matrix, but a diagonal one for
        ``numpyro-nuts`` from 25 free parameters on; True or False: always
        that one), ``chain_method`` (``'vectorized'``: all
        chains in one vmapped computation; ``'sequential'``), ``init``
        (``'map'``, ``'prior'``, a dict ``{name: value}`` or an array of
        parameter values), ``nstart`` (8 optimiser starts), ``progress`` (True:
        progress bars for the warmup and the draws, steps per second and time left).
        ``blackjax-nss``: ``nlive`` (500), ``num_delete`` (nlive / 10
        replaced per step), ``num_inner_steps`` (5 x dimension slice steps
        per new point), ``dlogz`` (0.01), ``max_steps``, ``nsamples``
        (posterior draws; default the effective sample size), ``seed``,
        ``progress``. ``blackjax-smc``: ``nparticles`` (4000, split into
        ``ngroups`` (4) independent runs of 1000, whose spread gives ``lnZerr``),
        ``target_ess`` (0.9: each temperature keeps 90% of the effective sample
        size), ``inner_kernel`` (``'nuts'`` or ``'hmc'``), ``num_mcmc_steps`` (10
        moves per temperature), ``max_tree_depth`` (6, NUTS),
        ``num_integration_steps`` (10, HMC), ``target_accept`` (0.65, tunes the
        step size), ``max_steps`` (1000), ``nsamples`` (posterior draws; default
        ``nparticles``), ``seed``, ``progress``. All: ``checkpoint_every`` (600 s;
        None: no checkpoints).
    checkpoint : str or None
        Folder of the checkpoint (:mod:`.checkpoint`): an unfinished run
        saved there with the same options is continued, and this run saves
        its state every ``checkpoint_every`` seconds and on Ctrl-C. The file
        stays after the run (``osiris.fit`` removes it once the results
        are saved; ``Checkpoint.remove`` otherwise). None (default): none.
    extend : dict or None
        NUTS: the final state of a finished run of the same model and options
        (``JaxResults.state``). Its chains are continued, without a new warmup, up to
        ``nsamples`` draws each in total. Only the new draws are returned
        (``JaxResults.extended`` joins them to the earlier ones).

    Returns
    -------
    :class:`~osiris.results.JaxResults`
    """
    from ..results import JaxResults
    from .checkpoint import Checkpoint
    name, opts = check_run(sampler, options, model.prior_set.ndim)
    ck = None
    if checkpoint is not None and opts['checkpoint_every'] is not None:
        ck = Checkpoint(checkpoint, name, opts)
    saved = ck.load() if ck is not None else None
    ndone = 0
    if extend is not None:
        from .checkpoint import changed_options
        ndone = int(extend['ndraws'])
        if name in EVIDENCE_SAMPLERS or extend['sampler'] != name:
            raise ValueError(f'extend: a {extend["sampler"]} run cannot be extended with {name}.')
        if changed_options(extend, opts):
            raise ValueError(f'extend: options {changed_options(extend, opts)} differ from the run\'s.')
        if opts['nsamples'] <= ndone:
            raise ValueError(f'extend: nsamples ({opts["nsamples"]}) is the total per chain and must exceed '
                             f'the {ndone} draws of the run.')
    if saved is not None and saved.get('extends', 0) != ndone:
        raise RuntimeError(f'{ck.path} does not continue a run of {ndone} draws per chain (but of '
                           f'{saved.get("extends", 0)}): delete it to start again.')
    if saved is not None and opts['progress']:
        print(f'{name}: continuing the run saved in {ck.path}', flush=True)
    data = model.data

    def logdens(z):
        return model._log_density(z, data)

    t = time.time()
    lp = jax.jit(logdens)
    try:
        float(lp(jnp.asarray(model.prior_set.unconstrain(model.prior_set.centre()))))
    except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError) as exc:
        raise TypeError('A function of yours (non-linear function or extra_loglikelihood) converts '
                        'JAX arrays to NumPy: write it with jax.numpy (import jax.numpy as jnp; '
                        f'jnp.exp, jnp.sin, ...) for the JAX samplers ({exc}).') from exc
    if name == 'blackjax-nss':
        return _blackjax_nss(model, opts, ck, saved)
    if name == 'blackjax-smc':
        return _blackjax_smc(model, opts, ck, saved)
    rng = np.random.default_rng(opts['seed'])
    if saved is not None or extend is not None:
        begin = (saved or extend)['start']
        z0, cov, centre, start, tstart = (begin[k] for k in ('z0', 'cov', 'centre', 'info', 'time'))
    else:
        if opts['progress'] and isinstance(opts['init'], str) and opts['init'] == 'map':
            print(f'{name}: posterior maximum from {opts["nstart"]} starts', flush=True)
        z0, cov, centre, start = _initial_positions(logdens, model.prior_set, opts, rng)
        tstart = time.time() - t
        if cov is None:      # init='prior' or given values: scales from the best starting point
            best = z0[int(np.argmax([float(lp(jnp.asarray(q))) for q in z0]))]
            cov, start['hessian_positive_definite'] = laplace_covariance(logdens, best)
            centre = best
    first = dict(z0=z0, cov=cov, centre=centre, info=start, time=tstart)
    resumes = 0 if saved is None else saved['resumes'] + 1

    def save(**run):
        ck.save(dict(start=first, run=run, resumes=resumes, extends=ndone))

    if ck is not None and saved is None and extend is None:
        save()
    # Sample u = L^-1 (z - centre), whitened by the Laplace approximation (L L^T = cov): every
    # scale is ~1 and the correlations at the maximum are removed. The warmup's mass-matrix
    # regularisation assumes unit scales (it adds ~1e-3 to the variances), so without this
    # parameters with small posterior widths get far too large a mass matrix and tiny steps.
    # An affine map: the posterior is unchanged (constant Jacobian).
    L, c = np.linalg.cholesky(cov), centre
    Lj, cj = jnp.asarray(L), jnp.asarray(c)

    def target(u):
        return logdens(cj + Lj @ u)

    u0 = np.linalg.solve(L, (z0 - c).T).T
    key = jax.random.PRNGKey(opts['seed'])
    run = _blackjax_nuts if name == 'blackjax-nuts' else _numpyro_nuts
    resume = None if saved is None else saved['run']
    if extend is not None and resume is None:
        resume = dict(warm=extend['warm'], tw=0.)
    out = run(target, u0, None, dict(opts, nsamples=opts['nsamples'] - ndone), key, ck=ck, resume=resume,
              save=save, first=ndone)
    out['z'] = c + out['z'] @ L.T
    out['time_start'] = tstart if extend is None else 0.
    start = dict(start)
    if ck is not None:
        start['checkpoint'] = dict(resumes=resumes, writes=ck.writes)
    res = JaxResults.from_chains(model, name, out, settings=opts, start=start)
    res.state = dict(sampler=name, options=dict(opts), ndraws=opts['nsamples'], start=first, warm=out['final'])
    return res
