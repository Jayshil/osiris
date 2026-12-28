"""Nested slice sampling from blackjax (posterior and evidence).

Ported from jstark ``jstark/fitting/jaxfit/samplers.py`` (commit 4b13bd2).
"""
import time

import numpy as np

import jax
import jax.numpy as jnp

__all__ = []


def _in_groups(f, size):
    """``f`` (one point -> scalar), which under ``jax.vmap`` over more than ``size`` points
    evaluates them ``size`` at a time (:func:`jax.lax.map`), so that its memory does not grow
    with their number. Up to ``size`` points: a plain ``vmap``."""
    g = jax.custom_batching.custom_vmap(f)

    @g.def_vmap
    def rule(n, batched, z):
        return (jax.vmap(f)(z) if n <= size else jax.lax.map(f, z, batch_size=size)), True

    return g


def _blackjax_nss(model, opts, ck=None, saved=None):
    """blackjax nested slice sampling (Yallup, Kroupa & Handley 2026) on the unconstrained ``z``.

    The prior there is the prior density of ``z`` (prior at ``x(z)`` times
    the Jacobian), normalised, so ``lnZ`` is the evidence of the given
    priors, comparable with dynesty's (juliet). Live points start at prior draws;
    the run stops when the live points could add less than ``dlogz`` to
    ``lnZ`` (dynesty's criterion). Posterior draws are resampled from the
    weighted dead points (``nsamples``, default the effective sample size).
    The likelihoods of the starting live points are computed ``num_delete`` at a time, as
    in the steps, so the start needs no more memory than a step.
    ``ck``, ``saved``: :class:`~.checkpoint.Checkpoint` and its saved state (live
    points, integrator, dead points, key) to continue from.
    """
    import blackjax
    from blackjax.ns import utils as nsu
    from jax.scipy.special import logsumexp
    from ..results import JaxResults

    ps, data = model.prior_set, model.data
    nlive, ndim = opts['nlive'], ps.ndim
    ndel = opts['num_delete'] or max(1, nlive // 10)
    ninner = opts['num_inner_steps'] or max(5, 5 * ndim)

    def logprior(z):
        return ps.log_density(z)[0]

    def loglike(z):
        return model._log_likelihood(ps.constrain(z)[0], data)

    loglike = _in_groups(loglike, ndel)      # all live points at once may not fit in memory

    algo = blackjax.nss(logprior_fn=logprior, loglikelihood_fn=loglike, num_inner_steps=ninner,
                        num_delete=ndel)
    t = time.time()
    if saved is None:
        rng = np.random.default_rng(opts['seed'])
        z0 = np.array([ps.unconstrain(x) for x in ps.sample(rng, nlive)])
        ll0 = np.asarray(jax.jit(jax.vmap(loglike))(jnp.asarray(z0)))
        if not np.any(np.isfinite(ll0)):
            raise RuntimeError('The log-likelihood is -inf at all prior draws: check the priors.')
        key = jax.random.PRNGKey(opts['seed'])
        key, k0 = jax.random.split(key)
        state = algo.init(jnp.asarray(z0), rng_key=k0)
        dead, nstep, elapsed, resumes = [], 0, 0., 0
    else:
        state, dead, key, nstep, elapsed = (saved[k] for k in ('state', 'dead', 'key', 'nstep', 'elapsed'))
        dead, resumes = list(dead), saved['resumes'] + 1
    step = jax.jit(algo.step)
    if opts['progress']:
        print(f'blackjax-nss: {nlive} live points, {ndel} replaced per step, {ninner} slice steps '
              f'each, until dlogz < {opts["dlogz"]}', flush=True)
    dlogz = np.inf
    if nstep:
        I = state.integrator
        dlogz = float(jnp.logaddexp(I.logZ, I.logZ_live) - I.logZ)
    report = time.time()
    progress = (state, len(dead), key, nstep)

    def save(p):                        # p: (state, number of dead steps, key, steps)
        ck.save(dict(state=p[0], dead=dead[:p[1]], key=p[2], nstep=p[3], resumes=resumes,
                     elapsed=elapsed + time.time() - t))

    try:
        while dlogz >= opts['dlogz'] and nstep < opts['max_steps']:
            key, k = jax.random.split(key)
            state, info = step(k, state)
            dead.append(info)
            nstep += 1
            progress = (state, len(dead), key, nstep)
            I = state.integrator
            dlogz = float(jnp.logaddexp(I.logZ, I.logZ_live) - I.logZ)
            if ck is not None and dlogz >= opts['dlogz'] and ck.due():
                save(progress)
            if opts['progress'] and time.time() - report > 30.:
                print(f'  step {nstep}: lnZ {float(I.logZ):.2f}, dlogz {dlogz:.3g}', flush=True)
                report = time.time()
    except KeyboardInterrupt:
        if ck is not None and progress[3]:
            save(progress)
            print(f'blackjax-nss: interrupted; {progress[3]} steps saved in {ck.path}', flush=True)
        raise
    converged = dlogz < opts['dlogz']
    fin = nsu.finalise(state, dead)
    k1, k2, k3 = jax.random.split(key, 3)
    lnz = np.asarray(logsumexp(nsu.log_weights(k1, fin, shape=200), axis=0))
    ess = float(nsu.ess(k2, fin))
    n = opts['nsamples'] or max(1, int(ess))
    draws = nsu.sample(k3, fin, shape=n)
    z = np.asarray(draws.position)[None]
    tt = elapsed + time.time() - t
    out = dict(z=z, logdensity=np.asarray(draws.loglikelihood)[None], diverging=np.zeros((1, n), bool),
               num_steps=np.zeros((1, n), int), accept=np.ones((1, n)), step_size=np.zeros(1),
               time_sampling=tt)
    ndead = int(np.asarray(fin.particles.loglikelihood).size)
    settings = dict(opts, num_delete=ndel, num_inner_steps=ninner)
    start = dict(steps=nstep, ndead=ndead, ess=ess, dlogz=dlogz, converged=bool(converged))
    if ck is not None:
        start['checkpoint'] = dict(resumes=resumes, writes=ck.writes)
    res = JaxResults.from_chains(model, 'blackjax-nss', out, settings=settings, start=start)
    res.lnZ, res.lnZerr = float(np.mean(lnz)), float(np.std(lnz))
    return res
