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


_MAX_STEPS, _MAX_SHRINKAGE = 10, 100        # blackjax.nss's defaults (max_steps, max_shrinkage)


def _update_without_waiting(init_state_fn):
    """Update strategy for :func:`blackjax.ns.nss.build_kernel`: the slice moves of its
    default one, with chains that do not wait for each other.

    blackjax maps its chains with ``jax.vmap``, where every loop lasts until its slowest chain
    is done: the chains step out together, shrink together, and begin every slice move
    together. Here every iteration computes one likelihood per chain, and each chain uses it
    for whatever it is doing (stepping out to the left, to the right, or shrinking) and begins its
    next move at once; only the last move ends with a wait. The random keys are used as in
    blackjax (``mcmc/slice.py``: ``_univariate_slice``, ``stepping_out``, ``_shrink``;
    ``ns/from_mcmc.py``: ``update_with_mcmc_take_last``), so the new points are the same.

    ``update_info`` of the steps is ``{'iterations': likelihood batches, 'likelihoods': the
    number each chain needed}``.
    """
    from blackjax.ns.nss import sample_direction_from_covariance_factor as sample_direction
    split, uniform = jax.random.split, jax.random.uniform
    LEFT, RIGHT, SHRINK = 0, 1, 2

    def strategy(constrained_step_fn, num_inner_steps, num_delete):
        del constrained_step_fn             # blackjax's slice move, written out below

        def update(rng_key, state, loglikelihood_0, covariance_factor):
            choice_key, sample_key = split(rng_key)
            particles = state.particles
            w = (particles.loglikelihood > loglikelihood_0).astype(jnp.float32)
            w = jnp.where(w.sum() > 0., w, jnp.ones_like(w))
            first = jax.random.choice(choice_key, len(w), shape=(num_delete,), p=w / w.sum(), replace=True)
            keys = jax.vmap(lambda k: split(k, num_inner_steps))(split(sample_key, num_delete))

            def begin(key, point):
                """A new slice move from ``point``: direction, level and first bracket."""
                prop_key, slice_key = split(key)
                level_key, interval_key, shrink_key = split(slice_key, 3)
                u_key, jk_key = split(interval_key)
                left = -uniform(u_key)
                j = jnp.floor(_MAX_STEPS * uniform(jk_key)).astype(int)
                return dict(direction=sample_direction(prop_key, point.position, covariance_factor),
                            level=point.logdensity + jnp.log(uniform(level_key)), key=shrink_key,
                            left=left, right=left + 1., nleft=j, nright=(_MAX_STEPS - 1) - j,
                            nshrink=jnp.asarray(0), phase=jnp.asarray(LEFT), t=left)

            def advance(keys, c):
                """One likelihood of one chain."""
                m, point = c['move'], c['point']
                x = jax.tree.map(lambda p, d: p + m['t'] * d, point.position, m['direction'])
                new = init_state_fn(x, loglikelihood_birth=loglikelihood_0)
                inside = (new.logdensity >= m['level']) & (new.loglikelihood > loglikelihood_0)
                phase, t = m['phase'], m['t']
                is_left, is_right, is_shrink = phase == LEFT, phase == RIGHT, phase == SHRINK
                # stepping out: on while the end is inside the slice and steps are left
                more_left = is_left & inside & (m['nleft'] > 0)
                more_right = is_right & inside & (m['nright'] > 0)
                left = jnp.where(more_left, m['left'] - 1., m['left'])
                right = jnp.where(more_right, m['right'] + 1., m['right'])
                # shrinking: the bracket ends at a point outside the slice
                found = is_shrink & inside
                left = jnp.where(is_shrink & (t < 0.), t, left)
                right = jnp.where(is_shrink & (t >= 0.), t, right)
                nshrink = m['nshrink'] + is_shrink
                end = found | (is_shrink & (nshrink >= _MAX_SHRINKAGE))      # else the chain stays put
                # the next point to try
                next_phase = jnp.where(is_left & ~more_left, RIGHT, jnp.where(is_right & ~more_right, SHRINK, phase))
                draws = next_phase == SHRINK
                key, sub = split(m['key'])
                t = jnp.where(draws, left + uniform(sub) * (right - left),
                              jnp.where(next_phase == LEFT, left, right))
                cont = dict(m, left=left, right=right, nleft=m['nleft'] - more_left,
                            nright=m['nright'] - more_right, nshrink=nshrink, phase=next_phase, t=t,
                            key=jnp.where(draws, key, m['key']))
                point = jax.tree.map(lambda a, b: jnp.where(found, a, b), new, point)
                i = c['i'] + end
                fresh = begin(keys[jnp.minimum(i, num_inner_steps - 1)], point)
                move = jax.tree.map(lambda a, b: jnp.where(end, a, b), fresh, cont)
                out = dict(point=point, move=move, i=i, n=c['n'] + 1)
                done = c['i'] >= num_inner_steps
                return jax.tree.map(lambda a, b: jnp.where(done, a, b), c, out)

            start = jax.tree.map(lambda x: x[first], particles)
            zero = jnp.zeros(num_delete, int)
            chains = dict(point=start, move=jax.vmap(begin)(keys[:, 0], start), i=zero, n=zero)
            chains = jax.lax.while_loop(lambda c: jnp.any(c['i'] < num_inner_steps),
                                        lambda c: jax.vmap(advance)(keys, c), chains)
            new = chains['point']
            new = new._replace(loglikelihood_birth=jnp.full_like(new.loglikelihood_birth, loglikelihood_0))
            return new, dict(iterations=jnp.max(chains['n']), likelihoods=chains['n'])

        return update

    return strategy


def _algorithm(logprior, loglike, num_inner_steps, num_delete):
    """:func:`blackjax.nss` with :func:`_update_without_waiting`."""
    from functools import partial
    import blackjax
    from blackjax.ns.base import init_state_strategy
    init_state_fn = partial(init_state_strategy, logprior_fn=logprior, loglikelihood_fn=loglike)
    return blackjax.nss(logprior_fn=logprior, loglikelihood_fn=loglike, num_inner_steps=num_inner_steps,
                        num_delete=num_delete, max_steps=_MAX_STEPS, max_shrinkage=_MAX_SHRINKAGE,
                        update_strategy=_update_without_waiting(init_state_fn))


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

    algo = _algorithm(logprior, loglike, ninner, ndel)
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
        # (checkpoints of earlier versions also hold the diagnostics of every slice move)
        dead, resumes = [d._replace(update_info=None) for d in dead], saved['resumes'] + 1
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
            dead.append(info._replace(update_info=None))     # the dead points alone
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
    fin = nsu.finalise(state, dead, update_info=False)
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
