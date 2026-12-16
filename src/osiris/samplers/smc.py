"""Adaptive tempered sequential Monte Carlo from blackjax (posterior and evidence).

Particles start at prior draws and move through the tempered posteriors
``prior x likelihood^beta`` from ``beta = 0`` to 1. Each step (blackjax
``adaptive_tempered_smc``):

1. the next ``beta`` is chosen so that the effective sample size of the
   reweighted particles is ``target_ess`` of their number;
2. the particles are resampled (systematic) and moved by ``num_mcmc_steps``
   MCMC steps at the current ``beta``: NUTS by default (``inner_kernel``), or
   HMC with ``num_integration_steps`` leapfrog steps;
3. they are reweighted by ``likelihood^(beta_new - beta)``; the mean weight is
   the step's factor of the evidence.

The moves are tuned between steps: the mass matrix is the inverse of the
weighted covariance of the particles (the sampled coordinates are whitened, as
for NUTS fits) and the step size follows the mean acceptance rate of the
previous step towards ``target_accept``. At ``beta = 1`` one more resampling
and move gives equally weighted posterior draws.

The particles are split into ``ngroups`` independent runs (vmapped, each with
its own temperatures and tuning). ``lnZ`` is the log of the mean of their
evidences, and ``lnZerr`` the standard deviation of their ``lnZ`` over
``sqrt(ngroups)``: measured, not the usual formula from the weights, which
assumes the moves decorrelate the particles completely and was 8 times too
small on a transit fit. The posterior draws come from all groups, each weighted
by its evidence.

Defaults (decided with the user, notes 3.11): 4 groups of 1000 particles,
NUTS moves, ``target_ess`` 0.9. On a transit fit (5 parameters, a wide
log-uniform jitter prior; reference lnZ from importance sampling 1317.155 +-
0.015) single runs of 1000 particles with NUTS and target_ess 0.9 gave a mean
lnZ 0.14 above the reference (scatter 0.59); with fixed-length HMC moves, a
target_ess of 0.5 or groups of 250 particles the runs came out 1 to 1.7 low
(the evidence estimate is unbiased but skewed: noisy runs are low in log).
Nested slice sampling was 0.67 low there and juliet's dynesty 0.37.

Every particle's moves are vmapped: thousands of particles run at once, which
suits GPUs.
"""
import time

import numpy as np

import jax
import jax.numpy as jnp

__all__ = []

_BAD = -1e300          # log-likelihood of particles where it is -inf or NaN (weight 0)


def _weighted_cov(z, w):
    m = w @ z
    d = z - m
    cov = (d * w[:, None]).T @ d
    return 0.5 * (cov + cov.T)


def _blackjax_smc(model, opts, ck=None, saved=None):
    """blackjax adaptive tempered SMC on the unconstrained ``z`` (see the module docstring).

    The prior is the prior density of ``z`` (prior at ``x(z)`` times the
    Jacobian), from which the particles start, so ``lnZ`` is the evidence of the
    given priors, comparable with blackjax-nss and dynesty. ``ck``, ``saved``:
    :class:`~.checkpoint.Checkpoint` and its saved state to continue from.
    """
    import blackjax
    from blackjax.smc import adaptive_tempered, resampling
    from jax.scipy.special import logsumexp
    from ..results import JaxResults

    ps, data = model.prior_set, model.data
    ng, ndim = opts['ngroups'], ps.ndim
    n = opts['nparticles'] // ng                  # particles per group
    nmcmc = opts['num_mcmc_steps']
    nuts = opts['inner_kernel'] == 'nuts'
    length = opts['max_tree_depth'] if nuts else opts['num_integration_steps']
    target_acc = float(opts['target_accept'])

    def logprior(z):
        return ps.log_density(z)[0]

    def loglike(z):
        ll = model._log_likelihood(ps.constrain(z)[0], data)
        return jnp.where(jnp.isfinite(ll), ll, _BAD)

    inner = blackjax.nuts.build_kernel() if nuts else blackjax.hmc.build_kernel()

    def mcmc_step(key, state, logdensity, step_size, inverse_mass_matrix):
        return inner(key, state, logdensity, step_size, inverse_mass_matrix, length)

    kernel = adaptive_tempered.build_kernel(logprior, loglike, mcmc_step, blackjax.hmc.init,
                                            resampling.systematic, float(opts['target_ess']))
    # the groups are independent SMC runs, vmapped: each with its own temperatures, step
    # size and mass matrix
    step = jax.jit(jax.vmap(lambda k, s, p: kernel(k, s, nmcmc, p)))
    t = time.time()
    if saved is None:
        rng = np.random.default_rng(opts['seed'])
        z0 = np.array([ps.unconstrain(x) for x in ps.sample(rng, ng * n)])
        ll0 = np.asarray(jax.jit(jax.vmap(loglike))(jnp.asarray(z0)))
        if not np.any(ll0 > _BAD):
            raise RuntimeError('The log-likelihood is -inf at all prior draws: check the priors.')
        state = jax.vmap(adaptive_tempered.init)(jnp.asarray(z0.reshape(ng, n, ndim)))
        key = jax.random.PRNGKey(opts['seed'])
        rec = dict(beta=[[0.] * ng], lnz=[], ess=[], accept=[], step_size=[], unique=[])
        eps = np.full(ng, 0.5)
        done = np.zeros(ng, bool)
        nstep, elapsed, resumes = 0, 0., 0
    else:
        state, key, rec, eps, done, nstep, elapsed = (saved[k] for k in ('state', 'key', 'rec', 'eps', 'done',
                                                                         'nstep', 'elapsed'))
        resumes = saved['resumes'] + 1
    if opts['progress']:
        what = (f'NUTS moves (max tree depth {length})' if nuts else f'HMC moves of {length} leapfrog steps')
        print(f'blackjax-smc: {ng} groups of {n} particles, target ESS {opts["target_ess"]}, {nmcmc} '
              f'{what} per temperature', flush=True)
    report = time.time()

    def save():
        ck.save(dict(state=state, key=key, rec=rec, eps=eps, done=done, nstep=nstep, resumes=resumes,
                     elapsed=elapsed + time.time() - t))

    def params(st):
        z, w = np.asarray(st.particles), np.asarray(st.weights)
        cov = np.stack([_weighted_cov(z[g], w[g]) for g in range(ng)]) + 1e-10 * np.eye(ndim)
        return dict(step_size=jnp.asarray(eps[:, None]), inverse_mass_matrix=jnp.asarray(cov[:, None]))

    try:
        while not np.all(done) and nstep < opts['max_steps']:
            at_one = np.asarray(state.tempering_param) >= 1.   # these move once more at beta = 1
            key, k = jax.random.split(key)
            state, info = step(jax.random.split(k, ng), state, params(state))
            nstep += 1
            done = done | at_one
            w = np.asarray(state.weights)
            acc = np.asarray(info.update_info.acceptance_rate).reshape(ng, -1).mean(axis=1)
            rec['beta'].append(np.asarray(state.tempering_param, float).tolist())
            rec['lnz'].append(np.asarray(info.log_likelihood_increment, float).tolist())
            rec['ess'].append((1. / np.sum(w ** 2, axis=1)).tolist())
            rec['accept'].append(acc.tolist())
            rec['step_size'].append(eps.tolist())
            rec['unique'].append([int(np.unique(a).size) for a in np.asarray(info.ancestors)])
            eps = eps * np.clip(np.exp(2. * (acc - target_acc)), 0.5, 2.)
            if ck is not None and not np.all(done) and ck.due():
                save()
            if opts['progress'] and time.time() - report > 30.:
                print(f'  step {nstep}: beta {np.min(rec["beta"][-1]):.3g} (slowest group), '
                      f'acceptance {np.mean(acc):.2f}', flush=True)
                report = time.time()
    except KeyboardInterrupt:
        if ck is not None and nstep:
            save()
            print(f'blackjax-smc: interrupted; {nstep} steps saved in {ck.path}', flush=True)
        raise
    converged = bool(np.all(done))
    # evidence: each group's is the sum of its increments; combined, their mean. The error is
    # the spread of the groups' lnZ (independent runs) over sqrt(ngroups).
    lnz_g = np.sum(np.asarray(rec['lnz']), axis=0)
    lnz = float(logsumexp(lnz_g) - np.log(ng))
    lnzerr = float(np.std(lnz_g, ddof=1) / np.sqrt(ng)) if ng > 1 else float('nan')
    # the posterior: the groups' particles, each group weighted by its evidence
    wg = np.exp(lnz_g - logsumexp(lnz_g))
    wall = (np.asarray(state.weights) * wg[:, None]).ravel()
    nout = opts['nsamples'] or ng * n
    key, k = jax.random.split(key)
    idx = np.asarray(resampling.systematic(k, jnp.asarray(wall / wall.sum()), nout))
    z = np.asarray(state.particles).reshape(ng * n, ndim)[idx]
    ll = np.asarray(jax.jit(jax.vmap(loglike))(jnp.asarray(z)))
    tt = elapsed + time.time() - t
    acc_all = np.asarray(rec['accept'])
    out = dict(z=z[None], logdensity=ll[None], diverging=np.zeros((1, nout), bool),
               num_steps=np.zeros((1, nout), int), accept=np.full((1, nout), float(np.mean(acc_all[-1]))),
               step_size=np.asarray(rec['step_size'][-1]), time_sampling=tt)
    beta = np.asarray(rec['beta'])
    temps = [int(np.sum(beta[1:, g] > beta[:-1, g])) for g in range(ng)]   # reweighting steps
    start = dict(steps=nstep, temperatures=temps, groups=ng, particles_per_group=n,
                 lnZ_groups=lnz_g.tolist(), group_weights=wg.tolist(),
                 ess=float(np.sum(wall) ** 2 / np.sum(wall ** 2)) if converged else float('nan'),
                 converged=converged, accept=np.mean(acc_all, axis=1).tolist(), beta=rec['beta'],
                 step_size=rec['step_size'], unique=int(np.sum(rec['unique'][-1])))
    if ck is not None:
        start['checkpoint'] = dict(resumes=resumes, writes=ck.writes)
    res = JaxResults.from_chains(model, 'blackjax-smc', out, settings=dict(opts), start=start)
    res.lnZ, res.lnZerr = lnz, lnzerr
    return res
