"""Starting points of the NUTS chains: the posterior maximum from several L-BFGS
starts and the covariance of the Laplace approximation there (used to whiten
the sampled coordinates).

Ported from jstark ``jstark/fitting/jaxfit/samplers.py`` (commit 4b13bd2).
"""
import warnings

import numpy as np

import jax
import jax.numpy as jnp

__all__ = ['find_start', 'laplace_covariance']


def find_start(logdens, prior_set, rng, nstart=8, maxiter=3000, vg=None, hess=None, extra=None):
    """Maximum of ``logdens`` (unconstrained ``z``) from several L-BFGS starts.

    Returns ``(z, cov, info)``: the best point, the covariance of the
    Laplace approximation (None if the Hessian is not positive definite)
    and a dict with the log density of every start before and after.
    ``vg``, ``hess``: compiled value-and-gradient and Hessian of
    ``-logdens`` (batched fits share them; default: compiled here).
    ``extra``: more starting points (unconstrained ``z``), tried first.
    """
    from scipy.optimize import minimize

    if vg is None:
        vg = jax.jit(jax.value_and_grad(lambda z: -logdens(z)))

    def fun(z):
        v, g = vg(jnp.asarray(z))
        v, g = float(v), np.asarray(g, float)
        if not np.isfinite(v) or not np.all(np.isfinite(g)):
            return 1e300, np.zeros_like(z)
        return v, g

    starts = [np.asarray(z, float) for z in (extra or [])]
    nstart = nstart + len(starts)
    starts.append(prior_set.unconstrain(prior_set.centre()))
    draws = prior_set.sample(rng, 20 * nstart)
    for x in draws:
        if len(starts) >= nstart:
            break
        starts.append(prior_set.unconstrain(x))
    good, before = [], []
    for z in starts:
        v = fun(z)[0]
        if v < 1e300:
            good.append(z)
            before.append(-v)
    if not good:
        raise RuntimeError('The log-likelihood is -inf at the prior centre and at all prior '
                           'draws tried: check the priors (e.g. b > 1 + p everywhere, or a '
                           'non-linear function that returns NaN).')
    best, after = None, []
    for z in good:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r = minimize(fun, z, jac=True, method='L-BFGS-B', options=dict(maxiter=maxiter))
        after.append(-float(r.fun))
        if best is None or r.fun < best.fun:
            best = r
    z = np.asarray(best.x, float)
    cov, pd = laplace_covariance(logdens, z, hess=hess)
    return z, cov, dict(logdensity_start=np.asarray(before), logdensity_end=np.asarray(after),
                        logdensity_max=-float(best.fun), hessian_positive_definite=pd)


def laplace_covariance(logdens, z, max_sd=10., hess=None):
    """Covariance of the Laplace approximation of ``logdens`` at ``z`` (unconstrained).

    The eigenvalues of the Hessian of ``-logdens`` are replaced by their
    absolute values and floored at ``1 / max_sd**2``, so the result is
    always positive definite (flat or curved-the-wrong-way directions get a
    width of at most ``max_sd``). Returns ``(cov, positive_definite)``.
    ``hess``: compiled Hessian of ``-logdens`` (default: compiled here).
    """
    if hess is None:
        hess = jax.jit(jax.hessian(lambda q: -logdens(q)))
    H = np.asarray(hess(jnp.asarray(z)), float)
    if not np.all(np.isfinite(H)):
        warnings.warn('The Hessian of the log density at the maximum is not finite: NUTS runs '
                      'without the Laplace whitening (unit scales), which can need very long '
                      'trajectories. Check the model for NaN second derivatives.')
        return np.eye(len(z)), False
    H = 0.5 * (H + H.T)
    w, V = np.linalg.eigh(H)
    pd = bool(w.min() > 0)
    w = np.maximum(np.abs(w), 1. / max_sd ** 2)
    cov = (V / w) @ V.T
    return 0.5 * (cov + cov.T), pd


def _initial_positions(logdens, prior_set, opts, rng, lp=None, vg=None, hess=None):
    """(nchains, ndim) starting points, the Laplace covariance (or None), its centre and a record.
    ``lp``, ``vg``, ``hess``: compiled log density, value-and-gradient and Hessian (batched fits)."""
    n = opts['nchains']
    lp = jax.jit(logdens) if lp is None else lp
    init = opts['init']
    info = {}
    if isinstance(init, str) and init == 'map':
        zmap, cov, info = find_start(logdens, prior_set, rng, nstart=opts['nstart'], vg=vg, hess=hess)
        out = []
        L = np.linalg.cholesky(cov)
        for _ in range(n):
            for _try in range(100):
                dz = L @ rng.standard_normal(zmap.size)
                if np.isfinite(float(lp(jnp.asarray(zmap + dz)))):
                    break
            else:
                dz = 1e-4 * rng.standard_normal(zmap.size)
            out.append(zmap + dz)
        info['map'] = prior_set.constrain(jnp.asarray(zmap))[0]
        return np.asarray(out), cov, zmap, info
    if isinstance(init, str) and init == 'prior':
        out = []
        for x in prior_set.sample(rng, 200 * n):
            z = prior_set.unconstrain(x)
            if np.isfinite(float(lp(jnp.asarray(z)))):
                out.append(z)
            if len(out) == n:
                return np.asarray(out), None, None, info
        raise RuntimeError('Fewer than nchains prior draws with a finite log-likelihood.')
    # values: a dict {name: value} or an array (ndim,) / (nchains, ndim) of parameter values
    if isinstance(init, dict):
        missing = [k for k in prior_set.free if k not in init]
        if missing:
            raise ValueError(f'init: no value for {missing}.')
        x = np.array([init[k] for k in prior_set.free], float)
    else:
        x = np.asarray(init, float)
    single = x.ndim == 1
    x = np.broadcast_to(x, (n, prior_set.ndim)) if single else x
    if x.shape != (n, prior_set.ndim):
        raise ValueError(f'init: shape {x.shape}, expected ({n}, {prior_set.ndim}) or ({prior_set.ndim},).')
    z = np.array([prior_set.unconstrain(xi) for xi in x])
    if single and n > 1:                       # chains that start apart make R-hat meaningful
        z = z + 1e-3 * rng.standard_normal(z.shape)
    return z, None, None, info

