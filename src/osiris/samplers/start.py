"""Starting points of the NUTS chains: the posterior maximum from several L-BFGS
starts, refined in scaled coordinates, and the covariance of the Laplace
approximation there (used to whiten the sampled coordinates).

Ported from jstark ``jstark/fitting/jaxfit/samplers.py`` (commit 4b13bd2); the refinement and
the Hessian from gradients are osiris's.
"""
import warnings

import numpy as np

import jax
import jax.numpy as jnp

__all__ = ['find_start', 'laplace_covariance']


def find_start(logdens, prior_set, rng, nstart=8, maxiter=3000, vg=None, extra=None):
    """Maximum of ``logdens`` (unconstrained ``z``) from several L-BFGS starts.

    The best end point is then refined (:func:`_refine`): L-BFGS in coordinates scaled by
    the curvature, with a stricter tolerance. Returns ``(z, cov, info)``: the best point, the
    covariance of the Laplace approximation (:func:`laplace_covariance`) and a dict with the
    log density of every start before and after its first search, and at the refined maximum.
    ``vg``: compiled value-and-gradient of ``-logdens`` (batched fits share it; default:
    compiled here). ``extra``: more starting points (unconstrained ``z``), tried first.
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
    z, v = _refine(fun, _gradient(vg), np.asarray(best.x, float), float(best.fun))
    cov, pd = laplace_covariance(logdens, z, vg=vg)
    return z, cov, dict(logdensity_start=np.asarray(before), logdensity_end=np.asarray(after),
                        logdensity_max=-v, hessian_positive_definite=pd)


def _gradient(vg):
    """Gradient function of ``vg``: NaN where the value is not finite."""
    def grad(z):
        v, g = vg(jnp.asarray(z))
        return np.asarray(g, float) if np.isfinite(float(v)) else np.full(np.shape(z), np.nan)
    return grad


def _gradient_difference(grad, z, i, h):
    """Derivative of ``grad`` along coordinate ``i`` (step ``h``): central differences, or
    one-sided next to a point where the density is not finite."""
    e = np.zeros(z.size)
    e[i] = h
    up, down = grad(z + e), grad(z - e)
    fu, fd = np.all(np.isfinite(up)), np.all(np.isfinite(down))
    if fu and fd:
        return (up - down) / (2. * h)
    return (up - grad(z)) / h if fu else (grad(z) - down) / h


def _scales(grad, z, max_sd=10., h=1e-6):
    """``1 / sqrt(|curvature|)`` of every coordinate (at most ``max_sd``)."""
    c = np.array([abs(_gradient_difference(grad, z, i, h)[i]) for i in range(z.size)])
    return 1. / np.sqrt(np.maximum(np.where(np.isfinite(c), c, 1.), 1. / max_sd ** 2))


def _refine(fun, grad, z, v, rounds=20, maxiter=1000, tol=1e-2):
    """Minimum of ``fun`` (``-ln density`` and its gradient) from ``z``, where it is ``v``
    (``grad``: the gradient alone, :func:`_gradient`).

    The unconstrained coordinates of a large fit can differ by 1e5 in scale, which slows
    L-BFGS down, and SciPy's default tolerance is relative: with a log density of 1e5 it stops
    at gains of 3e-4 per iteration, far from the maximum. So every coordinate is scaled by its
    curvature and the search repeated with a tolerance near the rounding error, until a round
    gains less than ``tol`` in the log density. Never worse than ``z``. Returns ``(z, v)``.
    """
    from scipy.optimize import minimize
    for _ in range(rounds):
        s, c = _scales(grad, z), z

        def scaled(u):
            f, g = fun(c + s * u)
            return f, s * g

        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r = minimize(scaled, np.zeros(z.size), jac=True, method='L-BFGS-B',
                         options=dict(maxiter=maxiter, ftol=1e-15, gtol=1e-6))
        gain = v - float(r.fun)
        if gain > 0:
            z, v = c + s * r.x, float(r.fun)
        if not gain > tol:
            break
    return z, v


def laplace_covariance(logdens, z, max_sd=10., vg=None):
    """Covariance of the Laplace approximation of ``logdens`` at ``z`` (unconstrained).

    The Hessian of ``-logdens`` comes from differences of its gradient, with steps of 0.01
    times the width of each coordinate (2 ndim gradients; for large fits much faster than the
    compiled Hessian, and it needs no finite second derivatives). Its eigenvalues, in
    coordinates scaled by the curvature, are replaced by their absolute values and floored so
    that no direction is wider than ``max_sd``: the result is always positive definite. Returns
    ``(cov, positive_definite)``. ``vg``: compiled value-and-gradient of ``-logdens``
    (default: compiled here).
    """
    if vg is None:
        vg = jax.jit(jax.value_and_grad(lambda q: -logdens(q)))
    grad = _gradient(vg)
    z = np.asarray(z, float)
    s = _scales(grad, z, max_sd)
    H = np.array([_gradient_difference(grad, z, i, 1e-2 * s[i]) * s[i] * s for i in range(z.size)])
    if not np.all(np.isfinite(H)):
        warnings.warn('The curvature of the log density at the maximum is not finite: NUTS runs '
                      'without the Laplace whitening (unit scales), which can need very long '
                      'trajectories. Check the model for NaN derivatives.')
        return np.eye(len(z)), False
    w, V = np.linalg.eigh(0.5 * (H + H.T))
    pd = bool(w.min() > 0)
    V = s[:, None] * V                             # directions in z, of length |V_k|
    w = np.maximum(np.abs(w), np.sum(V ** 2, axis=0) / max_sd ** 2)
    cov = (V / w) @ V.T
    return 0.5 * (cov + cov.T), pd


def _initial_positions(logdens, prior_set, opts, rng, lp=None, vg=None):
    """(nchains, ndim) starting points, the Laplace covariance (or None), its centre and a record.
    ``lp``, ``vg``: compiled log density, and value-and-gradient of its negative (batched fits)."""
    n = opts['nchains']
    lp = jax.jit(logdens) if lp is None else lp
    init = opts['init']
    info = {}
    if isinstance(init, str) and init == 'map':
        zmap, cov, info = find_start(logdens, prior_set, rng, nstart=opts['nstart'], vg=vg)
        if not info['hessian_positive_definite']:
            warnings.warn('The starting point of the chains is not a maximum of the posterior (its '
                          'curvature is not positive definite), so NUTS can be slow. Try more '
                          'optimiser starts (nstart), or give a good point (init={name: value}).')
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

