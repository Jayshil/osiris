"""juliet's GP kernels of light curves and radial velocities, in tinygp.

The kernel of a dataset is chosen by the names of its ``GP_`` priors, as in
juliet (``juliet.fit.gaussian_process``), and parametrised as juliet
parametrises celerite and george:

=========================  ===============  ======================================
juliet kernel              variables        k(tau)
=========================  ===============  ======================================
CeleriteExpKernel          sigma, timescale ``sigma exp(-timescale tau)`` (juliet
                                            puts ``log sigma`` and ``log
                                            timescale`` into celerite's
                                            ``RealTerm(log_a, log_c)``)
CeleriteMaternKernel       sigma, rho       Matern-3/2 (celerite's
                                            ``Matern32Term``, which approximates
                                            it with ``eps = 0.01``)
CeleriteMaternExpKernel    sigma, timescale ``RealTerm(sigma, timescale) x
                           rho              Matern32Term(1, rho)``
CeleriteSHOKernel          S0, Q, omega0    SHO (``sigma^2 = S0 omega0 Q``)
CeleriteQPKernel           B, L, Prot, C    juliet's ``RotationTerm``
CeleriteDoubleSHOKernel    sigma, Q0,       celerite2's ``RotationTerm``: two SHOs,
                           period, f, dQ    at ``period`` and ``period / 2``
CeleriteMaternSHOKernel    sigma, rho, S0,  Matern + SHO
                           Q, omega0
CeleriteSHORhoKernel       S0, Q, rho       SHO with ``omega0 = 2 pi / rho`` (rho: the
                                            undamped period; JAX only)
CeleriteTwoSHOKernel       S01, Q1, rho1,   two independent SHOs; the draws are
                           S02, Q2, rho2    relabelled so that ``rho1 < rho2`` (term
                                            1 is the shorter period; JAX only)
SEKernel                   sigma, alpha<i>  ``(1e-6 sigma)^2 exp(-sum alpha_i
                                            dx_i^2 / 2)`` (george, dense)
M32Kernel                  sigma, malpha<i> george Matern-3/2 (dense)
ExpSineSquaredSEKernel     sigma, alpha,    ``(1e-6 sigma)^2 exp(-alpha dx^2 / 2)
                           Gamma, Prot      exp(-Gamma sin^2(pi dx / Prot))``
=========================  ===============  ======================================

These are the formulas of juliet 2.2.11. Older versions of juliet, and of osiris until
2027-01-01, had three errors: the second SHO of ``CeleriteDoubleSHOKernel`` used the quality
factor of the first one in ``omega2`` (so its period was longer than ``period / 2``, most of all
for small ``Q0``), the variance of ``SEKernel`` and ``M32Kernel`` was multiplied by the number
of regressors, and ``ExpSineSquaredSEKernel`` used ``log(Gamma)`` instead of ``Gamma``
(``Gamma`` is now the logarithm of what those fits call ``Gamma``).

The two JAX-only kernels are not juliet's: juliet cannot fit them
(no juliet comparison). Two SHO terms are interchangeable (the kernel is the same with
the terms swapped), so the posterior has two mirrored modes. The sampler
explores the unordered parameters, and every draw is then relabelled
(:func:`relabel`): where ``rho1 > rho2`` the two terms swap, so term 1 is
always the shorter period. Relabelling changes neither the model nor the
likelihood of a draw, nor lnZ. (A hard ``rho1 < rho2`` boundary in the
likelihood instead gave ~40% divergent NUTS transitions where the broad
``rho2`` posterior reached ``rho1``.) A swap needs the two terms to be
interchangeable: each pair (``S01``/``S02``, ``Q1``/``Q2``,
``rho1``/``rho2``) both free, or fixed to the same value; otherwise the
draws are left as sampled. With different priors on the two terms, keep
them apart (relabelled draws mix them).

The celerite kernels need a sorted 1D regressor (``osiris.load`` sorts
the dataset by it) and cost O(N); the george ones are dense, O(N^3), and
exact (juliet uses george's approximate HODLR solver by default).

Ported from jstark ``fitting/jaxfit/gp.py`` (commit 4b13bd2).
"""
import math

import numpy as np

import jax
import jax.numpy as jnp

# GP kernels of osiris that juliet does not have: {kernel: variables}
JAX_ONLY_GP = {
    'CeleriteSHORhoKernel': ('S0', 'Q', 'rho'),
    'CeleriteTwoSHOKernel': ('S01', 'Q1', 'rho1', 'S02', 'Q2', 'rho2'),
}

__all__ = ['JAX_ONLY_GP', 'KERNELS', 'QUASISEP', 'JAX_ONLY', 'find_kernel', 'build_kernel', 'relabel',
           'MATERN_EPS', 'use_stacked', 'stack_groups', 'stacked_log_likelihoods']

MATERN_EPS = 0.01        # juliet's default matern_eps

# Celerite likelihoods of several datasets in one loop (stacked_log_likelihoods): True, False or
# None (on GPUs and TPUs only: on a CPU the padding makes it ~3 times slower than one by one)
STACK = None
_UNROLL = 16             # points per iteration of that loop
_SPREAD = 8              # longest / shortest dataset of one group, at most (limits the padding)

# juliet's kernel variables (juliet.fit.gaussian_process.all_kernel_variables)
KERNELS = {
    'CeleriteQPKernel': ('B', 'L', 'Prot', 'C'),
    'CeleriteExpKernel': ('sigma', 'timescale'),
    'CeleriteMaternKernel': ('sigma', 'rho'),
    'CeleriteMaternExpKernel': ('sigma', 'timescale', 'rho'),
    'CeleriteSHOKernel': ('S0', 'Q', 'omega0'),
    'CeleriteDoubleSHOKernel': ('sigma', 'Q0', 'period', 'f', 'dQ'),
    'CeleriteMaternSHOKernel': ('sigma', 'rho', 'S0', 'Q', 'omega0'),
    'ExpSineSquaredSEKernel': ('sigma', 'alpha', 'Gamma', 'Prot'),
}
KERNELS.update(JAX_ONLY_GP)          # kernels juliet does not have
JAX_ONLY = tuple(JAX_ONLY_GP)
QUASISEP = tuple(k for k in KERNELS if k.startswith('Celerite'))


def _variables(nx):
    out = {'SEKernel': ('sigma',) + tuple(f'alpha{i}' for i in range(nx)),
           'M32Kernel': ('sigma',) + tuple(f'malpha{i}' for i in range(nx))}
    out.update(KERNELS)
    return out


def find_kernel(priors, inst, nx=1):
    """juliet's kernel of dataset ``inst`` and the prior name of each of its variables.

    Returns ``(kernel, {variable: prior name})``, or ``(None, {})`` without GP priors.
    """
    found = {}
    for k in priors:
        vec = k.split('_')
        if vec[0] == 'GP' and len(vec) > 2 and inst in vec[2:]:
            found.setdefault(vec[1], k)
    if not found:
        return None, {}
    for name, var in _variables(nx).items():
        if set(var) == set(found) and len(var) == len(found):
            return name, {v: found[v] for v in var}
    raise ValueError(f'Dataset {inst}: GP priors {sorted(found.values())} match none of juliet\'s '
                     f'kernels ({ {k: list(v) for k, v in _variables(nx).items()} }).')


def _matern(sigma, rho):
    """celerite (v1) ``Matern32Term(log sigma, log rho, eps=0.01)``.

    celerite approximates the Matern-3/2 kernel by ``s^2 exp(-w t) (cos(eps
    t) + w / eps sin(eps t))`` (w = sqrt(3) / rho), (eps t)^2 / 6 from the
    exact kernel. That celerite form loses precision in tinygp's
    factorisation for small rho (rho ~ the cadence: -inf), so the exact
    kernel is used: its log-likelihood equals celerite's to ~1e-11
    (relative) on 300-point visits.
    """
    from tinygp.kernels import quasisep as q
    return q.Matern32(scale=rho, sigma=sigma)


def _sho(S0, Q, w0):
    from tinygp.kernels import quasisep as q
    return q.SHO(omega=w0, quality=Q, sigma=jnp.sqrt(S0 * w0 * Q))


def build_kernel(name, p, sigma_factor=1e-6):
    """tinygp kernel of juliet kernel ``name`` for variable values ``p`` ({variable: value}).

    For the george kernels the regressor scaling is part of the input
    (:func:`scale_input`); the kernel returned works on scaled inputs, and
    their ``sigma`` is multiplied by ``sigma_factor`` (juliet's: 1e-6 for light
    curves, where ``sigma`` is in ppm; 1 for radial velocities).
    """
    from tinygp import kernels
    from tinygp.kernels import quasisep as q
    if name == 'CeleriteExpKernel':
        return q.Exp(scale=1. / p['timescale'], sigma=jnp.sqrt(p['sigma']))
    if name == 'CeleriteMaternKernel':
        return _matern(p['sigma'], p['rho'])
    if name == 'CeleriteMaternExpKernel':
        return q.Exp(scale=1. / p['timescale'], sigma=jnp.sqrt(p['sigma'])) * _matern(1., p['rho'])
    if name == 'CeleriteSHOKernel':
        return _sho(p['S0'], p['Q'], p['omega0'])
    if name == 'CeleriteQPKernel':
        B, L, P, C = p['B'], p['L'], p['Prot'], p['C']
        real = q.Exp(scale=L, sigma=jnp.sqrt(B * (1. + C) / (2. + C)))
        return real + q.Celerite(a=B / (2. + C), b=0., c=1. / L, d=2. * jnp.pi / P)
    if name == 'CeleriteDoubleSHOKernel':
        sigma, Q0, P, f, dQ = p['sigma'], p['Q0'], p['period'], p['f'], p['dQ']
        Q1 = 0.5 + Q0 + dQ
        w1 = 4. * jnp.pi * Q1 / (P * jnp.sqrt(4. * Q1 ** 2 - 1.))
        S1 = sigma ** 2 / ((1. + f) * w1 * Q1)
        Q2 = 0.5 + Q0
        w2 = 8. * jnp.pi * Q2 / (P * jnp.sqrt(4. * Q2 ** 2 - 1.))      # this mode's own Q: period P / 2
        S2 = f * sigma ** 2 / ((1. + f) * w2 * Q2)
        return _sho(S1, Q1, w1) + _sho(S2, Q2, w2)
    if name == 'CeleriteMaternSHOKernel':
        return _matern(p['sigma'], p['rho']) + _sho(p['S0'], p['Q'], p['omega0'])
    if name == 'CeleriteSHORhoKernel':
        return _sho(p['S0'], p['Q'], 2. * jnp.pi / p['rho'])
    if name == 'CeleriteTwoSHOKernel':
        return (_sho(p['S01'], p['Q1'], 2. * jnp.pi / p['rho1'])
                + _sho(p['S02'], p['Q2'], 2. * jnp.pi / p['rho2']))
    amp = (sigma_factor * p['sigma']) ** 2
    if name in ('SEKernel', 'M32Kernel'):
        base = kernels.ExpSquared(scale=1.) if name == 'SEKernel' else kernels.Matern32(scale=1.)
        return amp * base
    if name == 'ExpSineSquaredSEKernel':
        return amp * kernels.ExpSquared(scale=1. / jnp.sqrt(p['alpha'])) * \
            kernels.ExpSineSquared(scale=p['Prot'], gamma=p['Gamma'])
    raise ValueError(f'Unknown GP kernel {name!r}.')


_TERMS = (('S01', 'S02'), ('Q1', 'Q2'), ('rho1', 'rho2'))


def relabel(name, params, free, fixed, x):
    """Draws ``x`` (``(..., len(free))``, parameter values) with the two SHO terms of a
    ``CeleriteTwoSHOKernel`` swapped where ``rho1 > rho2`` (term 1: the shorter period).

    ``params``: ``{variable: prior name}`` of the kernel; ``free``: names of the
    columns of ``x``; ``fixed``: ``{name: value}``. Unchanged for other kernels, and
    when the terms are not interchangeable (a pair with one free and one fixed
    parameter, or fixed to different values).
    """
    if name != 'CeleriteTwoSHOKernel':
        return x
    x = np.array(x, float, copy=True)
    pairs = []
    for a, b in _TERMS:
        na, nb = params[a], params[b]
        if na in free and nb in free:
            pairs.append((free.index(na), free.index(nb)))
        elif na in free or nb in free or fixed[na] != fixed[nb]:
            return x                          # terms not interchangeable
    if not pairs or params['rho1'] not in free:
        return x                              # nothing free to swap (or both rho fixed)
    i1, i2 = free.index(params['rho1']), free.index(params['rho2'])
    swap = x[..., i1] > x[..., i2]
    for i, j in pairs:
        xi, xj = x[..., i].copy(), x[..., j].copy()
        x[..., i] = np.where(swap, xj, xi)
        x[..., j] = np.where(swap, xi, xj)
    return x


def scale_input(name, p, X):
    """The GP input of the george kernels with the metric applied (``sqrt(alpha_i) x_i``)."""
    if name in ('SEKernel', 'M32Kernel'):
        pre = 'alpha' if name == 'SEKernel' else 'malpha'
        X2 = X if X.ndim == 2 else X[:, None]
        s = jnp.sqrt(jnp.stack([p[f'{pre}{i}'] for i in range(X2.shape[1])]))
        return X2 * s
    return X


def check_sorted(name, X, inst):
    """celerite kernels need a monotonic 1D input (juliet's condition)."""
    if name in QUASISEP:
        X = np.asarray(X)
        if X.ndim != 1:
            raise ValueError(f'Dataset {inst}: kernel {name} takes a 1D GP regressor.')
        d = np.diff(X)
        if not (np.all(d >= 0) or np.all(d <= 0)):
            raise ValueError(f'Dataset {inst}: the GP regressor of {name} must be sorted.')


# ----------------------------------------------------------------------
# Celerite likelihoods of several datasets at once (GPUs)
# ----------------------------------------------------------------------
def use_stacked():
    """Whether the celerite likelihoods of the datasets are computed together
    (:func:`stacked_log_likelihoods`): ``STACK``, by default on accelerators only."""
    return jax.default_backend() != 'cpu' if STACK is None else bool(STACK)


def stack_groups(sizes):
    """Groups of datasets (lists of indices) for :func:`stacked_log_likelihoods`, from their
    numbers of points: the longest first, each group with lengths within a factor ``_SPREAD``."""
    groups = []
    for i in sorted(range(len(sizes)), key=lambda i: -sizes[i]):
        if groups and sizes[i] * _SPREAD >= sizes[groups[-1][0]]:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def stacked_log_likelihoods(name, params, X, r, variance, sigma_factor=1e-6):
    """GP log-likelihoods of several datasets with the same celerite kernel ``name``, in one
    loop over the points.

    The factorisation of a quasiseparable matrix is a recursion over the points, which a GPU
    runs as one small program per iteration whatever the number of datasets: tinygp's two loops
    (factorisation, solution) per dataset, one dataset after the other, leave it idle. Here the
    datasets are padded to one length and advance together, both recursions share a loop, and
    ``_UNROLL`` points make one iteration. The padded points come last and are not counted, so
    the values are tinygp's.

    Parameters
    ----------
    params : list of dict
        ``{variable: value}`` of the kernel of every dataset.
    X, r, variance : lists of 1D arrays
        Increasing regressors, residuals and white-noise variances of every dataset.

    Returns
    -------
    array, one log-likelihood per dataset (nan if its matrix is not positive definite).
    """
    n = max(x.shape[0] for x in X)
    n = _UNROLL * math.ceil(n / _UNROLL)

    def stack(arrays, fill):
        return jnp.stack([jnp.concatenate([a, jnp.broadcast_to(fill(a), (n - a.shape[0],))]) for a in arrays])

    Xs, rs = stack(X, lambda a: a[-1]), stack(r, lambda a: 0.)
    vs = stack(variance, lambda a: 1.)
    use = jnp.asarray(np.arange(n) < np.array([x.shape[0] for x in X])[:, None], float)
    ps = {k: jnp.stack([jnp.asarray(p[k], float) for p in params]) for k in params[0]}

    def one(p, x, r, v, w):
        m = build_kernel(name, p, sigma_factor).to_symm_qsm(x)

        def point(carry, now):
            f, g, s = carry                 # as in tinygp: SymmQSM.cholesky, LowerTriQSM.solve
            d, p, q, a, r, w = now
            c2 = d - p @ f @ p
            c = jnp.sqrt(c2)
            fa = f @ a.T
            u = (q - p @ fa) / c
            y = (r - p @ g) / c
            return (a @ fa + jnp.outer(u, u), a @ g + u * y, s + w * (jnp.log(c2) + y ** 2)), None

        k = m.lower.q.shape[1]
        start = (jnp.zeros((k, k)), jnp.zeros(k), jnp.zeros(()))
        (_, _, s), _ = jax.lax.scan(point, start, (m.diag.d + v, m.lower.p, m.lower.q, m.lower.a, r, w),
                                    unroll=_UNROLL)
        return -0.5 * (s + jnp.sum(w) * math.log(2. * math.pi))

    return jax.vmap(one)(ps, Xs, rs, vs, use)
