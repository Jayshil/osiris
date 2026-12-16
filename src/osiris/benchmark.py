"""Speed benchmark of osiris fits (for GPUs; on a CPU for comparison).

Synthetic data (a transit with an exponential ramp, two linear regressors and
white noise; made with batman), so nothing has to be downloaded. Three tests:

``gradient``
    One log density and gradient of a :class:`~osiris.models.JaxModel` (the
    cost of a NUTS step), for light curves of increasing length, alone and
    vmapped over many parameter vectors (parallel chains).
``fit``
    A complete ``dataset.fit`` with each sampler (``--samplers``; NUTS by
    default, ``blackjax-nss`` and ``blackjax-smc`` on request): optimiser start, warmup and
    sampling time, R-hat and ESS.
``many``
    :func:`osiris.fit_many` of ``nfits`` light curves of one model (e.g. the
    wavelength bins of a spectrum: orbit fixed, depth, limb darkening and
    systematics free) with ``blackjax-nuts`` for several ``batch`` sizes
    (fits vmapped at once).

Run it on the machine to test (JAX picks the GPU when one is installed, e.g.
``pip install "jax[cuda12]"``)::

    python -m osiris.benchmark                  # all tests
    python -m osiris.benchmark --quick          # minutes: smaller sizes
    python -m osiris.benchmark --tests many --nfits 256 --batches 1,32,256
    JAX_PLATFORMS=cpu python -m osiris.benchmark   # the same on the CPU

Results are printed and saved as JSON (``--out``, default
``<outdir>/benchmark_<backend>.json``) with the device, the package versions
and every timing. The fits are written below ``--outdir`` (default
``./osiris_benchmark``) and run again on every call (``overwrite=True``).

The models run in double precision (needed for BJD times and ppm-level light
curves): consumer GPUs are much slower in float64 than data-centre GPUs (A100,
H100), so note the device in the output.

Ported from jstark ``jstark/fitting/jaxfit/benchmark.py`` (commit 4b13bd2);
the juliet dynesty reference run is left out (osiris does not import juliet).
"""
import argparse
import json
import os
import platform
import time
import warnings

import numpy as np

import jax
import jax.numpy as jnp

T0 = 2460000.0
PER = 3.0
TRUTH = dict(p=0.1, a=10., b=0.4, u=(0.3, 0.2))
NOISE = 3e-4                      # per point (relative)
SHORT = dict(nwarmup=500, nsamples=500, progress=False)    # --quick sampler settings


# ----------------------------------------------------------------------
# Synthetic data
# ----------------------------------------------------------------------
def synthetic(n, seed=0, span=0.3, depth_scale=1.):
    """``(t, flux, err, X)`` of ``n`` integrations over ``span`` days around a transit, with
    an exponential ramp, two linear regressors (columns of ``X``) and white noise."""
    import batman
    rng = np.random.default_rng(seed)
    t = T0 + np.linspace(-0.5 * span, 0.5 * span, n)
    pm = batman.TransitParams()
    pm.t0, pm.per, pm.a, pm.ecc, pm.w = T0, PER, TRUTH['a'], 0., 90.
    pm.inc = np.degrees(np.arccos(TRUTH['b'] / TRUTH['a']))
    pm.u, pm.limb_dark = list(TRUTH['u']), 'quadratic'
    pm.rp = TRUTH['p'] * depth_scale
    x, y = np.cumsum(rng.normal(0, 0.05, n)), rng.normal(0, 1, n)
    x = x - x.mean()
    syst = (1. + 2e-4 * x - 1e-4 * y) * (1. + 1e-3 * np.exp(-(t - t[0]) / 0.01))
    flux = batman.TransitModel(pm, t).light_curve(pm) * syst + rng.normal(0, NOISE, n)
    return t, flux, np.full(n, NOISE), np.column_stack([x, y])


def _nuisance():
    return {'q1_V1': ('uniform', [0., 1.]), 'q2_V1': ('uniform', [0., 1.]),
            'mdilution_V1': ('fixed', 1.), 'mflux_V1': ('normal', [0., 0.01]),
            'sigma_w_V1': ('loguniform', [1., 1e4]), 'theta0_V1': ('normal', [0., 0.01]),
            'theta1_V1': ('normal', [0., 0.01]), 'rampamp_V1': ('uniform', [-0.01, 0.01]),
            'ramptau_V1': ('loguniform', [1e-3, 0.1])}


def white_priors():
    return dict({'P_p1': ('fixed', PER), 't0_p1': ('normal', [T0, 0.002]), 'p_p1': ('uniform', [0.05, 0.15]),
                 'b_p1': ('uniform', [0., 0.9]), 'a_p1': ('uniform', [5., 15.]), 'ecc_p1': ('fixed', 0.),
                 'omega_p1': ('fixed', 90.)}, **_nuisance())


def bin_priors():
    """Orbit fixed, as in the bins of a spectrum after the white light curve."""
    return dict({'P_p1': ('fixed', PER), 't0_p1': ('fixed', T0), 'b_p1': ('fixed', TRUTH['b']),
                 'a_p1': ('fixed', TRUTH['a']), 'ecc_p1': ('fixed', 0.), 'omega_p1': ('fixed', 90.),
                 'p_p1': ('uniform', [0.05, 0.15])}, **_nuisance())


def dataset(n, folder, priors=None, seed=0, depth_scale=1.):
    """``osiris.load`` of a synthetic light curve (instrument ``V1``)."""
    from . import load
    t, f, e, X = synthetic(n, seed=seed, depth_scale=depth_scale)
    return load(priors=white_priors() if priors is None else priors, t_lc={'V1': t}, y_lc={'V1': f},
                yerr_lc={'V1': e}, linear_regressors_lc={'V1': X}, out_folder=folder)


# ----------------------------------------------------------------------
# Timing
# ----------------------------------------------------------------------
def _block(out):
    return jax.tree_util.tree_map(lambda a: a.block_until_ready(), out)


def _time(f, *args, repeat=5, min_time=0.5):
    """Compile time and median run time (s) of ``f(*args)``."""
    t0 = time.perf_counter()
    _block(f(*args))
    compile_time = time.perf_counter() - t0
    runs = []
    while len(runs) < repeat or sum(runs) < min_time:
        t0 = time.perf_counter()
        _block(f(*args))
        runs.append(time.perf_counter() - t0)
        if len(runs) >= 200:
            break
    return compile_time, float(np.median(runs))


def bench_gradient(sizes, widths, max_elements=5e7):
    """Log density + gradient per call, for ``n`` points and ``k`` parameter vectors at once."""
    rows = []
    for n in sizes:
        m = dataset(n, None).model()
        ps = m.prior_set
        rng = np.random.default_rng(1)
        z = jnp.asarray(np.array([ps.unconstrain(x) for x in ps.sample(rng, max(widths))]))
        vg = jax.value_and_grad(lambda q: m._log_density(q, m.data))
        for k in widths:
            if k * n > max_elements:                         # memory of the vmapped intermediates
                continue
            f = jax.jit(vg) if k == 1 else jax.jit(jax.vmap(vg))
            c, t = _time(f, z[0] if k == 1 else z[:k])
            rows.append(dict(points=int(n), width=int(k), ndim=int(ps.ndim), compile_s=c, call_s=t,
                             per_eval_us=1e6 * t / k))
            print(f'gradient: {n:7d} points x {k:5d} vmapped: {1e3 * t:9.3f} ms per call, '
                  f'{1e6 * t / k:9.2f} us per evaluation (compile {c:.1f} s)', flush=True)
    return rows


def _row(name, res, wall, extra=None):
    tab = res.diagnostics()
    row = dict(sampler=name, wall_s=wall, **{f'{k}_s': float(v) for k, v in res.timing.items()},
               nchains=int(res.nchains), ndraws=int(res.ndraws))
    if res.resampled:
        row.update(lnZ=float(res.lnZ), lnZerr=float(res.lnZerr))
    else:
        row.update(rhat_max=float(np.max(tab['rhat'])), ess_bulk_min=float(np.min(tab['ess_bulk'])),
                   ess_tail_min=float(np.min(tab['ess_tail'])), divergences=int(tab.meta['divergences']),
                   steps_per_draw=float(tab.meta['mean_steps']))
        row['ess_per_s'] = row['ess_bulk_min'] / wall
    row.update(extra or {})
    return row


def bench_fit(n, samplers, outdir, quick=False):
    rows = []
    for s in samplers:
        ds = dataset(n, os.path.join(outdir, f'fit_{s}'))
        opts = ({} if s in ('blackjax-nss', 'blackjax-smc') else SHORT) if quick else {}
        t0 = time.perf_counter()
        f = ds.fit(sampler=s, overwrite=True, **dict(opts, progress=False))
        wall = time.perf_counter() - t0
        res = f.results
        row = _row(s, res, wall, dict(points=int(n),
                                      p_p1=float(np.median(f.posteriors['posterior_samples']['p_p1']))))
        rows.append(row)
        tm = ', '.join(f'{k} {v:.1f}' for k, v in res.timing.items())
        if res.resampled:
            print(f'fit: {s:13s} {n} points: {wall:7.1f} s ({tm}); lnZ {row["lnZ"]:.2f} '
                  f'+- {row["lnZerr"]:.2f}', flush=True)
        else:
            print(f'fit: {s:13s} {n} points: {wall:7.1f} s ({tm}); R-hat {row["rhat_max"]:.4f}, '
                  f'min ESS {row["ess_bulk_min"]:.0f} ({row["ess_per_s"]:.1f} per s); '
                  f'{row["divergences"]} divergences', flush=True)
    return rows


def bench_many(n, nfits, batches, outdir, quick=False):
    from . import fit_many
    rows = []
    for b in batches:
        b = nfits if b in ('all', None) else min(int(b), nfits)
        dss = [dataset(n, os.path.join(outdir, f'many_b{b}', f'fit{i:03d}'), priors=bin_priors(),
                       seed=100 + i, depth_scale=1. + 0.01 * i) for i in range(nfits)]
        t0 = time.perf_counter()
        fits = fit_many(dss, sampler='blackjax-nuts', overwrite=True, batch=b,
                        **(SHORT if quick else {'progress': False}))
        wall = time.perf_counter() - t0
        ok = [f for f in fits if not isinstance(f, Exception)]
        tm = ok[0].results.timing if ok else {}
        rhat = max((float(np.max(f.diagnostics()['rhat'])) for f in ok), default=np.nan)
        rows.append(dict(points=int(n), nfits=int(nfits), batch=int(b), wall_s=wall, per_fit_s=wall / nfits,
                         failed=len(fits) - len(ok), rhat_max=rhat,
                         **{f'{k}_per_fit_s': float(v) for k, v in tm.items()}))
        print(f'many: {nfits} fits x {n} points, batch {b:4d}: {wall:8.1f} s ({wall / nfits:.2f} s per fit; '
              f'warmup {tm.get("warmup", np.nan):.2f}, sampling {tm.get("sampling", np.nan):.2f} s per fit); '
              f'max R-hat {rhat:.4f}; failed {len(fits) - len(ok)}', flush=True)
    return rows


# ----------------------------------------------------------------------
def environment():
    import importlib.metadata as md
    vers = {}
    for p in ('osiris-exo', 'jax', 'jaxlib', 'jaxoplanet', 'blackjax', 'numpyro', 'tinygp'):
        try:
            vers[p] = md.version(p)
        except md.PackageNotFoundError:
            vers[p] = None
    devs = jax.devices()
    return dict(backend=jax.default_backend(), devices=[f'{d.platform}:{d.device_kind}' for d in devs],
                ndevices=len(devs), x64=bool(jax.config.jax_enable_x64), cpu_count=os.cpu_count(),
                machine=platform.machine(), python=platform.python_version(), versions=vers,
                date=time.strftime('%Y-%m-%d %H:%M:%S'))


def _ints(s):
    return [int(v) for v in s.split(',') if v]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tests', default='gradient,fit,many', help='comma-separated: gradient, fit, many')
    ap.add_argument('--quick', action='store_true', help='small sizes and 500 + 500 NUTS steps')
    ap.add_argument('--sizes', help='gradient: light-curve lengths (default 1000,10000,100000)')
    ap.add_argument('--widths', help='gradient: parameter vectors vmapped at once (default 1,16,128,1024)')
    ap.add_argument('--points', type=int, help='fit: light-curve length (default 5000)')
    ap.add_argument('--samplers', default='blackjax-nuts,numpyro-nuts',
                    help='fit: samplers (blackjax-nuts, numpyro-nuts, blackjax-nss, blackjax-smc)')
    ap.add_argument('--nfits', type=int, help='many: fits (default 64)')
    ap.add_argument('--fit-points', type=int, help='many: points per fit (default 1000)')
    ap.add_argument('--batches', help="many: batch sizes, 'all' for all fits (default 1,8,all)")
    ap.add_argument('--outdir', default='osiris_benchmark', help='folder of the fits and the JSON')
    ap.add_argument('--out', help='JSON file (default <outdir>/benchmark_<backend>.json)')
    a = ap.parse_args(argv)

    q = a.quick
    sizes = _ints(a.sizes) if a.sizes else ([1000, 10000] if q else [1000, 10000, 100000])
    widths = _ints(a.widths) if a.widths else ([1, 16, 128] if q else [1, 16, 128, 1024])
    points = a.points or (1000 if q else 5000)
    nfits = a.nfits or (8 if q else 64)
    fit_points = a.fit_points or (500 if q else 1000)
    batches = [b if b == 'all' else int(b) for b in (a.batches or ('1,8' if q else '1,8,all')).split(',')]
    tests = [t.strip() for t in a.tests.split(',') if t.strip()]
    unknown = set(tests) - {'gradient', 'fit', 'many'}
    if unknown:
        ap.error(f'unknown tests {sorted(unknown)}')
    os.makedirs(a.outdir, exist_ok=True)
    env = environment()
    print(f'osiris benchmark: backend {env["backend"]}, devices {env["devices"]}, '
          f'jax {env["versions"]["jax"]}', flush=True)
    if env['backend'] == 'cpu' and 'many' in tests and any(b == 'all' or b > 1 for b in batches):
        print('note: on a CPU vmapped fits run in lockstep (slower than batch=1)', flush=True)
    out = dict(environment=env, settings=dict(quick=q, sizes=sizes, widths=widths, points=points,
                                              nfits=nfits, fit_points=fit_points, batches=batches))
    path = a.out or os.path.join(a.outdir, f'benchmark_{env["backend"]}.json')

    def save():
        with open(path, 'w') as f:
            json.dump(out, f, indent=1)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if 'gradient' in tests:
            out['gradient'] = bench_gradient(sizes, widths)
            save()
        if 'fit' in tests:
            out['fit'] = bench_fit(points, [s for s in a.samplers.split(',') if s], a.outdir, q)
            save()
        if 'many' in tests:
            out['many'] = bench_many(fit_points, nfits, batches, a.outdir, q)
            save()
    print(f'saved {path}', flush=True)
    return out


if __name__ == '__main__':
    main()
