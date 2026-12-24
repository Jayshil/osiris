"""Phase 7: batched NUTS (:mod:`osiris.batch`) and :func:`osiris.fit_many`.

* Padding is exact: the log-likelihood of a dataset padded to a longer one (with
  its ``mask``) equals that of the dataset alone, for white noise and GPs, light
  curves and radial velocities.
* Fits are grouped by structure.
* A fit's draws do not depend on the fits run with it (CPU, equal lengths).
* ``fit_many`` saves every fit like ``dataset.fit``, reloads finished ones and
  agrees with ``dataset.fit`` within the Monte Carlo error.
"""
import os
import warnings

import numpy as np
import pytest

import jax
import jax.numpy as jnp

import osiris
from osiris import batch

T0 = 2460000.0
SHORT = dict(nchains=2, nwarmup=150, nsamples=150, progress=False)


def _transit_flux(t, p=0.1, a=10., b=0.3, per=3.):
    import batman
    pm = batman.TransitParams()
    pm.t0, pm.per, pm.rp, pm.a, pm.ecc, pm.w = T0, per, p, a, 0., 90.
    pm.inc = np.degrees(np.arccos(b / a))
    pm.u, pm.limb_dark = [0.3, 0.2], 'quadratic'
    return batman.TransitModel(pm, np.asarray(t, float)).light_curve(pm)


def _priors(gp=False):
    pri = {'P_p1': ('fixed', 3.0), 't0_p1': ('normal', [T0, 0.002]), 'p_p1': ('uniform', [0.05, 0.15]),
           'b_p1': ('uniform', [0., 0.9]), 'a_p1': ('uniform', [5., 15.]), 'ecc_p1': ('fixed', 0.),
           'omega_p1': ('fixed', 90.), 'q1_V1': ('uniform', [0, 1]), 'q2_V1': ('uniform', [0, 1]),
           'mdilution_V1': ('fixed', 1.), 'mflux_V1': ('normal', [0., 0.1]),
           'sigma_w_V1': ('loguniform', [0.1, 1e4])}
    if gp:
        pri.update(GP_sigma_V1=('loguniform', [1e-5, 1e-2]), GP_rho_V1=('loguniform', [1e-3, 1.]))
    return pri


def _lc(seed, n=200, p=0.1, gp=False, folder=None):
    rng = np.random.default_rng(seed)
    t = T0 + np.linspace(-0.12, 0.12, n)
    y = _transit_flux(t, p=p) + rng.normal(0., 4e-4, n)
    kw = dict(GP_regressors_lc={'V1': t}) if gp else {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return osiris.load(priors=_priors(gp), t_lc={'V1': t}, y_lc={'V1': y},
                           yerr_lc={'V1': np.full(n, 4e-4)}, out_folder=folder, **kw)


def _rv(seed, n=30, gp=False):
    rng = np.random.default_rng(seed)
    t = np.sort(T0 + rng.uniform(0., 40., n))
    y = 15. * np.sin(2 * np.pi * (t - T0) / 3.) + rng.normal(0., 2., n)
    pri = {'P_p1': ('normal', [3., 1e-3]), 't0_p1': ('normal', [T0, 1e-2]), 'K_p1': ('uniform', [0., 50.]),
           'ecc_p1': ('fixed', 0.), 'omega_p1': ('fixed', 90.), 'mu_H': ('uniform', [-20., 20.]),
           'sigma_w_H': ('loguniform', [0.01, 10.])}
    kw = {}
    if gp:
        pri.update(GP_sigma_H=('loguniform', [0.1, 10.]), GP_rho_H=('loguniform', [10., 100.]))
        kw = dict(GP_regressors_rv={'H': t})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return osiris.load(priors=pri, t_rv={'H': t}, y_rv={'H': y}, yerr_rv={'H': np.full(n, 2.)}, **kw)


# ----------------------------------------------------------------------
# Padding and grouping
# ----------------------------------------------------------------------
@pytest.mark.parametrize('kind', ['lc', 'lc-gp', 'rv', 'rv-gp'])
def test_padded_log_likelihood_is_exact(kind):
    """The log-likelihood of a short dataset padded to a longer one equals its own."""
    if kind.startswith('lc'):
        dss = [_lc(1, n=150, gp='gp' in kind), _lc(2, n=230, gp='gp' in kind)]
    else:
        dss = [_rv(1, n=20, gp='gp' in kind), _rv(2, n=35, gp='gp' in kind)]
    models = [d.model(**({'ta': T0} if kind.startswith('rv') else {})) for d in dss]
    assert batch.group_models(models) == [[0, 1]]
    data, rv_data, hyper, fixed = batch.stack_data(models)
    rng = np.random.default_rng(4)
    for k, m in enumerate(models):
        args = jax.tree_util.tree_map(lambda a: a[k], (data, rv_data, hyper, fixed))
        for x in m.prior_set.sample(rng, 3):
            x = jnp.asarray(x)
            own = float(m._log_likelihood(x))
            padded = float(models[0]._log_likelihood(x, args[0], args[1], fixed=args[3]))
            assert np.isfinite(own)
            assert padded == pytest.approx(own, rel=1e-10, abs=1e-8)


def test_structure_groups():
    a, b = _lc(1, n=100), _lc(2, n=140)
    c = _lc(3, n=100, gp=True)                      # another model
    pri = dict(_priors(), b_p1=('normal', [0.3, 0.1]))   # another prior type
    t = T0 + np.linspace(-0.12, 0.12, 100)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        d = osiris.load(priors=pri, t_lc={'V1': t}, y_lc={'V1': _transit_flux(t)},
                        yerr_lc={'V1': np.full(100, 4e-4)})
    e = _lc(4, n=100)
    e.priors['p_p1'] = dict(e.priors['p_p1'], hyperparameters=[0.02, 0.2])  # another range only
    models = [x.model() for x in (a, b, c, d, e)]
    assert batch.group_models(models) == [[0, 1, 4], [2], [3]]
    data, _, hyper, _ = batch.stack_data([models[0], models[4]])
    i = models[0].prior_set.free.index('p_p1')
    assert np.allclose(np.asarray(hyper[:, i, :2]), [[0.05, 0.15], [0.02, 0.2]])
    assert data['V1']['t'].shape == (2, 100)


def test_fit_many_checks():
    with pytest.raises(ValueError, match='out_folder'):
        osiris.fit_many([_lc(1), _lc(2)], nproc=2)
    with pytest.raises(ValueError, match='Unknown sampler'):
        osiris.fit_many([_lc(1)], sampler='emcee')
    with pytest.raises(ValueError, match='blackjax-nuts'):
        batch.run_batch([_lc(1).model()], sampler='numpyro-nuts')


# ----------------------------------------------------------------------
# Fits
# ----------------------------------------------------------------------
def test_draws_do_not_depend_on_the_other_fits():
    """CPU, equal lengths: a fit's draws are the same alone and with other fits."""
    dss = [_lc(1, p=0.09), _lc(2, p=0.1), _lc(3, p=0.11)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        together = osiris.fit_many(dss, **SHORT)
        alone = osiris.fit_many(dss[1:2], _seeds=[1], **SHORT)[0]
    for f in together:
        assert isinstance(f, osiris.fit)
        assert f.results.settings['batched']
    assert np.array_equal(together[1].results.samples, alone.results.samples)
    pm = [float(np.median(f.posteriors['posterior_samples']['p_p1'])) for f in together]
    assert pm == pytest.approx([0.09, 0.1, 0.11], abs=0.006)


def test_fit_many_saves_reloads_and_skips(tmp_path):
    folders = {k: str(tmp_path / k) for k in ('a', 'b')}
    dss = {k: _lc(i + 5, folder=f) for i, (k, f) in enumerate(folders.items())}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = osiris.fit_many(dss, **SHORT)
    assert set(out) == {'a', 'b'}
    for k, f in folders.items():
        assert os.path.isfile(os.path.join(f, 'posteriors.txt'))
        r = osiris.fit.load(f)
        assert np.array_equal(r.results.samples, out[k].results.samples)
    # again: loaded, not sampled (an identical finished fit)
    dss = {k: _lc(i + 5, folder=f) for i, (k, f) in enumerate(folders.items())}
    again = osiris.fit_many(dss, **SHORT)
    for k in folders:
        assert np.array_equal(again[k].results.samples, out[k].results.samples)
    # a changed dataset in the same folder: refused (as dataset.fit), the others are loaded
    dss['b'] = _lc(99, folder=folders['b'])
    with pytest.raises(RuntimeError, match='different fit'):
        osiris.fit_many(dss, **SHORT)
    # one folder for two fits
    with pytest.raises(ValueError, match='share an out_folder'):
        osiris.fit_many([_lc(1, folder=folders['a']), _lc(2, folder=folders['a'])], **SHORT)
    # evaluation works on a batched fit
    m = again['a'].lc.evaluate('V1')
    assert m.shape == again['a'].dataset.data['V1']['t'].shape


def test_extend_a_batched_fit(tmp_path):
    """fit_many saves the final states too: dataset.fit(..., extend=True) continues one of its fits."""
    folders = [str(tmp_path / f) for f in 'ab']
    dss = [_lc(1, folder=folders[0]), _lc(2, n=150, folder=folders[1])]      # b is padded to a's length
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        many = osiris.fit_many(dss, batch=2, **SHORT)
        r = dss[1].fit(extend=True, nsamples=400).results
    old = many[1].results
    assert r.samples.shape[:2] == (2, 400) and np.array_equal(r.samples[:, :150], old.samples)
    assert np.allclose(r.stats['step_size'], old.stats['step_size'])
    # the new draws go on where the chains were: same place, same width, moves accepted as before
    new = r.samples[:, 150:].reshape(-1, len(r.names))
    x = old.samples.reshape(-1, len(r.names))
    assert np.all(np.abs(np.median(new, axis=0) - np.median(x, axis=0)) < 1.5 * np.std(x, axis=0))
    assert abs(np.mean(r.stats['accept'][:, 150:]) - np.mean(old.stats['accept'])) < 0.1
    assert abs(np.median(r.loglike[:, 150:]) - np.median(old.loglike)) < 2.


@pytest.mark.slow
def test_fit_many_agrees_with_single_fits():
    """Batched and single fits sample the same posterior (percentiles within the MC error)."""
    opts = dict(nchains=4, nwarmup=500, nsamples=500, progress=False)
    dss = [_lc(11, n=150), _lc(12, n=260), _rv(13, gp=True)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        many = osiris.fit_many(dss, **opts)
        single = [d.fit(**opts) for d in dss]
    for fm, fs in zip(many, single):
        for name in fs.results.names:
            a, b = (f.posteriors['posterior_samples'][name] for f in (fm, fs))
            # 2000 draws each. Single fits with other seeds scatter by up to ~0.15 sd in
            # the median and ~0.4 sd in the 16th percentile of b_p1 (skewed towards b = 0)
            qa, qb = np.percentile(a, [16, 50, 84]), np.percentile(b, [16, 50, 84])
            assert np.all(np.abs(qa - qb) < np.array([0.5, 0.25, 0.5]) * np.std(b)), (name, qa, qb)


@pytest.mark.slow
def test_fit_many_other_samplers_and_workers(tmp_path):
    """Non-batched samplers run one fit after the other; nproc=2 spawns workers."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        seq = osiris.fit_many([_lc(21), _lc(22)], sampler='numpyro-nuts', **SHORT)
        ref = _lc(21).fit(sampler='numpyro-nuts', **SHORT)
        assert np.array_equal(seq[0].results.samples, ref.results.samples)
        dss = [_lc(30 + i, folder=str(tmp_path / f'f{i}')) for i in range(3)]
        par = osiris.fit_many(dss, nproc=2, **SHORT)
    for i, f in enumerate(par):
        assert isinstance(f, osiris.fit), f
        assert os.path.isfile(str(tmp_path / f'f{i}' / 'posteriors.txt'))


def test_benchmark_runs(tmp_path):
    from osiris import benchmark
    out = benchmark.main(['--tests', 'gradient', '--sizes', '200', '--widths', '1,4',
                          '--outdir', str(tmp_path)])
    assert [r['width'] for r in out['gradient']] == [1, 4]
    assert os.path.isfile(tmp_path / f'benchmark_{out["environment"]["backend"]}.json')


def test_batched_map_fits_match_their_own_models():
    """Ported from jstark ``test_batched_map_bins_match_their_own_models``: the shared log
    density of each of three eigenmap fits equals the fit's own, also when one has 40
    points fewer near the eclipse (its occultation window shorter); windows are padded to
    the longest window only."""
    from osiris.maps import EigenMap, eigen_basis
    from test_emap import _lc, _eig_priors, _dataset, T0, P, A, P_RAT, COSI
    geo = {'b_p1': ('fixed', 0.66), 'a_p1': ('fixed', A), 'p_p1': ('fixed', P_RAT), 't0_p1': ('fixed', T0)}
    lc0 = _lc(n=900, start=-0.065)
    V, rms, frac = eigen_basis(2, lc0['t'], T0, P, A, COSI, 0., np.pi / 2, P_RAT)
    rng = np.random.default_rng(4)
    win = np.flatnonzero(np.abs(lc0['t'] - (T0 + 0.5 * P)) < 0.04)
    models = []
    for i in range(3):
        keep = np.ones(900, bool)
        if i == 2:
            keep[win[10:50]] = False                     # fit 2 loses 40 points near the eclipse
        lc = dict(t=lc0['t'][keep], y=(1. + rng.normal(0, 1e-4, 900))[keep], e=np.full(keep.sum(), 1e-4))
        em = EigenMap(lmax=2, ncomp=4)
        em.set_basis(V, rms, frac)
        models.append(_dataset(lc, _eig_priors() | geo, planet_map=em).model())
    npts = [int(m.data['LRS']['t'].size) for m in models]
    nwin = [int(m.data['LRS']['win_p1'].size) for m in models]
    assert npts[2] == npts[0] - 40 and nwin[2] == nwin[0] - 40 and nwin[0] < npts[0]
    assert batch.group_models(models) == [[0, 1, 2]]
    data, rv_data, hyper, fixed = batch.stack_data(models)
    assert data['LRS']['win_p1'].shape == (3, max(nwin)) and data['LRS']['t'].shape == (3, max(npts))
    tpl, ps0 = models[0], models[0].prior_set
    draws = ps0.sample(np.random.default_rng(0), 5)
    for b, m in enumerate(models):
        d, rd, h, f = jax.tree_util.tree_map(lambda a: a[b], (data, rv_data, hyper, fixed))
        for x in draws:
            z = jnp.asarray(m.prior_set.unconstrain(x))
            mine = float(m._log_density(z, m.data))
            shared = float(ps0.log_density(z, h)[0] + tpl._log_likelihood(ps0.constrain(z, h)[0], d, rd, fixed=f))
            assert np.isfinite(mine) and abs(shared - mine) < 1e-8 * max(1., abs(mine)), (b, shared, mine)
