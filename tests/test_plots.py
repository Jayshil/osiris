"""Plots of a fit (Phase 4): ``results.plots()``.

Every plot method runs and saves its figure on a transit with a GP, eclipses with a
ramp and a GP, a phase curve, two-planet radial velocities with an RV GP, and a joint
transit + RV fit; the arrays behind the plots equal juliet's (and celerite's) for the
same draws.

The fits are draws near the truth (no sampling): the plots only need posterior draws.
"""
import os
import warnings

import numpy as np
import pytest

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

import osiris  # noqa: E402
from osiris.results import JaxResults  # noqa: E402
from test_fit import T0, _batman_lc, _rv_two_planets, _sampler_priors  # noqa: E402
from test_models import _rv_data  # noqa: E402

NDRAW = 40


# ----------------------------------------------------------------------
# Fits: draws near the truth
# ----------------------------------------------------------------------
def _complete_load(priors, folder, **args):
    """``osiris.load`` with the suggested nuisance priors added."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            return osiris.load(priors=priors, out_folder=str(folder), **args)
        except osiris.MissingPriorError as err:
            assert not err.problems and len(err.suggested) == len(err.missing), err
            return osiris.load(priors=dict(priors, **err.suggested), out_folder=str(folder), **args)


def _default(name, lc_names):
    head, parts = name.split('_')[0], name.split('_')[1:]
    if head == 'mflux':
        return 0., 1e-5
    if head == 'mdilution':
        return 0.98, 0.003
    if head in ('q1', 'q2'):
        return 0.4, 0.02
    if head == 'sigma_w' and set(parts) & set(lc_names):
        return 100., 5.
    return None


def _near_fit(ds, truth, ndraw=NDRAW, seed=3):
    """An ``osiris.fit`` of draws around ``truth`` (``{name: (value, sd)}``; light-curve
    nuisance parameters have defaults, the others are drawn from their priors)."""
    jm = ds.model()
    ps = jm.prior_set
    rng = np.random.default_rng(seed)
    rows = []
    for q in ps.sample(rng, 50 * ndraw):
        q = np.array(q, float)
        for i, k in enumerate(ps.free):
            v = truth.get(k) or _default(k, jm.names)
            if v is not None:
                q[i] = v[0] + v[1] * rng.normal()
        if np.isfinite(float(jm.log_likelihood(q))):
            rows.append(q)
        if len(rows) == ndraw:
            break
    assert len(rows) == ndraw
    x = np.asarray(rows)
    res = JaxResults('blackjax-nuts', ps.free, x[None], np.zeros((1, len(x))), stats={})
    fo = osiris.fit.__new__(osiris.fit)
    fo.dataset, fo.model, fo.sampler, fo.verbose = ds, jm, 'blackjax-nuts', False
    fo.out_folder = ds.out_folder
    os.makedirs(fo.out_folder, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fo._finish(res, new=False)
    return fo


def _transit_gp(folder):
    """A transit with a linear regressor and red noise (Matern GP on time)."""
    rng = np.random.default_rng(4)
    t, y, e = _batman_lc(n=300)
    x = rng.normal(0, 1, t.size)
    y = y * (1 + 3e-4 * np.sin((t - t[0]) / 0.03)) + 2e-4 * x
    pri = dict(_sampler_priors(), theta0_V1=('uniform', [-1e-3, 1e-3]),
               GP_sigma_V1=('loguniform', [1e-6, 1e-2]), GP_rho_V1=('loguniform', [1e-3, 1.]))
    ds = _complete_load(pri, folder, t_lc={'V1': t}, y_lc={'V1': y}, yerr_lc={'V1': e},
                        linear_regressors_lc={'V1': x}, GP_regressors_lc={'V1': t})
    truth = {'t0_p1': (T0, 1e-4), 'p_p1': (0.1, 1e-3), 'b_p1': (0.3, 0.01), 'a_p1': (10., 0.05),
             'theta0_V1': (2e-4, 1e-5), 'GP_sigma_V1': (2e-4, 1e-5), 'GP_rho_V1': (0.03, 0.002),
             'sigma_w_V1': (20., 2.)}
    return _near_fit(ds, truth)


PER_E, FP_E = 2.6, 5e-4


def _eclipses(folder, ramp=True):
    """jstark's plot test: two eclipses with a linear regressor, V1 with a ramp and a free
    dilution, V2 with red noise (Matern GP on time)."""
    rng = np.random.default_rng(2)
    t_lc, y_lc, e_lc, x_lc = {}, {}, {}, {}
    for name, epoch in (('V1', 0), ('V2', 3)):
        t = T0 + epoch * PER_E + PER_E / 2 + np.linspace(-0.1, 0.1, 300)
        xc = rng.normal(0, 1, t.size)
        ecl = 1. + FP_E * (np.abs(t - (T0 + (epoch + 0.5) * PER_E)) > 0.025)
        rmp = 1. + (3e-3 * np.exp(-(t - t[0]) / 0.01) if name == 'V1' and ramp else 0.)
        red = 2e-4 * np.sin((t - t[0]) / 0.03) if name == 'V2' else 0.
        t_lc[name], x_lc[name], e_lc[name] = t, xc, np.full(t.size, 3e-4)
        y_lc[name] = ecl * (1 + 2e-4 * xc) * rmp + red + rng.normal(0, 3e-4, t.size)
    b = 16. * np.cos(np.radians(89.5))
    pri = {'P_p1': ('fixed', PER_E), 't0_p1': ('fixed', T0), 'p_p1': ('fixed', 0.03), 'b_p1': ('fixed', b),
           'a_p1': ('fixed', 16.), 'ecc_p1': ('fixed', 0.), 'omega_p1': ('fixed', 90.),
           'fp_p1': ('uniform', [0, 2e-3]), 't_secondary_p1': ('normal', [T0 + PER_E / 2, 0.005]),
           'mdilution_V1': ('uniform', [0.9, 1.]), 'mdilution_V2': ('fixed', 1.),
           'theta0_V1': ('uniform', [-1e-3, 1e-3]), 'theta0_V2': ('uniform', [-1e-3, 1e-3]),
           'GP_sigma_V2': ('loguniform', [1e-6, 1e-2]), 'GP_rho_V2': ('loguniform', [1e-3, 1.])}
    if ramp:
        pri.update(rampamp_V1=('uniform', [-0.01, 0.01]), ramptau_V1=('loguniform', [1e-3, 0.1]))
    ds = _complete_load(pri, folder, t_lc=t_lc, y_lc=y_lc, yerr_lc=e_lc, linear_regressors_lc=x_lc,
                        GP_regressors_lc={'V2': t_lc['V2']})
    truth = {'fp_p1': (FP_E, 2e-5), 't_secondary_p1': (T0 + PER_E / 2, 2e-4), 'mdilution_V1': (0.98, 0.003),
             'theta0_V1': (2e-4, 1e-5), 'theta0_V2': (2e-4, 1e-5), 'rampamp_V1': (3e-3, 1e-4),
             'ramptau_V1': (0.01, 4e-4), 'GP_sigma_V2': (2e-4, 1e-5), 'GP_rho_V2': (0.03, 0.002)}
    return _near_fit(ds, truth)


def _phase_curve(folder):
    """A transit, an eclipse and a phase curve over 1.3 orbits: data simulated with the
    osiris model at the truth."""
    per = 1.5
    t = T0 + np.linspace(-0.2, per + 0.2, 900)
    e = np.full(t.size, 2e-4)
    pri = {'P_p1': ('fixed', per), 't0_p1': ('normal', [T0, 0.001]), 'p_p1': ('uniform', [0.09, 0.11]),
           'b_p1': ('uniform', [0., 0.6]), 'a_p1': ('uniform', [4.5, 5.5]), 'ecc_p1': ('fixed', 0.),
           'omega_p1': ('fixed', 90.), 'q1_PC': ('uniform', [0., 1.]), 'q2_PC': ('uniform', [0., 1.]),
           't_secondary_p1': ('normal', [T0 + per / 2, 0.003]), 'fp_p1': ('uniform', [1e-3, 5e-3]),
           'C1_p1': ('uniform', [0., 2e-3]), 'D1_p1': ('uniform', [-5e-4, 5e-4])}
    truth = {'t0_p1': (T0, 1e-4), 'p_p1': (0.1, 5e-4), 'b_p1': (0.3, 0.01), 'a_p1': (5., 0.02),
             't_secondary_p1': (T0 + per / 2, 2e-4), 'fp_p1': (3e-3, 3e-5), 'C1_p1': (1e-3, 3e-5),
             'D1_p1': (2e-4, 1e-5), 'sigma_w_PC': (50., 5.)}
    sim = _near_fit(_complete_load(pri, folder / 'sim', t_lc={'PC': t}, y_lc={'PC': np.ones(t.size)},
                                   yerr_lc={'PC': e}), truth, ndraw=1)
    pv = {k: (truth.get(k) or _default(k, ['PC']))[0] for k in sim.model.prior_set.free}
    y = sim.lc.evaluate('PC', parameter_values=pv) + np.random.default_rng(6).normal(0, 2e-4, t.size)
    ds = _complete_load(pri, folder, t_lc={'PC': t}, y_lc={'PC': y}, yerr_lc={'PC': e})
    return _near_fit(ds, truth)


def _rv_gp(folder):
    """Two planets, two instruments: H with stellar activity (Matern GP on time), E with a
    linear regressor."""
    rng = np.random.default_rng(7)
    pri, data, truth = _rv_two_planets()
    tH, tE = data['t_rv']['H'], data['t_rv']['E']
    data['y_rv']['H'] = data['y_rv']['H'] + 4. * np.sin(2 * np.pi * (tH - T0) / 9.)
    x = rng.normal(0, 1, tE.size)
    data['y_rv']['E'] = data['y_rv']['E'] + 2. * x
    pri.update(GP_sigma_H=('loguniform', [0.1, 50.]), GP_rho_H=('loguniform', [0.5, 50.]),
               theta0_E=('uniform', [-10., 10.]))
    ds = _complete_load(pri, folder, linear_regressors_rv={'E': x}, GP_regressors_rv={'H': tH}, **data)
    near = {k: (v, 1e-3 * abs(v) if k.startswith(('P', 't0')) else 0.02 * abs(v)) for k, v in truth.items()}
    near.update(sigma_w_H=(1., 0.1), sigma_w_E=(1.5, 0.1), GP_sigma_H=(4., 0.2), GP_rho_H=(4., 0.2),
                theta0_E=(2., 0.05))
    near['t0_p1'], near['t0_p2'] = (truth['t0_p1'], 2e-3), (truth['t0_p2'], 5e-3)
    return _near_fit(ds, near), truth


def _joint(folder):
    pri = dict(_sampler_priors(), K_p1=('uniform', [0., 100.]), ecc_p1=('fixed', 0.2), omega_p1=('fixed', 60.),
               mu_HARPS=('uniform', [-100., 100.]), sigma_w_HARPS=('loguniform', [0.01, 100.]))
    t, y, e = _batman_lc(n=200)
    rt, rv, re = _rv_data()
    ds = _complete_load(pri, folder, t_lc={'V1': t}, y_lc={'V1': y}, yerr_lc={'V1': e},
                        t_rv={'HARPS': rt}, y_rv={'HARPS': rv}, yerr_rv={'HARPS': re})
    truth = {'t0_p1': (T0, 1e-4), 'p_p1': (0.1, 1e-3), 'b_p1': (0.3, 0.01), 'a_p1': (10., 0.05),
             'K_p1': (30., 0.5), 'mu_HARPS': (5., 0.2), 'sigma_w_HARPS': (1., 0.1)}
    return _near_fit(ds, truth)


# ----------------------------------------------------------------------
# Every plot runs and is saved
# ----------------------------------------------------------------------
def _saved(fo, figs, name):
    """Save a figure (or each of a list) into the fit's folder; return the paths."""
    figs = figs if isinstance(figs, list) else [figs]
    paths = []
    for i, f in enumerate(figs):
        p = os.path.join(fo.out_folder, f'{name}_{i}.png')
        f.savefig(p, dpi=60)
        paths.append(p)
    return paths


def _exists(fo, *names):
    for n in names:
        assert os.path.isfile(os.path.join(fo.out_folder, n)), n


def _lc_plots(fo, pl, gp=True):
    """Every light-curve plot method, each figure saved."""
    figs, a1, a2 = pl.full_model_lc(save=True)
    _exists(fo, *[f'full_model_{n}.png' for n in fo.model.names])
    pl.full_model_lc(quantile_models=False, nrandom=5)
    for hr in (False, True):
        for one in (False, True):
            out = pl.phase_folded_lc(highres=hr, one_plot=one)
            _saved(fo, out[0], f'phase_folded_{hr}_{one}')
    out = pl.phase_folded_lc(pycheops_binning=True, quantile_models=False, nrandom=5, one_plot=False)
    _saved(fo, out[0], 'phase_folded_pycheops')
    if gp:
        figs, axs = pl.plot_gp()
        _saved(fo, figs, 'gp')
        fig, ax = pl.plot_gp(highres=True, one_plot=True, robust_errors=True, plot_errorbars=True)
        _saved(fo, fig, 'gp_one')
        fig, ax = pl.plot_gp(one_plot=True, pycheops_binning=True)
        _saved(fo, fig, 'gp_pycheops')
    else:
        with pytest.raises(ValueError, match='no GP'):
            pl.plot_gp()
    with warnings.catch_warnings():
        warnings.simplefilter('error')            # no 'invalid value in scalar divide' (jstark)
        figs, axs, binsize, noise, white = pl.plot_fake_allan_deviation()
    _saved(fo, figs, 'allan')
    assert all(np.all(np.isfinite(n)) for n in noise)
    pl.plot_corner(save=True)
    pl.plot_corner(planet_only=True, save=False)
    _exists(fo, 'corner_plot.png')
    plt.close('all')


def test_transit_with_gp_plots(tmp_path):
    fo = _transit_gp(tmp_path)
    pl = fo.plots(N=1000)
    _lc_plots(fo, pl)
    # the phase-folded data are the data with the GP, linear model and offsets removed: close
    # to the planet model
    pl.detrend_data(phmin=0.8, instruments=['V1'])
    pl.detrend_model(['V1'], 0.8, highres=False)
    r = pl.detrended_data['V1'] - pl.planet_only_models['V1'][1]
    assert np.std(r) < 2 * 5e-4 / np.sqrt(2)
    # the GP of the plots: the full model's, and the GP of the medians conditioned on the data
    q = pl.compute_gp_model(instrument='V1', highres=False)
    assert q.shape == (3, 300) and np.all(q[1] >= q[2])
    assert np.std(q[0] - pl.lc_models['V1']['gp']) < 0.1 * np.std(q[0])
    with pytest.raises(TypeError):
        pl.compute_gp_model(instrument='V1', parameter_vector=[1., 2.])
    with pytest.raises(ValueError, match='radial velocities'):
        pl.plot_rv()
    with pytest.raises(ValueError, match='Unknown'):
        pl.full_model_lc(instruments='nope')


def test_eclipse_with_ramp_plots(tmp_path):
    fo = _eclipses(tmp_path)
    pl = fo.plots(N=1000)
    _lc_plots(fo, pl)
    # planet-only model: no ramp, flat out of eclipse; at the eclipse phase of t_secondary
    pl.phase_folded_lc(highres=False, one_plot=False)
    m, ph = pl.planet_only_models['V1'][1], pl.phases_model['V1']
    assert np.ptp(m[np.abs(ph - 0.5) > 0.02]) < 1e-12
    assert np.ptp(m) > 0.5 * FP_E
    # the detrended data: the ramp, dilution, linear model and GP are out (jstark notes 4)
    for n in ('V1', 'V2'):
        r = pl.detrended_data[n] - pl.planet_only_models[n][1]
        assert abs(np.median(r)) < 5e-5 and np.std(r) < 1.5 * 3e-4, n
    q = pl.compute_gp_model(instrument='V2', highres=True, parameter_vector={'GP_rho_V2': 0.05})
    assert q.shape == (3, 10000) and np.all(q[1] >= q[2])
    plt.close('all')


def test_binned_eclipse_sets_the_y_limits(tmp_path):
    """jstark's open item: a low-S/N eclipse, its binned points inside the y-limits."""
    fo = _eclipses(tmp_path, ramp=False)
    pl = fo.plots(N=200)
    fig, ax1, ax2, _, _ = pl.phase_folded_lc(one_plot=True)
    lo, hi = ax1.get_ylim()
    binned = [c for c in ax1.containers if c.lines[0].get_markerfacecolor() == 'white']
    y = np.concatenate([np.asarray(c.lines[0].get_ydata()) for c in binned])
    assert y.size and np.all((y > lo) & (y < hi))
    plt.close('all')


def test_phase_curve_plots(tmp_path):
    fo = _phase_curve(tmp_path)
    pl = fo.plots(N=1000)
    assert pl.ev.fit_type('PC') == 'phasecurve'
    _lc_plots(fo, pl, gp=False)
    fig, ax1, ax2, ax3, ax4 = pl.phase_folded_lc(one_plot=True)
    assert ax3 is not None and ax4 is not None
    # the phase-curve panel shows the phase curve (3000 ppm), not the 10000 ppm transit:
    # its binned points inside the transit do not set the y-limits
    assert ax3.get_ylim()[0] > -3000.
    # derived=True: the derived quantities after the fitted parameters (not fp again in ppm)
    nfit = sum(np.ndim(v) == 1 for k, v in fo.results.posteriors['posterior_samples'].items()
               if k != 'loglike')
    der = fo.derived_samples()
    assert not any(k.startswith('index__') for k in der)       # all on every draw
    assert {'depth_p1_ppm', 'fp_p1_ppm', 'inc_p1', 'pcamp_p1_ppm', 'pcoffset_p1_deg'} <= set(der)
    fig = pl.plot_corner(derived=True, save=False)
    assert len(fig.axes) == (nfit + len(der) - 1) ** 2
    fig = pl.plot_corner(param_list=['p_p1', 'depth_p1_ppm', 'pcoffset_p1_deg'], derived=True, save=False)
    assert len(fig.axes) == 9
    assert [a.get_xlabel() for a in fig.axes[6:]] == ['p_p1', 'depth_p1 [ppm]', 'pcoffset_p1 [deg]']
    assert len(pl.plot_corner(save=False).axes) == nfit ** 2
    plt.close('all')


def test_rv_two_planets_with_gp_plots(tmp_path):
    fo, truth = _rv_gp(tmp_path)
    pl = fo.plots(N=1000)
    fig, axes = pl.plot_rv(save=True)
    assert axes.shape == (2, 3)
    figs, a1, a2 = pl.full_model_rv(save=True)
    _exists(fo, 'rv.png', 'full_model_rv_H.png', 'full_model_rv_E.png')
    # H (GP on time, no linear model): on a time grid; E (linear model): at the data
    npts = [max(len(ln.get_xdata()) for ln in ax.lines) for ax in a1]
    assert npts[0] > 500 and npts[1] == 30
    pl.full_model_rv(quantile_models=False, nrandom=5, highres=False)
    with pytest.raises(ValueError, match='highres=False'):
        pl.full_model_rv(instruments='E', highres=True)
    figs, a1, a2 = pl.phase_folded_rv(save=True)
    _exists(fo, 'phase_folded_rv_p1.png', 'phase_folded_rv_p2.png')
    pl.phase_folded_rv(planets='p2', instruments='H', quantile_models=False, nrandom=5, nbin=0)
    with pytest.raises(ValueError, match='RV planet'):
        pl.phase_folded_rv(planets='p3')
    # folded data: one Keplerian left
    from osiris.models import orbit
    import jax.numpy as jnp
    for n in ('H', 'E'):
        full, cp = fo.rv.evaluate(n, nsamples=1000, return_components=True)
        t, y, e = fo.evaluator.rv_data(n)
        kep = np.asarray(orbit.rv_keplerian(jnp.asarray(t), truth['t0_p1'], truth['P_p1'], truth['K_p1'], 0.,
                                            np.pi / 2))
        assert np.std(y - (full - cp['p1']) - kep) < 3., n
    # RV GP plots: in the units of the RVs, the GP of the medians
    figs, axs = pl.plot_gp(instruments='H')
    _saved(fo, figs, 'gp_rv')
    fig, ax = pl.plot_gp(instruments='H', highres=True, one_plot=True)
    _saved(fo, fig, 'gp_rv_one')
    q = pl.compute_gp_model(instrument='H', highres=False)
    assert q.shape == (3, 40) and np.std(q[0]) > 1.
    assert np.std(q[0] - np.median(pl.rv_models['H']['gp'], axis=0)) < 0.2 * np.std(q[0])
    assert np.allclose(pl.gp_data['H'], fo.evaluator.rv_data('H')[1]
                       - fo.evaluator.rv('H', nsamples=1000, components=True)['deterministic'])
    # band: each draw's GP shifted by its offset minus the median offset (mu for RVs), plus
    # the GP's predictive variance; without the shift the GP-offset trade-off widens it
    x = fo.evaluator.draws(pl.nsamps)
    mu = fo.evaluator.offset_levels('H', x)
    names = fo.results.names
    assert np.allclose(mu, x[:, names.index(fo.model.rv_inst_config['H']['mu'])])
    s = pl.rv_models['H']['gp'] + (mu - np.median(mu))[:, None]
    lo, med, up = np.percentile(s, [15.865, 50., 84.135], axis=0)
    var = (q[1] - q[0]) ** 2
    o = np.argsort(pl._gpx('H'))

    def band(**kw):
        figs, axs = pl.plot_gp(instruments='H', **kw)
        v = axs[0].collections[-1].get_paths()[0].vertices[:, 1]
        return np.sort(v)

    ref = np.sort(np.concatenate([med + np.sqrt((up - med) ** 2 + var), med - np.sqrt((med - lo) ** 2 + var)]))
    got = band()
    # the polygon of fill_between: the band's values plus a few closing vertices
    assert np.max(np.min(np.abs(ref[:, None] - got[None, :]), axis=1)) < 1e-9
    w = [np.ptp(band(with_offset=wo, gp_variance=False)) for wo in (True, False)]
    assert w[0] <= w[1] + 1e-9
    with pytest.raises(ValueError, match='GP fitting is not found'):
        pl.plot_gp(instruments='E')
    with pytest.raises(ValueError, match='light curves'):
        pl.plot_fake_allan_deviation(instruments='H')
    pl.plot_corner(save=True)
    assert pl.full_model_lc() == ([], [], [])
    plt.close('all')


def test_joint_transit_and_rv_plots(tmp_path):
    fo = _joint(tmp_path)
    pl = fo.plots(N=1000)
    _lc_plots(fo, pl, gp=False)
    pl.plot_rv(save=True)
    pl.full_model_rv(save=True)
    pl.phase_folded_rv(save=True)
    _exists(fo, 'rv.png', 'full_model_rv_HARPS.png', 'phase_folded_rv_p1.png')
    with pytest.raises(ValueError, match='Unknown'):
        pl.full_model_rv(instruments='V1')
    plt.close('all')


def test_save_needs_a_folder(tmp_path):
    fo = _joint(tmp_path)
    fo.out_folder = None
    pl = fo.plots(N=50)
    with pytest.raises(ValueError, match='out_folder'):
        pl.plot_rv(save=True)
    plt.close('all')


# ----------------------------------------------------------------------
# The arrays of the plots against juliet and celerite, for the same draws
# ----------------------------------------------------------------------
@pytest.mark.reference
def test_plot_arrays_match_juliet_with_the_same_draws(tmp_path):
    """The eclipses with a ramp, a dilution, linear models and a GP: the full models,
    planet-only models, ramp, orbit and GP prediction of the plots against juliet's
    ``evaluate_model`` and celerite for the same posterior draws."""
    pytest.importorskip('juliet')
    celerite = pytest.importorskip('celerite')
    from _juliet_ref import juliet_model, juliet_values
    fo = _eclipses(tmp_path / 'osiris')
    pl = fo.plots(N=1000)                      # N > draws: all draws, in their order
    post = dict(fo.posteriors['posterior_samples'])
    n = len(post['loglike'])
    post.update({k: np.full(n, float(np.atleast_1d(v['hyperparameters'])[0]))
                 for k, v in fo.priors.items() if str(v['distribution']).lower() == 'fixed'})
    post = juliet_values(fo.dataset, post)
    jl = juliet_model(fo.dataset, tmp_path / 'juliet', 'lc')
    # juliet's planet model has its non-linear function (the ramp) in it: a model without
    jl0 = juliet_model(_eclipses(tmp_path / 'noramp', ramp=False).dataset, tmp_path / 'juliet0', 'lc')
    for name in ('V1', 'V2'):
        s, _ = jl.evaluate_model(instrument=name, parameter_values=post, all_samples=True, return_samples=True)
        assert np.max(np.abs(pl.lc_models[name]['samples'] - s)) < 1e-8, name
        assert np.max(np.abs(pl.models_all_ins[name][1] - np.median(s, axis=0))) < 1e-8, name
    # planet-only: juliet's transit model without dilution, offsets and ramp
    plain = dict(post, mdilution_V1=np.ones(n), mflux_V1=np.zeros(n), mflux_V2=np.zeros(n))
    for name in ('V1', 'V2'):
        s, _ = jl0.evaluate_model(instrument=name, parameter_values=plain, all_samples=True, return_samples=True,
                                  evaluate_transit=True)
        assert np.max(np.abs(pl.ev.planet_models(name, 1000)['samples'] - s)) < 1e-10, name
    # the ramp at the posterior medians
    t = fo.model.data['V1']['t']
    ramp, f, mult = pl._nlm('V1')
    a, tau = np.median(post['rampamp_V1']), np.median(post['ramptau_V1'])
    assert f is None and np.max(np.abs(ramp - (1 + a * np.exp(-(t - t.min()) / tau)))) < 1e-12
    # orbit and eclipse phase
    o = pl.ev.orbit('p1', 'V1')
    for k, v in (('P', PER_E), ('t0', T0), ('p', 0.03), ('a', 16.)):
        assert np.isclose(o[k], v, rtol=1e-12), k
    pl.phase_folded_lc(one_plot=False)
    # GP: celerite at the posterior medians, conditioned on the GP data, sigma_w in the errors
    pl.plot_gp(instruments='V2')
    x, r, e = pl._gpx('V2'), pl.gp_data['V2'], pl.detrended_errs['V2']
    sw = np.median(post['sigma_w_V2']) * 1e-6
    assert np.allclose(e, np.hypot(fo.model.data['V2']['e'], sw), rtol=1e-12)
    sig, rho = np.median(post['GP_sigma_V2']), np.median(post['GP_rho_V2'])
    gp = celerite.GP(celerite.terms.Matern32Term(np.log(sig), np.log(rho), eps=0.01))
    gp.compute(x, e)
    xp = np.linspace(x.min(), x.max(), 2000)
    for pred in (x, xp):
        mc, vc = gp.predict(r, pred, return_var=True)
        q = pl.compute_gp_model(instrument='V2', times=x, pred_time=pred, resids=r, errors=e)
        assert np.max(np.abs(q[0] - mc)) < 1e-6 * np.std(mc)
        assert np.max(np.abs((q[1] - q[0]) / np.sqrt(vc) - 1.)) < 1e-6
    plt.close('all')
