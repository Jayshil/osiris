"""Plots of a fit (``results.plots()``): full models, phase-folded light curves and radial
velocities, GP components, noise versus bin size, corner plots and an RV overview.

Every model comes from the fit's evaluator (:class:`osiris.evaluate.JaxEvaluator`) and
its ``results.rv`` models; nothing is fitted again and juliet is not used.

Ported from jstark ``fitting/plots.py`` (``julietPlots``, commit 4b13bd2), with its
fixes (few-point bins, robust residual limits, the eclipse phase from ``t_secondary``
or the orbit, planet-only models without ramps or non-linear functions, ``sigma_w``
counted once in the GP plots). New: the y-limits of the phase-folded panels include the
binned data (low-S/N eclipses), RV plots (:meth:`Plots.full_model_rv`,
:meth:`Plots.phase_folded_rv`, :meth:`Plots.plot_gp` of RV instruments), and the
planet-map plots of :mod:`osiris.mapplots` with a ``save`` option.
"""
import os
import re

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gd

from .style import styled, INK2, MUTED, PALETTE, WIDTH, DATA, MODEL, BAND
from .utils import t14, pipe_mad, lcbin, fake_allan_deviation, corner_plot, get_phases, bin_data

__all__ = ['Plots']

_DATA, _MODEL, _BAND = DATA, MODEL, BAND
_BINNED = dict(fmt='o', c=_MODEL, elinewidth=2, capthick=2, capsize=3, mfc='white', zorder=100)


def _bin_data(x, y, n_bin, yerr=None):
    """Bins of ``n_bin`` consecutive points (:func:`osiris.utils.bin_data`: few or no
    points are fine)."""
    return bin_data(x, y, n_bin, yerr=yerr)


def _robust_ylim(ax, v, k=5.):
    """y-limits of median +- k robust sigma of ``v``; left alone if ``v`` has no finite values."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return
    m, s = np.median(v), pipe_mad(v)
    if np.isfinite(s) and s > 0:
        ax.set_ylim(m - k * s, m + k * s)


def _include_ylim(ax, y, err=None, pad=0.08):
    """Widen the y-limits of ``ax`` to show the points ``y`` (with their error bars)."""
    y = np.asarray(y, float)
    e = np.zeros_like(y) if err is None else np.nan_to_num(np.asarray(err, float))
    ok = np.isfinite(y)
    if not ok.any():
        return
    lo, hi = np.min((y - e)[ok]), np.max((y + e)[ok])
    a, b = ax.get_ylim()
    span = max(hi - lo, b - a, 1e-30)
    ax.set_ylim(min(a, lo - pad * span), max(b, hi + pad * span))


def _phase_bins(x, y, e, nbin):
    """Weighted means in ``nbin`` equal phase bins over [-0.5, 0.5); empty bins are left out."""
    edges = np.linspace(-0.5, 0.5, int(nbin) + 1)
    i = np.clip(np.digitize(x, edges) - 1, 0, int(nbin) - 1)
    w = 1. / np.asarray(e, float) ** 2
    out = []
    for k in range(int(nbin)):
        j = i == k
        if j.sum():
            sw = np.sum(w[j])
            out.append((np.sum(w[j] * x[j]) / sw, np.sum(w[j] * y[j]) / sw, 1. / np.sqrt(sw)))
    return tuple(np.array(v) for v in zip(*out)) if out else (np.array([]),) * 3


class _Lazy(dict):
    """A dict that computes a missing entry with ``make(key)``."""

    def __init__(self, make):
        super().__init__()
        self._make = make

    def __missing__(self, key):
        v = self[key] = self._make(key)
        return v


class Plots(object):
    """Plots of a fit (:meth:`osiris.fit.plots`).

    Parameters
    ----------
    fit : osiris.fit
        A finished fit (or one reloaded with :meth:`osiris.fit.load`).
    N : int
        Number of posterior draws for the models (the same draws in every plot).

    Main methods
    ------------
    full_model_lc(instruments=None, save=False, nrandom=50, quantile_models=True)
        Light curves with the full model and residuals, one figure per instrument.
    phase_folded_lc(phmin=0.8, instruments=None, planet='p1', highres=False, ...)
        Detrended, phase-folded light curves with the planet model (transit, eclipse and
        phase-curve panels).
    full_model_rv(instruments=None, save=False, nrandom=50, quantile_models=True, highres=None)
        Radial velocities (offsets removed) with the full model and residuals.
    phase_folded_rv(planets=None, instruments=None, nrandom=50, quantile_models=True, nbin=10)
        Radial velocities folded on each planet's orbit, everything else removed.
    plot_rv(nrandom=300, save=False)
        One overview figure: RV time series and the folded orbit of every planet.
    plot_gp(instruments=None, highres=False, one_plot=False, ...)
        GP component against its regressor (light-curve or RV instruments).
    compute_gp_model(instrument=None, highres=None, ...)
        GP mean and 68% band at the posterior medians.
    plot_fake_allan_deviation(instruments=None, binmax=10, method='pipe', timeunit=None)
        Noise of the light-curve residuals against bin size.
    plot_corner(planet_only=False, param_list=None, save=True, derived=False)
        Corner plot of the posteriors (needs ``corner``), optionally with the derived
        quantities of the summary.
    plot_map, plot_map_summary, plot_disk, plot_hotspot, plot_lon_profile, plot_eclipse_signal
        Planet maps (:mod:`osiris.mapplots`), from one map posterior of ``N`` draws.

    Figures are saved (``save=True``) into the fit's ``out_folder``.
    """

    def __init__(self, fit, N=1000):
        self.fit = fit
        self.ev = fit.evaluator
        self.model = fit.model
        self.input_folder = fit.out_folder
        self.names = list(self.ev.names)
        self.rv_names = list(self.ev.rv_names)
        self.priors = self.ev.priors
        self.groups = dict(getattr(fit.dataset, 'groups', {}) or {})
        self.nsamps = int(N)
        self.times, self.flux, self.errs = {}, {}, {}
        self._lm, self._gp = {}, {}
        self.idx_time_sort = {}
        for n in self.names:
            self.times[n], self.flux[n], self.errs[n] = self.ev.data(n)
            reg = self.ev.regressors(n)
            if reg['linear'] is not None:
                self._lm[n] = reg['linear']
            if reg['gp'] is not None:
                self._gp[n] = reg['gp']
            self.idx_time_sort[n] = np.argsort(self.times[n], kind='stable')
        self.rv_times, self.rv_data, self.rv_errs = {}, {}, {}
        self._rv_gp = {}
        for n in self.rv_names:
            self.rv_times[n], self.rv_data[n], self.rv_errs[n] = self.ev.rv_data(n)
            reg = self.ev.rv_regressors(n)
            if reg['gp'] is not None:
                self._rv_gp[n] = reg['gp']
            self.idx_time_sort[n] = np.argsort(self.rv_times[n], kind='stable')
        # models of each instrument, computed when first needed: lc_models[name] is the
        # evaluator's dict; models_all_ins[name] is (samples, median, upper 68%, lower 68%,
        # {'lm': median linear model})
        self.lc_models = _Lazy(lambda n: self.ev.lc_models(n, nsamples=self.nsamps))
        self.models_all_ins = _Lazy(self._all_ins)
        self.rv_models = _Lazy(lambda n: self.ev.rv_components(n, self.ev.draws(self.nsamps)))
        self.gp_data, self.detrended_errs = {}, {}

    def _all_ins(self, n):
        m = self.lc_models[n]
        comp = {} if m['linear'] is None else {'lm': m['linear']}
        return (m['samples'], m['median'], m['upper'], m['lower'], comp)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _save(self, fig, name):
        if self.input_folder is None:
            raise ValueError('save=True: this fit has no out_folder to save the figure in.')
        fig.savefig(os.path.join(self.input_folder, name), dpi=250)

    def _gpx(self, instrument):
        """First (or only) column of the GP regressor of an instrument (light curve or RV)."""
        x = np.asarray(self._gp[instrument] if instrument in self._gp else self._rv_gp[instrument])
        return x if x.ndim == 1 else x[:, 0]

    def _instruments(self, instruments, names=None):
        """List of instrument names (None: all; a single name or a group is accepted)."""
        names = self.names if names is None else names
        if instruments is None:
            return list(names)
        if isinstance(instruments, str):
            instruments = [instruments]
        out = [m for i in instruments for m in self.groups.get(i, [i])]
        unknown = [m for m in out if m not in names]
        if unknown:
            raise ValueError(f'Unknown instrument(s) {unknown}; these plots take {list(names)}.')
        return out

    def _value(self, name, default):
        v = self.fit.values(name)
        return np.atleast_1d(float(default)) if v is None else np.asarray(v, float)

    def _samples(self, prefix, instrument, default):
        """Posterior samples of a dataset parameter (``mflux``, ``mdilution``, ``sigma_w``;
        shared names included), its fixed value, or ``default``."""
        return self._value(self.model.config[instrument][prefix], default)

    def _nlm(self, instrument):
        """Ramp and non-linear function of a light curve at the posterior medians:
        ``(ramp, function, multiplicative)`` (each None when absent)."""
        return self.ev.non_linear(instrument)

    def _pmed(self, name):
        """Posterior median of a parameter, else its fixed prior value (KeyError if neither)."""
        v = self.fit.values(name)
        if v is None:
            raise KeyError(name)
        return float(np.nanmedian(v))

    def _period_t0(self, planet, instrument=None):
        """Period and time of transit of a planet (posterior medians, fixed values, or the
        evaluator's orbit)."""
        out = []
        for k in ('P', 't0'):
            try:
                out.append(self._pmed(f'{k}_{planet}'))
            except KeyError:
                out.append(self.ev.orbit(planet, instrument)[k])
        return tuple(out)

    # ------------------------------------------------------------------
    # Light curves
    # ------------------------------------------------------------------
    @styled
    def full_model_lc(self, instruments=None, save=False, nrandom=50, quantile_models=True):
        """Light curves with the full fitted model (median, and the 68% band or ``nrandom``
        random draws) and residuals, one figure per instrument.

        Parameters
        ----------
        instruments : list, str or None
            Instruments (or groups) to plot; None: all light curves.
        save : bool
            Save each figure as ``<out_folder>/full_model_<instrument>.png``.
        nrandom : int
            Number of random posterior models drawn when ``quantile_models`` is False.
        quantile_models : bool
            Plot the 68% credible band (True) or ``nrandom`` random models (False).

        Returns
        -------
        all_fig, all_axs1, all_axs2 : lists of figures, data axes and residual axes.
        """
        instruments = self._instruments(instruments)
        rng = np.random.default_rng(0)
        all_fig, all_axs1, all_axs2 = [], [], []
        for ins in instruments:
            o = self.idx_time_sort[ins]
            tim, fl, fle = self.times[ins][o], self.flux[ins][o], self.errs[ins][o]
            # BJDs are plotted relative to the floor of the first time, as in the other plots
            tref = float(np.floor(tim.min())) if tim.min() > 1e4 else 0.
            tim = tim - tref
            samples, med, up, lo, _ = self.models_all_ins[ins]
            med, up, lo, samples = med[o], up[o], lo[o], samples[:, o]
            fig = plt.figure(figsize=(9, 5.4))
            gs = gd.GridSpec(2, 1, height_ratios=[2, 1])
            ax1 = plt.subplot(gs[0])
            ax1.errorbar(tim, fl, yerr=fle, fmt='.', elinewidth=0.5, markersize=1.5, color=_DATA)
            ax1.plot(tim, med, c=_MODEL, lw=2, zorder=50)
            if quantile_models:
                ax1.fill_between(x=tim, y1=lo, y2=up, color=_BAND, alpha=0.5, zorder=25)
            else:
                for k in rng.choice(samples.shape[0], size=nrandom):
                    ax1.plot(tim, samples[k], color=_BAND, alpha=0.5, lw=1., zorder=25)
            ax1.set_ylabel('Relative Flux')
            ax1.set_title('Full fitted model for instrument ' + str(ins))
            ax1.set_xlim(np.min(tim), np.max(tim))
            ax1.xaxis.set_major_formatter(plt.NullFormatter())
            ax2 = plt.subplot(gs[1])
            ax2.errorbar(tim, (fl - med) * 1e6, yerr=fle * 1e6, fmt='.', elinewidth=0.5, markersize=1.5,
                         color=_DATA)
            ax2.axhline(y=0.0, c='black', ls='--', zorder=100)
            ax2.set_ylabel('Residuals [ppm]')
            ax2.set_xlabel(rf'Time [BJD$_\mathrm{{TDB}}$ - {tref:.0f}]' if tref else 'Time')
            ax2.set_xlim(np.min(tim), np.max(tim))
            all_fig.append(fig)
            all_axs1.append(ax1)
            all_axs2.append(ax2)
            if save:
                self._save(fig, 'full_model_' + ins + '.png')
        return all_fig, all_axs1, all_axs2

    def detrend_data(self, phmin, instruments, planet='p1'):
        """Detrended light curves (``self.detrended_data``, errors with ``sigma_w`` in
        ``self.detrended_errs``) and their phases (``self.phase``).

        The full model is ``((T F1 + F2) + LM) * ramp`` times (or plus) the non-linear
        function, plus the GP, with ``F1 = D / (1 + D mflux)`` and ``F2 = (1 - D) / (1 + D
        mflux)``; everything but the planet model ``T`` is taken out (posterior medians).
        """
        instruments = self._instruments(instruments)
        self.phase, self.detrended_data = {}, {}
        self.ph_minimum, self.ph_maximum = 1e10, -1e10
        self.F1, self.F2 = {}, {}
        for ins in instruments:
            per, t0 = self._period_t0(planet, ins)
            gp_model = self.lc_models[ins]['gp'] if ins in self._gp else 0.
            linear_model = self.models_all_ins[ins][-1]['lm'] if ins in self._lm else 0.
            mflx = self._samples('mflux', ins, 0.)
            mdil = self._samples('mdilution', ins, 1.)
            n = max(mflx.size, mdil.size)
            mflx, mdil = np.broadcast_to(mflx, (n,)), np.broadcast_to(mdil, (n,))
            F1 = np.nanmedian(mdil / (1 + (mdil * mflx)))
            F2 = np.nanmedian((1 - mdil) / (1 + (mdil * mflx)))
            self.F1[ins], self.F2[ins] = F1, F2
            sigw = np.nanmedian(self._samples('sigma_w', ins, 0.) * 1e-6)
            ramp, f, mult = self._nlm(ins)
            data_i = self.flux[ins] - gp_model
            if f is not None:
                data_i = data_i / f if mult else data_i - f
            if ramp is not None:
                data_i = data_i / ramp
            self.detrended_data[ins] = (data_i - linear_model - F2) / F1
            self.detrended_errs[ins] = np.sqrt(self.errs[ins] ** 2 + sigw ** 2)
            ph = get_phases(self.times[ins], P=per, t0=t0, phmin=phmin)
            self.phase[ins] = ph
            self.ph_maximum = max(self.ph_maximum, np.max(ph))
            self.ph_minimum = min(self.ph_minimum, np.min(ph))

    def detrend_model(self, instruments, phmin, highres, planet='p1'):
        """Planet-only models (no dilution, offsets, systematics or GP; uncertainties of the
        planet parameters only) at the data, or with ``highres`` at 10000 times over the
        phases of the data (``self.planet_only_models``: samples, median, upper, lower)."""
        instruments = self._instruments(instruments)
        self.times_model, self.phases_model = {}, {}
        self.planet_only_models = {}
        per, t0 = self._period_t0(planet, instruments[0])
        if highres:
            phs = np.linspace(self.ph_minimum, self.ph_maximum, 10000)
            tim = t0 + phs * per
        for ins in instruments:
            if highres:
                m = self.ev.planet_models(ins, nsamples=self.nsamps, t=tim)
                self.times_model[ins], self.phases_model[ins] = tim, phs
            else:
                m = self.ev.planet_models(ins, nsamples=self.nsamps)
                self.times_model[ins] = self.times[ins]
                self.phases_model[ins] = get_phases(self.times[ins], P=per, t0=t0, phmin=phmin)
            self.planet_only_models[ins] = (m['samples'], m['median'], m['upper'], m['lower'])

    @styled
    def phase_folded_lc(self, phmin=0.8, instruments=None, planet='p1', highres=False, nrandom=50,
                        quantile_models=True, one_plot=None, figsize=(9, 5.4), pycheops_binning=False,
                        nos_bin_tra=20, nos_bin_pc=30, window=1.):
        """Phase-folded, detrended light curves with the planet model and residuals.

        The kind of fit (transit, eclipse, phase curve) decides the panels: one
        transit/eclipse panel, or with a phase curve also a full-orbit panel (ppm).

        Parameters
        ----------
        phmin : float
            Phases are in ``[phmin - 1, phmin)``.
        instruments : list, str or None
            Instruments (or groups); None: all light curves.
        planet : str
            Planet to fold on (``'p1'``, ``'p2'``, ...).
        highres : bool
            Planet models at 10000 phases instead of at the data.
        nrandom : int
            Random posterior models when ``quantile_models`` is False.
        quantile_models : bool
            68% band (True) or ``nrandom`` random models.
        one_plot : bool or None
            One figure for all instruments (None: if all instruments are plotted).
        figsize : tuple
        pycheops_binning : bool
            Bins of equal phase width (pycheops ``lcbin``) instead of bins of consecutive
            points (juliet's).
        nos_bin_tra, nos_bin_pc : int
            Number of points per bin (juliet binning) or number of bins (pycheops
            binning) of the transit/eclipse and phase-curve panels.
        window : float
            Half-width of the transit/eclipse panels in units of the transit duration T14
            (the binning uses ``window + 0.1``).

        Returns
        -------
        tuple
            With one figure, ``fig, ax1, ax2, ax3, ax4``; otherwise lists
            ``figs_all, axs1_all, axs2_all, axs3_all, axs4_all`` (``ax3``, ``ax4``:
            phase-curve panels, or None).
        """
        instruments = self._instruments(instruments)
        if one_plot is None:
            one_plot = len(instruments) == len(self.names)
        rng = np.random.default_rng(0)

        orb = self.ev.orbit(planet, instruments[0])
        per, rprs, ar, b = orb['P'], orb['p'], orb['a'], orb['b']
        t14_phs = t14(per=per, ar=ar, rprs=rprs, b=b, ecc=orb['ecc'], omega=orb['w']) / per
        # phase of the eclipse centre: the fitted t_secondary, else the orbit's (light-travel delay)
        ecl_ph = 0.5
        try:
            ecl_ph = ((self._pmed('t_secondary_' + planet) - self._pmed('t0_' + planet)) / per) % 1.
        except KeyError:
            if orb.get('eclipse_phase') is not None and np.isfinite(orb['eclipse_phase']):
                ecl_ph = orb['eclipse_phase']

        self.detrend_data(phmin=phmin, instruments=instruments, planet=planet)
        self.detrend_model(instruments=instruments, phmin=phmin, highres=highres, planet=planet)

        phasecurve, transit, eclipse = False, False, False
        for ins in instruments:
            kind = self.ev.fit_type(ins)
            if kind == 'phasecurve':
                phasecurve = True
            elif kind == 'eclipse':
                eclipse = True
            else:
                transit = True
        if phasecurve and eclipse:
            eclipse = False
        if phasecurve and self.ph_maximum - self.ph_minimum < 0.3:
            phasecurve, eclipse = False, True
        centre = 0. if (transit or phasecurve) else ecl_ph
        ppt = 1e-3 if phasecurve else 1.

        def new_figure():
            fig = plt.figure(figsize=figsize)
            if not phasecurve:
                gs = gd.GridSpec(2, 1, height_ratios=[2, 1])
                return fig, plt.subplot(gs[0]), plt.subplot(gs[1]), None, None
            gs = gd.GridSpec(2, 2, height_ratios=[2, 1], width_ratios=[1, 3])
            return (fig, plt.subplot(gs[0, 0]), plt.subplot(gs[1, 0]), plt.subplot(gs[0, 1]),
                    plt.subplot(gs[1, 1]))

        def binned_transit(ax1, ax2, phs, fl, fle, res):
            """Binned data and residuals of the transit/eclipse window."""
            idx = (phs > centre - (window + 0.1) * t14_phs) & (phs < centre + (window + 0.1) * t14_phs)
            rscale = ppt * 1e6 if (phasecurve or eclipse) else 1e6
            escale = ppt if (phasecurve or eclipse) else 1e6
            if not pycheops_binning:
                nbin = int(np.sum(idx) / nos_bin_tra)
                bp, bf, be = _bin_data(x=phs[idx], y=fl[idx] * ppt, n_bin=nbin, yerr=fle[idx] * ppt)
                _, br, bre = _bin_data(x=phs[idx], y=res[idx] * rscale, n_bin=nbin, yerr=fle[idx] * escale)
            elif np.sum(idx) > 1:
                binwid = np.ptp(phs[idx]) / nos_bin_tra
                bp, bf, be, _ = lcbin(time=phs[idx], flux=fl[idx] * ppt, binwidth=binwid)
                _, br, bre, _ = lcbin(time=phs[idx], flux=res[idx] * rscale, binwidth=binwid)
            else:
                bp = bf = be = br = bre = np.array([])
            ax1.errorbar(bp, bf, yerr=be, **_BINNED)
            ax2.errorbar(bp, br, yerr=bre, **_BINNED)
            _robust_ylim(ax2, br)
            _include_ylim(ax1, bf, be)

        def binned_pc(ax3, ax4, phs, fl, fle, res, nper):
            if not pycheops_binning:
                bp, bf, be = _bin_data(x=phs, y=fl, n_bin=int(len(phs) / nper), yerr=fle)
                _, br, bre = _bin_data(x=phs, y=res * 1e6, n_bin=int(len(phs) / nper), yerr=fle)
            else:
                bp, bf, be, _ = lcbin(time=phs, flux=fl, binwidth=1 / nos_bin_pc)
                _, br, bre, _ = lcbin(time=phs, flux=res * 1e6, binwidth=1 / nos_bin_pc)
            ax3.errorbar(bp, bf, yerr=be, **_BINNED)
            ax4.errorbar(bp, br, yerr=bre, **_BINNED)
            _robust_ylim(ax4, br)
            # the panel shows the phase curve: its limits leave out the transit (as the model's)
            out = np.abs(np.asarray(bp, float)) > 0.1
            _include_ylim(ax3, np.asarray(bf)[out], np.asarray(be)[out])

        def labels(ax1, ax2, ax3, ax4):
            ax1.xaxis.set_major_formatter(plt.NullFormatter())
            if not phasecurve:
                ax1.set_ylabel('Normalised flux [ppm]' if eclipse else 'Normalised flux')
                ax2.set_ylabel('Residuals [ppm]')
            else:
                ax1.set_ylabel('Normalised flux [ppt]')
                ax2.set_ylabel('Residuals [ppt]')
            ax2.set_xlabel('Orbital phase')
            if phasecurve:
                ax3.xaxis.set_major_formatter(plt.NullFormatter())
                for ax in (ax3, ax4):
                    ax.yaxis.tick_right()
                    ax.tick_params(labelright=True)
                    ax.yaxis.set_label_position('right')
                ax3.set_ylabel('Normalised flux [ppm]', rotation=270, labelpad=25)
                ax4.set_xlabel('Orbital phase')
                ax4.set_ylabel('Residuals [ppm]', rotation=270, labelpad=25)

        if one_plot:
            fig, ax1, ax2, ax3, ax4 = new_figure()
            bin_phs, bin_fl, bin_fle, bin_res = (np.array([]) for _ in range(4))
            all_mod, all_lo, all_up = np.array([]), np.array([]), np.array([])
        else:
            figs_all, axs1_all, axs2_all, axs3_all, axs4_all = [], [], [], [], []

        for ins in instruments:
            if not one_plot:
                fig, ax1, ax2, ax3, ax4 = new_figure()
            o = np.argsort(self.phase[ins])
            phs = self.phase[ins][o]
            fl, fle = self.detrended_data[ins][o], self.detrended_errs[ins][o]
            om = np.argsort(self.phases_model[ins])
            phs_model = self.phases_model[ins][om]
            samples, med, up, lo = self.planet_only_models[ins]
            mod, up, lo = med[om], up[om], lo[om]
            random_models = samples[:, om][rng.choice(samples.shape[0], size=nrandom)]
            residuals = (self.flux[ins] - self.models_all_ins[ins][1])[o]
            if phasecurve or eclipse:
                fl, fle = (fl - 1.) * 1e6, fle * 1e6
                mod, random_models = (mod - 1.) * 1e6, (random_models - 1.) * 1e6
                lo, up = (lo - 1.) * 1e6, (up - 1.) * 1e6
            if one_plot:
                bin_phs, bin_fl = np.hstack((bin_phs, phs)), np.hstack((bin_fl, fl))
                bin_fle, bin_res = np.hstack((bin_fle, fle)), np.hstack((bin_res, residuals))
                all_mod, all_lo, all_up = np.hstack((all_mod, mod)), np.hstack((all_lo, lo)), np.hstack((all_up, up))

            # transit / eclipse panel
            ax1.errorbar(phs, fl * ppt, fmt='.', elinewidth=0.5, markersize=1.5, alpha=0.5, color=_DATA, zorder=1)
            if (not one_plot) or highres:
                ax1.plot(phs_model, mod * ppt, color=_MODEL, lw=2.5, zorder=50)
            if quantile_models:
                if (not one_plot) or highres:
                    ax1.fill_between(phs_model, y1=lo * ppt, y2=up * ppt, color=_BAND, alpha=0.15, zorder=25)
            else:
                for r in random_models:
                    ax1.plot(phs_model, r * ppt, color=_BAND, alpha=0.5, lw=1., zorder=25)
            ax1.set_xlim(centre - window * t14_phs, centre + window * t14_phs)
            if transit:
                ax1.set_ylim([np.min(mod) - 0.2 * np.ptp(mod), 1 + 0.2 * np.ptp(mod)])
            elif phasecurve:
                ax1.set_ylim([np.min(mod * ppt) - 0.2 * np.ptp(mod * ppt), 0. + 0.2 * np.ptp(mod * ppt)])
            else:
                ax1.set_ylim([1 - 0.3 * np.ptp(mod), np.max(mod) + 0.3 * np.ptp(mod)])
            ax2.errorbar(phs, residuals * ppt * 1e6, fmt='.', elinewidth=0.5, markersize=1.5, alpha=0.5,
                         color=_DATA, zorder=1)
            ax2.axhline(y=0., ls='--', color='k', zorder=50)
            ax2.set_xlim(centre - window * t14_phs, centre + window * t14_phs)
            if not one_plot:
                binned_transit(ax1, ax2, phs, fl, fle, residuals)

            # phase-curve panels
            if phasecurve:
                ax3.errorbar(phs, fl, fmt='.', elinewidth=0.5, markersize=1.5, alpha=0.5, color=_DATA, zorder=1)
                if (not one_plot) or highres:
                    ax3.plot(phs_model, mod, color=_MODEL, lw=2.5, zorder=50)
                ax3.axhline(0.0, color='k', ls='--', lw=1.5, zorder=45)
                if quantile_models:
                    if (not one_plot) or highres:
                        ax3.fill_between(phs_model, y1=lo, y2=up, color=_BAND, alpha=0.15, zorder=25)
                else:
                    for r in random_models:
                        ax3.plot(phs_model, r, color=_BAND, alpha=0.5, lw=1., zorder=25)
                ax3.set_xlim(phmin - 1., phmin)
                ylen = np.ptp(mod[np.abs(phs_model) > 0.1])
                ax3.set_ylim([-0.4 * ylen, 1.5 * ylen])
                ax4.errorbar(phs, residuals * 1e6, fmt='.', elinewidth=0.5, markersize=1.5, alpha=0.5,
                             color=_DATA, zorder=1)
                ax4.axhline(y=0., ls='--', color='k', zorder=10)
                ax4.set_xlim(phmin - 1., phmin)
                if not one_plot:
                    binned_pc(ax3, ax4, phs, fl, fle, residuals, nos_bin_pc)

            if not one_plot:
                labels(ax1, ax2, ax3, ax4)
                figs_all.append(fig)
                axs1_all.append(ax1)
                axs2_all.append(ax2)
                axs3_all.append(ax3)
                axs4_all.append(ax4)

        if not one_plot:
            return figs_all, axs1_all, axs2_all, axs3_all, axs4_all

        o = np.argsort(bin_phs)
        bin_phs, bin_fl, bin_fle, bin_res = bin_phs[o], bin_fl[o], bin_fle[o], bin_res[o]
        binned_transit(ax1, ax2, bin_phs, bin_fl, bin_fle, bin_res)
        if phasecurve:
            binned_pc(ax3, ax4, bin_phs, bin_fl, bin_fle, bin_res, nos_bin_pc)
        if not highres:
            all_mod, all_lo, all_up = all_mod[o], all_lo[o], all_up[o]
            ax1.plot(bin_phs, all_mod * ppt, color=_MODEL, lw=2.5, zorder=50)
            if quantile_models:
                ax1.fill_between(bin_phs, y1=all_lo * ppt, y2=all_up * ppt, color=_BAND, alpha=0.5, zorder=25)
            if phasecurve:
                ax3.plot(bin_phs, all_mod, color=_MODEL, lw=2.5, zorder=50)
                if quantile_models:
                    ax3.fill_between(bin_phs, y1=all_lo, y2=all_up, color=_BAND, alpha=0.5, zorder=25)
        labels(ax1, ax2, ax3, ax4)
        return fig, ax1, ax2, ax3, ax4

    @styled
    def plot_fake_allan_deviation(self, instruments=None, binmax=10, method='pipe', timeunit=None):
        """Noise of the residuals (data minus the median full model) against bin size, one
        figure per light curve (:func:`osiris.utils.fake_allan_deviation`).

        Parameters
        ----------
        instruments : list, str or None
            Light-curve instruments (or groups); None: all. (Not for RVs: their sparse
            sampling makes the curve uninformative.)
        binmax : int
            Bin sizes go up to ``n / binmax`` points.
        method : {'pipe', 'std', 'rms', 'astropy'}
            Scatter of the binned residuals.
        timeunit : {'d', 'hr', 'min'} or None
            Unit of the secondary (time) axis; None: chosen from the time span.

        Returns
        -------
        figs_all, axs_all, binsize_all, noise_all, white_noise_all : lists, per instrument.
        """
        if instruments is not None:
            rv = [i for i in ([instruments] if isinstance(instruments, str) else instruments)
                  if i in self.rv_names]
            if rv:
                raise ValueError(f'{rv}: the noise-versus-bin-size plot is for light curves.')
        instruments = self._instruments(instruments)
        figs_all, axs_all, binsize_all, noise_all, white_noise_all = [], [], [], [], []
        for ins in instruments:
            o = self.idx_time_sort[ins]
            residuals = self.flux[ins][o] - self.models_all_ins[ins][1][o]
            fig, ax, binsize, noise, white = fake_allan_deviation(times=self.times[ins][o], residuals=residuals,
                                                                  binmax=binmax, method=method,
                                                                  timeunit=timeunit, plot=True)
            figs_all.append(fig)
            axs_all.append(ax)
            binsize_all.append(binsize)
            noise_all.append(noise)
            white_noise_all.append(white)
        return figs_all, axs_all, binsize_all, noise_all, white_noise_all

    @styled
    def plot_corner(self, planet_only=False, param_list=None, save=True, derived=False):
        """Corner plot of the posteriors (needs ``corner``).

        Parameters
        ----------
        planet_only : bool
            Planet parameters only (with ``q1``/``q2`` and ``rho``).
        param_list : list of str or None
            Only these parameters (fitted or, with ``derived``, derived names).
        save : bool
            Save as ``<out_folder>/corner_plot.png``.
        derived : bool
            Also plot the derived quantities of the summary
            (:meth:`osiris.fit.derived_samples`, in its units), after the fitted
            parameters. Those of physical phase curves and maps come from ``N`` draws (the
            draws of the other plots); with them, every parameter is plotted for those
            draws. Eclipse depths ``fp_..._ppm`` are left out (the ``fp`` panels are in
            ppm already), and so are ``ecc_`` and ``omega_`` when the plot derives them
            from ``secosomega``/``sesinomega``.

        Returns
        -------
        fig : the corner figure.
        """
        post_samps = dict(self.ev.posteriors)
        der = {}
        if derived:
            der = self.fit.derived_samples(nsamples=self.nsamps)
            idx = next((v for k, v in der.items() if k.startswith('index__')), None)
            der = {k: v for k, v in der.items() if not k.startswith('index__')
                   and not (k.endswith('_ppm') and k[:-4] in post_samps)}
            if idx is not None:          # the draws of the phase curves and maps
                n = len(idx)
                post_samps = {k: v[idx] if np.ndim(v) == 1 else v for k, v in post_samps.items()}
                der = {k: v if v.size == n else v[idx] for k, v in der.items()}
        posteriors, labels, titles = [], [], []
        shown = set()
        for i in post_samps.keys():
            if param_list is not None and i not in param_list:
                continue
            if i in ('loglike', 'unnamed') or np.ndim(post_samps[i]) != 1:
                continue
            par = i.split('_')
            planetary = any(re.fullmatch(r'p\d+', q) for q in par) or par[0] in ('q1', 'q2', 'rho')
            if not planetary:
                if not planet_only:
                    posteriors.append(post_samps[i])
                    labels.append('_'.join(par[0:3]) + '_et al.' if len(par) > 3 else i)
                    titles.append(par[0])
                continue
            if i[0:3] == 'P_p':
                sd = np.nanstd(post_samps[i])
                expo = np.ceil(np.log10(sd)) if sd > 0 else 0.
                pmed = np.nanmedian(post_samps[i])
                posteriors.append((post_samps[i] - pmed) / (10 ** expo))
                labels.append(i + ' [(P $-$ ' + str(np.around(pmed, 5)) + ') / $10^{' + str(int(expo)) + '}$ d]')
                titles.append(par[0])
            elif i[0:2] == 't0':
                t02 = np.floor(np.nanmedian(post_samps[i]))
                posteriors.append(post_samps[i] - t02)
                labels.append(i + ' [t0 $-$ ' + str(int(t02)) + ' d]')
                titles.append(par[0])
            elif i[0:3] == 'p_p' or i[0:4] == 'p1_p' or i[0:4] == 'p2_p':
                posteriors.append(post_samps[i])
                titles.append(par[0])
                labels.append('_'.join(par[0:3]) + '_et al.' if len(par) > 3 else i)
            elif i[0:2] in ('q1', 'q2'):
                posteriors.append(post_samps[i])
                titles.append(par[0])
                labels.append('_'.join(par[0:2]) + '_et al.' if len(par) > 2 else i)
            elif par[0] in ('fp', 'C1', 'C2', 'D1', 'D2'):
                posteriors.append(post_samps[i] * 1e6)
                titles.append(par[0])
                labels.append('_'.join(par[0:3]) + '_et al. [ppm]' if len(par) > 3 else i + ' [ppm]')
            elif i[0:10] == 'secosomega' and 'sesinomega_' + par[-1] in post_samps:
                pl = par[-1]
                s, c = post_samps['sesinomega_' + pl], post_samps['secosomega_' + pl]
                posteriors += [post_samps[i], s ** 2 + c ** 2, np.degrees(np.arctan2(s, c))]
                labels += [i, 'e_' + pl, r'$\omega$_' + pl + ' [deg]']
                titles += [par[0], 'e', r'$\omega$']
                shown |= {'ecc_' + pl, 'omega_' + pl}
            else:
                posteriors.append(post_samps[i])
                labels.append('_'.join(par[0:3]) + '_et al.' if len(par) > 3 else i)
                titles.append(par[0])
        for i, v in der.items():
            if i in shown or (param_list is not None and i not in param_list):
                continue
            par = i.split('_')
            if planet_only and not any(re.fullmatch(r'p\d+', q) for q in par):
                continue
            if par[0] in ('P', 't0', 'T') and len(par) > 1 and par[1][:1] == 'p':   # TTV times
                ref = np.nanmedian(v) if par[0] == 'P' else np.floor(np.nanmedian(v))
                posteriors.append(v - ref)
                labels.append(f'{i} [{par[0]} $-$ {np.around(ref, 5):g} d]')
            else:
                unit = par[-1] if par[-1] in ('ppm', 'deg') else None
                posteriors.append(v)
                labels.append('_'.join(par[:-1]) + f' [{unit}]' if unit else i)
            titles.append(par[0])
        if not posteriors:
            raise ValueError('No parameters to plot.')
        plt.rcParams.update({'font.size': 10., 'axes.labelsize': 'medium', 'xtick.labelsize': 'medium',
                             'ytick.labelsize': 'medium', 'axes.titlesize': 'large'})
        fig = corner_plot(samples=posteriors, labels=labels, titles=titles)
        if save:
            self._save(fig, 'corner_plot.png')
        return fig

    # ------------------------------------------------------------------
    # GPs (light curves and radial velocities)
    # ------------------------------------------------------------------
    def _gp_instruments(self, instruments):
        have = list(self._gp) + list(self._rv_gp)
        if instruments is None:
            out = list(self._gp) or list(self._rv_gp)
        else:
            out = self._instruments(instruments, self.names + self.rv_names)
            for ins in out:
                if ins not in have:
                    raise ValueError('GP fitting is not found for instrument ' + ins)
        if not out:
            raise ValueError('This fit has no GP.')
        if any(i in self._gp for i in out) and any(i in self._rv_gp for i in out):
            raise ValueError('Plot the GPs of light curves and of radial velocities separately.')
        return out

    def _gp_data(self, ins):
        """Data the GP is fitted to (data minus the deterministic model at the posterior
        medians, with the planet model's median) and their errors (with ``sigma_w``)."""
        if ins in self.gp_data:
            return self.gp_data[ins], self.detrended_errs[ins]
        if ins in self._rv_gp:
            c = self.ev.rv(ins, nsamples=self.nsamps, components=True)
            cfg = self.model.rv_inst_config[ins]
            sw = float(np.nanmedian(self._value(cfg['sigma_w'], 0.)))
            self.gp_data[ins] = self.rv_data[ins] - c['deterministic']
            self.detrended_errs[ins] = np.sqrt(self.rv_errs[ins] ** 2 + sw ** 2)
            return self.gp_data[ins], self.detrended_errs[ins]
        self.detrend_data(phmin=0.8, instruments=[ins])
        self.detrend_model(instruments=[ins], phmin=0.8, highres=False)
        linear_model = self.models_all_ins[ins][-1]['lm'] if ins in self._lm else 0.
        ramp, f, mult = self._nlm(ins)
        det = (self.F1[ins] * self.planet_only_models[ins][1] + self.F2[ins] + linear_model)
        if ramp is not None:
            det = det * ramp
        if f is not None:
            det = det * f if mult else det + f
        self.gp_data[ins] = self.flux[ins] - det
        return self.gp_data[ins], self.detrended_errs[ins]

    @styled
    def plot_gp(self, instruments=None, highres=False, one_plot=False, figsize=(9, 5.4), pycheops_binning=False,
                xlabel='GP regressor', robust_errors=False, plot_errorbars=False, parameter_vector=None,
                nos_bin=20, with_offset=True, gp_variance=True):
        """GP component against its regressor: the data the GP is fitted to (data minus the
        deterministic model), binned, and the GP with its 68% band.

        A GP with a long timescale and the offset (``mflux`` of a light curve, ``mu`` of
        RVs) both move the level of the model, so the GP's own level is uncertain even when
        their sum is not. By default (``with_offset``) the GP of every draw is shifted by
        that draw's offset level minus its median (for light curves the level
        ``1 / (1 + D mflux)``): the band then shows how well the data fix the GP's shape and
        the level together, not the trade-off between the two. The GP's own predictive
        variance (``gp_variance``) is added to that spread, so the band is the uncertainty
        of the GP signal (spread of the draws' GP means plus the variance of the GP given
        the data, law of total variance).

        Parameters
        ----------
        instruments : list, str or None
            Instruments with a GP, light curves or radial velocities (not both in one
            call); None: every light curve with a GP (else every RV instrument with one).
        highres : bool
            The GP at 10000 values of the regressor (:meth:`compute_gp_model`).
        one_plot : bool
            One figure for all instruments (assumes the same GP for all of them).
        figsize : tuple
        pycheops_binning : bool
            Bins of equal width instead of bins of consecutive points.
        xlabel : str
        robust_errors : bool
            The band from :meth:`compute_gp_model` (GP at the posterior medians) instead
            of the spread of the GP predictions of the draws.
        plot_errorbars : bool
            Error bars on the points (always for RVs).
        parameter_vector : dict or None
            ``{prior name: value}`` replacing posterior medians in :meth:`compute_gp_model`.
        nos_bin : int
            Points per bin (or number of bins with ``pycheops_binning``). RVs are not
            binned.
        with_offset : bool
            Shift each draw's GP by its offset's departure from the median (see above).
            False: the GP of the draws alone, its band widened by the GP-offset trade-off.
            (``robust_errors`` and ``highres`` use the GP at the posterior medians, with
            no such trade-off.)
        gp_variance : bool
            Add the GP's predictive variance at the posterior medians
            (:meth:`compute_gp_model`) to the spread of the draws. False: the spread of
            the draws' GP means alone (narrower: the uncertainty of the mean function).

        Returns
        -------
        ``fig, axs`` with ``one_plot``, else lists ``fig_all, axs_all``.
        """
        instruments = self._gp_instruments(instruments)
        rv = instruments[0] in self._rv_gp
        plot_errorbars = plot_errorbars or rv
        scale, ylabel = (1., 'GP component [RV units]') if rv else (1e6, 'Relative flux [ppm]')
        xs, med, up, lo = {}, {}, {}, {}
        for ins in instruments:
            self._gp_data(ins)
            if not highres:
                xs[ins] = np.copy(self._gpx(ins))
                s = self.rv_models[ins]['gp'] if rv else self.lc_models[ins]['gp_samples']
                if with_offset:
                    lev = self.ev.offset_levels(ins, self.ev.draws(self.nsamps))
                    s = s + (lev - np.nanmedian(lev))[:, None]
                lo[ins], med[ins], up[ins] = np.nanpercentile(s, [15.865, 50., 84.135], axis=0)
                if gp_variance and not robust_errors:
                    q = self.compute_gp_model(instrument=ins, highres=False, parameter_vector=parameter_vector)
                    var = (q[1] - q[0]) ** 2
                    up[ins] = med[ins] + np.sqrt((up[ins] - med[ins]) ** 2 + var)
                    lo[ins] = med[ins] - np.sqrt((med[ins] - lo[ins]) ** 2 + var)
                if robust_errors:
                    q = self.compute_gp_model(instrument=ins, highres=False, parameter_vector=parameter_vector)
                    up[ins], lo[ins] = q[1], q[2]
            else:
                xs[ins] = np.linspace(np.min(self._gpx(ins)), np.max(self._gpx(ins)), 10000)
                q = self.compute_gp_model(instrument=ins, highres=True, pred_time=xs[ins],
                                          parameter_vector=parameter_vector)
                med[ins], up[ins], lo[ins] = q[0], q[1], q[2]

        def binned(x, y, e, nbin_pts, width):
            if rv:                       # sparse RVs: no binned points
                return np.array([]), np.array([]), np.array([])
            if not pycheops_binning:
                return _bin_data(x=x, y=y, yerr=e, n_bin=nbin_pts)
            if len(x) < 2:
                return np.array([]), np.array([]), np.array([])
            o = np.argsort(x)
            bt, bf, be, _ = lcbin(time=x[o], flux=y[o], binwidth=width)
            return bt, bf, be

        def offset(x):
            # times (BJD): plotted relative to the floor of the first one, as the other plots
            x0 = float(np.min(x))
            return float(np.floor(x0)) if x0 > 1e4 else 0.

        def finish(axs, x, bf, off=0.):
            axs.set_xlabel(f'{xlabel} - {off:.0f}' if off else xlabel)
            axs.set_ylabel(ylabel)
            axs.set_xlim([np.min(x) - off, np.max(x) - off])
            if not rv and np.size(bf) > 1 and np.isfinite(pipe_mad(bf)) and pipe_mad(bf) > 0:
                axs.set_ylim([np.nanmedian(bf) - 10 * pipe_mad(bf), np.nanmedian(bf) + 10 * pipe_mad(bf)])

        if not one_plot:
            fig_all, axs_all = [], []
            for ins in instruments:
                fig, axs = plt.subplots(figsize=figsize)
                x, (y, e) = self._gpx(ins), self._gp_data(ins)
                off = offset(x)
                axs.errorbar(x - off, y * scale, yerr=e * scale if plot_errorbars else None, fmt='.', elinewidth=1. if rv else 0.3,
                             markersize=1.5 if not rv else 4, alpha=0.3 if plot_errorbars and not rv else 0.8, color=_DATA,
                             zorder=1)
                o = np.argsort(x)
                bt, bf, be = binned(x[o], y[o] * scale, e[o] * scale, int(len(y) / nos_bin), np.ptp(x) / nos_bin)
                axs.errorbar(bt - off, bf, yerr=be, **_BINNED)
                axs.plot(xs[ins] - off, med[ins] * scale, color=_MODEL, lw=1.5, zorder=50)
                axs.fill_between(xs[ins] - off, y1=lo[ins] * scale, y2=up[ins] * scale, color=_BAND, alpha=0.5,
                                 zorder=25)
                finish(axs, x, bf, off)
                fig_all.append(fig)
                axs_all.append(axs)
            return fig_all, axs_all

        fig, axs = plt.subplots(figsize=figsize)
        x = np.concatenate([self._gpx(i) for i in instruments])
        y = np.concatenate([self._gp_data(i)[0] for i in instruments]) * scale
        e = np.concatenate([self._gp_data(i)[1] for i in instruments]) * scale
        off = offset(x)
        axs.errorbar(x - off, y, yerr=e if plot_errorbars else None, fmt='.', elinewidth=1. if rv else 0.3,
                     markersize=1.5 if not rv else 4, alpha=0.3 if plot_errorbars and not rv else 0.8, color=_DATA, zorder=1)
        o = np.argsort(x)
        x, y, e = x[o], y[o], e[o]
        bt, bf, be = binned(x, y, e, int(len(x) / nos_bin / len(instruments)), np.ptp(x) / nos_bin / len(instruments))
        axs.errorbar(bt - off, bf, yerr=be, **_BINNED)
        if highres:
            pred = np.linspace(np.min(x), np.max(x), 10000)
            q = self.compute_gp_model(instrument=None, highres=True, times=x, pred_time=pred, resids=y / scale,
                                      errors=e / scale, parameter_vector=parameter_vector)
            axs.plot(pred - off, q[0] * scale, color=_MODEL, lw=1.5, zorder=50)
            axs.fill_between(pred - off, y1=q[2] * scale, y2=q[1] * scale, color=_BAND, alpha=0.5, zorder=25)
        else:
            xr = np.concatenate([xs[i] for i in instruments])
            mr, lr, ur = (np.concatenate([d[i] for i in instruments]) * scale for d in (med, lo, up))
            o = np.argsort(xr)
            axs.plot(xr[o] - off, mr[o], color=_MODEL, lw=1.5, zorder=50)
            axs.fill_between(xr[o] - off, y1=lr[o], y2=ur[o], color=_BAND, alpha=0.5, zorder=25)
        finish(axs, x, bf, off)
        return fig, axs

    def compute_gp_model(self, instrument=None, highres=None, times=None, pred_time=None, resids=None,
                         errors=None, parameter_vector=None):
        """GP mean and 68% band (``(3, n)``: mean, mean + std, mean - std) at the posterior
        medians, conditioned on the data the GP is fitted to (with errors that include
        ``sigma_w``; the GP has no jitter of its own), for a light-curve or RV instrument.

        Parameters
        ----------
        instrument : str or None
            Instrument whose GP (kernel and medians) is used; None with ``times``: the
            first instrument with a GP.
        highres : bool or None
            Without ``times``: predict at 10000 values over the regressor's range (True)
            or at the data (False).
        times, resids, errors : arrays, optional
            Regressor values, data and errors to condition on (default: the instrument's).
        pred_time : array, optional
            Regressor values to predict at.
        parameter_vector : dict or None
            ``{prior name: value}`` replacing posterior medians.
        """
        if parameter_vector is not None and not isinstance(parameter_vector, dict):
            raise TypeError('parameter_vector: give GP parameters as {prior name: value}.')
        if times is None:
            times = self._gpx(instrument)
            resids, errors = self._gp_data(instrument)
            if pred_time is None:
                pred_time = np.linspace(np.min(times), np.max(times), 10000) if highres else np.copy(times)
        elif instrument is None:
            instrument = (list(self._gp) + list(self._rv_gp))[0]
        gp_mean, gp_std = self.ev.gp_predict(instrument, times, resids, errors, pred_time, params=parameter_vector)
        return np.stack([gp_mean, gp_mean + gp_std, gp_mean - gp_std])

    # ------------------------------------------------------------------
    # Radial velocities
    # ------------------------------------------------------------------
    def _rv_planets(self, planets=None):
        allp = [f'p{i}' for i in self.model.rv_planets]
        if not self.rv_names or not allp:
            raise ValueError('This fit has no radial velocities.')
        if planets is None:
            return allp
        planets = [planets] if isinstance(planets, str) else list(planets)
        bad = [p for p in planets if p not in allp]
        if bad:
            raise ValueError(f'No RV planet(s) {bad}; the RV planets are {allp}.')
        return planets

    def _orbit_draws(self, planets, nrandom):
        """Keplerian parameters ``[P, t0, e, w (rad), K]`` of random posterior draws."""
        fit = self.fit
        post = self.ev.posteriors
        nall = max(np.size(v) for k, v in post.items() if k != 'unnamed' and np.ndim(v) == 1)
        idx = np.random.default_rng(0).choice(nall, size=min(int(nrandom), nall), replace=False)

        def get(name, default=0.):
            v = fit.values(name)
            v = np.full(1, default) if v is None else np.asarray(v, float)
            return v[idx] if v.size == nall else np.full(idx.size, v[0])

        par = {}
        for pl in planets:
            e, w = fit._eccentricity(pl)
            e, w = (np.full(idx.size, d) if x is None else (x[idx] if np.size(x) == nall
                    else np.full(idx.size, np.ravel(x)[0])) for x, d in ((e, 0.), (w, 90.)))
            par[pl] = [get(f'P_{pl}'), get(f't0_{pl}'), e, np.radians(w), get(f'K_{pl}')]
        return par, get

    def _rv_median_parts(self, n):
        """Median offset, linear model and GP of an RV instrument at its data."""
        cfg = self.model.rv_inst_config[n]
        c = self.ev.rv(n, nsamples=self.nsamps, components=True)
        mu = float(np.nanmedian(self._value(cfg['mu'], 0.)))
        sw = float(np.nanmedian(self._value(cfg['sigma_w'], 0.)))
        return mu, c, np.hypot(self.rv_errs[n], sw)

    @styled
    def plot_rv(self, nrandom=300, save=False):
        """Radial velocities: time series, and phase-folded orbit of every planet.

        Offsets, linear models, non-linear functions and GPs are subtracted from the data, so the time series
        shows the Keplerians and the trend; the folded panels also have the trend and
        the other planets subtracted (all at the posterior medians). Errors include the
        jitter. Lines are the median model, bands its 68% interval. Phase 0 is the
        transit (conjunction).

        Parameters
        ----------
        nrandom : int
            Posterior samples for the models.
        save : bool
            Save the figure as ``<out_folder>/rv.png``.

        Returns
        -------
        fig, axes : the figure and its axes (first row data and models, second row
            residuals; first column the time series).
        """
        planets = self._rv_planets()
        par, get = self._orbit_draws(planets, nrandom)

        def orbit(pl, t):
            P, t0, e, w, K = par[pl]
            return self.ev.keplerian(t, P, t0, e, w, K)

        ta = self.ev.rv_ta

        def trend(t):
            d = t[None, :] - ta
            return get('rv_intercept')[:, None] + get('rv_slope')[:, None] * d + get('rv_quad')[:, None] * d ** 2

        fig, axes = plt.subplots(2, 1 + len(planets), figsize=(WIDTH, 4.6), sharex='col', sharey='row',
                                 gridspec_kw=dict(height_ratios=[2, 1], hspace=0.08, wspace=0.1), squeeze=False)
        allt = np.concatenate([self.rv_times[n] for n in self.rv_names])
        tref = np.floor(allt.min())
        pad = 0.02 * max(np.ptp(allt), 1.)
        per = min(np.median(par[pl][0]) for pl in planets)
        ngrid = int(np.clip(30 * (np.ptp(allt) + 2 * pad) / per, 500, 6000))
        tg = np.linspace(allt.min() - pad, allt.max() + pad, ngrid)
        mod = np.median(trend(tg) + sum(orbit(pl, tg) for pl in planets), axis=0)
        axes[0, 0].plot(tg - tref, mod, color=MUTED, lw=float(np.clip(1500. / ngrid, 0.5, 1.5)), alpha=0.8, zorder=1)
        ph = np.linspace(-0.5, 0.5, 301)
        for j, pl in enumerate(planets, start=1):
            Pi, ti, e, w, K = par[pl]
            m = self.ev.keplerian(ti[:, None] + ph[None, :] * Pi[:, None], Pi, ti, e, w, K)
            lo, md, hi = np.percentile(m, [15.865, 50., 84.135], axis=0)
            axes[0, j].fill_between(ph, lo, hi, color=MUTED, alpha=0.35, lw=0, zorder=1)
            axes[0, j].plot(ph, md, color=INK2, lw=1.5, zorder=2)
            axes[1, j].set_xlabel('Orbital phase')
            axes[1, j].set_xticks([-0.4, -0.2, 0., 0.2, 0.4])
            axes[0, j].set_xlim(-0.53, 0.53)
            axes[0, j].text(0.97, 0.96, f'Planet {pl[1:]}', transform=axes[0, j].transAxes, ha='right', va='top')
        for i, n in enumerate(self.rv_names):
            o = self.idx_time_sort[n]
            mu, c, err = self._rv_median_parts(n)
            t, y = self.rv_times[n][o], self.rv_data[n][o]
            resid = (y - c['model'][o])
            clean = y - c['gp'][o]
            if self.model.rv_inst_config[n]['multiplicative']:
                clean = clean / c['function'][o]
            elif self.model.rv_inst_config[n]['non_linear'] is not None:
                clean = clean - c['function'][o]
            clean = clean - mu - c['linear'][o]
            err = err[o]
            kw = dict(fmt='osD^vPX*'[i % 8], color=PALETTE[i % len(PALETTE)], ms=5, elinewidth=1,
                      mec='white', mew=0.6, zorder=5)
            axes[0, 0].errorbar(t - tref, clean, err, label=n, **kw)
            axes[1, 0].errorbar(t - tref, resid, err, **kw)
            for j, pl in enumerate(planets, start=1):
                P, t0 = np.median(par[pl][0]), np.median(par[pl][1])
                x = (t - t0 + 0.5 * P) % P / P - 0.5
                axes[0, j].errorbar(x, resid + np.median(orbit(pl, t), axis=0), err, **kw)
                axes[1, j].errorbar(x, resid, err, **kw)
        for ax in axes[1]:
            ax.axhline(0., color=MUTED, ls='--', lw=1, zorder=1)
        axes[0, 0].set_ylabel('Radial velocity - offset')
        axes[1, 0].set_ylabel('Residual')
        axes[1, 0].set_xlabel(f'Time [BJD - {tref:.0f}]')
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(0.5, 0.89),
                   ncols=min(len(self.rv_names), 5))
        if save:
            self._save(fig, 'rv.png')
        return fig, axes

    @styled
    def full_model_rv(self, instruments=None, save=False, nrandom=50, quantile_models=True, highres=None):
        """Radial velocities (offset removed) with the full model (Keplerians, trend, linear
        model and GP; median, and the 68% band or ``nrandom`` random draws) and residuals,
        one figure per RV instrument. Errors include the jitter.

        Parameters
        ----------
        instruments : list, str or None
            RV instruments (or groups); None: all.
        save : bool
            Save each figure as ``<out_folder>/full_model_rv_<instrument>.png``.
        nrandom : int
            Random posterior models when ``quantile_models`` is False.
        quantile_models : bool
            68% band (True) or ``nrandom`` random models.
        highres : bool or None
            The model on a fine time grid (True) or at the data (False). The grid needs
            an instrument without a linear model whose GP and non-linear function (if
            any) have the time as their regressor; None: the grid where possible.

        Returns
        -------
        all_fig, all_axs1, all_axs2 : lists of figures, data axes and residual axes.
        """
        self._rv_planets()
        instruments = self._instruments(instruments, self.rv_names)
        rng = np.random.default_rng(0)
        all_fig, all_axs1, all_axs2 = [], [], []
        for ins in instruments:
            cfg, d = self.model.rv_inst_config[ins], self.model.rv_data[ins]
            gp_time = cfg['gp'] is None or (np.ndim(d['G']) == 1 and np.array_equal(np.asarray(d['G']),
                                                                                     np.asarray(d['t'])))
            nl_time = cfg['non_linear'] is None or self.fit.dataset.non_linear[ins]['regressor'] is None
            can = not cfg['theta'] and gp_time and nl_time
            if highres and not can:
                raise ValueError(f'{ins}: the model on a time grid needs the regressors at those times '
                                 '(a linear model, or a GP on another regressor); use highres=False.')
            grid = can if highres is None else bool(highres)
            o = self.idx_time_sort[ins]
            mu, c, err = self._rv_median_parts(ins)
            t, y, err = self.rv_times[ins][o], self.rv_data[ins][o], err[o]
            if grid:
                pad = 0.02 * max(np.ptp(t), 1.)
                per = min(float(np.median(self._value(f'P_p{i}', 1.))) for i in self.model.rv_planets)
                ng = int(np.clip(30 * (np.ptp(t) + 2 * pad) / per, 500, 6000))
                tm = np.linspace(t.min() - pad, t.max() + pad, ng)
                samples, _ = self.fit.rv.evaluate(ins, nsamples=self.nsamps, return_samples=True, t=tm,
                                                  GPregressors=tm if cfg['gp'] is not None else None)
            else:
                tm, samples = t, self.rv_models[ins]['model'][:, o]
            lo, med, up = np.nanpercentile(samples, [15.865, 50., 84.135], axis=0)
            tref = np.floor(t.min())
            fig = plt.figure(figsize=(9, 5.4))
            gs = gd.GridSpec(2, 1, height_ratios=[2, 1])
            ax1 = plt.subplot(gs[0])
            ax1.errorbar(t - tref, y - mu, yerr=err, fmt='o', ms=4, elinewidth=1, color=PALETTE[0], mec='white',
                         mew=0.5, zorder=60)
            if grid:
                ax1.plot(tm - tref, med - mu, c=_MODEL, lw=1.5, zorder=50)
                if quantile_models:
                    ax1.fill_between(tm - tref, lo - mu, up - mu, color=_BAND, alpha=0.4, lw=0, zorder=25)
                else:
                    for k in rng.choice(samples.shape[0], size=nrandom):
                        ax1.plot(tm - tref, samples[k] - mu, color=_BAND, alpha=0.3, lw=0.8, zorder=25)
            else:                        # the model at the data only: no lines between the points
                if quantile_models:
                    ax1.errorbar(t - tref, med - mu, yerr=[med - lo, up - med], fmt='_', ms=12, mew=2,
                                 elinewidth=3, color=_BAND, zorder=70)
                else:
                    for k in rng.choice(samples.shape[0], size=nrandom):
                        ax1.plot(t - tref, samples[k] - mu, '_', ms=10, color=_BAND, alpha=0.3, zorder=25)
                ax1.plot(t - tref, med - mu, '_', ms=12, mew=2, c=_MODEL, zorder=80)
            ax1.set_ylabel('Radial velocity - offset')
            ax1.set_title('Full fitted model for instrument ' + str(ins))
            ax1.tick_params(labelbottom=False)
            ax2 = plt.subplot(gs[1], sharex=ax1)
            ax2.errorbar(t - tref, y - c['model'][o], yerr=err, fmt='o', ms=4, elinewidth=1, color=PALETTE[0],
                         mec='white', mew=0.5)
            ax2.axhline(0., c='black', ls='--', zorder=100)
            ax2.set_ylabel('Residuals')
            ax2.set_xlabel(f'Time [BJD - {tref:.0f}]')
            pad = 0. if grid else 0.02 * max(np.ptp(t), 1.)
            ax1.set_xlim(tm.min() - tref - pad, tm.max() - tref + pad)
            all_fig.append(fig)
            all_axs1.append(ax1)
            all_axs2.append(ax2)
            if save:
                self._save(fig, 'full_model_rv_' + ins + '.png')
        return all_fig, all_axs1, all_axs2

    @styled
    def phase_folded_rv(self, planets=None, instruments=None, nrandom=50, quantile_models=True, nbin=10,
                        save=False):
        """Radial velocities folded on the orbit of each planet, with the offsets, trend,
        linear models, GPs and the other planets subtracted (posterior medians), the
        planet's Keplerian (median, and the 68% band or ``nrandom`` random draws), binned
        points and residuals; one figure per planet. Phase 0 is the transit (conjunction);
        errors include the jitter.

        Parameters
        ----------
        planets : list, str or None
            Planets (``'p1'``, ...); None: every planet with an RV semi-amplitude.
        instruments : list, str or None
            RV instruments (or groups); None: all.
        nrandom : int
            Posterior draws for the Keplerian band, or random Keplerians plotted when
            ``quantile_models`` is False.
        quantile_models : bool
        nbin : int
            Number of equal phase bins of the weighted means (0: none).
        save : bool
            Save each figure as ``<out_folder>/phase_folded_rv_<planet>.png``.

        Returns
        -------
        figs, axs1, axs2 : lists (one per planet) of figures, data axes and residual axes.
        """
        planets = self._rv_planets(planets)
        instruments = self._instruments(instruments, self.rv_names)
        par, _ = self._orbit_draws(planets, max(int(nrandom), 100))
        comps = {n: self.fit.rv.evaluate(n, nsamples=self.nsamps, return_components=True) for n in instruments}
        errs = {n: self._rv_median_parts(n)[2] for n in instruments}
        ph = np.linspace(-0.5, 0.5, 301)
        figs, axs1, axs2 = [], [], []
        for pl in planets:
            Pi, ti, e, w, K = par[pl]
            P, t0 = np.median(Pi), np.median(ti)
            m = self.ev.keplerian(ti[:, None] + ph[None, :] * Pi[:, None], Pi, ti, e, w, K)
            fig = plt.figure(figsize=(9, 5.4))
            gs = gd.GridSpec(2, 1, height_ratios=[2, 1], hspace=0.08)
            ax1 = plt.subplot(gs[0])
            ax2 = plt.subplot(gs[1], sharex=ax1)
            if quantile_models:
                lo, md, hi = np.percentile(m, [15.865, 50., 84.135], axis=0)
                ax1.fill_between(ph, lo, hi, color=_BAND, alpha=0.35, lw=0, zorder=1)
            else:
                md = np.median(m, axis=0)
                for k in range(min(int(nrandom), len(m))):
                    ax1.plot(ph, m[k], color=_BAND, alpha=0.3, lw=0.8, zorder=1)
            ax1.plot(ph, md, color=_MODEL, lw=1.8, zorder=2)
            allx, ally, alle = [], [], []
            for i, n in enumerate(instruments):
                full, cp = comps[n]
                y = self.rv_data[n]
                kep = cp[pl]
                folded = y - (full - kep)
                x = (self.rv_times[n] - t0 + 0.5 * P) % P / P - 0.5
                kw = dict(fmt='osD^vPX*'[i % 8], color=PALETTE[i % len(PALETTE)], ms=5, elinewidth=1,
                          mec='white', mew=0.6, zorder=5, alpha=0.8)
                ax1.errorbar(x, folded, errs[n], label=n, **kw)
                ax2.errorbar(x, y - full, errs[n], **kw)
                allx.append(x)
                ally.append(folded)
                alle.append(errs[n])
            if nbin:
                bx, by, be = _phase_bins(np.concatenate(allx), np.concatenate(ally), np.concatenate(alle), nbin)
                ax1.errorbar(bx, by, be, **dict(_BINNED, zorder=10))
            ax2.axhline(0., color='black', ls='--', lw=1, zorder=1)
            ax1.set_xlim(-0.52, 0.52)
            ax1.tick_params(labelbottom=False)
            ax1.set_ylabel('Radial velocity')
            ax1.set_title(f'Planet {pl[1:]}: everything else subtracted')
            ax1.legend(loc='upper right')
            ax2.set_ylabel('Residuals')
            ax2.set_xlabel('Orbital phase')
            figs.append(fig)
            axs1.append(ax1)
            axs2.append(ax2)
            if save:
                self._save(fig, f'phase_folded_rv_{pl}.png')
        return figs, axs1, axs2

    # ------------------------------------------------------------------
    # Planet maps (osiris.mapplots)
    # ------------------------------------------------------------------
    def map_posterior(self, planet='p1', instrument=None):
        """The map posterior of ``planet`` (:meth:`osiris.fit.planet_map`, ``N`` draws on a
        2-degree grid), computed once for all map plots. A planet without an eclipse map
        but with a kelp thermal phase curve has its temperature map
        (:meth:`osiris.fit.temperature_map` in dataset ``instrument``)."""
        if not hasattr(self, '_maps'):
            self._maps = {}
        key = (planet, instrument)
        if key not in self._maps:
            if planet in (self.fit.planet_maps or {}):
                self._maps[key] = self.fit.planet_map(planet, nsamples=self.nsamps)
            elif self.fit.thermal_map_datasets(planet):
                self._maps[key] = self.fit.temperature_map(planet, instrument, nsamples=self.nsamps)
            else:
                raise ValueError(f'This fit has no planet map of {planet} (an eclipse map or a kelp '
                                 'thermal phase curve).')
        return self._maps[key]

    def _eclipse_map(self, planet, what):
        mp = self.map_posterior(planet)
        if getattr(mp, 'temperature', False):
            raise ValueError(f'{what} needs an eclipse map; {planet} has a kelp temperature map '
                             '(plot_map, plot_map_summary).')
        return mp

    def _fig_of(self, out):
        return out if hasattr(out, 'savefig') else np.ravel(out)[0].figure

    @styled
    def plot_map(self, planet='p1', what='median', save=False, instrument=None, **kw):
        """One map of the posterior (:func:`osiris.mapplots.plot_map`): ``what`` =
        ``'median'``, ``'sd'``, ``'snr'``, ``'temperature'`` or ``'temperature_sd'`` (with
        ``wave``, ``response``, ``teff_star`` or ``stellar_flux``); ``kw``: its other
        options (``projection``, ``hotspot``, ``contours``, ``cmap``, ...). For a kelp
        temperature map, ``instrument`` names its dataset when several have one. Saved as
        ``map_<what>_<planet>.png``. Returns the axes."""
        from . import mapplots
        ax = mapplots.plot_map(self.fit, planet, what=what, mp=self.map_posterior(planet, instrument), **kw)
        if save:
            self._save(ax.figure, f'map_{what}_{planet}.png')
        return ax

    @styled
    def plot_map_summary(self, planet='p1', save=False, instrument=None, **tb):
        """Median map, its standard deviation and median/sd, and the brightness
        temperature when ``tb`` (``wave``, ``teff_star`` or ``stellar_flux``, ...) is given
        (:func:`osiris.mapplots.plot_map_summary`). For a kelp thermal phase curve: the
        median temperature map, its standard deviation and median/sd (``instrument``: its
        dataset, when several have one). Saved as ``map_summary_<planet>.png``."""
        from . import mapplots
        fig = mapplots.plot_map_summary(self.fit, planet, mp=self.map_posterior(planet, instrument), **tb)
        if save:
            self._save(fig, f'map_summary_{planet}.png')
        return fig

    @styled
    def plot_disk(self, planet='p1', phases=(0.25, 0.4, 0.5, 0.6, 0.75), save=False, cmap='inferno'):
        """The median map as the observer sees it at several orbital phases
        (:func:`osiris.mapplots.plot_disk`). Saved as ``map_disk_<planet>.png``."""
        from . import mapplots
        fig = mapplots.plot_disk(self.fit, planet, phases=phases, mp=self._eclipse_map(planet, 'plot_disk'), cmap=cmap)
        if save:
            self._save(fig, f'map_disk_{planet}.png')
        return fig

    @styled
    def plot_hotspot(self, planet='p1', save=False, ax=None, color='C0', label=None):
        """Posterior of the hot-spot position (:func:`osiris.mapplots.plot_hotspot`). Saved
        as ``map_hotspot_<planet>.png``. Returns the axes."""
        from . import mapplots
        ax = mapplots.plot_hotspot(self.fit, planet, mp=self._eclipse_map(planet, 'plot_hotspot'), ax=ax, color=color,
                                   label=label)
        if save:
            self._save(ax.figure, f'map_hotspot_{planet}.png')
        return ax

    @styled
    def plot_lon_profile(self, planet='p1', save=False, ax=None, color='C0', label=None):
        """Latitude-averaged map against longitude (:func:`osiris.mapplots.plot_lon_profile`).
        Saved as ``map_lon_profile_<planet>.png``. Returns the axes."""
        from . import mapplots
        ax = mapplots.plot_lon_profile(self.fit, planet, mp=self._eclipse_map(planet, 'plot_lon_profile'), ax=ax, color=color,
                                       label=label)
        if save:
            self._save(ax.figure, f'map_lon_profile_{planet}.png')
        return ax

    @styled
    def plot_eclipse_signal(self, instrument, planet='p1', save=False, **kw):
        """The eclipse-mapping signal around every eclipse of a light curve
        (:func:`osiris.mapplots.plot_eclipse_signal`; ``kw``: ``binsize``, ``window``,
        ``nsamples``, ...). Saved as ``map_eclipse_signal_<instrument>.png``. Returns the
        axes."""
        from . import mapplots
        axs = mapplots.plot_eclipse_signal(self.fit, instrument, planet, **kw)
        if save:
            self._save(self._fig_of(axs), f'map_eclipse_signal_{instrument}.png')
        return axs
