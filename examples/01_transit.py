"""A transit observed by two instruments: one space-based light curve with two
transits, and one ground-based transit with an airmass trend (a linear model).

Run: python examples/01_transit.py   (about a minute on a laptop CPU)
"""
import os

import numpy as np

import osiris
from simulate import transit

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output', '01_transit')
rng = np.random.default_rng(42)

# ---- synthetic data -------------------------------------------------------------
t0, per, p, a, b = 2460000.3, 3.21, 0.12, 9.5, 0.35
t_tess = np.concatenate([t0 + k * per + np.arange(-0.2, 0.2, 2. / 1440.) for k in (0, 1)])
y_tess = transit(t_tess, t0, per, p, a, b, 0.35, 0.3) + rng.normal(0, 4e-4, t_tess.size)
t_gb = t0 + 4 * per + np.arange(-0.15, 0.15, 1. / 1440.)
airmass = 1. + 0.8 * ((t_gb - t_gb.mean()) / 0.15) ** 2
y_gb = transit(t_gb, t0, per, p, a, b, 0.5, 0.35) * (1. + 2e-3 * (airmass - 1.3)) \
    + rng.normal(0, 1e-3, t_gb.size)

times = {'TESS': t_tess, 'GB': t_gb}
fluxes = {'TESS': y_tess, 'GB': y_gb}
errors = {'TESS': np.full(t_tess.size, 4e-4), 'GB': np.full(t_gb.size, 1e-3)}

# ---- priors: juliet's names and distributions ---------------------------------------
priors = {
    'P_p1': ('normal', [3.21, 0.01]),
    't0_p1': ('normal', [2460000.3, 0.01]),
    'p_p1': ('uniform', [0.05, 0.2]),             # one radius ratio for both instruments
    'b_p1': ('uniform', [0., 1.]),
    'a_p1': ('uniform', [3., 20.]),
    'ecc_p1': ('fixed', 0.),
    'omega_p1': ('fixed', 90.),
    'q1_TESS': ('uniform', [0., 1.]), 'q2_TESS': ('uniform', [0., 1.]),
    'q1_GB': ('uniform', [0., 1.]), 'q2_GB': ('uniform', [0., 1.]),
    'theta0_GB': ('uniform', [-0.1, 0.1]),        # coefficient of the airmass regressor
}

# Dilution, flux offset and jitter (mdilution_, mflux_, sigma_w_) are left out on
# purpose: osiris lists every missing prior with a suggestion, and we take those.
try:
    osiris.load(priors=priors, t_lc=times, y_lc=fluxes, yerr_lc=errors,
                linear_regressors_lc={'GB': airmass})
except osiris.MissingPriorError as err:
    print(err)                                    # what is missing, and why
    priors.update(err.suggested)

dataset = osiris.load(priors=priors, t_lc=times, y_lc=fluxes, yerr_lc=errors,
                      linear_regressors_lc={'GB': airmass}, out_folder=OUT)

# ---- fit ----------------------------------------------------------------------
# blackjax NUTS; a second run with the same data and priors loads these results.
results = dataset.fit(sampler='blackjax-nuts', nchains=2, nwarmup=500, nsamples=1000)

print(results.summary())                         # medians and 68% intervals, also saved
print(results.report())                          # convergence (R-hat, ESS, divergences)
for name in ('p_p1', 'b_p1', 'a_p1'):
    v = results.values(name)
    print(f'{name}: {np.median(v):.4f} +- {np.std(v):.4f}')

# ---- models and plots ---------------------------------------------------------
model, upper, lower = results.lc.evaluate('GB', return_err=True)          # as juliet
tt = np.linspace(t0 - 0.15, t0 + 0.15, 500)
planet_only = results.lc.evaluate('TESS', t=tt, evaluate_transit=True)   # planet model at new times

plots = results.plots()                          # posterior models of 1000 draws
plots.full_model_lc(save=True)                   # full_model_<instrument>.png in OUT
fig = plots.phase_folded_lc(one_plot=True)[0]    # both instruments, detrended
fig.savefig(os.path.join(OUT, 'phase_folded.png'))
for fig, name in zip(plots.plot_fake_allan_deviation()[0], results.lc.instruments):
    fig.savefig(os.path.join(OUT, f'noise_{name}.png'))
print(f'Figures and tables are in {OUT}')

# later, without the dataset object:
again = osiris.fit.load(OUT)
assert np.allclose(again.values('p_p1'), results.values('p_p1'))
