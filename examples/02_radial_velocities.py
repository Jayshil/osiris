"""Radial velocities of two planets from two instruments, with offsets, jitters and a
linear trend.

Run: python examples/02_radial_velocities.py
"""
import os

import numpy as np

import osiris
from simulate import keplerian

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output', '02_radial_velocities')
rng = np.random.default_rng(1)

# ---- synthetic data: planets b (5.4 d, eccentric) and c (21 d), trend 0.05 m/s/d --------
truth = dict(P1=5.4, t01=2460001.2, K1=18., e1=0.2, w1=60., P2=21.3, t02=2460010.5, K2=9.)


def rv_model(t):
    return keplerian(t, truth['t01'], truth['P1'], truth['K1'], truth['e1'], truth['w1']) \
        + keplerian(t, truth['t02'], truth['P2'], truth['K2']) + 0.05 * (t - 2460060.)


t_h = np.sort(2460000. + rng.uniform(0., 120., 45))
t_e = np.sort(2460000. + rng.uniform(20., 120., 25))
times = {'HARPS': t_h, 'ESPRESSO': t_e}
rvs = {'HARPS': rv_model(t_h) + 12.0 + rng.normal(0, 2.5, t_h.size),
       'ESPRESSO': rv_model(t_e) - 5.0 + rng.normal(0, 1.0, t_e.size)}
errors = {'HARPS': np.full(t_h.size, 2.0), 'ESPRESSO': np.full(t_e.size, 0.6)}

priors = {
    'P_p1': ('normal', [5.4, 0.05]), 't0_p1': ('normal', [2460001.2, 0.2]),
    'K_p1': ('uniform', [0., 50.]),
    'ecosomega_p1': ('uniform', [-0.6, 0.6]), 'esinomega_p1': ('uniform', [-0.6, 0.6]),
    'P_p2': ('normal', [21.3, 0.2]), 't0_p2': ('normal', [2460010.5, 0.5]),
    'K_p2': ('uniform', [0., 50.]), 'ecc_p2': ('fixed', 0.), 'omega_p2': ('fixed', 90.),
    'mu_HARPS': ('uniform', [-50., 50.]), 'mu_ESPRESSO': ('uniform', [-50., 50.]),
    'sigma_w_HARPS': ('loguniform', [0.01, 20.]), 'sigma_w_ESPRESSO': ('loguniform', [0.01, 20.]),
    'rv_slope': ('uniform', [-1., 1.]),          # trend about ta, the middle of the RV times
    'rv_intercept': ('fixed', 0.),               # the offsets mu take the constant
}

dataset = osiris.load(priors=priors, t_rv=times, y_rv=rvs, yerr_rv=errors, out_folder=OUT)
results = dataset.fit(sampler='blackjax-nuts', nchains=2, nwarmup=500, nsamples=1000)
tab = results.summary()
print(tab)
for name in ('K_p1', 'K_p2', 'ecc_p1', 'rv_slope'):
    row = tab[tab['name'] == name][0]
    print(f"{name}: {row['median']:.3f} +{row['err_plus']:.3f} -{row['err_minus']:.3f} ({row['kind']})")

# the model at new times, as juliet: results.rv.evaluate(instrument, t=...)
tm = np.linspace(2460000., 2460120., 2000)
model = results.rv.evaluate('HARPS', t=tm)
print(results.rv_noise())                        # per instrument: rms of residuals, jitter

plots = results.plots()
plots.plot_rv(save=True)                         # time series + one folded panel per planet
plots.full_model_rv(save=True)                   # per instrument, with residuals
plots.phase_folded_rv(save=True)                 # per planet
print(f'Figures and tables are in {OUT}')
