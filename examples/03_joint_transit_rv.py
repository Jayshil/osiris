"""A joint fit of a transit light curve and radial velocities: one orbit (P, t0, e,
omega) for both, the stellar density instead of a/R*.

Run: python examples/03_joint_transit_rv.py
"""
import os

import numpy as np

import osiris
from simulate import keplerian, transit
from osiris.utils import rho_to_ar

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output', '03_joint_transit_rv')
rng = np.random.default_rng(3)

t0, per, p, b, rho = 2460000.8, 4.05, 0.09, 0.4, 1400.       # rho in kg/m^3
a = float(rho_to_ar(rho, per))
t_lc = np.concatenate([t0 + k * per + np.arange(-0.18, 0.18, 2. / 1440.) for k in (0, 1)])   # two transits
y_lc = transit(t_lc, t0, per, p, a, b, 0.4, 0.3) + rng.normal(0, 3e-4, t_lc.size)
t_rv = np.sort(t0 + rng.uniform(-10., 40., 30))
y_rv = keplerian(t_rv, t0, per, 25.) + 3. + rng.normal(0, 3., t_rv.size)

priors = {
    # one orbit, seen by both kinds of data
    'P_p1': ('normal', [4.05, 0.01]), 't0_p1': ('normal', [2460000.8, 0.01]),
    'ecc_p1': ('fixed', 0.), 'omega_p1': ('fixed', 90.),
    # light curve: rho (stellar density, kg/m^3) gives a/R* of every planet
    'rho': ('loguniform', [100., 10000.]), 'p_p1': ('uniform', [0.03, 0.2]), 'b_p1': ('uniform', [0., 1.]),
    'q1_TESS': ('uniform', [0., 1.]), 'q2_TESS': ('uniform', [0., 1.]),
    'mdilution_TESS': ('fixed', 1.), 'mflux_TESS': ('normal', [0., 1e-3]),
    'sigma_w_TESS': ('loguniform', [1., 1000.]),                  # ppm
    # radial velocities
    'K_p1': ('uniform', [0., 100.]), 'mu_CORALIE': ('uniform', [-30., 30.]),
    'sigma_w_CORALIE': ('loguniform', [0.01, 30.]),               # m/s
}

dataset = osiris.load(priors=priors, t_lc={'TESS': t_lc}, y_lc={'TESS': y_lc},
                      yerr_lc={'TESS': np.full(t_lc.size, 3e-4)},
                      t_rv={'CORALIE': t_rv}, y_rv={'CORALIE': y_rv},
                      yerr_rv={'CORALIE': np.full(t_rv.size, 3.)}, out_folder=OUT)
results = dataset.fit()                 # defaults: 4 chains x 1000 draws after 1000 warmup steps

# derived rows (a/R* from rho, the inclination, the depth) are in the summary
tab = results.summary()
for name in ('rho', 'a_p1', 'inc_p1', 'depth_p1_ppm', 'K_p1'):
    row = tab[tab['name'] == name][0]
    print(f"{name:14s} {row['median']:.4g} +{row['err_plus']:.2g} -{row['err_minus']:.2g}")

plots = results.plots()
plots.full_model_lc(save=True)
plots.plot_rv(save=True)
print(f'Figures and tables are in {OUT}')
