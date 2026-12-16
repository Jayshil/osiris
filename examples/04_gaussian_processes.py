"""GPs: a transit on top of stellar variability (a Matern GP in time), and radial
velocities from two instruments with one activity GP whose hyperparameters they share.

As in juliet, the names of the GP_ priors choose the kernel:
GP_sigma + GP_rho = Matern-3/2 (celerite), GP_sigma + GP_timescale = exponential,
GP_S0 + GP_Q + GP_omega0 = SHO, GP_B + GP_C + GP_L + GP_Prot = quasi-periodic.

Run: python examples/04_gaussian_processes.py
"""
import os

import numpy as np

import osiris
from simulate import keplerian, red_noise, transit

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output', '04_gaussian_processes')
rng = np.random.default_rng(4)

# ---- a transit with correlated noise -------------------------------------------------
t0, per = 2460000.5, 2.7
t_lc = t0 + np.arange(-0.3, 0.3, 2. / 1440.)
y_lc = transit(t_lc, t0, per, 0.1, 8., 0.3, 0.4, 0.3) + red_noise(t_lc, 6e-4, 0.05, seed=1) \
    + rng.normal(0, 3e-4, t_lc.size)

lc_priors = {
    'P_p1': ('fixed', 2.7), 't0_p1': ('normal', [t0, 0.01]), 'p_p1': ('uniform', [0.05, 0.2]),
    'b_p1': ('uniform', [0., 1.]), 'a_p1': ('uniform', [3., 20.]),
    'ecc_p1': ('fixed', 0.), 'omega_p1': ('fixed', 90.),
    'q1_TESS': ('uniform', [0., 1.]), 'q2_TESS': ('uniform', [0., 1.]),
    'mdilution_TESS': ('fixed', 1.), 'mflux_TESS': ('normal', [0., 1e-3]),
    'sigma_w_TESS': ('loguniform', [1., 1000.]),
    'GP_sigma_TESS': ('loguniform', [1e-5, 1e-2]),      # relative flux (celerite kernels)
    'GP_rho_TESS': ('loguniform', [1e-3, 1.]),          # days
}
lc = osiris.load(priors=lc_priors, t_lc={'TESS': t_lc}, y_lc={'TESS': y_lc},
                 yerr_lc={'TESS': np.full(t_lc.size, 3e-4)},
                 GP_regressors_lc={'TESS': t_lc},     # the GP's input: here the time
                 out_folder=os.path.join(OUT, 'transit'))
res_lc = lc.fit()                         # 4 chains x 1000 draws
print(res_lc.summary())

# the GP and the deterministic model separately (juliet's model dict)
model = res_lc.lc.evaluate('TESS')
gp = res_lc.lc.model['TESS']['GP']
det = res_lc.lc.model['TESS']['deterministic']
plots = res_lc.plots()
plots.full_model_lc(save=True)
fig = plots.plot_gp(xlabel='BJD')[0][0]                 # (figures, axes), one per instrument
fig.savefig(os.path.join(OUT, 'transit', 'gp.png'))

# ---- radial velocities with a shared activity GP ----------------------------------------
t_h = np.sort(2460000. + rng.uniform(0., 80., 50))
t_e = np.sort(2460000. + rng.uniform(0., 80., 30))
# the same activity signal at both instruments' times
grid = np.sort(np.concatenate([t_h, t_e]))
signal = red_noise(grid, 6., 6., seed=2)
act = {k: np.interp(t, grid, signal) for k, t in (('HARPS', t_h), ('ESPRESSO', t_e))}
times = {'HARPS': t_h, 'ESPRESSO': t_e}
rvs = {k: keplerian(t, 2460003., 7.8, 10.) + act[k] + rng.normal(0, 1., t.size)
       for k, t in times.items()}
rvs['ESPRESSO'] += 20.

rv_priors = {
    'P_p1': ('normal', [7.8, 0.05]), 't0_p1': ('normal', [2460003., 0.3]),
    'K_p1': ('uniform', [0., 40.]), 'ecc_p1': ('fixed', 0.), 'omega_p1': ('fixed', 90.),
    'mu_HARPS': ('uniform', [-50., 50.]), 'mu_ESPRESSO': ('uniform', [-50., 50.]),
    'sigma_w_HARPS': ('loguniform', [0.01, 10.]), 'sigma_w_ESPRESSO': ('loguniform', [0.01, 10.]),
    # one amplitude and one timescale, shared: name the parameter after both instruments
    'GP_sigma_HARPS_ESPRESSO': ('loguniform', [0.1, 50.]),   # m/s
    'GP_rho_HARPS_ESPRESSO': ('loguniform', [1., 100.]),     # days
}
rv = osiris.load(priors=rv_priors, t_rv=times, y_rv=rvs,
                 yerr_rv={k: np.full(t.size, 1.) for k, t in times.items()},
                 GP_regressors_rv=times, out_folder=os.path.join(OUT, 'rv'))
res_rv = rv.fit(nchains=2, nwarmup=500, nsamples=1000)
print(res_rv.summary())
res_rv.plots().full_model_rv(save=True)
print(f'Figures and tables are in {OUT}')
