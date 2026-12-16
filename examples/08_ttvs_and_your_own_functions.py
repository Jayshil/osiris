"""Transit-timing variations, a likelihood term of your own, and a non-linear
function of a radial-velocity instrument.

1. Three transits that arrive early or late: one shift dt per transit
   (juliet's dt_p1_<instrument>_<n>, transit n at t0 + n P + dt), and a stellar
   density from spectroscopy as an extra log-likelihood term on a derived quantity.
2. Radial velocities with a term proportional to an activity indicator.

Functions of your own must be written with jax.numpy: osiris differentiates them.

Run: python examples/08_ttvs_and_your_own_functions.py
"""
import os

import numpy as np
import jax.numpy as jnp

import osiris
from simulate import keplerian, transit

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output', '08_ttvs_and_functions')
rng = np.random.default_rng(8)

# ---- 1. TTVs ---------------------------------------------------------------------
t0, per, p, a, b = 2460000.4, 3.0, 0.1, 9.0, 0.3
shifts = {0: 0.0021, 1: -0.0030, 2: 0.0012}              # days (+3.0, -4.3, +1.7 min)
win = np.arange(-0.15, 0.15, 2. / 1440.)
times = {'K1': np.concatenate([t0 + win, t0 + per + win]), 'K2': t0 + 2 * per + win}
fluxes = {}
for ins, tt in times.items():
    n = np.round((tt - t0) / per)                       # transit number of each point
    dt = np.vectorize(shifts.get)(n.astype(int))
    fluxes[ins] = transit(tt - dt, t0, per, p, a, b, 0.4, 0.3) + rng.normal(0, 3e-4, tt.size)

priors = {
    # the dt's are shifts from a known ephemeris: with P and t0 free as well they would be
    # degenerate with them (fit T_p1_<instrument>_<n> priors instead to fit the ephemeris)
    'P_p1': ('fixed', 3.0), 't0_p1': ('fixed', t0),
    'p_p1': ('uniform', [0.05, 0.15]), 'b_p1': ('uniform', [0., 0.9]), 'a_p1': ('uniform', [5., 15.]),
    'ecc_p1': ('fixed', 0.), 'omega_p1': ('fixed', 90.),
    'q1_K1_K2': ('uniform', [0., 1.]), 'q2_K1_K2': ('uniform', [0., 1.]),   # shared limb darkening
    # one shift per transit: dt_p1_<instrument>_<transit number>
    'dt_p1_K1_0': ('uniform', [-0.01, 0.01]), 'dt_p1_K1_1': ('uniform', [-0.01, 0.01]),
    'dt_p1_K2_2': ('uniform', [-0.01, 0.01]),
}
for ins in times:
    priors.update({f'mdilution_{ins}': ('fixed', 1.), f'mflux_{ins}': ('normal', [0., 1e-3]),
                   f'sigma_w_{ins}': ('fixed', 0.)})
# (or T_p1_<instrument>_<n>: the transit times themselves; P and t0 are then the
# least-squares line through them and need no priors)

G = 6.674e-8                                             # cgs


def density_constraint(par):
    """ln-likelihood of a spectroscopic stellar density, 1.53 +- 0.1 g/cm^3, from
    a/R* and P (Seager & Mallen-Ornelas 2003)."""
    rho = 3. * jnp.pi * par['a_p1'] ** 3 / (G * (par['P_p1'] * 86400.) ** 2)
    return -0.5 * ((rho - 1.53) / 0.1) ** 2


dataset = osiris.load(priors=priors, t_lc=times, y_lc=fluxes,
                      yerr_lc={k: np.full(v.size, 3e-4) for k, v in times.items()},
                      extra_loglikelihood=density_constraint, out_folder=os.path.join(OUT, 'ttv'))
results = dataset.fit(nchains=2, nwarmup=500, nsamples=1000)
post = results.posteriors['posterior_samples']
for (ins, n), true in zip((('K1', 0), ('K1', 1), ('K2', 2)), shifts.values()):
    T = post[f'T_p1_{ins}_{n}']                          # derived transit time, as juliet adds it
    print(f'transit {n}: T = {np.median(T):.5f} +- {np.std(T):.5f}; '
          f'dt = {1440 * np.median(post[f"dt_p1_{ins}_{n}"]):+.2f} min (simulated {1440 * true:+.2f})')
# reloading needs the function again (only its source is stored)
again = osiris.fit.load(os.path.join(OUT, 'ttv'), extra_loglikelihood=density_constraint)

# ---- 2. a non-linear function of an RV instrument --------------------------------------
t = np.sort(2460000. + rng.uniform(0., 60., 50))
sindex = rng.normal(0., 1., t.size)                     # an activity indicator
rv = keplerian(t, 2460002., 4.2, 9.) + 5. + 3.5 * sindex + rng.normal(0, 1.5, t.size)


def activity(x, par):
    """RV term proportional to the activity indicator x (added to the model, as juliet's
    non-linear functions; multiplicative=True multiplies instead)."""
    return par['cact_HARPS'] * x


rv_priors = {'P_p1': ('normal', [4.2, 0.05]), 't0_p1': ('normal', [2460002., 0.2]),
             'K_p1': ('uniform', [0., 30.]), 'ecc_p1': ('fixed', 0.), 'omega_p1': ('fixed', 90.),
             'mu_HARPS': ('uniform', [-20., 20.]), 'sigma_w_HARPS': ('loguniform', [0.01, 10.]),
             'cact_HARPS': ('normal', [0., 10.])}        # the function's own parameter
rv_fit = osiris.load(priors=rv_priors, t_rv={'HARPS': t}, y_rv={'HARPS': rv},
                     yerr_rv={'HARPS': np.full(t.size, 1.5)},
                     non_linear_functions={'HARPS': {'function': activity, 'regressor': sindex}},
                     out_folder=os.path.join(OUT, 'rv')).fit(nchains=2, nwarmup=500, nsamples=1000)
c = rv_fit.values('cact_HARPS')
print(f'activity coefficient: {np.median(c):.2f} +- {np.std(c):.2f} m/s (simulated 3.5)')
# at new times the function needs its regressor there
tm = np.linspace(t.min(), t.max(), 5)
print(rv_fit.rv.evaluate('HARPS', t=tm, NLregressors=np.zeros(5)))
