"""Eclipses and phase curves: a secondary eclipse with a detector ramp in one
instrument, and a full-orbit phase curve (transit, eclipse and a Cowan & Agol phase
curve) in another, with their own eclipse depths.

Run: python examples/05_eclipse_phase_curve.py
"""
import os

import numpy as np

import osiris
from simulate import eclipse_visible, phase_curve

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output', '05_eclipse_phase_curve')
rng = np.random.default_rng(5)

t0, per, p, a, b = 2460000.2, 1.1, 0.11, 3.6, 0.2
tsec = t0 + 0.5 * per                     # circular orbit, no light-travel delay

# eclipse with an exponential ramp at the start of the visit
t_nrs = tsec + np.arange(-0.13, 0.13, 1. / 1440.)
vis, _ = eclipse_visible(t_nrs, t0, per, p, a, b)
ramp = 1. + 2e-3 * np.exp(-(t_nrs - t_nrs[0]) / 0.02)
y_nrs = (1. + 8e-4 * vis) * ramp + rng.normal(0, 2e-4, t_nrs.size)

# phase curve over one orbit
t_miri = t0 - 0.1 + np.arange(0., 1.3, 2. / 1440.)
y_miri = phase_curve(t_miri, t0, per, p, a, b, 0.3, 0.3, fp=1.5e-3, C1=6e-4, D1=-1.5e-4) \
    + rng.normal(0, 1.5e-4, t_miri.size)

priors = {
    'P_p1': ('fixed', per), 't0_p1': ('normal', [t0, 0.002]),
    'p_p1': ('uniform', [0.05, 0.2]), 'b_p1': ('uniform', [0., 1.]), 'a_p1': ('uniform', [2., 6.]),
    'ecc_p1': ('fixed', 0.), 'omega_p1': ('fixed', 90.),
    # the eclipse time is a parameter (or light_travel_delay=True with stellar_radius)
    't_secondary_p1': ('normal', [tsec, 0.01]),
    # eclipse depths per instrument: fp_p1_<instrument>
    'fp_p1_NRS': ('uniform', [0., 5e-3]), 'fp_p1_MIRI': ('uniform', [0., 5e-3]),
    # Cowan & Agol phase curve of MIRI (C2, D2: second harmonic, 0 when left out)
    'C1_p1_MIRI': ('uniform', [-3e-3, 3e-3]), 'D1_p1_MIRI': ('uniform', [-3e-3, 3e-3]),
    # limb darkening only where there is a transit
    'q1_MIRI': ('uniform', [0., 1.]), 'q2_MIRI': ('uniform', [0., 1.]),
    # the ramp of NRS: its priors switch it on, 1 + A exp(-(t - t_first) / tau)
    'rampamp_NRS': ('uniform', [0., 0.01]), 'ramptau_NRS': ('loguniform', [1e-3, 0.2]),
}
for ins in ('NRS', 'MIRI'):
    priors.update({f'mdilution_{ins}': ('fixed', 1.), f'mflux_{ins}': ('normal', [0., 1e-3]),
                   f'sigma_w_{ins}': ('loguniform', [1., 1000.])})

dataset = osiris.load(priors=priors, t_lc={'NRS': t_nrs, 'MIRI': t_miri},
                      y_lc={'NRS': y_nrs, 'MIRI': y_miri},
                      yerr_lc={'NRS': np.full(t_nrs.size, 2e-4), 'MIRI': np.full(t_miri.size, 1.5e-4)},
                      out_folder=OUT)
# (osiris warns that NRS gets no transit: right, it only has the eclipse)
print(dataset.models)                    # what each instrument's model is
# short chains for the example; they may report a few divergences or a low ESS for b
# (for a real fit keep the defaults, 4 chains x 1000 draws)
results = dataset.fit(nchains=2, nwarmup=500, nsamples=1000)

tab = results.summary()                  # with the phase-curve quantities of MIRI
for name in ('fp_p1_NRS_ppm', 'fp_p1_MIRI_ppm', 'pcoffset_p1_MIRI_deg', 'rampamp_NRS'):
    row = tab[tab['name'] == name][0]
    print(f"{name:22s} {row['median']:.4g} +{row['err_plus']:.2g} -{row['err_minus']:.2g}")

plots = results.plots()
plots.full_model_lc(save=True)
# phase-folded, with ramps and systematics divided out; eclipse and phase-curve panels
for fig, ins in zip(plots.phase_folded_lc(one_plot=False)[0], ('NRS', 'MIRI')):
    fig.savefig(os.path.join(OUT, f'phase_folded_{ins}.png'))
print(f'Figures and tables are in {OUT}')
