"""Physical phase curves: an optical phase curve of a hot Jupiter with reflected light
(a Lambert sphere) and thermal emission (kelp's temperature map with a hot-spot offset),
fitted with that model and with Hu et al. (2015)'s rotating photosphere, and compared.

Run: python examples/09_physical_phase_curves.py
"""
import os
import warnings

import numpy as np

import osiris
from simulate import model_light_curve

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output', '09_physical_phase_curves')
rng = np.random.default_rng(9)

t0, per, p, a, b = 2460000.3, 1.3, 0.1, 3.2, 0.25
tsec = t0 + 0.5 * per                     # circular orbit
# the bandpass (CHEOPS-like, a top hat 0.4-1.1 micron): wavelengths in metres
wl = np.linspace(0.35, 1.15, 200) * 1e-6
band = (wl, ((wl > 0.4e-6) & (wl < 1.1e-6)).astype(float))

truth = {'P_p1': per, 't0_p1': t0, 'p_p1': p, 'b_p1': b, 'a_p1': a, 'ecc_p1': 0., 'omega_p1': 90.,
         't_secondary_p1': tsec, 'q1_CH': 0.4, 'q2_CH': 0.3, 'mdilution_CH': 1., 'mflux_CH': 0.,
         'sigma_w_CH': 1., 'teff': 6800.,
         'aglambert_p1': 0.25,                                   # reflection
         'cml11_p1': 0.2, 'hotspotoff_p1': 25., 'wdrag_p1': 3., 'alpha_p1': 0.6, 'fprime_p1': 0.75}
with warnings.catch_warnings():
    warnings.simplefilter('ignore')        # (the long-cadence hint: these are 2-min points)
    t = t0 - 0.15 + np.arange(0., 1.6, 2. / 1440.)
    y = model_light_curve(t, truth, filters=band) + rng.normal(0, 60e-6, t.size)

common = {
    'P_p1': ('fixed', per), 't0_p1': ('normal', [t0, 0.002]), 'p_p1': ('uniform', [0.05, 0.15]),
    'b_p1': ('uniform', [0., 0.8]), 'a_p1': ('uniform', [2., 5.]), 'ecc_p1': ('fixed', 0.),
    'omega_p1': ('fixed', 90.), 't_secondary_p1': ('normal', [tsec, 0.005]),
    'q1_CH': ('uniform', [0., 1.]), 'q2_CH': ('uniform', [0., 1.]),
    'mdilution_CH': ('fixed', 1.), 'mflux_CH': ('normal', [0., 1e-3]),
    'sigma_w_CH': ('loguniform', [1., 1000.]),
    'teff': ('normal', [6800., 100.]),          # the star's effective temperature (K)
}
models = {
    # Lambertian reflection + kelp thermal emission (wdrag, alpha fixed at kelp's usual values).
    # In one optical band the albedo and the dayside temperature (fprime) are nearly
    # degenerate (both brighten the dayside): free, they mix slowly; here fprime is fixed.
    'lambert_kelp': {'aglambert_p1': ('uniform', [0., 1.]),
                     'cml11_p1': ('uniform', [0., 0.5]), 'hotspotoff_p1': ('uniform', [-60., 60.]),
                     'wdrag_p1': ('fixed', 3.), 'alpha_p1': ('fixed', 0.6),
                     'fprime_p1': ('fixed', 0.75)},
    # Hu et al.: Bond albedo, epsilon (> 0: eastward winds), greenhouse factor. (kelp's
    # hotspotoff > 0 puts the maximum after the eclipse, i.e. a westward hot spot: expect
    # epsilon < 0 here.)
    'hu': {'abond_p1': ('uniform', [0., 0.9]), 'epsilon_p1': ('uniform', [-20., 20.]),
           'fgreen_p1': ('uniform', [0.8, 2.])},
}

results = {}
for name, extra in models.items():
    dataset = osiris.load(priors=dict(common, **extra), t_lc={'CH': t}, y_lc={'CH': y},
                          yerr_lc={'CH': np.full(t.size, 60e-6)},
                          filters={'CH': band},             # needed by the thermal models
                          out_folder=os.path.join(OUT, name))
    print(name, dataset.models['CH'])
    # short chains for the example (for a real fit keep the defaults)
    results[name] = res = dataset.fit(nchains=2, nwarmup=500, nsamples=500)
    tab = res.summary()
    # the parameters, then the phase curve's dayside, nightside, extrema and their offsets
    # (positive: before the eclipse, east), and each model's albedos
    rows = [r for r in tab['name'] if r in extra and extra[r][0] != 'fixed'] + \
        [r for r in tab['name'] if r.endswith('_p1_CH_ppm') or r.endswith('_p1_CH_deg') or '_A' in r]
    for r in rows:
        row = tab[tab['name'] == r][0]
        print(f"  {r:24s} {row['median']:9.4g} +{row['err_plus']:.2g} -{row['err_minus']:.2g}")
    # posterior phase curves: res.phase_curve_samples('p1', 'CH')['flux'] (phase x draws)
    fig = res.plots().phase_folded_lc(one_plot=True)[0]
    fig.savefig(os.path.join(OUT, f'phase_folded_{name}.png'))

for name, res in results.items():
    mc = res.model_comparison(evidence=False)
    print(f"{name:14s} BIC = {mc['bic']:9.2f}")
print(f'Figures and tables are in {OUT}')
