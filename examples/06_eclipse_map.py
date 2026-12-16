"""Eclipse mapping: the map of a planet from the shape of its eclipse, with eigenmaps
(Rauscher et al. 2018) and a positive map.

The orbit is fixed here, as it would be from transits; the map's free parameters are
the uniform-map flux fmap_p1 and the eigenmap weights eig1_p1, eig2_p1, ... One
prior 'eig_p1' covers every weight.

Run: python examples/06_eclipse_map.py   (a few minutes on a laptop CPU)
"""
import os

import numpy as np

import osiris
from simulate import dipole_map_eclipse

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output', '06_eclipse_map')
rng = np.random.default_rng(6)

t0, per, p, a, b = 2459772.0, 0.8135, 0.16, 4.9, 0.66
t = t0 + 0.5 * per + np.arange(-0.07, 0.07, 10. / 86400.)
y = dipole_map_eclipse(t, t0, per, p, a, b, level=4e-3, amp=3e-3, lon0=25.) \
    * (1. + rng.normal(0., 1e-4, t.size))

priors = {
    'P_p1': ('fixed', per), 't0_p1': ('fixed', t0), 'a_p1': ('fixed', a), 'b_p1': ('fixed', b),
    'p_p1': ('fixed', p), 'ecc_p1': ('fixed', 0.), 'omega_p1': ('fixed', 90.),
    'fmap_p1': ('uniform', [0., 0.02]),          # planet flux of the uniform map
    'eig_p1': ('normal', [0., 3e-3]),            # every eigenmap weight
    'mdilution_LRS': ('fixed', 1.), 'mflux_LRS': ('normal', [0., 1e-3]),
    'sigma_w_LRS': ('fixed', 1.),                # ppm
}
# (osiris warns that LRS gets no transit: right, these data only cover the eclipse)
dataset = osiris.load(priors=priors, t_lc={'LRS': t}, y_lc={'LRS': y},
                      yerr_lc={'LRS': np.full(t.size, 1e-4)},
                      planet_map=osiris.EigenMap(lmax=1), out_folder=OUT)

# The eigenmaps are computed when the fit starts (at the posterior maximum of a
# uniform-eclipse control model) and stored with the fit. positive='reject' (default)
# keeps only the posterior draws whose map is positive everywhere.
results = dataset.fit(nchains=2, nwarmup=500, nsamples=1000)
print(f'draws kept (positive maps): {results.results.nkept} of {results.results.keep.size}')

tab = results.summary()
row = tab[tab['name'] == 'hotspot_lon_p1_deg'][0]
print(f"hot-spot longitude: {row['median']:.1f} +{row['err_plus']:.1f} -{row['err_minus']:.1f} deg "
      '(simulated: 25)')

mp = results.planet_map()                       # the map posterior (osiris.maps.MapPosterior)
for k, (med, up, lo) in mp.summary().items():  # median, +err, -err (ppm or degrees)
    if k in ('hotspot_lat', 'fday', 'fnight', 'amp'):
        print(f'{k:12s} {med:9.1f} +{up:.1f} -{lo:.1f}')
plots = results.plots(N=500)
plots.plot_map(save=True)                       # median map
plots.plot_map_summary(save=True)
plots.plot_eclipse_signal('LRS', save=True)     # the map's eclipse minus a uniform disk's

# Which lmax and how many eigenmaps? BIC at the posterior maximum of each.
print(results.select_eigenmap(lmax=(1, 2), nstart=2))
print(f'Figures and tables are in {OUT}')
