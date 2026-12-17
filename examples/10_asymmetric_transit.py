"""An asymmetric (catwoman) transit: a planet whose evening limb is larger than its
morning limb, fitted with two semicircles, against the same data fitted with a circle.

Run: python examples/10_asymmetric_transit.py   (a few minutes on a laptop CPU)
"""
import os

import numpy as np

import osiris
from simulate import asymmetric_transit

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output', '10_asymmetric_transit')
rng = np.random.default_rng(7)

# ---- synthetic data: one JWST-like white-light transit -----------------------------
# evening (trailing) limb p1 = 0.150, morning (leading) limb p2 = 0.135: limb depths
# p^2/2 of 11250 and 9113 ppm, Delta delta = depth2 - depth1 = -2138 ppm
t0, per, a, b, q1, q2 = 2460000.3, 4.05, 11.4, 0.2, 0.3, 0.3
p1, p2 = 0.150, 0.135
t = t0 + np.arange(-0.15, 0.15, 30. / 86400.)
noise = 2e-4
y = asymmetric_transit(t, t0, per, p1, p2, 90., a, b, q1, q2) + rng.normal(0, noise, t.size)
data = dict(t_lc={'NRS': t}, y_lc={'NRS': y}, yerr_lc={'NRS': np.full(t.size, noise)})

# ---- priors: juliet's names; p1_/p2_/phi_ instead of p_ ----------------------------
# The time of transit must come from elsewhere (earlier transits): a planet with a larger
# evening limb looks like a symmetric planet transiting a little later, so with a free t0
# the limbs cannot be told apart (Espinoza & Jones 2021). Here 5 s.
orbit_priors = {
    'P_p1': ('fixed', per),
    't0_p1': ('normal', [t0, 5. / 86400.]),
    'b_p1': ('uniform', [0., 1.]),
    'a_p1': ('normal', [a, 0.3]),                 # e.g. from the stellar density
    'ecc_p1': ('fixed', 0.),
    'omega_p1': ('fixed', 90.),
    'q1_NRS': ('uniform', [0., 1.]), 'q2_NRS': ('uniform', [0., 1.]),
    'mdilution_NRS': ('fixed', 1.),
    'mflux_NRS': ('normal', [0., 1e-3]),
    'sigma_w_NRS': ('loguniform', [1., 1e4]),
}
priors = dict(orbit_priors, p1_p1=('uniform', [0.05, 0.25]), p2_p1=('uniform', [0.05, 0.25]))

# phi_p1 left out: osiris suggests catwoman's phi = 90 (the line between the limbs
# perpendicular to the orbit, p1 the trailing / evening limb)
try:
    osiris.load(priors=priors, **data)
except osiris.MissingPriorError as err:
    print(err)
    priors.update(err.suggested)

# ---- fits ---------------------------------------------------------------------------
dataset = osiris.load(priors=priors, out_folder=os.path.join(OUT, 'catwoman'), **data)
results = dataset.fit(sampler='blackjax-nuts', nchains=2, nwarmup=500, nsamples=1000)
print(results.report())

tab = results.summary()
rows = {r['name']: r for r in tab}
for name in ('p1_p1', 'p2_p1', 'depth1_p1_ppm', 'depth2_p1_ppm', 'depth_p1_ppm', 'ddepth_p1_ppm', 'dp_p1'):
    r = rows[name]
    print(f'{name:15s} {r["median"]:10.5g} +{r["err_plus"]:.3g} -{r["err_minus"]:.3g}')
print(f'truth: p1 {p1}, p2 {p2}, Delta delta {0.5 * (p2 ** 2 - p1 ** 2) * 1e6:.0f} ppm')

# The limb depths are correlated; their difference is the quantity to look at
post = results.posteriors['posterior_samples']
print('corr(depth1, depth2) =', np.corrcoef(post['p1_p1'] ** 2, post['p2_p1'] ** 2)[0, 1].round(2))

# the same data with one radius
circle = osiris.load(priors=dict(orbit_priors, p_p1=('uniform', [0.05, 0.25])),
                     out_folder=os.path.join(OUT, 'circle'), **data)
res_c = circle.fit(sampler='blackjax-nuts', nchains=2, nwarmup=500, nsamples=1000)
# The evidence, not the BIC: the BIC uses only the best likelihood, where the circle can
# still move t0; the t0 prior, which tells the two apart, enters only the evidence.
mc, mc_c = results.model_comparison(), res_c.model_comparison()
print(f'ln Z: two semicircles {mc["lnZ_is"]:.2f}, circle {mc_c["lnZ_is"]:.2f}; '
      f'difference {mc["lnZ_is"] - mc_c["lnZ_is"]:.1f} in favour of the semicircles '
      f'(BIC difference {mc_c["bic"] - mc["bic"]:.1f}, misleading here)')

plots = results.plots()
plots.full_model_lc(save=True)
plots.phase_folded_lc()
