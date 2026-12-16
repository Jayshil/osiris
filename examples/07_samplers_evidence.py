"""Samplers and the Bayesian evidence: does the RV model need a linear trend?

Two models of the same radial velocities, each fitted with NUTS and with nested
slice sampling (blackjax-nss, which gives ln Z). model_comparison adds BIC, AIC and
ln Z by importance sampling of the NUTS draws, a check on the nested-sampling value.

Run: python examples/07_samplers_evidence.py   (a few minutes)
"""
import os

import numpy as np

import osiris
from simulate import keplerian

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output', '07_samplers_evidence')
rng = np.random.default_rng(7)

t = np.sort(2460000. + rng.uniform(0., 90., 40))
rv = keplerian(t, 2460002., 6.3, 12.) + 0.08 * (t - 2460045.) + rng.normal(0, 2., t.size)
data = dict(t_rv={'FEROS': t}, y_rv={'FEROS': rv}, yerr_rv={'FEROS': np.full(t.size, 2.)})

base = {'P_p1': ('normal', [6.3, 0.05]), 't0_p1': ('normal', [2460002., 0.3]),
        'K_p1': ('uniform', [0., 40.]), 'ecc_p1': ('fixed', 0.), 'omega_p1': ('fixed', 90.),
        'mu_FEROS': ('uniform', [-30., 30.]), 'sigma_w_FEROS': ('loguniform', [0.1, 10.])}
models = {'no_trend': base,
          'trend': dict(base, rv_slope=('uniform', [-1., 1.]), rv_intercept=('fixed', 0.))}

for name, priors in models.items():
    # one folder per sampler: a folder holds one fit
    nuts = osiris.load(priors=priors, out_folder=os.path.join(OUT, name, 'nuts'), **data).fit(
        sampler='blackjax-nuts', nchains=2, nwarmup=500, nsamples=1000)
    nss = osiris.load(priors=priors, out_folder=os.path.join(OUT, name, 'nss'), **data).fit(
        sampler='blackjax-nss', nlive=500)
    mc = nuts.model_comparison()
    print(f"{name:9s} lnZ (NSS) = {nss.results.lnZ:8.2f} +- {nss.results.lnZerr:.2f}   "
          f"lnZ (NUTS + IS) = {mc['lnZ_is']:8.2f} +- {mc['is_lnZerr']:.2f}   "
          f"BIC = {mc['bic']:7.2f}   Pareto k = {mc['is_pareto_k']:.2f}")
    # samplers: the posteriors agree
    print(f"          K_p1: NUTS {np.median(nuts.values('K_p1')):.2f}, NSS {np.median(nss.values('K_p1')):.2f}")
    print(nuts.report())
