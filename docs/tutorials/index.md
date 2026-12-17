# Tutorials

Worked examples on synthetic data, each a Jupyter notebook stored with its outputs.
The notebooks are in
[`docs/tutorials/`](https://github.com/Jayshil/osiris/tree/main/docs/tutorials) (the
"view source" icon at the top of each page links to its notebook), and the same
examples are plain scripts in
[`examples/`](https://github.com/Jayshil/osiris/tree/main/examples). The notebooks make their data with the helpers of
[`examples/simulate.py`](https://github.com/Jayshil/osiris/blob/main/examples/simulate.py),
so run them from `docs/tutorials/` in a clone.

The run times are for a laptop CPU (Apple M-series). Each notebook saves its fits in
`fits/`; running it again loads them instead of sampling.

| tutorial | what it shows | time |
| --- | --- | --- |
| {doc}`01_transit` | two instruments, a linear model, missing priors, convergence, results, models, plots, reloading | 1 min |
| {doc}`02_radial_velocities` | two planets, two spectrographs, offsets, jitters, a trend | 15 s |
| {doc}`03_joint_fit` | one orbit for a transit and RVs, the stellar density, planet mass and radius | 3 min |
| {doc}`04_gaussian_processes` | a transit on stellar variability; RVs with a shared activity GP | 4 min |
| {doc}`05_eclipse_phase_curve` | an eclipse with a detector ramp; a full-orbit Cowan & Agol phase curve | 2.5 min |
| {doc}`06_physical_phase_curves` | Lambertian reflection and kelp thermal emission against Hu et al. (2015) | 7 min |
| {doc}`07_eclipse_mapping` | an eigenmap of a hot spot, positive maps, choosing the number of eigenmaps | 1.5 min |
| {doc}`08_model_comparison` | NUTS and nested sampling, the evidence by two methods, BIC | 30 s |
| {doc}`09_ttvs_and_functions` | transit-timing variations, an extra likelihood term, an RV function | 2 min |
| {doc}`10_many_fits` | a transmission spectrum with `osiris.fit_many` | 1 min |
| {doc}`11_asymmetric_transits` | morning and evening limbs (catwoman): limb depths, the time of transit, against a circular planet | 13 min |

```{toctree}
:hidden:
:maxdepth: 1

01_transit
02_radial_velocities
03_joint_fit
04_gaussian_processes
05_eclipse_phase_curve
06_physical_phase_curves
07_eclipse_mapping
08_model_comparison
09_ttvs_and_functions
10_many_fits
11_asymmetric_transits
```
