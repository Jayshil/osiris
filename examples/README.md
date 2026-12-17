# osiris examples

Each script makes synthetic data (with [`simulate.py`](simulate.py), from osiris's
own model functions), fits it and saves tables and figures in `output/<name>/`.
Run them from this folder, e.g. `python 01_transit.py`. Times on a laptop CPU
(Apple M-series):

| script | what | time |
| --- | --- | --- |
| [`01_transit.py`](01_transit.py) | transits from two instruments, a linear airmass model, missing-prior suggestions, evaluate, plots, reload | 1 min |
| [`02_radial_velocities.py`](02_radial_velocities.py) | two planets, two spectrographs, offsets, jitters, trend | 15 s |
| [`03_joint_transit_rv.py`](03_joint_transit_rv.py) | one orbit for a light curve and RVs, the stellar density | 3 min |
| [`04_gaussian_processes.py`](04_gaussian_processes.py) | a transit with a Matern GP; RVs with GP hyperparameters shared by two instruments | 2 min |
| [`05_eclipse_phase_curve.py`](05_eclipse_phase_curve.py) | an eclipse with a ramp, a Cowan & Agol phase curve | 2.5 min |
| [`06_eclipse_map.py`](06_eclipse_map.py) | an eigenmap fit of a hot spot, positive maps, BIC selection | 1.5 min |
| [`07_samplers_evidence.py`](07_samplers_evidence.py) | NUTS and nested sampling, ln Z by both, BIC | 30 s |
| [`08_ttvs_and_your_own_functions.py`](08_ttvs_and_your_own_functions.py) | TTVs, an extra log-likelihood term, an RV non-linear function | 1 min |
| [`09_physical_phase_curves.py`](09_physical_phase_curves.py) | an optical phase curve: Lambertian reflection + kelp thermal emission, against Hu et al. (2015); a bandpass, BIC | 7 min |
| [`10_asymmetric_transit.py`](10_asymmetric_transit.py) | an asymmetric (catwoman) transit: morning and evening limbs, their depths and difference, the time of transit from an ephemeris, against a circular planet (evidence) | 3.5 min |

The [tutorials](../docs/tutorials/index.md) run them as notebooks, and the
[user guide](../docs/user_guide/index.md) explains each topic. A second run
of a script loads its saved fits instead of sampling again; delete
`output/<name>` to sample again.
