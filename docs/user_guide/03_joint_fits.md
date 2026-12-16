# Joint transit and RV fits

Tutorial: {doc}`/tutorials/03_joint_fit`. Script:
[`examples/03_joint_transit_rv.py`](https://github.com/Jayshil/osiris/blob/main/examples/03_joint_transit_rv.py).

Give light curves and radial velocities to the same `load`: parameters with the
same name are one parameter. The orbit (`P_p1`, `t0_p1`, `ecc_p1`, `omega_p1` or
their other parametrisations) is then shared by the transit and the Keplerian:

```python
dataset = osiris.load(priors=priors,
                      t_lc={'TESS': t_lc}, y_lc={'TESS': y_lc}, yerr_lc={'TESS': e_lc},
                      t_rv={'CORALIE': t_rv}, y_rv={'CORALIE': y_rv}, yerr_rv={'CORALIE': e_rv},
                      out_folder='fit_03')
results = dataset.fit()
```

An instrument is either a light curve or an RV instrument: use different names.
Light-curve jitters are in ppm, RV jitters in the units of the RVs.

## The stellar density

`rho` (kg/m³) instead of `a_p1`, `a_p2`, ... gives every planet's a/R* from its
period (Kepler's third law). With several transiting planets it ties their
transit durations together; with a spectroscopic density as its prior, it
constrains the eccentricity through the transit duration. The summary gives the
derived `a_p1` of each planet.

## Everything else

`results.lc` and `results.rv` evaluate the two kinds of data; `results.plots()`
has the light-curve and the RV plots; `results.summary()` has one row per
parameter, whichever data constrain it.
