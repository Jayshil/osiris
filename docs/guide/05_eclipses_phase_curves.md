# 5. Eclipses and phase curves

Script: [`examples/05_eclipse_phase_curve.py`](../../examples/05_eclipse_phase_curve.py),
an eclipse with a detector ramp, and a full-orbit phase curve.

## Which model an instrument gets

As in juliet, the priors decide, per instrument:

| priors of the instrument | model |
| --- | --- |
| limb darkening (`q1_`, `u1_`, ...) | transit |
| `fp_` (eclipse depth) | eclipse: `1 + fp x visible fraction` |
| both | transit and eclipse: `transit x (1 + fp x visible fraction - fp)` (flat outside the eclipse) |
| both, and `phaseoffset_` | ... with juliet's sinusoidal phase curve |
| both, and `C1_`, `D1_` (and `C2_`, `D2_`) | ... with a Cowan & Agol (2008) phase curve; missing `C2`, `D2` count as 0 |

`dataset.models` shows what each instrument got. Eclipse and phase-curve
priors are per planet and instrument: `fp_p1` for all instruments,
`fp_p1_MIRI` for one; `C1_p1_MIRI`, `phaseoffset_p1_MIRI` likewise.

## The eclipse time

Give `t_secondary_p1` a prior, or fit with `light_travel_delay=True` and
`stellar_radius` (R*/Rsun): the eclipse time then follows from the orbit, and
the light-travel time across the orbit is applied (as juliet).

```python
results = dataset.fit(light_travel_delay=True, stellar_radius=0.95)
```

NUTS does not jump between separated modes: if the eclipse time is uncertain
by more than about an eclipse duration, separate solutions (or an inverted
eclipse) can trap chains. Narrow `t_secondary` from independent information, or
compare fits started in each mode by their evidence ([chapter 7](07_samplers_evidence.md)).

## Ramps and other systematics

JWST-like ramps at the start of a visit:

```python
priors.update({'rampamp_NRS': ('uniform', [0., 0.01]),
               'ramptau_NRS': ('loguniform', [1e-3, 0.2])})     # days
```

multiply the model by `1 + A exp(-(t - t_first) / tau)`. Two terms:
`rampamp1_NRS`, `ramptau1_NRS`, `rampamp2_NRS`, `ramptau2_NRS`. A long `tau`
is degenerate with linear trends and phase curves: if it runs to the top of its
prior, cap it (e.g. log-uniform from two cadences to 0.1 day). Linear models,
GPs and functions of your own combine with ramps as in juliet: the
deterministic model is `(planet + linear) x ramp`, then times or plus your
function.

## Results

The summary has the eclipse depths in ppm (`fp_p1_MIRI_ppm`) and, for Cowan &
Agol phase curves, the nightside flux, the maximum and minimum, the
peak-to-peak amplitude (ppm) and the phase offsets of the maximum and minimum
(degrees, positive = eastward): `pcoffset_p1_MIRI_deg`, ... The samples are in
`results.phase_curve('_p1_MIRI')`.

`plots.phase_folded_lc()` shows the transit, eclipse and phase-curve panels of
each instrument, with ramps, linear models, GPs and your functions divided out.
Its y-limits include the binned points, so a shallow eclipse stays visible.
