# Eclipses and phase curves

Tutorial: {doc}`/tutorials/05_eclipse_phase_curve`. Script:
[`examples/05_eclipse_phase_curve.py`](https://github.com/Jayshil/osiris/blob/main/examples/05_eclipse_phase_curve.py),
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
| limb darkening and the priors of a physical model (below) | transit, eclipse and that phase curve (no `fp_` needed) |

`dataset.models` shows what each instrument got. Eclipse and phase-curve
priors are per planet and instrument: `fp_p1` for all instruments,
`fp_p1_MIRI` for one; `C1_p1_MIRI`, `phaseoffset_p1_MIRI` likewise.

Any of these may go with an asymmetric (catwoman) transit, `p1_`/`p2_`/`phi_` priors
instead of `p_` ({doc}`01_transits`): the transit is then the two semicircles, and the
eclipse and the phase curves use the circle of the same area, `sqrt((p1² + p2²) / 2)`.

## Physical phase curves

Tutorial: {doc}`/tutorials/06_physical_phase_curves`. Script:
[`examples/09_physical_phase_curves.py`](https://github.com/Jayshil/osiris/blob/main/examples/09_physical_phase_curves.py).

Reflection and thermal-emission models, switched on by their priors as in
juliet. Each one gives the planet's flux relative to the star; the
light curve is `transit x (1 + F_planet x visible fraction)`, with
`F_planet` the sum of all the instrument's phase curves (they add, e.g. a
kelp thermal curve and a Lambertian reflection). They need limb-darkening
priors (a transit) and, unless a sinusoidal or Cowan & Agol term is also
there, no `fp_` prior: the eclipse depth is the model's flux at the eclipse.

| model | priors (`_p1` or `_p1_<instrument>`) | what |
| --- | --- | --- |
| Lambertian (Deline et al. 2022, as juliet) | `aglambert` | geometric albedo `A_g` of a Lambert sphere: `A_g (Rp/r)^2 [sin z + (pi - z) cos z] / pi`, with the orbit's true anomaly, inclination and distance (eccentric orbits too) |
| kelp homogeneous reflection (Heng, Morris & Kitzmann 2021) | `singlescat`, `g` | single-scattering albedo `omega` in [0, 1) and Henyey-Greenstein asymmetry `g` in (-1, 1) of a uniform atmosphere |
| kelp inhomogeneous reflection | `agkelp`, `w0`, `wp`, `x1`, `x2` (or `x1prime`, `x2prime` = sin x; or `wa`, `wb` and `y1`, `y2`; or `gkelp` instead of `agkelp`, see below) | geometric albedo (or the asymmetry factor `g` in (-1, 1)); single-scattering albedos `w0` and `w0 + wp` outside and inside the band of longitudes `x1 <= x2` (degrees, 0 = substellar; kelp's sign, see below) |
| kelp thermal (Morris et al. 2022) | `cml11`, `hotspotoff`, `wdrag`, `alpha`, `fprime`, and `teff` | the temperature map `T = f' T_eff a^-1/2 (1 + h_11)` from Hermite functions: amplitude `C_11`, hot-spot offset (degrees; kelp's sign, see below), drag frequency, `alpha`, greenhouse factor `f'` |
| Hu et al. (2015) | `abond`, `epsilon`, `fgreen`, and `teff`; optional `tcond` (or `tcfrac`), `kappa`; or `ra`, `rb`, `tcfrac` instead of `abond`, `kappa` (see below) | thermal emission of the rotating photosphere of Cowan & Agol (2011) (Bond albedo, radiative/advective time ratio `epsilon`, positive = eastward winds, greenhouse factor) and Lambertian reflection with reflectivity `r0 = A_B`; with `tcond` (condensation temperature, K) and `kappa = r1/r0`, the dayside colder than `tcond` reflects `r0 + r1` (clouds), the rest `r0`, with `A_B` kept as given; `tcfrac` in [0, 1] puts `tcond` within the dayside temperatures |
| Hu et al. reflection alone | `refl0`, `refl1`, `xi1`, `xi2` | reflectivities `r0` everywhere and `r0 + r1` outside the band `xi1 <= xi2` (degrees, positive = east) |

Hu et al.'s model is complete on its own: it already has the reflected light
(the cloud band from `tcond` and `kappa`, whose edges and reflectivities it
derives) and the thermal emission. Do not add `refl0`, `refl1`, `xi1`,
`xi2` to it, nor another physical model for the same planet and instrument:
`load` refuses that, since the reflection or the emission would be counted
twice. The other models can be added together (e.g. a Lambertian reflection
and kelp's thermal emission).

With `abond`, `kappa` and `tcond` the clouds are allowed only where
`r0 + r1 <= 1` (elsewhere the likelihood is -inf), and `tcond` changes the
model only while it lies between the coolest and the hottest dayside
temperatures: beyond them the dayside is all clear or all cloudy, which is the
model without clouds, with `tcond` and `kappa` free. NUTS meets both as
divergences and slow, long trajectories. Two options remove them:

- `tcfrac` in [0, 1] instead of `tcond`: `tcond = T_min + tcfrac (T_max - T_min)`,
  with `T_min`, `T_max` the dayside's coolest and hottest temperatures (of
  `T0 P(xi)`, `-90 <= xi <= 90` degrees), so every `tcfrac` in (0, 1) gives a
  partial cloud band. The band then depends on `epsilon` and `tcfrac` alone
  (`T0` cancels), not on `A_B`. Reported: `hu_tcond_...` (K).
- `ra`, `rb` in [0, 1] instead of `abond`, `kappa` (with `tcfrac`): the
  reflectivities `r0 + r1 = sqrt(ra)`, `r0 = sqrt(ra) rb` (as `wa`, `wb` above:
  with uniform [0, 1] priors, uniform over `r0, r1 >= 0, r0 + r1 <= 1`), and the
  Bond albedo from them, `A_B = r0 + (2/3) r1 q'` (Hu et al.'s Eq. 11, `q'` the
  band's phase integral). Every draw is allowed. Reported: `hu_abond_...`,
  `hu_kappa_...`. With `tcond` the band depends on `A_B` (through `T0`), which
  follows from the band: `A_B` can have several solutions, and `load` refuses
  `ra`, `rb` with `tcond`.

The clouds cover the dayside where `T0 P(xi) < tcond`. That is usually the
two terminators, but the dayside is coldest a little downwind of the morning
terminator (2 degrees at |`epsilon`| = 1, 15-18 for |`epsilon`| of 15 or more): a `tcond`
just below the temperature at the terminator leaves a clear strip there, with a
cloud strip beyond it (`tcfrac` below 0.03-0.04 for `epsilon` of 15 or more). osiris
keeps both strips (`osiris.models.phasecurves.hu_cloud_intervals`), so the model
changes continuously with `tcond`; `hu_xi1_...`, `hu_xi2_...` are the edges of the
clear band around the hottest point.

As in Hu et al. (Sect. 3.3), `tcond` is compared with `T0 P(xi)`, the temperature without
the greenhouse factor `fgreen` (which only scales the thermal emission). They caution
that the clouds may lie deeper and hotter: compare the range from `tcond` to
`fgreen` x `tcond`, not `tcond` alone, with the condensation curves of cloud species
(1480-1730 K for their Kepler-7 b). The same holds for the reported `hu_tcond_...`.

`epsilon` sets the direction of the winds, and the model is singular at
`epsilon = 0`, where the coolest dayside point moves from one terminator to the
other: a prior that includes 0 gives divergences when trajectories cross it, even
if the posterior is far from it. Give `epsilon` one sign (e.g. uniform from 1 to
100 for eastward winds), and fit the other sign separately if needed.

So Hu et al.'s model takes `abond` (no clouds), `abond`, `kappa`, `tcond`,
`abond`, `kappa`, `tcfrac`, or `ra`, `rb`, `tcfrac`, each with `epsilon`,
`fgreen` and `teff`. A uniform `tcfrac` and a uniform `tcond` are different
priors, and so are uniform `ra`, `rb` and uniform `abond`, `kappa`.

kelp's inhomogeneous model allows only `w0 + wp <= 1` and `x1 <= x2`: elsewhere
the likelihood is -inf, a wall that NUTS hits as divergences when the posterior
is near it (e.g. a bright region with `w0 + wp` close to 1). Two Kipping (2013)
style parametrisations, as in kelp's documentation, keep every draw allowed:

- `wa`, `wb` in [0, 1] instead of `w0`, `wp`: `w0 + wp = sqrt(wa)`,
  `w0 = sqrt(wa) wb`;
- `y1`, `y2` in [0, 1] instead of `x1`, `x2` (or `x1prime`, `x2prime`):
  `sin x2 = 2 sqrt(y2) - 1`, `sin x1 = 2 sqrt(y2) y1 - 1`.

With uniform [0, 1] priors they are uniform over the allowed triangles
(`w0, wp >= 0, w0 + wp <= 1`; `-1 <= sin x1 <= sin x2 <= 1`, i.e. uniform in the
projected area): the prior of independent uniform `w0`, `wp` (`x1prime`,
`x2prime` on (-1, 1)) with the constraint, without the wall, and with no
longitude that the band must contain. The two groups are independent (e.g.
`wa`, `wb` with `x1prime`, `x2prime`), but one group takes one parametrisation.
The summary then also reports `kelpinh_w0_p1_<instrument>`, `kelpinh_wp_...` and
`kelpinh_x1_p1_<instrument>_deg`, `kelpinh_x2_..._deg`; `osiris.models.phasecurves.albedos_from_kipping` and
`longitudes_from_kipping` (radians) convert posterior samples.

The model also needs the asymmetry factor `g` of its Henyey-Greenstein phase
function, which kelp derives from the geometric albedo `agkelp`. Only albedos
above the value of `g = 1` (which depends on `w0`, `wp`, `x1`, `x2`) have a `g`:
below it the likelihood is -inf again, and near it a narrow range of `agkelp`
spans a wide range of `g`. A prior on `gkelp` (the asymmetry factor, in (-1, 1))
instead of `agkelp` samples `g`, as Heng, Morris & Kitzmann (2021) did, with
`agkelp` from it (`osiris.models.phasecurves.ag_from_g`; reported as
`kelpinh_Ag_...`): every `g` gives an allowed albedo. Give one of the two: a
uniform `agkelp` and a uniform `gkelp` are different priors (a uniform `agkelp`
gives little weight to forward scattering, `g` near 1). With `gkelp`, `wa`, `wb`
and `y1`, `y2` no prior draw has a -inf likelihood.

`teff` (the star's effective temperature, K) is one prior for all planets.
The thermal models need the instrument's bandpass, as wavelengths in metres
and their transmission:

```python
dataset = osiris.load(priors=priors, t_lc=t, y_lc=f, yerr_lc=e,
                      filters={'CHEOPS': (wavelength_m, transmission)})
```

Conventions:

- the phase angle of the kelp and Hu et al. models is the circular one,
  `2 pi (t - t0e) / P - pi`, with `t0e` the time of transit for the eclipse
  time (as juliet: these models assume a circular orbit seen edge-on; an
  eccentric orbit gets a warning). The Lambertian uses the true orbit.
- signs: the summary's `pcoffset` is positive for a maximum before the eclipse
  (the eastern hemisphere faces the observer then). Hu et al.'s `epsilon > 0`
  (eastward winds) and `xi1`, `xi2 > 0` are east. kelp's `hotspotoff` and
  `x1`, `x2`, with kelp's functions called as juliet calls them, have the
  opposite sign: `hotspotoff_p1 = 20` puts the maximum about 20 degrees
  *after* the eclipse (`pcoffset` about -20), and a bright band at
  `x1, x2 > 0` brightens the phase curve after the eclipse.
- parameters outside a model's range (`x1 > x2`, `w0 + wp > 1`, an `A_g` no
  `g` can give, `r0 + r1 > 1`) have zero likelihood.
- the summary gives, per planet and instrument, the dayside and nightside
  fluxes, the maximum, minimum and amplitude (ppm) and the longitudes of
  maximum and minimum (degrees) of the total phase curve, and each model's
  albedos: `lambert_Ab_p1_CH` (`3/2 A_g`), `kelp_Ag_...`, `kelp_q_...`,
  `kelp_Ab_...` (geometric albedo, phase integral, spherical albedo),
  `kelpinh_g_...` (`kelpinh_Ag_...` with `gkelp`), `kelpinh_q_...`, `kelpinh_Ab_...`, `hu_Ag_...` (with
  clouds also `hu_r0_...`, `hu_r1_...`, `hu_xi1_..._deg`, `hu_xi2_..._deg`; with
  `tcfrac` `hu_tcond_...`; with `ra`, `rb` `hu_abond_...`, `hu_kappa_...`),
  `hurefl_Ag_...`, `hurefl_Ab_...`. For kelp's thermal emission: `kelpth_Ab_...` and
  `kelpth_eps_...`, the Bond albedo and heat redistribution efficiency of its
  temperature map (below). `results.phase_curve_samples('p1', 'CH')`
  gives the phase curves of posterior draws over the orbit.

### kelp's temperature map

kelp's thermal model is a temperature map, `T = f' T_eff a^-1/2 (1 + h_11)`. The
summary derives from it, as kelp's `Model.albedo_redist` does:

- the Bond albedo, from the energy balance of a planet without internal heat:
  `A_B = 1 - (a/R*)^2 int T^4 dOmega / (pi T_eff^4) = 1 - f'^4 int (1 + h_11)^4 dOmega / pi`.
  A uniform map with `f' = 2^-1/2` gives 0. Because `(1 + h_11)^4` averages to more
  than 1, a map with a hot spot and `f' = 2^-1/2` gives `A_B < 0`: the map radiates
  more than the planet absorbs. The value is reported as it comes;
- the heat redistribution efficiency `epsilon = <T^4>_night / <T^4>_day`, the
  area-weighted means over the hemispheres centred on the antistellar and substellar
  points: 0 when no heat reaches the nightside, 1 for a uniform planet.

`results.temperature_map('p1')` gives the map for posterior draws
(`osiris.maps.TemperatureMapPosterior`: `maps` in K on a 2-degree grid, and per draw
the hot spot, `tmax`, `tmin`, `Ab`, `eps`), and the map plots show it:

```python
plots = results.plots()
plots.plot_map_summary(save=True)        # median temperature, its s.d., median / s.d.
plots.plot_map(what='median', projection='rect')
```

Longitudes are positive east, as for eclipse maps: kelp's `hotspotoff_p1 = 20` puts
the hot spot at longitude -20. With kelp thermal curves in several datasets, give
`instrument=`. A planet with an eclipse map shows that map instead. `plot_disk`,
`plot_hotspot` and `plot_lon_profile` need an eclipse map.

Differences from juliet and kelp (the models agree with juliet's Lambertian
and kelp homogeneous reflection to 1e-8 of the flux in the tests):

- kelp's inhomogeneous model is normalised by its maximum over the whole orbit
  (kelp: over the observed phases, so the model depended on the sampling).
- the thermal integral is Gauss-Legendre over the visible hemisphere, exact to
  1e-7; juliet's default 75 x 5 kelp grid is off by about 1e-3 of the peak.
  For Hu et al. the integral is split at the terminator, where the temperature
  falls sharply at small `epsilon`: within 4e-5 of the peak for
  `|epsilon| >= 3e-3`, and below 1e-6 at `epsilon = 0`. Between, the
  temperature changes over less than a degree of longitude at the terminators:
  within 2e-4 of the peak at 15 um, 4e-5 at 4.5 um, 1e-6 in the optical.
- the thermal models are computed at 512 phases over the orbit and
  interpolated to the data's phases (no interpolation knots to choose); the
  interpolation adds less than 1e-6 of the peak. The reflection models are
  computed at every phase of the data.
- kelp counts the band twice at exactly full phase (a jump); osiris does not.
  Near the transit osiris avoids kelp's cancellation (1e-9 of the peak).
- kelp's `albedo_redist` takes `epsilon` from the means of `T^4` over its grid points,
  which are uniform in colatitude, so the poles count as much as the equator; osiris
  weights by area (Gauss-Legendre over the sphere). The two differ: 0.36 (osiris)
  against 0.41 (kelp) for `C_11 = 0.18`, `alpha = 0.6`, `omega_drag = 4.5`. `A_B` agrees
  with kelp's to 2e-5.
- the Hu et al. reflection boundaries come from `T0 P(xi)`, without the
  greenhouse factor (the clouds condense where the atmosphere is at its
  radiative-equilibrium temperature).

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
compare fits started in each mode by their evidence ({doc}`07_samplers_evidence`).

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
