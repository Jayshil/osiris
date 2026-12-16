# Eclipse maps

Tutorial: {doc}`/tutorials/07_eclipse_mapping`. Script:
[`examples/06_eclipse_map.py`](https://github.com/Jayshil/osiris/blob/main/examples/06_eclipse_map.py), a
synthetic eclipse of a planet with an eastward hot spot, fitted with eigenmaps.

During ingress and egress the star covers the planet's disk slice by slice, so
the shape of the eclipse carries the map of the planet's dayside; the phase
curve carries its longitudinal structure. osiris models the planet as a
spherical-harmonic map (starry's exact occultation, in JAX) and fits it with
the rest of the model. A map replaces the `fp_`/phase-curve priors of its
planet: it is the eclipse and the phase curve.

```python
dataset = osiris.load(priors=priors, t_lc=..., y_lc=..., yerr_lc=...,
                      planet_map=osiris.EigenMap(lmax=2))         # planet p1
# or planet_map={'p1': osiris.EclipseMap(lmax=2)}
```

The map is used for every instrument that its priors name; with limb-darkening
priors as well, the instrument gets the transit and the map.

## Pixel maps: `EclipseMap`

The free parameters are pixel values (planet flux per pixel, in units of the
stellar flux) at `npix` points of a Fibonacci grid; the harmonic map is a
least-squares fit through them. One prior `pix_p1` covers every pixel
(`pix0_p1`, `pix1_p1`, ... for one each). Pixel priors are yours (there is no
default); log-normal priors work well:

```python
priors['pix_p1'] = ('lognormal', [3e-3, 3e-3])     # mean and sd of each pixel
em = osiris.EclipseMap(lmax=2, positive='pixels')  # or 'grid', 'reject'
```

Positivity: `'pixels'` (default) keeps the pixels positive through their
priors; the map between pixels can still dip below zero (`map_negfrac` in the
summary). `'grid'` adds a steep penalty for maps negative on a 3-degree grid.
`'reject'` drops posterior draws whose map is negative anywhere.

## Eigenmaps: `EigenMap`

The free parameters are the uniform-map flux `fmap_p1` and the weights
`eig1_p1 ... eigN_p1` of the `N` eigenmaps whose light curves carry the most
signal (Rauscher et al. 2018). One prior `eig_p1` covers every weight:

```python
priors.update({'fmap_p1': ('uniform', [0., 0.02]), 'eig_p1': ('normal', [0., 3e-3])})
em = osiris.EigenMap(lmax=2, ncomp=None)           # None: all (lmax + 1)^2 - 1
```

The eigenmaps are computed at a reference orbit. By default osiris finds it
when the fit starts (the posterior maximum of a control model with all
harmonics free) and stores the basis with the fit; `reference={'b_p1': ...}`
gives it yourself. The orbit can still be fitted with the map.

`positive='reject'` (the default for eigenmaps) samples without a constraint
and then keeps only the draws whose map is positive on a 2-degree grid: exactly
the posterior with a positivity prior. The fit reports the fraction kept (run
longer chains if it is small), and the nested-sampling and importance-sampling
`ln Z` are corrected for the fraction of prior maps that are positive.

Choose `lmax` and `N` by BIC:

```python
results.select_eigenmap(lmax=(1, 2, 3), ncomp=None)   # table sorted by BIC
```

## Is there a map in the data?

`uniform_eclipse=True` gives a control model: the same map freedom for the
phase curve, but the eclipse of a uniformly bright disk. Compare the two fits
by their evidence or BIC: the eclipse shape carries spatial information only if
the map fit wins.

## Results

```python
mp = results.planet_map()           # osiris.maps.MapPosterior
mp.summary()                        # hot-spot longitude and latitude, day and night flux, ...
mp.median_map(), mp.sd_map()
mp.temperature_maps(wave=4.5, teff_star=4400.)   # brightness temperatures (micron, K)
```

The summary of the fit has the same rows (`hotspot_lon_p1_deg`, `fday_p1_ppm`,
`map_min_p1_ppm`, ...). Plots:

```python
plots = results.plots()
plots.plot_map(what='median')        # 'median', 'sd', 'snr', 'temperature', 'temperature_sd'
plots.plot_map_summary()             # map, uncertainty, profiles
plots.plot_disk()                    # the disk at several phases
plots.plot_hotspot()                 # posterior of the hot-spot position
plots.plot_lon_profile()             # latitude-averaged brightness against longitude
plots.plot_eclipse_signal('LRS')     # the map's eclipse minus a uniform disk's
```

## Practical notes

- Occultations are computed only in windows around each eclipse (`margin`
  minutes plus the prior widths of `t0` and `P`); draws that move an eclipse out
  of its window are rejected.
- Log-uniform priors on many pixels cannot be sampled well; use log-normal or
  uniform priors.
- With few eigenmaps (e.g. N = 4) the latitudes are fixed by the basis: the
  data constrain longitudes much better than latitudes.
