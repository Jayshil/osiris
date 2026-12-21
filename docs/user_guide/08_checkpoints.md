# Checkpoints and output folders

## What a folder holds

With `out_folder`, `load` writes the inputs there in juliet's formats
(`lc.txt`, `rvs.txt`, `priors.txt`, regressor files), and `fit` adds:

| file | contents |
| --- | --- |
| `fit.json` | the record: fingerprint, sampler, options, model settings, osiris version |
| `inputs.npz`, `priors.json` | the exact inputs (read by `osiris.fit.load`) |
| `posteriors.npz` | the draws and their log-likelihoods |
| `posteriors.txt` | juliet's `posteriors.dat` table |
| `summary.ecsv`, `sampler_diagnostics.ecsv` | the summary and convergence tables |
| `derived_samples.npz` | the draws of the summary's derived rows |
| `noise.ecsv`, `rv_noise.ecsv`, `model_comparison.json` | when you call those methods |
| `checkpoint.pkl` | while a run is unfinished |
| figures | when plots are saved |

## Running the same fit again

The fingerprint of a fit is a hash of the data, regressors, priors, limb-darkening
laws, supersampling, functions of your own, maps and model options (`ecclim`,
`light_travel_delay`, `ta`, ...). Calling `fit` on a folder:

- with the same fingerprint and a finished run of the same sampler: the results
  are loaded, nothing is sampled (whatever the sampler options; delete or
  `overwrite=True` to sample again);
- with a different fingerprint: a `RuntimeError` (a folder holds one fit); use
  another folder, or `overwrite=True` to delete the earlier fit's files;
- with an unfinished run of the same options: the run continues from its
  checkpoint.

## Checkpoints

Long runs save their state every `checkpoint_every` seconds (600 by default;
`None` switches it off) and when you press Ctrl-C. Run the same script again and
the sampler continues where it stopped; a resumed NUTS or nested-sampling run
gives the same draws as an uninterrupted one on the same device. Only
`progress`, `checkpoint_every` and (nested sampling) `max_steps` may change on
resume; other changed options raise an error, so a checkpoint is never mixed
with a different run. Checkpoints are written atomically (a temporary file,
then a rename), so a crash while saving does not corrupt them.

NUTS warmup is one compiled call and is not split: a run interrupted during
warmup starts its warmup again.

## Reloading

```python
results = osiris.fit.load('my_fit')
```

rebuilds the model from `inputs.npz` and `priors.json` without your data
files or the dataset object. Pass your non-linear functions and
`extra_loglikelihood` again if the fit had them: only their source code is
stored, and a function that differs from the fitted one gives a warning.
