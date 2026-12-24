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
| `sampler_state.pkl` | the final state of the NUTS chains, from which `extend=True` continues |
| `checkpoint.pkl` | while a run is unfinished |
| figures | when plots are saved |

## Running the same fit again

The fingerprint of a fit is a hash of the data, regressors, priors, limb-darkening
laws, supersampling, functions of your own, maps and model options (`ecclim`,
`light_travel_delay`, `ta`, ...). Calling `fit` on a folder:

- with the same fingerprint and a finished run of the same sampler: the results
  are loaded, nothing is sampled (whatever the sampler options: a warning names those
  that differ, and `fit.json` keeps the options of the run; `extend=True` for
  more draws, below; delete or `overwrite=True` to sample again);
- with the same fingerprint and a finished run of another sampler: a `RuntimeError`;
  use one folder per sampler, or `overwrite=True` to delete the earlier run;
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

(more-draws)=
## More draws from a finished run

When a finished NUTS run has too few effective samples, continue it:

```python
results = dataset.fit(sampler='blackjax-nuts', nsamples=4000, extend=True)
```

- `nsamples` is the **total** number of draws per chain, the earlier ones included: a run
  of 1000 gets 3000 more here. Running the same line again loads the 4000 draws and
  samples nothing.
- The chains go on from their last states with their step sizes and mass matrices: no new
  search for the maximum and no new warmup. The result has exactly the draws that a single
  run with `nsamples=4000` would have given (on the same device).
- Sampler options you leave out are those of the run. Only `nsamples`, `progress` and
  `checkpoint_every` may change; others raise an error. `sampler` must be the run's.
- Checkpoints work as in any run: after an interruption, run the same line again. The
  earlier draws stay in the folder until the longer run is finished.
- Without a finished run in the folder, `extend=True` is an ordinary fit, so it can stay in
  a script.
- The posterior, summary, diagnostics and derived draws are written again.
  `noise.ecsv`, `rv_noise.ecsv`, `model_comparison.json` and figures are not: call those
  methods again.

How many draws? The effective sample size grows about in proportion to `nsamples`, so aim
for the present `nsamples` times 400 / (smallest ESS), and some margin.

More draws help when the chains agree (R-hat below about 1.01) and only the ESS is low.
They do not repair a warmup that was too short or chains in different modes (high R-hat:
the early draws stay in the posterior), nor divergences: fit again with other options or
priors ({doc}`troubleshooting`).

`extend=True` needs `out_folder`, a NUTS sampler, and the jax, blackjax and numpyro versions
that made the run. A fit from {func}`osiris.fit_many` is extended by itself, with its own
`dataset.fit(..., extend=True)`: a valid continuation of its chains, though not the same
draws as a longer `fit_many` run (which makes its random keys differently).

### Runs without a sampler state

Runs of earlier osiris versions have no `sampler_state.pkl`, and one written with other
library versions cannot be read. Start a second run from the last draws of the first, with
a short warmup, and join them:

```python
import os, shutil
import numpy as np
from osiris.results import JaxResults

a = osiris.fit.load('run1').results
# dataset2: the same data and priors with out_folder='run2'. Give the other options of run 1 too.
r2 = dataset2.fit(sampler=a.sampler, nchains=a.nchains, nwarmup=200, nsamples=3000,
                  init=a.samples[:, -1, :], seed=1)      # a seed other than run 1's
b = r2.results

def join(u, v):
    return np.concatenate([u, v], axis=1)

stats = {k: b.stats[k] if k == 'step_size' else join(a.stats[k], b.stats[k]) for k in b.stats}
both = JaxResults(b.sampler, b.names, join(a.samples, b.samples), join(a.loglike, b.loglike), stats,
                  settings=b.settings, start=a.start,
                  timing={k: a.timing[k] + b.timing[k] for k in b.timing})
os.makedirs('merged')
for f in ('fit.json', 'inputs.npz', 'priors.json'):
    shutil.copy(os.path.join(r2.out_folder, f), 'merged')
both.save('merged')
results = osiris.fit.load('merged')
```

`run2` can be extended from then on; `merged` cannot.

## Reloading

```python
results = osiris.fit.load('my_fit')
```

rebuilds the model from `inputs.npz` and `priors.json` without your data
files or the dataset object. Pass your non-linear functions and
`extra_loglikelihood` again if the fit had them: only their source code is
stored, and a function that differs from the fitted one gives a warning.
