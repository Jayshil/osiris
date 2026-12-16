# Tutorials (notebooks)

The tutorials are Jupyter notebooks, stored **with their outputs**: the
documentation build does not run them (`nb_execution_mode = 'off'` in
`docs/conf.py`), so Read the Docs needs no long sampler runs.

After changing osiris or a notebook, execute it again from this folder and
commit the result:

    jupyter nbconvert --to notebook --execute --inplace 01_transit.ipynb

Each notebook writes its fits to `fits/` here (ignored by git). A notebook run
a second time loads its saved fits instead of sampling; delete `fits/<name>`
to sample again (needed when you change a fit's sampler options).

The notebooks import the synthetic-data helpers of `examples/simulate.py`.
