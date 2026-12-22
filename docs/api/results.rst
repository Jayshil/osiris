Results
=======

.. autoclass:: osiris.fit
   :members: values, summary, derived_samples, report, diagnostics, posteriors, noise, residuals,
             rv_noise, rv_residuals, model_comparison, plots, phase_curve,
             phase_curve_samples, planet_map, temperature_map, thermal_map_datasets, select_eigenmap, eigen_reference, load,
             evaluator
   :inherited-members:

Models of a fit
---------------

``results.lc`` and ``results.rv``.

.. autoclass:: osiris.evaluate.LCModel
   :members: evaluate

.. autoclass:: osiris.evaluate.RVModel
   :members: evaluate
