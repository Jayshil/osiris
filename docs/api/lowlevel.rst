Lower level
===========

The model, priors, samplers and draws behind :class:`osiris.load` and
:class:`osiris.fit`, for using them directly: e.g. to compute the log-likelihood and its
gradient with JAX, or to run a sampler on a model you built yourself.

Model
-----

.. autoclass:: osiris.models.JaxModel
   :members: log_likelihood, log_density, params, components, rv_components,
             planet_model, planet_phase_curve, phase_curve_parameters, geometry,
             derived_samples

Priors
------

.. autoclass:: osiris.distributions.PriorSet

Samplers
--------

.. autofunction:: osiris.samplers.run_sampler

Draws
-----

.. autoclass:: osiris.results.JaxResults
   :members: posteriors, flat, diagnostics, report, save, load

Evidence
--------

.. automodule:: osiris.evidence
   :members:
