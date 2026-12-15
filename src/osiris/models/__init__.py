"""The models of osiris in JAX: orbits, planets (transits, eclipses, phase curves),
eclipse maps, GP kernels, systematics, and the full model and likelihood
(:class:`JaxModel`)."""
from .model import JaxModel  # noqa: F401

__all__ = ['JaxModel']
