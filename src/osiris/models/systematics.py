"""Systematics models of osiris fits besides the linear model and GPs.

:func:`ramp_terms` and :class:`ExpRamp`: multiplicative exponential ramps,
switched on by their priors. :func:`_describe_function` identifies your
non-linear functions by their source and stored values (fingerprints of fits).

Ported from jstark ``jstark/fitting/fit.py`` (commit 4b13bd2).
"""
import functools
import hashlib
import inspect
import re

import numpy as np

__all__ = ['ExpRamp', 'ramp_terms']


_RAMP = re.compile(r'ramp(amp|tau)(\d*)')


def ramp_terms(priors, inst):
    """The exponential-ramp terms of dataset ``inst`` from its priors (decision D9).

    Returns ``(terms, problems)``: ``terms`` is a list of ``(amplitude prior name,
    timescale prior name)``, one per term in order (a term given by one of its two
    priors gets ``rampamp<k>_<inst>`` or ``ramptau<k>_<inst>`` for the other, which
    then has no prior); ``problems`` lists what else is wrong with the ramp priors (the
    unnumbered and numbered forms mixed, gaps in the numbering, a term named twice). A prior applies to
    ``inst`` when ``inst`` is one of the parts after the first ``_``
    (``ramptau_V1_V2`` is shared by ``V1`` and ``V2``).
    """
    found = {}                                  # (number or None, 'amp'/'tau') -> [names]
    for k in priors:
        parts = k.split('_')
        m = _RAMP.fullmatch(parts[0])
        if m is None or inst not in parts[1:]:
            continue
        num = int(m.group(2)) if m.group(2) else None
        found.setdefault((num, m.group(1)), []).append(k)
    if not found:
        return [], []
    problems = []
    for key, names in found.items():
        if len(names) > 1:
            problems.append(f'{inst}: several ramp priors for one term ({", ".join(names)}).')
    nums = sorted({n for n, _ in found}, key=lambda n: -1 if n is None else n)
    if None in nums and len(nums) > 1:
        problems.append(f'{inst}: unnumbered ramp priors (rampamp_/ramptau_) mixed with numbered '
                        'ones (rampamp1_, ramptau1_, ...); use one form.')
    numbered = [n for n in nums if n is not None]
    if numbered and numbered != list(range(1, len(numbered) + 1)):
        problems.append(f'{inst}: ramp terms must be numbered 1, 2, ... without gaps '
                        f'(got {numbered}).')
    terms = []
    for n in nums:
        sfx = '' if n is None else str(n)
        amp, tau = found.get((n, 'amp')), found.get((n, 'tau'))
        if amp is None:
            amp = [f'rampamp{sfx}_{inst}']
        if tau is None:
            tau = [f'ramptau{sfx}_{inst}']
        terms.append((amp[0], tau[0]))
    return terms, problems


class ExpRamp:
    """Multiplicative exponential ramp ``1 + sum_k A_k exp(-x / tau_k)`` of one dataset.

    ``x`` is the time since the first point of the dataset (days). The terms come
    from the priors (decision D9): ``rampamp_<ds>`` and ``ramptau_<ds>`` for one
    term, or ``rampamp1_<ds>``, ``ramptau1_<ds>``, ``rampamp2_<ds>``, ... for any
    number (:func:`ramp_terms`). NumPy version, for tests and plots; the fitted
    model is :class:`osiris.models.JaxModel`.
    """

    def __init__(self, name, priors):
        self.name = name
        self.terms, problems = ramp_terms(priors, name)
        if problems:
            raise ValueError(' '.join(problems))

    @property
    def nterms(self):
        return len(self.terms)

    def names(self):
        return [k for term in self.terms for k in term]

    def neutral(self):
        """Parameter values that make the ramp 1 (used to plot planet-only models)."""
        return {a: 0. for a, _ in self.terms}

    def __call__(self, x, pv):
        r = np.ones_like(np.asarray(x, float))
        for a, tau in self.terms:
            r = r + pv[a] * np.exp(-np.asarray(x, float) / pv[tau])
        return r


def _describe_function(f):
    """``(name, text)`` identifying a function: its source code and simple stored values."""
    def values(x):
        if isinstance(x, np.ndarray):
            return hashlib.sha1(np.ascontiguousarray(x).tobytes()).hexdigest()
        if isinstance(x, (list, tuple)):
            return [values(i) for i in x]
        if isinstance(x, dict):
            return {str(k): values(v) for k, v in sorted(x.items(), key=lambda i: str(i[0]))}
        if callable(x):
            return list(_describe_function(x))
        return repr(x) if isinstance(x, (str, bytes, int, float, bool, type(None), np.generic)) \
            else type(x).__name__
    if isinstance(f, functools.partial):
        name, text = _describe_function(f.func)
        return name, text + repr(values([f.args, f.keywords]))
    target = f if inspect.isroutine(f) else type(f)
    name = getattr(target, '__qualname__', type(f).__name__)
    try:
        text = inspect.getsource(target)
    except (OSError, TypeError):               # e.g. defined in an interactive session
        code = getattr(f, '__code__', None)
        text = repr((code.co_code, code.co_consts, code.co_names)) if code is not None else ''
    extra = []
    if inspect.isfunction(f):
        extra = [f.__defaults__, f.__kwdefaults__] + [c.cell_contents for c in f.__closure__ or ()]
        extra = [e for e in extra if e is not None]
    elif not inspect.isroutine(f):
        extra = [vars(f)] if hasattr(f, '__dict__') else []
    return name, text + (repr(values(extra)) if extra else '')
