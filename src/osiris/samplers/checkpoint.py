"""Checkpoints of unfinished JAX sampler runs (save and resume).

A run with a folder writes ``checkpoint.pkl`` there every
``checkpoint_every`` seconds (and when interrupted with Ctrl-C):

* ``blackjax-nss``: the live points, the evidence integrator, the dead
  points so far and the random key (any step);
* ``blackjax-smc``: the particles, their weights and temperature, the step
  size, the record of the steps so far and the random key (any step);
* ``blackjax-nuts``, ``numpyro-nuts``: the starting points and whitening
  once found, the adapted state after the warmup, then the draws so far
  and the chain states after every chunk of draws (the warmup itself is
  one compiled call and is not split).

The next run of the same fit with the same sampler options continues from
it and gives the same draws as an uninterrupted run (on the same device).
``progress`` and ``checkpoint_every`` may change between the runs (and
``max_steps`` of blackjax-nss and blackjax-smc); other changes raise an error. The file is
removed when the run finishes. It holds the sampler states as pickled
pytrees, so it is tied to the jax, blackjax and numpyro versions.

A finished NUTS run leaves ``sampler_state.pkl`` (:func:`save_state`): the last
state of its chains, their step sizes and mass matrices and the whitening, from
which ``fit(..., extend=True)`` draws more. The same library versions are needed.

Ported from jstark ``fitting/jaxfit/checkpoint.py`` (commit 4b13bd2).
"""
import json
import os
import pickle
import time

import numpy as np

import jax

__all__ = ['CHECKPOINT_FILE', 'STATE_FILE', 'Checkpoint', 'versions', 'save_state', 'load_state',
           'changed_options', 'ignored_options']

CHECKPOINT_FILE = 'checkpoint.pkl'
STATE_FILE = 'sampler_state.pkl'
# options that may differ between the interrupted run and its continuation
_FREE = {'progress', 'checkpoint_every'}
_FREE_NSS = _FREE | {'max_steps'}


def versions():
    """Versions of the libraries whose state objects a checkpoint holds."""
    out = {'jax': jax.__version__}
    for m in ('blackjax', 'numpyro'):
        try:
            out[m] = __import__(m).__version__
        except ImportError:
            out[m] = None
    return out


def _canonical(v):
    """JSON text of an option value (arrays and dicts compared by value)."""
    def conv(x):
        if isinstance(x, np.ndarray) or hasattr(x, '__array__'):
            return np.asarray(x).tolist()
        if isinstance(x, np.generic):
            return x.item()
        return repr(x)
    return json.dumps(v, sort_keys=True, default=conv)


def _write(path, rec):
    """Pickle ``rec`` atomically: a crash while writing leaves the previous file intact."""
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        pickle.dump(rec, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def save_state(folder, state):
    """Write the final state of a finished NUTS run (``JaxResults.state``) to ``folder``; None
    (samplers without chains) removes the state of an earlier run."""
    path = os.path.join(folder, STATE_FILE)
    if state is not None:
        _write(path, dict(jax.device_get(state), versions=versions()))
    elif os.path.isfile(path):
        os.remove(path)


def load_state(folder, sampler, ndraws):
    """The final state of the finished ``sampler`` run of ``ndraws`` draws per chain in
    ``folder``; raises a RuntimeError when the run cannot be extended."""
    path = os.path.join(folder, STATE_FILE)
    hint = ('Start a new run from its last draws instead (see "More draws from a finished run" in the '
            'checkpoints guide), or overwrite=True to delete it and fit again.')
    if not os.path.isfile(path):
        raise RuntimeError(f'{folder} holds a finished run without its sampler state ({STATE_FILE}; made '
                           f'by an earlier osiris?), so it cannot be extended. {hint}')
    with open(path, 'rb') as f:
        state = pickle.load(f)
    if state['versions'] != versions():
        raise RuntimeError(f'{path} was written with {state["versions"]}, now {versions()}: the run '
                           f'cannot be extended. {hint}')
    if state['sampler'] != sampler or state['ndraws'] != ndraws:
        raise RuntimeError(f'{path} ({state["sampler"]}, {state["ndraws"]} draws per chain) does not belong '
                           f'to the draws in the folder ({sampler}, {ndraws}). {hint}')
    return state


def changed_options(state, options):
    """Names of the ``options`` that differ from those of the run of ``state`` and may not
    change when it is extended."""
    return sorted(k for k, v in options.items() if k not in _FREE | {'nsamples'}
                  and _canonical(v) != _canonical(state['options'][k]))


def ignored_options(settings, given):
    """The ``given`` options (a dict) that differ from the ``settings`` of a finished run, and
    so have no effect when it is loaded. None stands for a default chosen by the sampler."""
    return {k: v for k, v in given.items() if k not in _FREE_NSS and k in settings and v is not None
            and _canonical(v) != _canonical(settings[k])}


class Checkpoint:
    """The checkpoint file of one run in ``folder``.

    Parameters
    ----------
    folder : str
    sampler : str
    options : dict
        Complete sampler options (``checkpoint_every`` in seconds, None:
        never written; Ctrl-C still writes one).
    """

    def __init__(self, folder, sampler, options):
        self.path = os.path.join(folder, CHECKPOINT_FILE)
        self.sampler, self.options = sampler, dict(options)
        every = self.options.get('checkpoint_every')
        self.every = None if every is None else float(every)
        self.last = time.time()
        self.writes = 0

    # ------------------------------------------------------------------
    def _key(self):
        free = _FREE_NSS if self.sampler in ('blackjax-nss', 'blackjax-smc') else _FREE
        return {k: _canonical(v) for k, v in self.options.items() if k not in free}

    def exists(self):
        return os.path.isfile(self.path)

    def check(self, discard='overwrite=True'):
        """Raise if the file belongs to another sampler, other options or library versions
        (``discard``: what the error suggests to get rid of it)."""
        rec = self._read()
        if rec['sampler'] != self.sampler:
            raise RuntimeError(f'{self.path} holds an unfinished {rec["sampler"]} run, not '
                               f'{self.sampler}: fit with sampler={rec["sampler"]!r} to continue '
                               f'it, or {discard} to discard it.')
        mine = self._key()
        diff = sorted(k for k in set(mine) | set(rec['options'])
                      if mine.get(k) != rec['options'].get(k))
        if diff:
            raise RuntimeError(f'{self.path} holds an unfinished {self.sampler} run with other '
                               f'options ({", ".join(diff)}): give the same options to continue '
                               f'it, or {discard} to discard it.')
        if rec['versions'] != versions():
            raise RuntimeError(f'{self.path} was written with {rec["versions"]}, now '
                               f'{versions()}: the sampler states cannot be restored; '
                               f'{discard} to start again.')
        return rec

    def load(self):
        """The saved payload (``check`` first), or None without a file."""
        if not self.exists():
            return None
        return self.check()['payload']

    def _read(self):
        with open(self.path, 'rb') as f:
            return pickle.load(f)

    # ------------------------------------------------------------------
    def due(self):
        """True when ``checkpoint_every`` seconds have passed since the last write."""
        return self.every is not None and time.time() - self.last >= self.every

    def save(self, payload):
        """Write ``payload`` (arrays moved to the host) atomically: a crash while writing
        leaves the previous checkpoint intact."""
        rec = dict(sampler=self.sampler, options=self._key(), versions=versions(),
                   time=time.time(), payload=jax.device_get(payload))
        _write(self.path, rec)
        self.last = time.time()
        self.writes += 1

    def remove(self):
        for p in (self.path, self.path + '.tmp'):
            if os.path.isfile(p):
                os.remove(p)
