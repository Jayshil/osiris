"""blackjax-smc: adaptive tempered sequential Monte Carlo (posterior and evidence).

* A correlated Gaussian likelihood in a uniform prior box has a known evidence and
  posterior: SMC recovers both, and its ``lnZerr`` (from independent groups)
  covers the error.
* Options are checked; a fit goes through the front end (summary, report, files,
  reload, model comparison).
* (slow) Against nested slice sampling on a transit: evidence and posterior.
* (slow) An interrupted run continues from its checkpoint with the same draws.
"""
import os
import warnings

import numpy as np
import pytest

import jax.numpy as jnp

import osiris
from osiris.distributions import PriorSet
from osiris.samplers import run_sampler, check_run, SMC_OPTIONS
from osiris.samplers.smc import _blackjax_smc

from test_models import _load, _batman_lc, _sampler_priors, _crash_after, _Crash

QUICK = dict(nparticles=400, ngroups=4, progress=False, checkpoint_every=None)


class _Gauss:
    """Duck-typed model: a correlated Gaussian likelihood (normalised) inside the unit box,
    whose evidence is 1 (lnZ = 0) while the Gaussian lies well inside the box."""

    def __init__(self, d=3, sig=1e-3, seed=0):
        rng = np.random.default_rng(seed)
        a = rng.normal(size=(d, d))
        c = a @ a.T / d + 0.1 * np.eye(d)
        self.cov = sig ** 2 * c / np.mean(np.diag(c))
        self.mu = rng.uniform(0.3, 0.7, d)
        self.ci = jnp.asarray(np.linalg.inv(self.cov))
        self.norm = -0.5 * (np.linalg.slogdet(self.cov)[1] + d * np.log(2 * np.pi))
        self.prior_set = PriorSet({f'x{i}': dict(distribution='uniform', hyperparameters=[0., 1.])
                                   for i in range(d)})
        self.data = {'none': {'t': np.zeros(1)}}

    def _log_likelihood(self, x, data=None):
        r = x - self.mu
        return self.norm - 0.5 * r @ self.ci @ r

    def relabel(self, x, fixed=None):
        return x


@pytest.mark.parametrize('kernel', ['nuts', 'hmc'])
def test_gaussian_evidence_and_posterior(kernel):
    m = _Gauss()
    opts = check_run('blackjax-smc', dict(QUICK, inner_kernel=kernel))[1]
    res = _blackjax_smc(m, opts)
    assert res.sampler == 'blackjax-smc' and res.resampled and not res.nested
    assert res.start['converged'] and len(res.start['lnZ_groups']) == 4
    assert abs(res.lnZ) < 4 * res.lnZerr + 0.1, (res.lnZ, res.lnZerr)
    x = res.samples[0]
    assert x.shape == (400, 3)
    sd = np.sqrt(np.diag(m.cov))
    assert np.all(np.abs(x.mean(axis=0) - m.mu) < 0.2 * sd)
    assert np.allclose(np.cov(x.T), m.cov, atol=0.25 * np.max(np.diag(m.cov)))
    tab = res.diagnostics()
    assert tab.meta['groups'] == 4 and tab.meta['lnZ'] == res.lnZ and tab.meta['temperatures'] > 3
    assert 'lnZ = ' in res.report()


def test_options():
    with pytest.raises(ValueError, match='per group'):
        check_run('blackjax-smc', dict(nparticles=30, ngroups=4))
    with pytest.raises(ValueError, match='inner_kernel'):
        check_run('blackjax-smc', dict(inner_kernel='mala'))
    with pytest.raises(ValueError, match='target_ess'):
        check_run('blackjax-smc', dict(target_ess=1.))
    with pytest.raises(TypeError, match='Unknown option'):
        check_run('blackjax-smc', dict(nlive=100))
    assert check_run('blackjax_smc', {})[0] == 'blackjax-smc'
    assert set(SMC_OPTIONS) <= set(check_run('blackjax-smc', {})[1])
    d = check_run('blackjax-smc', {})[1]
    assert (d['nparticles'], d['ngroups'], d['target_ess'], d['inner_kernel']) == (4000, 4, 0.9, 'nuts')


def test_fit_through_the_front_end(tmp_path):
    import test_fit as tf
    pri = dict(tf._sampler_priors(), t0_p1=('fixed', tf.T0), q1_V1=('fixed', 0.25), q2_V1=('fixed', 0.3))
    ds = tf._load(tmp_path / 'f', priors=pri, lc=tf._batman_lc(n=150))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        f = ds.fit(sampler='blackjax_smc', **dict(QUICK, checkpoint_every=600.))
    assert f.sampler == 'blackjax-smc' and np.isfinite(f.results.lnZ) and f.results.lnZerr > 0
    assert f.posteriors['lnZ'] == f.results.lnZ
    assert abs(np.median(f.values('p_p1')) - 0.1) < 0.01
    tab = f.summary()
    assert np.isclose(tab.meta['lnZ'], f.results.lnZ)
    back = osiris.fit.load(str(tmp_path / 'f'))
    assert back.sampler == 'blackjax-smc' and back.results.lnZ == f.results.lnZ
    assert np.array_equal(back.results.samples, f.results.samples)
    assert not os.path.isfile(str(tmp_path / 'f' / 'checkpoint.pkl'))
    mc = f.model_comparison(evidence=False, save=False)
    assert mc['lnZ_smc'] == f.results.lnZ and 'lnZ_nss' not in mc


@pytest.mark.slow
def test_smc_against_nested_sampling(tmp_path):
    """The transit of the dynesty test: SMC and NSS agree on lnZ and the posterior."""
    import test_fit as tf
    pri = dict(tf._sampler_priors(), t0_p1=('fixed', tf.T0), q1_V1=('fixed', 0.25), q2_V1=('fixed', 0.3))
    ds = tf._load(None, priors=pri, lc=tf._batman_lc(n=200))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        # cheaper than the defaults (4 x 1000, target_ess 0.9: about 16 min on a CPU)
        smc = ds.fit(sampler='blackjax-smc', nparticles=1000, target_ess=0.5, progress=False)
        nss = ds.fit(sampler='blackjax-nss', nlive=400, progress=False)
    # NSS's own scatter is 0.49 from run to run (twice its lnZerr; notes 3.10)
    assert abs(smc.results.lnZ - nss.results.lnZ) < 4 * np.hypot(smc.results.lnZerr, 0.49), \
        (smc.results.lnZ, smc.results.lnZerr, nss.results.lnZ)
    for k in ('p_p1', 'b_p1', 'a_p1'):
        a, b = smc.values(k), nss.values(k)
        assert abs(np.median(a) - np.median(b)) < 0.3 * np.std(b), k
        assert 0.8 < np.std(a) / np.std(b) < 1.25, k


@pytest.mark.slow
def test_smc_checkpoint_resume_same_draws(tmp_path, monkeypatch):
    m = _load({'V1': _batman_lc(n=150)}, _sampler_priors(), tmp_path / 'f').model()
    o = dict(nparticles=120, ngroups=3, num_mcmc_steps=3, progress=False, checkpoint_every=1e-9)
    ref = run_sampler(m, 'blackjax-smc', **dict(o, checkpoint_every=None))
    folder = str(tmp_path / 'ck')
    os.makedirs(folder)
    with monkeypatch.context() as mp:
        _crash_after(mp, 5)
        with pytest.raises(_Crash):
            run_sampler(m, 'blackjax-smc', checkpoint=folder, **o)
    with pytest.raises(RuntimeError, match='nparticles'):
        run_sampler(m, 'blackjax-smc', checkpoint=folder, **dict(o, nparticles=150))
    res = run_sampler(m, 'blackjax-smc', checkpoint=folder, **dict(o, max_steps=2000))
    assert np.array_equal(res.samples, ref.samples) and res.lnZ == ref.lnZ
    assert res.start['steps'] == ref.start['steps'] and res.start['checkpoint']['resumes'] == 1
