"""NUTS from blackjax and numpyro, with draws in chunks for checkpoints.

Ported from jstark ``jstark/fitting/jaxfit/samplers.py`` (commit 4b13bd2).
"""
import contextlib
import time
import warnings

import numpy as np

import jax
import jax.numpy as jnp

__all__ = ['NUTS_CHUNKS']

# with checkpoints, the NUTS draws are taken in this many pieces (a checkpoint can follow each)
NUTS_CHUNKS = 10


def _stage(label, opts, steps, name='blackjax-nuts'):
    """blackjax's progress bar if its extra (jaxtap) is installed, else one line per stage."""
    if not opts['progress']:
        return contextlib.nullcontext()
    try:
        if name != 'blackjax-nuts':
            raise ImportError
        import jaxtap  # noqa: F401
    except ImportError:
        print(f'{name}: {label} ({opts["nchains"]} chains x {steps} steps)', flush=True)
        return contextlib.nullcontext()
    import blackjax
    return blackjax.progress_bar(label=label)


def _chunks(ndraw, ck):
    """Draw ranges ``(start, stop)``: one piece without checkpoints, else NUTS_CHUNKS pieces."""
    n = ndraw if ck is None else max(1, -(-ndraw // NUTS_CHUNKS))
    return [(a, min(a + n, ndraw)) for a in range(0, ndraw, n)]


def _sample_chunks(run_chunk, state, ndraw, opts, ck, save, resume, label):
    """Draws in chunks: ``run_chunk(state, a, b)`` -> ``(state, out)`` for draws ``a:b``, outputs
    concatenated along the draw axis (axis 1). ``resume``: saved ``(state, done, outs, ts)``.
    A checkpoint follows every chunk once due, and a Ctrl-C (the last finished chunk)."""
    done, outs, ts = 0, [], 0.
    if resume is not None:
        state, done, outs, ts = resume['state'], resume['done'], list(resume['outs']), resume['ts']
    pieces = [(a, b) for a, b in _chunks(ndraw, ck) if a >= done]
    t = time.time()
    progress = (state, done, outs)
    try:
        for a, b in pieces:
            with _stage(f'sampling {b}/{ndraw}' if ck is not None else 'sampling', opts,
                        b - a, label):
                st, o = run_chunk(progress[0], a, b)
                o = jax.block_until_ready(o)
            progress = (st, b, progress[2] + [tuple(np.asarray(v) for v in o)])
            if ck is not None and b < ndraw and ck.due():
                save(state=progress[0], done=b, outs=progress[2], ts=ts + time.time() - t)
    except KeyboardInterrupt:
        if ck is not None and progress[1] > done:
            save(state=progress[0], done=progress[1], outs=progress[2], ts=ts + time.time() - t)
            print(f'{label}: interrupted; {progress[1]} of {ndraw} draws saved in {ck.path}',
                  flush=True)
        raise
    out = tuple(np.concatenate([o[k] for o in progress[2]], axis=1) for k in range(len(progress[2][0])))
    return progress[0], out, ts + time.time() - t


def _blackjax_nuts(logdens, z0, imm, opts, key, ck=None, resume=None, save=None):
    import blackjax
    depth, dense = opts['max_tree_depth'], bool(opts['dense_mass'])
    nwarm, ndraw = opts['nwarmup'], opts['nsamples']
    imm0 = None if imm is None else jnp.asarray(imm)
    nch = len(z0)

    def warm(key, z):
        wa = blackjax.window_adaptation(blackjax.nuts, logdens, is_mass_matrix_diagonal=not dense,
                                        initial_inverse_mass_matrix=imm0,
                                        target_acceptance_rate=float(opts['target_accept']),
                                        max_num_doublings=depth)
        (state, params), _ = wa.run(key, z, num_steps=nwarm)
        return state, params['step_size'], params['inverse_mass_matrix']

    def sample(state, step, inv_mass, keys):
        kernel = blackjax.nuts(logdens, step_size=step, inverse_mass_matrix=inv_mass,
                               max_num_doublings=depth)

        def one(s, k):
            s, i = kernel.step(k, s)
            return s, (s.position, s.logdensity, i.is_divergent, i.num_integration_steps,
                       i.acceptance_rate)

        return jax.lax.scan(one, state, keys)

    kw, ks = jax.random.split(key)
    kws, kss = jax.random.split(kw, nch), jax.random.split(ks, nch)
    keys = jax.vmap(lambda k: jax.random.split(k, ndraw))(kss)        # (nchains, ndraws, key)
    vec = opts['chain_method'] == 'vectorized'
    resume = resume or {}
    if 'warm' in resume:
        (state, step, inv), tw = resume['warm'], resume['tw']
    else:
        t = time.time()
        if vec:
            with _stage('warmup', opts, nwarm):
                state, step, inv = jax.block_until_ready(jax.jit(jax.vmap(warm))(kws, jnp.asarray(z0)))
        else:
            jw = jax.jit(warm)
            with _stage('warmup', opts, nwarm):
                res = jax.block_until_ready([jw(kws[i], jnp.asarray(z0[i])) for i in range(nch)])
            state, step, inv = jax.tree_util.tree_map(lambda *a: jnp.stack(a), *res)
        tw = time.time() - t
        if ck is not None:
            save(warm=(state, step, inv), tw=tw)
    if vec:
        sv = jax.jit(jax.vmap(sample))

        def run_chunk(st, a, b):
            return sv(st, step, inv, keys[:, a:b])
    else:
        sj = jax.jit(sample)

        def run_chunk(st, a, b):
            res = [sj(jax.tree_util.tree_map(lambda v: v[i], st), step[i],
                      jax.tree_util.tree_map(lambda v: v[i], inv), keys[i, a:b]) for i in range(nch)]
            return jax.tree_util.tree_map(lambda *v: jnp.stack(v), *res)

    def save_sampling(**kw):
        save(warm=(state, step, inv), tw=tw, sampling=kw)

    _, out, ts = _sample_chunks(run_chunk, state, ndraw, opts, ck, save_sampling,
                                resume.get('sampling'), 'blackjax-nuts')
    z, logd, div, nsteps, acc = out
    return dict(z=z, logdensity=logd, diverging=div, num_steps=nsteps, accept=acc,
                step_size=np.asarray(step), time_warmup=tw, time_sampling=ts)


def _numpyro_nuts(logdens, z0, imm, opts, key, ck=None, resume=None, save=None):
    from numpyro.infer import MCMC, NUTS
    kernel = NUTS(potential_fn=lambda z: -logdens(z), target_accept_prob=float(opts['target_accept']),
                  max_tree_depth=opts['max_tree_depth'], dense_mass=bool(opts['dense_mass']),
                  inverse_mass_matrix=None if imm is None else jnp.asarray(imm))
    nch, ndraw = len(z0), opts['nsamples']
    init = jnp.asarray(z0) if nch > 1 else jnp.asarray(z0[0])
    fields = ('diverging', 'num_steps', 'accept_prob', 'potential_energy')

    def results(z, e):
        return (np.asarray(z), np.asarray(e['diverging']), np.asarray(e['num_steps']),
                np.asarray(e['accept_prob']), -np.asarray(e['potential_energy']))

    def make(nsamples, progress):
        return MCMC(kernel, num_warmup=opts['nwarmup'], num_samples=nsamples, num_chains=nch,
                    chain_method=opts['chain_method'], progress_bar=progress)

    quiet = warnings.catch_warnings()
    with quiet:
        warnings.filterwarnings('ignore', message='.*There are not enough devices.*')
        if ck is None:                         # one call: warmup and draws
            mcmc = make(ndraw, bool(opts['progress']))
            t = time.time()
            mcmc.run(key, init_params=init, extra_fields=fields)
            z = mcmc.get_samples(group_by_chain=True)     # waits for the run (JAX is asynchronous)
            z, div, nst, acc, logd = results(z, mcmc.get_extra_fields(group_by_chain=True))
            tt = time.time() - t
            step = np.atleast_1d(np.asarray(mcmc.last_state.adapt_state.step_size))
            return dict(z=z, logdensity=logd, diverging=div, num_steps=nst, accept=acc,
                        step_size=step, time_warmup=np.nan, time_sampling=tt)
        resume = resume or {}
        mcmc = make(1, bool(opts['progress']))
        if 'warm' in resume:
            state, tw = resume['warm'], resume['tw']
        else:
            t = time.time()
            mcmc.warmup(key, init_params=init)
            state = jax.block_until_ready(mcmc.post_warmup_state)
            tw = time.time() - t
            save(warm=state, tw=tw)
        mcmc.progress_bar = False

        def run_chunk(st, a, b):
            mcmc.num_samples = b - a
            mcmc.post_warmup_state = st
            mcmc.run(st.rng_key, init_params=st.z, extra_fields=fields)
            z = mcmc.get_samples(group_by_chain=True)
            return mcmc.last_state, results(z, mcmc.get_extra_fields(group_by_chain=True))

        def save_sampling(**kw):
            save(warm=state, tw=tw, sampling=kw)

        last, out, ts = _sample_chunks(run_chunk, state, ndraw, opts, ck, save_sampling,
                                       resume.get('sampling'), 'numpyro-nuts')
    z, div, nst, acc, logd = out
    step = np.atleast_1d(np.asarray(last.adapt_state.step_size))
    return dict(z=z, logdensity=logd, diverging=div, num_steps=nst, accept=acc, step_size=step,
                time_warmup=tw, time_sampling=ts)
