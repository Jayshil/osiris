"""NUTS from blackjax and numpyro, with draws in chunks for checkpoints.

Ported from jstark ``jstark/fitting/jaxfit/samplers.py`` (commit 4b13bd2).
"""
import contextlib
import threading
import time
import warnings

import numpy as np

import jax
import jax.numpy as jnp

__all__ = ['NUTS_CHUNKS']

# with checkpoints, the NUTS draws are taken in this many pieces (a checkpoint can follow each)
NUTS_CHUNKS = 10


class _Bar:
    """Progress of one stage on a tqdm bar: steps done of ``total``, rate and time left.

    jaxtap calls :meth:`step` on the host at each step of the outermost ``lax.scan`` traced
    inside the stage; ``offset`` (set by the caller before each compiled call) places the
    steps of one call (a chunk of draws, one chain) within the stage. A thread redraws the
    bar, so the callback only stores a number and never raises (an exception there would
    end the computation).
    """

    def __init__(self, label, total):
        from tqdm.auto import tqdm
        self.offset, self.done, self.total = 0, 0, total
        self.bar = tqdm(total=total, desc=label, unit='step', dynamic_ncols=True)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._draw, daemon=True)
        self.thread.start()

    def step(self, event):
        try:
            self.done = min(self.total, max(self.done, self.offset + int(event.step) + 1))
        except Exception:
            pass

    def _draw(self):
        while not self.stop.wait(0.2):
            if self.done != self.bar.n:
                self.bar.n = self.done
                self.bar.refresh()

    def close(self, finished):
        self.stop.set()
        self.thread.join(timeout=2.)
        if finished:
            self.bar.n = self.total
        self.bar.refresh()
        self.bar.close()


class _Lines:
    """Without a bar: one line per stage (the bar's ``offset`` is ignored)."""
    offset = 0


@contextlib.contextmanager
def _stage(label, opts, steps, name='blackjax-nuts', per=1):
    """Shows the progress of one sampler stage (warmup, draws) while it runs; yields an
    object whose ``offset`` the caller sets to the steps of the stage done before each call.

    blackjax-nuts: a progress bar over all its steps (chains and chunks of draws included),
    which needs jaxtap (a dependency of osiris, through ``blackjax[progress]``). Without it,
    or if the bar cannot start, one line per stage, as for the other samplers. ``steps``:
    of the whole stage, ``per`` of them for each step of a chain (chains in sequence).
    """
    if not opts['progress']:
        yield _Lines()
        return
    bar = None
    with contextlib.ExitStack() as stack:
        if name == 'blackjax-nuts':
            try:
                import jaxtap
                rec = jaxtap.record(select=lambda _: (), ops=('scan',), max_depth=0,
                                    on_step=lambda e: bar.step(e))
                bar = _Bar(label, steps)
                stack.callback(lambda: bar.close(finished))
                stack.enter_context(rec)
            except Exception:           # no jaxtap, or a version that does not fit: lines
                if bar is not None:
                    bar.close(False)
                stack.pop_all()
                bar = None
        if bar is None:
            print(f'{name}: {label} ({opts["nchains"]} chains x {steps // per} steps)', flush=True)
        finished = False
        yield bar if bar is not None else _Lines()
        finished = True


def _chunks(ndraw, ck):
    """Draw ranges ``(start, stop)``: one piece without checkpoints, else NUTS_CHUNKS pieces."""
    n = ndraw if ck is None else max(1, -(-ndraw // NUTS_CHUNKS))
    return [(a, min(a + n, ndraw)) for a in range(0, ndraw, n)]


def _sample_chunks(run_chunk, state, ndraw, opts, ck, save, resume, label, per=1):
    """Draws in chunks: ``run_chunk(state, a, b, bar)`` -> ``(state, out)`` for draws ``a:b``,
    outputs concatenated along the draw axis (axis 1). ``resume``: saved ``(state, done, outs,
    ts)``. A checkpoint follows every chunk once due, and a Ctrl-C (the last finished chunk).
    ``bar``: the progress of the draws (see :func:`_stage`), ``per`` steps a draw (the
    number of chains, when they run one after another)."""
    done, outs, ts = 0, [], 0.
    if resume is not None:
        state, done, outs, ts = resume['state'], resume['done'], list(resume['outs']), resume['ts']
    pieces = [(a, b) for a, b in _chunks(ndraw, ck) if a >= done]
    t = time.time()
    progress = (state, done, outs)
    try:
        with _stage('sampling', opts, per * (ndraw - done), label, per) as bar:
            for a, b in pieces:
                bar.offset = per * (a - done)
                st, o = run_chunk(progress[0], a, b, bar)
                o = jax.block_until_ready(o)
                progress = (st, b, progress[2] + [tuple(np.asarray(v) for v in o)])
                if isinstance(bar, _Lines) and opts['progress'] and len(pieces) > 1:
                    print(f'  {b}/{ndraw} draws, {ts + time.time() - t:.0f} s', flush=True)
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


def window_adaptation(logdens, opts, ndim, **kwargs):
    """blackjax's warmup (step size and mass matrix) for whitened coordinates.

    The mass matrix is re-estimated from windows of 25, 50, 100, ... draws. Each estimate is
    averaged with the previous matrix (at first the unit matrix, right for whitened coordinates),
    which counts as ``ndim`` draws (blackjax's ``imm_shrinkage_to_previous``). Without this,
    a window with fewer draws than parameters leaves widths of ~0.01 in the directions it cannot
    determine, and every trajectory reaches ``max_tree_depth``. The matrix only sets how NUTS
    moves: it is fixed after the warmup, and the posterior does not depend on it.
    """
    import blackjax
    return blackjax.window_adaptation(blackjax.nuts, logdens,
                                      is_mass_matrix_diagonal=not opts['dense_mass'],
                                      imm_shrinkage_to_previous=float(ndim),
                                      target_acceptance_rate=float(opts['target_accept']),
                                      max_num_doublings=opts['max_tree_depth'], **kwargs)


def _blackjax_nuts(logdens, z0, imm, opts, key, ck=None, resume=None, save=None, first=0):
    """``first``: number of the first draw (the draws an extended run has already), so that
    its new draws get the random keys they would have in one longer run."""
    import blackjax
    depth = opts['max_tree_depth']
    nwarm, ndraw = opts['nwarmup'], opts['nsamples']
    imm0 = None if imm is None else jnp.asarray(imm)
    nch = len(z0)

    def warm(key, z):
        wa = window_adaptation(logdens, opts, z.size, initial_inverse_mass_matrix=imm0)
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
    # (nchains, ndraws, key): those of split(k, n), written so that key i does not depend on n
    keys = jax.vmap(lambda k: jax.vmap(lambda i: jax.random.fold_in(k, i))(
        jnp.arange(first, first + ndraw)))(kss)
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
            res = []
            with _stage('warmup', opts, nch * nwarm, per=nch) as bar:
                for i in range(nch):    # one chain after another: wait for each (bar offset)
                    bar.offset = i * nwarm
                    res.append(jax.block_until_ready(jw(kws[i], jnp.asarray(z0[i]))))
            state, step, inv = jax.tree_util.tree_map(lambda *a: jnp.stack(a), *res)
        tw = time.time() - t
        if ck is not None:
            save(warm=(state, step, inv), tw=tw)
    if vec:
        sv = jax.jit(jax.vmap(sample))

        def run_chunk(st, a, b, bar):
            return sv(st, step, inv, keys[:, a:b])
    else:
        sj = jax.jit(sample)

        def run_chunk(st, a, b, bar):
            res, base = [], bar.offset
            for i in range(nch):        # one chain after another: wait for each (bar offset)
                bar.offset = base + i * (b - a)
                res.append(jax.block_until_ready(sj(
                    jax.tree_util.tree_map(lambda v: v[i], st), step[i],
                    jax.tree_util.tree_map(lambda v: v[i], inv), keys[i, a:b])))
            return jax.tree_util.tree_map(lambda *v: jnp.stack(v), *res)

    def save_sampling(**kw):
        save(warm=(state, step, inv), tw=tw, sampling=kw)

    last, out, ts = _sample_chunks(run_chunk, state, ndraw, opts, ck, save_sampling,
                                   resume.get('sampling'), 'blackjax-nuts', 1 if vec else nch)
    z, logd, div, nsteps, acc = out
    return dict(z=z, logdensity=logd, diverging=div, num_steps=nsteps, accept=acc,
                step_size=np.asarray(step), time_warmup=tw, time_sampling=ts, final=(last, step, inv))


def _numpyro_nuts(logdens, z0, imm, opts, key, ck=None, resume=None, save=None, first=0):
    # first (see _blackjax_nuts) is not needed: the chain states carry their random keys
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
        if ck is None and not resume:          # one call: warmup and draws
            mcmc = make(ndraw, bool(opts['progress']))
            t = time.time()
            mcmc.run(key, init_params=init, extra_fields=fields)
            z = mcmc.get_samples(group_by_chain=True)     # waits for the run (JAX is asynchronous)
            z, div, nst, acc, logd = results(z, mcmc.get_extra_fields(group_by_chain=True))
            tt = time.time() - t
            step = np.atleast_1d(np.asarray(mcmc.last_state.adapt_state.step_size))
            return dict(z=z, logdensity=logd, diverging=div, num_steps=nst, accept=acc,
                        step_size=step, time_warmup=np.nan, time_sampling=tt, final=mcmc.last_state)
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

        def run_chunk(st, a, b, bar):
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
                time_warmup=tw, time_sampling=ts, final=last)
