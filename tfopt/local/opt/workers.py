"""Parallel multistart workers (DECISIONS_T6, seventh block, item 2).

Starts run in separate processes (spawn). A spawned process normally imports the parent's main module, and so runs a
script without an ``if __name__ == "__main__":`` guard again from the top. The workers need only TFOpt's own modules
(the payload is NumPy data and settings), so the pool runs with the main module hidden (`_main_hidden`), from its start to its end, replacement
workers included: a script runs once, guarded or not. (A frozen application, such as one built with PyInstaller,
still needs ``multiprocessing.freeze_support()``.) The parent sets thread limits in the environment while the pool starts, so
every worker starts with XLA, OpenMP and BLAS limited to ``threads`` threads and the workers do not oversubscribe the
cores. Each worker builds the solver engine once from the problem payload and solves the starting points it is given;
each start keeps its own seed (its starting point is fixed by the parent). This module imports nothing heavy at import
time.
"""
import contextlib
import multiprocessing as mp
import os

THREAD_ENV = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS',
              'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')
_ENGINE = None


@contextlib.contextmanager
def thread_limited_env(threads=1):
    """Temporarily set the thread-limit environment (inherited by spawned workers)."""
    saved = {k: os.environ.get(k) for k in (*THREAD_ENV, 'XLA_FLAGS')}
    try:
        for k in THREAD_ENV:
            os.environ[k] = str(threads)
        flags = os.environ.get('XLA_FLAGS', '')
        os.environ['XLA_FLAGS'] = (f'{flags} --xla_cpu_multi_thread_eigen=false '
                                   f'intra_op_parallelism_threads={threads}').strip()
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


_HIDDEN = ('__file__', '__spec__')
_ABSENT = object()


@contextlib.contextmanager
def _main_hidden():
    """Hide the main module's ``__file__`` and ``__spec__`` while the pool starts its workers.

    ``multiprocessing.spawn`` reads them to make each new process import the main module (as ``__mp_main__``); without
    them it does not, as when TFOpt runs from a notebook or the interactive interpreter. Both are restored, as they
    were, on leaving the block (`solve_parallel` leaves it when the pool has finished).
    """
    import sys
    main = sys.modules.get('__main__')
    if main is None:
        yield
        return
    saved = {k: main.__dict__.get(k, _ABSENT) for k in _HIDDEN}
    try:
        main.__dict__.pop('__file__', None)
        main.__dict__['__spec__'] = None
        yield
    finally:
        for k, v in saved.items():
            if v is _ABSENT:
                main.__dict__.pop(k, None)
            else:
                main.__dict__[k] = v


def _from_main(payload):
    """The first object in ``payload`` that is defined in the main module (or is an instance of a class defined
    there), else None. With the main module hidden the workers cannot unpickle such an object."""
    import io
    import pickle
    found = []

    class _Check(pickle.Pickler):
        def persistent_id(self, obj):
            module = getattr(obj if isinstance(obj, type) or callable(obj) else type(obj), '__module__', None)
            if module == '__main__' and not found:
                found.append(obj)
            return None

    _Check(io.BytesIO(), protocol=pickle.HIGHEST_PROTOCOL).dump(payload)
    return found[0] if found else None


def _init(payload):
    global _ENGINE
    import jax
    jax.config.update('jax_enable_x64', True)
    from tfopt.local.opt.optrun import _Engine
    _ENGINE = _Engine(*payload)


def _solve(x0):
    import numpy as np
    result = _ENGINE.run(np.asarray(x0, dtype=float))
    result.x = np.asarray(result.x, dtype=float)
    return result


def _solve_indexed(item):
    index, x0 = item
    return index, _solve(x0)


def resolve_jobs(n_jobs):
    """Worker count: -1 means all cores; otherwise at least 1."""
    n_jobs = int(n_jobs)
    return os.cpu_count() or 1 if n_jobs == -1 else max(1, n_jobs)


def solve_parallel(payload, x0s, n_jobs, threads=1, progress=None):
    """Solve each starting point in a pool of ``n_jobs`` spawned workers; results keep the input order.

    ``progress(done, total, result)`` is called in the parent each time a start finishes (in finishing order).
    """
    ctx = mp.get_context('spawn')
    x0s = list(x0s)
    bad = _from_main(payload)
    if bad is not None:
        raise TypeError(f'parallel starts (n_jobs != 1) cannot use {bad!r}: it is defined in the main script, which '
                        'the worker processes do not import. Define it in a module, or set n_jobs = 1')
    # For the pool's whole life, not only its start: Pool replaces a worker that dies, and the replacement must start
    # the same way (no main module, the same thread limits).
    with thread_limited_env(threads), _main_hidden():
        pool = ctx.Pool(processes=min(resolve_jobs(n_jobs), len(x0s)), initializer=_init, initargs=(payload,))
        try:
            out = [None] * len(x0s)
            for done, (index, result) in enumerate(pool.imap_unordered(_solve_indexed, enumerate(x0s), chunksize=1),
                                                    1):
                out[index] = result
                if progress is not None:
                    progress(done, len(x0s), result)
            return out
        finally:
            pool.close()
            pool.join()
