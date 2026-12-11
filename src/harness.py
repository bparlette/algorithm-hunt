"""Candidate evaluation harness skeleton.

Hard rules learned the expensive way:
- Subprocess hard timeout (SIGALRM inside scipy loops can hang for hours).
- Anytime incumbent salvage: a timeout must not discard a winning result.
- BLAS threads pinned to 1 per worker (oversubscription thrashes SLSQP).
- Timeouts count in the denominator, never silently become zeros.
- Candidates are sandboxed: no file reads, no records table visible.
"""
import multiprocessing as mp
import os
import time

WORKER_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def evaluate_candidate(fn, args, timeout_s: float = 25.0):
    """Run fn(*args, deadline) in a subprocess with a hard kill.

    fn receives a soft deadline (start + timeout - 4s) and should write its
    best-so-far incumbent to a temp file; on hard kill the caller salvages it.
    Returns (result_or_None, elapsed_s, timed_out).
    """
    for k, v in WORKER_ENV.items():
        os.environ.setdefault(k, v)
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    deadline = time.perf_counter() + max(1.0, timeout_s - 4.0)

    def run():
        try:
            q.put(fn(*args, deadline))
        except Exception as e:  # candidate errors are data, not crashes
            q.put({"error": repr(e)})

    start = time.perf_counter()
    proc = ctx.Process(target=run)
    proc.start()
    proc.join(timeout_s)
    elapsed = time.perf_counter() - start
    if proc.is_alive():
        proc.terminate()
        proc.join(5)
        if proc.is_alive():
            proc.kill()
        return None, elapsed, True
    result = q.get() if not q.empty() else None
    return result, elapsed, False
