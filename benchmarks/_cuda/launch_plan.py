"""Inference-only launch plans. A plan never owns an input, output, stream or weight."""
from contextlib import contextmanager
from contextvars import ContextVar
import os
from statistics import median

import torch

# Tuning during warmup should reflect how the selected operation will run.
GRAPH = ContextVar("triton_graph_warmup", default=False)


@contextmanager
def graph_warmup():
    token = GRAPH.set(True)
    try:
        yield
    finally:
        GRAPH.reset(token)


class Launch:
    """Reuse a compiled Triton grid for the same validated shape/device/dtype.

    All pointer arguments precede all constexpr arguments. Use Triton's
    compiled[grid] API so it still looks up the current stream on each call.
    A JIT launch is always used for non-16-byte-aligned views.
    """
    def __init__(self, kernel, grid, meta, warps, stages=1):
        self.grid = tuple(grid) + (1,) * (3 - len(grid))
        self.jit = kernel[self.grid]
        self.meta = tuple(meta)
        self.warps = warps
        self.stages = stages
        self.bound = None
        self.fast = (os.getenv("TRITON_INTERPRET") != "1" and
                     os.getenv("RAGC_FAST_LAUNCH", "1") != "0" and
                     getattr(torch.version, "hip", None) is None)

    def __call__(self, *args):
        aligned = self.fast and args[0].is_cuda and all(t.data_ptr() % 16 == 0 for t in args)
        bound = self.bound
        if aligned and bound is not None:
            run, extra = bound
            run(*args, *extra)
            return
        compiled = self.jit(*args, *self.meta, num_warps=self.warps, num_stages=self.stages)
        if aligned and compiled is not None and hasattr(compiled, "__getitem__"):
            # Older launchers take tensors only. Newer launchers include
            # constexpr parameters in their signature. Unknown ABI -> JIT.
            sig = getattr(getattr(compiled, "src", None), "signature", None)
            if sig is None:
                import triton
                if not triton.__version__.startswith("2.3."):
                    self.fast = False
                    return
                extra = ()
            elif len(sig) == len(args):
                extra = ()
            elif len(sig) == len(args) + len(self.meta) and all(
                    ty == "constexpr" for ty in list(sig.values())[len(args):]):
                extra = self.meta
            else:
                self.fast = False
                return
            self.bound = compiled[self.grid], extra


def _matches(actual, expected, tf32):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False
    tol = 0.03 if actual.dtype == torch.bfloat16 else (
        0.005 if tf32 or actual.dtype == torch.float16 else 0.0002)
    try:
        for a, b in zip(actual.reshape(-1).split(1048576), expected.reshape(-1).split(1048576)):
            torch.testing.assert_close(a, b, rtol=tol, atol=tol)
    except AssertionError:
        return False
    return True


# Sec. 4.3 distinguishes Eager from Graph. This optional tuner compares
# the same two-axis operation under the requested dispatch mode.
def _time_candidate(fn, args, side, reps, rounds):
    if side is not None:
        trial = torch.cuda.CUDAGraph()
        with torch.cuda.graph(trial, stream=side):
            output = fn(*args)  # keep graph output alive through all replays
        call = trial.replay
    else:
        call = lambda: fn(*args)
    for _ in range(4):
        call()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    end.record()
    end.synchronize()
    times = []
    for _ in range(rounds):
        start.record()
        for _ in range(reps):
            call()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) / reps)
    return median(times)


def choose(candidates, args, graph, tf32):
    """Validate, shortlist, then remeasure the two best in reverse order.

    Keep only the chosen program, never the trials' graphs or addresses.
    Benchmark complete operations including both axes. The test driver
    handles input refresh separately, equally for all candidates.
    """
    if len(candidates) == 1:
        return candidates[0]
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm up the requested shape and mode before capturing a graph")
    reps = max(2, min(24, 80000000 // args[0].numel()))
    # Use the first schedule as a numerical reference for Eq. (4) before
    # timing alternatives. The independent dense check lives in check_cuda_operators.py.
    first = candidates[0](*args)
    valid = [candidates[0]]
    for fn in candidates[1:]:
        try:
            if _matches(fn(*args), first, tf32):
                valid.append(fn)
        except Exception as exc:
            # Optional large tiles may be unavailable on a smaller GPU.
            # Never suppress a compilation bug or a CUDA execution failure.
            if type(exc).__name__ != "OutOfResources":
                raise
    del first
    if len(valid) == 1:
        return valid[0]
    side = torch.cuda.Stream(device=args[0].device) if graph else None
    scores = [_time_candidate(fn, args, side, reps, 5) for fn in valid]
    best = sorted(range(len(scores)), key=scores.__getitem__)[:2]
    if scores[best[1]] <= scores[best[0]] * 1.12:
        for i in reversed(best):
            extra = _time_candidate(valid[i], args, side, 2 * reps, 7)
            scores[i] = (scores[i] + 2 * extra) / 3
    return valid[min(best, key=scores.__getitem__)]
