"""Run the optional zero-padded cuFFT or Fused operator comparison."""

import argparse
import gc
from importlib.util import find_spec

import torch

from .benchmark_ragc import (
    BenchmarkConfig, DTYPE_MAP, RAGCDecompC3, benchmark_stable,
    configure_cuda_backends, set_random_seed,
)
from .compact_operators import C3_TOLERANCES, PreparedCompactRAGC
from .execution import EXECUTIONS, execution_modes, REFRESH, prepare_execution


def prepare(name, taps, shape, k):
    return PreparedCompactRAGC(name, taps, shape, k).eval()


def plan(args):
    for precision in args.precisions:
        for batch in args.batches:
            for k in args.group_sizes:
                sizes = args.sizes or ([56, 112, 224, 448, 896] if k == 1 else [56, 112, 160, 224])
                for n in sizes:
                    yield precision, batch, k, n


def report(name, operation, x, args):
    cfg = BenchmarkConfig(warmup_iters=args.warmup, benchmark_iters=args.iterations, num_runs=args.repeats)
    for execution in execution_modes(args.execution):
        try:
            measured = prepare_execution(operation, x, execution, args.input_refresh)
            stat = benchmark_stable(measured, x, cfg, x.device)
            print(f"  {name:11} {execution:5} {stat['median_time_ms']:.5f} ms/batch  {stat['fps']:.3f} img/s  "
                  f"CV={stat['cv']:.3%}  stable={stat['is_stable']}", flush=True)
        except RuntimeError as error:
            if execution != "graph":
                raise
            print(f"  {name:11} {execution:5} error: {error}", flush=True)
        finally:
            measured = None


@torch.no_grad()
def run_case(args, precision, batch, k, n):
    from ._cuda.compact_taps import compact_tables
    from ._cuda.cufft_xt import NativeFFTResourceLimit, NativeFFTUnsupported, clear_plan_cache

    device = torch.device("cuda", args.gpu_id)
    torch.cuda.set_device(device)
    dtype = DTYPE_MAP[precision]
    configure_cuda_backends(allow_tf32=precision == "tf32")
    set_random_seed(42)
    shape = (batch, args.channels, n, n)
    dense = RAGCDecompC3(args.channels, k).to(device=device, dtype=dtype).eval()
    taps = compact_tables(dense, n, n, dtype)
    dense.build_cache(n, n, device, dtype)
    x = torch.randn(shape, device=device, dtype=dtype)
    expected = dense(x[:1])
    report("c3", dense, x, args)
    del dense
    for name in args.methods:
        try:
            compared = prepare(name, taps, shape, k)
            actual = compared(x[:1])
            rtol, atol = C3_TOLERANCES[precision]
            torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
            del actual
            report(name, compared, x, args)
        except (NativeFFTUnsupported, NativeFFTResourceLimit, torch.cuda.OutOfMemoryError) as err:
            print(f"  {name}: {type(err).__name__}: {err}", flush=True)
        finally:
            compared = None
            torch.cuda.synchronize(device)
            clear_plan_cache()
            gc.collect()
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=("fft_native", "fft_fp32", "fused"),
                        default=["fft_native", "fft_fp32"])
    parser.add_argument("--precisions", nargs="+", choices=DTYPE_MAP, default=["fp32", "fp16"])
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 8])
    parser.add_argument("--group-sizes", "--groups", nargs="+", type=int,
                        choices=(1, 2, 4, 8), default=[1, 8], help="channels per group (k)")
    parser.add_argument("--sizes", nargs="+", type=int, help="square feature-map side lengths")
    parser.add_argument("--channels", type=int, default=256)
    parser.add_argument("--input-refresh", choices=REFRESH, default="graph")
    parser.add_argument("--execution", choices=EXECUTIONS, default="eager")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(args.batches + [args.warmup, args.iterations, args.repeats, args.channels]) < 1:
        parser.error("batch, warmup, iterations, repeats and channels must be positive")
    if args.sizes and min(args.sizes) < 7:
        parser.error("feature maps must support the original 13-tap static table (side >= 7)")
    if any(args.channels % k for k in args.group_sizes):
        parser.error("channels must be divisible by each group size")
    if not args.dry_run and not torch.cuda.is_available():
        parser.error("a visible CUDA GPU is required")
    if not args.dry_run and find_spec("triton") is None:
        parser.error("install the root requirements.txt to use Triton")

    for precision, batch, k, n in plan(args):
        modes = ", ".join(execution_modes(args.execution))
        methods = ", ".join(["c3"] + args.methods)
        print(f"{precision}  B={batch}  C={args.channels}  H=W={n}  k={k}  {modes}  [{methods}] refresh={args.input_refresh}",
              flush=True)
        if not args.dry_run:
            run_case(args, precision, batch, k, n)


if __name__ == "__main__":
    main()
