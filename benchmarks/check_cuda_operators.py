"""Check every benchmark operator on a GPU in Eager and CUDA Graph modes."""

import argparse

import torch
from torch.nn import functional as F

from . import benchmark_cascaded_1d as cascaded
from . import benchmark_ragc as bench
from ._cuda.cufft_xt import clear_plan_cache
from .compact_operators import C3_TOLERANCES
from .execution import MeasuredOp
from .igemm import require_igemm


def cases(channels, shapes, precisions, groups, methods, serial_lengths, batch=1):
    common = dict(channels=channels, feature_sizes=shapes, precisions=precisions)
    r_cfg = bench.BenchmarkConfig(
        **common, ragc_k_values=groups, methods=tuple(m for m in methods if m != "serial1d"))
    yield from bench.generate_tasks(r_cfg, batch_size=batch)
    if "serial1d" in methods:
        s_cfg = cascaded.BenchmarkConfig(
            **common, serial1d_k_values=groups, serial1d_kernel_sizes=serial_lengths)
        yield from cascaded.generate_tasks(s_cfg, batch_size=batch)


@torch.no_grad()
def check_case(task, channels, device, label):
    method, param, height, width, batch, precision = task
    if method == "DWConv2D-Acc":
        require_igemm(precision, "graph")
    bench.configure_cuda_backends(allow_tf32=precision == "tf32")
    bench.set_random_seed(42)
    runner = cascaded if method.startswith("Serial1D-") else bench
    op, x = runner._init_module_on_device(method, channels, param, height, width, batch, device, precision)
    op.eval()
    inputs = (x, x.mul(-.5).add_(.125))
    expected = [op(value) for value in inputs]
    for y in expected:
        if y.shape != x.shape or y.dtype != x.dtype or not y.isfinite().all().item():
            raise AssertionError(f"unexpected output shape, dtype or non-finite values: {y.shape}, {y.dtype}")

    # Compare operators of the same mathematical family on the same inputs.
    rtol, atol = C3_TOLERANCES[precision]
    if method.startswith("RAGC-") and method != "RAGC-C3":
        bench.set_random_seed(42)
        # Eqs. (1)-(4). Resetting the seed reproduces the same generator for
        # the dense reference, isolating differences in cache and execution.
        c3, _ = bench._init_module_on_device(
            "RAGC-C3", channels, param, height, width, batch, device, precision)
        for value, output in zip(inputs, expected):
            torch.testing.assert_close(output, c3(value), rtol=rtol, atol=atol)
    elif method == "DWConv2D-Acc":
        for value, output in zip(inputs, expected):
            dw13 = F.conv2d(value, op.conv.weight, op.conv.bias, padding=param // 2, groups=channels)
            torch.testing.assert_close(output, dw13, rtol=rtol, atol=atol)
    print(f"PASS eager {label}", flush=True)

    graph = MeasuredOp(op, x)
    for value, output in zip(inputs, expected):
        torch.testing.assert_close(graph(value), output, rtol=rtol, atol=atol)
    del graph
    # Exercise the timed path with two values at the same source address.
    for direct in (False, True):
        source = x.clone()
        fixed = MeasuredOp(op, source, fixed_input=True, direct=direct)
        run = fixed.timed_call(source)
        for value, output in zip(inputs, expected):
            source.copy_(value)
            run()
            torch.testing.assert_close(fixed.output, output, rtol=rtol, atol=atol)
        del run, fixed, source
    print(f"PASS graph {label}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0, help="visible CUDA device index")
    parser.add_argument("--channels", type=int, default=256)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1])
    parser.add_argument("--feature-sizes", nargs="+", default=["56x56"])
    parser.add_argument("--precisions", nargs="+", choices=bench.PRECISIONS, default=["fp32", "fp16"])
    parser.add_argument("--groups", type=int, nargs="+", choices=(1, 2, 4, 8), default=[1],
                        help="channels per group for RAGC and cascaded 1D")
    parser.add_argument("--serial1d-kernels", type=int, nargs="+", default=list(cascaded.S1D_KERNELS))
    parser.add_argument("--methods", type=str.lower, nargs="+", choices=("all",) + bench.OPERATOR_METHODS,
                        default=["all"])
    parser.add_argument("--dry-run", action="store_true", help="list the paired checks without a GPU")
    args = parser.parse_args()
    shapes = bench.parse_feature_sizes(args.feature_sizes)
    if args.channels < 1 or any(args.channels % k for k in args.groups):
        parser.error("channels must be positive and divisible by the requested groups")
    if min(args.batch_sizes) < 1:
        parser.error("batch sizes must be positive")
    if min(side for shape in shapes for side in shape) < 1:
        parser.error("feature sizes must be positive")
    if any(size < 1 or size % 2 == 0 for size in args.serial1d_kernels):
        parser.error("cascaded 1D kernel lengths must be positive and odd")
    methods = bench.OPERATOR_METHODS if "all" in args.methods else args.methods
    tasks = [task for batch in args.batch_sizes for task in
             cases(args.channels, shapes, args.precisions, args.groups, methods, args.serial1d_kernels, batch)]

    if not args.dry_run:
        if not torch.cuda.is_available() or not 0 <= args.device < torch.cuda.device_count():
            parser.error("a visible NVIDIA CUDA GPU is required")
        device = torch.device("cuda", args.device)
        torch.cuda.set_device(device)
        print(f"Checking {torch.cuda.get_device_name(device)} with PyTorch {torch.__version__}")

    failures = 0
    for task in tasks:
        method, param, h, w, batch, precision = task
        label = f"{method} p={param} {precision} B={batch} C={args.channels} {h}x{w}"
        if args.dry_run:
            print(f"eager, graph  {label}")
            continue
        try:
            check_case(task, args.channels, device, label)
        except (AssertionError, ImportError, RuntimeError, TypeError, ValueError) as error:
            failures += 1
            print(f"FAIL {label}: {error}", flush=True)
        finally:
            if method == "RAGC-FFT-Native":
                torch.cuda.synchronize(device)
                clear_plan_cache()

    if args.dry_run:
        print(f"{len(tasks)} configurations, {2 * len(tasks)} planned mode checks")
    else:
        print(f"{len(tasks) - failures}/{len(tasks)} configurations passed in both modes")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
