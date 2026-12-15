"""Random-init, complete-network RAGC / depthwise comparisons with paired execution modes.

Run from the project root with python -m benchmarks.benchmark_end_to_end --run.
No checkpoint or external dataset is read.
"""
import argparse
import csv
from datetime import datetime
import gc
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
import time

import torch

from models.ragc import MODEL_SPECS
from .benchmark_model_inference import TASK_SIZES, replace_sync_batch_norm_for_cpu
from .execution import EXECUTIONS, REFRESH, MeasuredOp, execution_modes, input_copy, prepare_execution
from .model_variants import (build_network, check_fused_stages, make_workload,
                             schedules, sites, substitute)


FIELDS = (
    "task", "model", "backend", "method", "scope", "execution", "graph_coverage", "input_copy",
    "precision", "batch_size", "height", "width", "fps", "median_ms_batch", "p90_ms_batch",
    "status", "error", "ragc_sites", "unchanged_3x3", "schedule", "checked_against",
    "bbox_rois", "mask_rois", "score_thr", "detections_per_image", "seed", "tune",
    "warmup", "iterations", "repeats", "device", "run_medians_ms",
)


def positive(v):
    value = int(v)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group()
    action.add_argument("--run", action="store_true", help="validate and measure")
    action.add_argument("--dry-run", action="store_true", help="preview only (default)")
    action.add_argument("--check-only", action="store_true", help="validate each forward without timing")
    p.add_argument("--task", choices=("all", *TASK_SIZES), default="all")
    p.add_argument("--model", choices=tuple(MODEL_SPECS), default="ragc_t")
    p.add_argument("--backend", choices=("native", "openmmlab"), default="native",
                   help="dense prediction heads. The classifier always uses models.create_model")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--methods", nargs="+", type=str.lower,
                   help="c1 c2 c3 fused dw5 dw13 dw55 or another dw<odd>")
    p.add_argument("--dw-kernels", type=positive, nargs="+",
                   help="set DW sizes for the default suite, or append to explicit --methods")
    p.add_argument("--execution", choices=EXECUTIONS)
    p.add_argument("--input-refresh", choices=REFRESH, default="none")
    p.add_argument("--precisions", "--precision", nargs="+", choices=("fp16", "fp32"))
    p.add_argument("--batch-sizes", "--batch-size", type=positive, nargs="+", default=[1])
    p.add_argument("--image-size", type=positive, nargs=2, metavar=("H", "W"))
    p.add_argument("--detector-scope", choices=("fixed-roi", "full", "both"), default="both")
    p.add_argument("--bbox-rois", type=positive, default=1000, help="fixed box count or RPN cap per image")
    p.add_argument("--mask-rois", type=positive, default=100, help="fixed mask count or final cap per image")
    p.add_argument("--score-thr", type=float, default=0.,
                   help="full detection. Use 0.05 for the COCO config threshold")
    p.add_argument("--seg-output", choices=("labels", "logits"), default="labels")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--benchmark-iters", "--iterations", type=positive, default=20)
    p.add_argument("--num-runs", "--repeats", type=positive, default=3)
    p.add_argument("--cpu-threads", type=positive, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=Path("output/end_to_end"))
    p.add_argument("--reverse", action="store_true", help="reverse the method order")
    p.add_argument("--tune", action="store_true", help="tune Triton kernels and enable cuDNN search")
    a = p.parse_args(argv)
    try:
        device = torch.device(a.device)
    except (RuntimeError, ValueError, TypeError) as exc:
        p.error(str(exc))
    if device.type not in ("cuda", "cpu"):
        p.error("use cuda or cpu")
    cpu = device.type == "cpu"
    a.execution = a.execution or ("eager" if cpu else "both")
    a.precisions = list(dict.fromkeys(a.precisions or (["fp32"] if cpu else ["fp16"])))
    a.batch_sizes = list(dict.fromkeys(a.batch_sizes))
    kernels = a.dw_kernels or ([] if a.methods else [13, 5])
    methods = a.methods or (["c3"] if cpu else ["c3", "fused"])
    selected = []
    for m in methods + [f"dw{k}" for k in kernels]:
        if m.startswith("dw") and m[2:].isdigit() and int(m[2:]) % 2 == 1:
            m = f"dw{int(m[2:])}"
        elif m not in ("c1", "c2", "c3", "fused"):
            p.error(f"invalid method {m}, use c1 c2 c3 fused or dw<positive odd>")
        if m not in selected:
            selected.append(m)
    a.methods = list(reversed(selected)) if a.reverse else selected
    if a.task != "classification" and a.model != "ragc_t":
        p.error("use --model ragc_t for segmentation, detection or all")
    if a.image_size and a.task == "all":
        p.error("--image-size requires a single task")
    if a.warmup < 0 or not 0 <= a.score_thr <= 1 or not 0 <= a.seed < 2**32:
        p.error("warmup must be nonnegative, seed in [0, 2^32) and score-thr in [0,1]")
    if cpu and (a.execution != "eager" or "fp16" in a.precisions or
                "fused" in a.methods):
        p.error("CPU supports Eager FP32 with c1 c2 c3 and dw methods")
    if a.run or a.check_only:
        if not cpu and (not torch.cuda.is_available() or (device.index or 0) >= torch.cuda.device_count()):
            p.error("select a visible NVIDIA GPU, or use --device cpu for FP32 checks")
        if os.getenv("TRITON_INTERPRET") == "1" and "fused" in a.methods:
            p.error("unset TRITON_INTERPRET for GPU benchmarks")
    return a


def cases(a):
    tasks = TASK_SIZES.keys() if a.task == "all" else [a.task]
    for task in tasks:
        h, w = a.image_size or TASK_SIZES[task]
        scopes = ["logits"] if task == "classification" else [a.seg_output]
        if task == "detection":
            scopes = ["fixed-roi", "full"] if a.detector_scope == "both" else [a.detector_scope]
        for precision in a.precisions:
            for batch in a.batch_sizes:
                yield task, precision, batch, h, w, scopes


def make_row(a, task, precision, batch, h, w, scope, method, mode):
    detection = task == "detection"
    full = detection and scope == "full"
    graph = mode == "graph"
    coverage = ("backbone_fpn_rpn" if full else "whole_forward") if graph else "none"
    layout = MODEL_SPECS[a.model][1]
    return dict(task=task, model=a.model, backend=a.backend if task != "classification" else "native",
                method=method, scope=scope, execution="hybrid" if graph and full else mode,
                graph_coverage=coverage, input_copy=input_copy(mode, a.input_refresh),
                precision="amp_fp16" if precision == "fp16" else "fp32", batch_size=batch,
                height=h, width=w, status="planned", ragc_sites=sum(s.count(13) for s in layout),
                unchanged_3x3=sum(s.count(3) for s in layout), seed=a.seed, tune=a.tune,
                bbox_rois=a.bbox_rois if detection else "", mask_rois=a.mask_rois if detection else "",
                score_thr=a.score_thr if full else "", warmup=a.warmup, iterations=a.benchmark_iters,
                repeats=a.num_runs, device=a.device)


def describe(row):
    return ("{task} {scope} {backend} {model} {method} {execution} {precision} "
            "B={batch_size} {height}x{width} copy={input_copy}").format(**row)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure(fn, image, a):
    """Synchronize each latency sample identically, including the dynamic suffix."""
    timings, medians = [], []
    for _ in range(a.num_runs):
        for _ in range(a.warmup):
            fn()
        _sync(image.device)
        samples = []
        for _ in range(a.benchmark_iters):
            start = time.perf_counter()
            fn()
            _sync(image.device)
            samples.append((time.perf_counter()-start)*1000)
        medians.append(median(samples))
        timings.extend(samples)
    mid = median(timings)
    if not math.isfinite(mid) or mid <= 0:
        raise ValueError("invalid measured duration")
    return dict(fps=round(image.shape[0]*1000/mid, 4), median_ms_batch=round(mid, 6),
                p90_ms_batch=round(sorted(timings)[math.ceil(.90*len(timings))-1], 6),
                run_medians_ms="|".join(f"{m:.6f}" for m in medians), status="ok")


def _tensors(y):
    if isinstance(y, torch.Tensor):
        yield y
    elif isinstance(y, (list, tuple)):
        for z in y:
            yield from _tensors(z)


def _finite(y):
    found = False
    for tensor in _tensors(y):
        found = True
        if tensor.is_floating_point():
            for part in tensor.reshape(-1).split(4194304):
                if not torch.isfinite(part).all().item():
                    raise ValueError("model returned non-finite values")
    if not found:
        raise ValueError("model returned no tensors")


def _validate_output(row, actual):
    batch, h, w = row["batch_size"], row["height"], row["width"]
    if row["scope"] == "full":
        if len(actual) != batch:
            raise ValueError("wrong number of detector outputs")
        if row["backend"] == "native":
            _finite(actual)
            counts = []
            for boxes, scores, labels, masks in actual:
                n = len(scores)
                if boxes.shape != (n, 4) or labels.shape != (n,) or masks.shape != (n, h, w):
                    raise ValueError("unexpected final box, label or mask shape")
                counts.append(n)
        else:
            counts = [sum(map(len, boxes)) for boxes, masks in actual]
        row["detections_per_image"] = "|".join(str(c) for c in counts)
        if not all(counts):
            print("Warning: zero detections in at least one image. Some mask work may be skipped.")
        return
    _finite(actual)
    if row["task"] == "classification":
        ok = actual.shape == (batch, 1000)
    elif row["task"] == "segmentation":
        shape = (batch, 150, h, w) if row["scope"] == "logits" else (batch, h, w)
        ok = actual.shape == shape
    else:
        rpn, boxes, masks = actual
        ok = (len(rpn) == 2 and len(rpn[0]) == len(rpn[1]) == 5 and len(boxes) == len(masks) == 3
              and all(c.shape == (batch*row["bbox_rois"], 81)
                      and d.shape == (batch*row["bbox_rois"], 320) for c, d in boxes)
              and all(m.shape == (batch*row["mask_rois"], 80, 28, 28) for m in masks))
    if not ok:
        raise ValueError("unexpected model output shape")


def _probe(fn, image):
    y = fn(image)
    _finite(y)
    return tuple(t.detach().cpu() for t in _tensors(y))


def _run_one(a, row, model, bb, image, reference, mode, precision):
    method, task, scope = row["method"], row["task"], row["scope"]
    amp = precision == "fp16"
    with torch.no_grad(), torch.autocast(image.device.type, enabled=amp, dtype=torch.float16 if amp else None):
        # Appendix H.4 motivates the matched-site comparison. This driver uses
        # synthetic inputs and random weights for timing, separate from the
        # checkpoint-based evaluations in Secs. 4.1 and 4.2.
        with substitute(bb, method, image, precision, mode, a.tune, a.seed) as desc:
            if len(desc) != row["ragc_sites"]:
                raise ValueError("inconsistent stage layout")
            forward, finish, probe = make_workload(model, image, task, scope, a)
            if not method.startswith("dw"):
                with check_fused_stages(desc, precision):
                    actual = _probe(probe, image)
                rtol, atol = (.03, .05) if amp else (.0002, .0003)
                torch.testing.assert_close(actual, reference, rtol=rtol, atol=atol, check_dtype=False)
                row["checked_against"] = "C3/FPN" if task == "detection" else "C3/logits"
                if method == "fused":
                    row["checked_against"] += "+4_stage_mixers"
                del actual
            else:
                row["checked_against"] = "own_output_shape_and_finiteness"
            if a.tune and mode == "graph":
                # cuDNN algorithm search must happen before capture, including DW.
                forward(image)
            # Sec. 4.3. Input refresh is configurable here. For full detection the
            # dynamic suffix runs after replay and remains inside the timed call.
            operation = prepare_execution(forward, image, mode, a.input_refresh)
            if isinstance(operation, MeasuredOp):
                run = operation.timed_call(image)
                if finish is None:
                    call = run
                else:
                    def call():
                        run()
                        return finish(operation.output)
            elif finish is not None:
                call = lambda: finish(operation(image))
            else:
                call = lambda: operation(image)
            sample = operation(image)
            _validate_output(row, finish(sample) if finish else sample)
            del sample
            row["schedule"] = schedules(desc, method)
            if a.run:
                row.update(measure(call, image, a))
            else:
                row["status"] = "checked"


def _build(a, task, precision, device):
    # Construct outside inference_mode. Trainable parameters keep version counters.
    torch.manual_seed(a.seed)
    model = build_network(a, task)
    if device.type == "cpu":
        replace_sync_batch_norm_for_cpu(model)
    elif task == "detection" and a.backend == "openmmlab" and precision == "fp16":
        from mmcv.runner import wrap_fp16_model
        wrap_fp16_model(model)
    return model.to(device).eval()


def _reference(a, task, scope, model, bb, image, precision):
    if all(m.startswith("dw") for m in a.methods):
        return None
    amp = precision == "fp16"
    with torch.no_grad(), torch.autocast(image.device.type, enabled=amp, dtype=torch.float16 if amp else None):
        bb.set_inference_method("C3")
        if task == "detection":
            return _probe(model.extract_feat, image)
        return _probe(make_workload(model, image, task, scope, a)[2], image)


def _case(a, item, device, emit):
    task, precision, batch, h, w, scopes = item
    rows = [(mode, make_row(a, task, precision, batch, h, w, scope, method, mode))
            for scope in scopes for method in a.methods for mode in execution_modes(a.execution)]
    try:
        model = _build(a, task, precision, device)
        bb = model if task == "classification" else model.backbone
        image = torch.randn(batch, 3, h, w, generator=torch.Generator().manual_seed(a.seed)).to(device)
        reference = _reference(a, task, scopes[0], model, bb, image, precision)
        for _, _, block in sites(bb):
            block.dwconv.clear_cache()
    except Exception as exc:
        for _, row in rows:
            emit(row, exc)
        return
    for mode, row in rows:
        try:
            _run_one(a, row, model, bb, image, reference, mode, precision)
            emit(row)
        except Exception as exc:
            emit(row, exc)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def main(argv=None):
    a = parse_args(argv)
    if not (a.run or a.check_only):
        for task, prec, batch, h, w, scopes in cases(a):
            for scope in scopes:
                for method in a.methods:
                    for mode in execution_modes(a.execution):
                        print(describe(make_row(a, task, prec, batch, h, w, scope, method, mode)))
        print("Plan only. Add --run for timing or --check-only for verification.")
        return 0
    device = torch.device(a.device)
    torch.set_num_threads(a.cpu_threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = a.tune
    if device.type == "cuda":
        torch.cuda.set_device(device if device.index is not None else torch.cuda.current_device())
        device = torch.device("cuda", torch.cuda.current_device())
    a.device = str(device)
    output = a.output_dir / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    import torchvision
    meta = dict(vars(a), torch_version=torch.__version__, torchvision_version=torchvision.__version__,
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                weights="random", input="seeded_synthetic", sizes=TASK_SIZES,
                timing="synchronized wall clock per batch", tf32=False)
    if "fused" in a.methods:
        try:
            import triton
            meta["triton_version"] = triton.__version__
        except ImportError:
            meta["triton_version"] = None
    (output/"config.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    print(f"Random weights, fixed synthetic input. {meta['gpu'] or 'CPU'}  torch={torch.__version__}")
    if (a.task in ("all", "detection") and a.detector_scope != "fixed-roi"
            and a.execution != "eager"):
        print("Full detection in hybrid mode captures backbone, FPN and RPN tensors. All postprocessing is timed.")
    failed = 0
    with (output/"fps.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()

        def emit(row, exc=None):
            nonlocal failed
            if exc is not None:
                failed += 1
                row.update(status="error", error=type(exc).__name__+" "+" ".join(str(exc).split()))
            writer.writerow(row)
            f.flush()
            print(describe(row), row["status"],
                  f"{row['fps']:.2f} FPS" if "fps" in row else row.get("error", ""),
                  row.get("detections_per_image", ""), flush=True)

        for item in cases(a):
            _case(a, item, device, emit)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    print(output/"fps.csv", flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
