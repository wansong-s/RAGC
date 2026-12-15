"""Compare RAGC inference methods using one released checkpoint and input."""

import argparse
import csv
import time
from importlib.util import find_spec
from pathlib import Path
from statistics import median

import numpy as np
import torch
from torch import nn
from torchvision import transforms
from PIL import Image

from models import MODEL_VARIANTS, create_model
from models.checkpoints import (
    CLASSIFICATION_FILES, DENSE_INIT_FILE, DETECTION_FILE, SEGMENTATION_FILE,
    download_checkpoint,
)
from models.ragc import CACHE_LEVELS, INFERENCE_METHODS, RAGCOperator
from .execution import EXECUTIONS, MeasuredOp, execution_modes, REFRESH, input_copy, prepare_execution


TASK_SIZES = {
    "classification": (224, 224),
    "segmentation": (512, 512),
    "detection": (800, 1344),
}


def load_model(args):
    checkpoint = args.checkpoint
    if args.task == "classification":
        filename = DENSE_INIT_FILE if args.dense_init else CLASSIFICATION_FILES[args.model]
        checkpoint = checkpoint or download_checkpoint(filename)
        model = create_model(args.model, checkpoint=checkpoint, dense_init=args.dense_init)
        return model, model, Path(checkpoint).name
    if args.task == "segmentation":
        from segmentation.workflow import make_segmentor

        checkpoint = checkpoint or download_checkpoint(SEGMENTATION_FILE)
        model = make_segmentor(checkpoint=checkpoint)
    else:
        from detection.workflow import make_detector

        checkpoint = checkpoint or download_checkpoint(DETECTION_FILE)
        model = make_detector(checkpoint=checkpoint)
    return model, model.backbone, Path(checkpoint).name


def replace_sync_batch_norm_for_cpu(model):
    """Use equivalent evaluation BatchNorm for CPU on older PyTorch."""
    for module in model.modules():
        for name, child in list(module.named_children()):
            if isinstance(child, nn.SyncBatchNorm):
                norm = nn.BatchNorm2d(child.num_features, child.eps, child.momentum,
                                      child.affine, child.track_running_stats)
                norm.load_state_dict(child.state_dict())
                setattr(module, name, norm)


def model_input(args, height, width, device):
    if args.image is None:
        rng = torch.Generator().manual_seed(args.seed)
        return torch.randn(args.batch_size, 3, height, width, generator=rng).to(device)
    preprocess = transforms.Compose([
        transforms.Resize((height, width), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    with Image.open(args.image) as photo:
        image = preprocess(photo.convert("RGB"))
    return image.unsqueeze(0).repeat(args.batch_size, 1, 1, 1).to(device)


def model_forward(model, task, image, detector_scope="full", bbox_rois=1000, mask_rois=100, seed=42):
    if task == "classification":
        return model, model, "classifier_logits"
    shape = (*image.shape[-2:], 3)
    metadata = [
        dict(img_shape=shape, ori_shape=shape, pad_shape=shape,
             scale_factor=np.ones(4, dtype=np.float32), flip=False,
             batch_input_shape=image.shape[-2:])
        for _ in range(image.shape[0])
    ]
    if task == "segmentation":
        def segment(x):
            return model.encode_decode(x, metadata)

        return segment, segment, "segmentation_logits"

    if detector_scope == "fixed-roi":
        from .fixed_roi import fixed_detector_forward

        forward = fixed_detector_forward(model, image, bbox_rois, mask_rois, seed)
        return forward, forward, "rpn_bbox_and_mask_tensors"

    def detect(x):
        return model.simple_test(x, metadata, rescale=False)

    # NMS and mask thresholds can amplify small rounding differences.
    return detect, model.extract_feat, "detector_fpn_features"


def time_forward(operation, image, args):
    device = image.device
    replay = operation.timed_call(image) if isinstance(operation, MeasuredOp) and operation.source is not None else None
    timings = []
    for _ in range(args.repeats):
        for _ in range(args.warmup):
            if replay is None:
                operation(image)
            else:
                replay()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        for _ in range(args.iterations):
            start = time.perf_counter()
            if replay is None:
                operation(image)
            else:
                replay()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timings.append((time.perf_counter() - start) * 1000)
    return median(timings)


def weight_cache_mib(backbone):
    # Sec. 3.4 and Appendix H.4. Count resident learned cache tensors only.
    # The shared C1 geometry and temporary activations live elsewhere.
    return sum(t.numel() * t.element_size()
               for block in backbone.modules() if isinstance(block, RAGCOperator)
               for tables in block._cache.values() for t in tables) / 2 ** 20


@torch.inference_mode()
def run_methods(model, backbone, image, args, checkpoint):
    forward, verify, output_kind = model_forward(
        model, args.task, image, args.detector_scope, args.bbox_rois, args.mask_rois, args.seed,
    )
    use_amp = args.precision == "fp16"
    rtol, atol = (0.03, 0.05) if use_amp else (1e-4, 2e-4)
    device = image.device
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    height, width = image.shape[-2:]
    rows = []
    with torch.autocast("cuda", enabled=use_amp, dtype=torch.float16):
        # Appendix G.2. On one checkpoint, use C1 as the numerical reference
        # before timing other implementations with the same input and weights.
        backbone.set_inference_method("C1")
        expected = verify(image)
        for method in args.methods:
            backbone.set_inference_method(method)
            actual = verify(image)
            torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol, check_dtype=False,
                                       msg=lambda msg: f"{method} vs C1 ({output_kind})\n{msg}")
            del actual
            detection_counts = ""
            if args.detector_scope == "full":
                detection_counts = ",".join(str(sum(map(len, boxes))) for boxes, _ in forward(image))
            common = dict(
                task=args.task, checkpoint=checkpoint, method=method,
                device=str(device), device_name=device_name, precision="amp_fp16" if use_amp else "fp32",
                input_name=args.image.name if args.image else "synthetic",
                batch_size=image.shape[0], height=height, width=width, cpu_threads=args.cpu_threads,
                warmup=args.warmup, iterations=args.iterations, repeats=args.repeats, seed=args.seed,
                checked_against_c1=output_kind, detector_scope=args.detector_scope or "",
                bbox_rois_per_image=args.bbox_rois if args.detector_scope == "fixed-roi" else "",
                mask_rois_per_image=args.mask_rois if args.detector_scope == "fixed-roi" else "",
                weight_cache_mib=weight_cache_mib(backbone),
                detections_per_image=detection_counts,
            )
            for execution in execution_modes(args.execution):
                row = dict(common, execution=execution, input_copy=input_copy(execution, args.input_refresh),
                           median_ms_per_batch="", images_per_second="",
                           status="success", error="")
                try:
                    operation = prepare_execution(forward, image, execution, args.input_refresh)
                    milliseconds = time_forward(operation, image, args)
                    row["median_ms_per_batch"] = milliseconds
                    row["images_per_second"] = 1000 * image.shape[0] / milliseconds
                    print(f"{method:5}  {execution:5}  {milliseconds:9.3f} ms/batch  "
                          f"{row['images_per_second']:9.3f} images/s  "
                          f"{row['weight_cache_mib']:8.3f} MiB weight cache", flush=True)
                except RuntimeError as error:
                    if execution != "graph":
                        raise
                    row.update(status="error", error=str(error))
                    print(f"{method:5}  {execution:5}  {error}", flush=True)
                finally:
                    operation = None
                rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASK_SIZES, required=True)
    parser.add_argument("--model", choices=MODEL_VARIANTS, default="ragc_t",
                        help="ImageNet classifier variant")
    parser.add_argument("--dense-init", action="store_true",
                        help="use the three-tap Tiny ImageNet checkpoint")
    checkpoints = parser.add_mutually_exclusive_group(required=True)
    checkpoints.add_argument("--checkpoint", type=Path, help="local released checkpoint")
    checkpoints.add_argument("--pretrained", action="store_true", help="use the public Hugging Face weights")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--methods", nargs="+", choices=INFERENCE_METHODS)
    parser.add_argument("--input-refresh", choices=REFRESH, default="graph")
    parser.add_argument("--execution", choices=EXECUTIONS, default="eager")
    parser.add_argument("--detector-scope", choices=("full", "fixed-roi"),
                        help="use fixed RoIs for a paired Eager/Graph detector comparison")
    parser.add_argument("--bbox-rois", type=int, default=1000, help="fixed box-head RoIs per image")
    parser.add_argument("--mask-rois", type=int, default=100, help="fixed mask-head RoIs per image")
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32",
                        help="FP32 or CUDA AMP FP16")
    parser.add_argument("--image-size", nargs=2, type=int, metavar=("H", "W"))
    parser.add_argument("--image", type=Path, help="resize and normalize a local RGB image for the timed batch")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="save the measurements as CSV")
    parser.add_argument("--dry-run", action="store_true", help="show the selected workloads and execution modes")
    args = parser.parse_args()
    height, width = args.image_size or TASK_SIZES[args.task]
    if min(height, width, args.batch_size, args.iterations, args.repeats, args.cpu_threads) < 1 or args.warmup < 0:
        parser.error("image size, batch size, iterations, repeats and threads must be positive, and warmup nonnegative")
    if args.dense_init and (args.task != "classification" or args.model != "ragc_t"):
        parser.error("--dense-init requires --task classification --model ragc_t")
    if args.task != "classification" and args.model != "ragc_t":
        parser.error("the released dense models use RAGC-T")
    executions = execution_modes(args.execution)
    has_graph = "graph" in executions
    if args.task == "detection":
        args.detector_scope = args.detector_scope or ("fixed-roi" if has_graph else "full")
        if has_graph and args.detector_scope == "full":
            parser.error("use --detector-scope fixed-roi with CUDA Graph or --execution eager for full detection")
        if args.detector_scope == "fixed-roi" and min(args.bbox_rois, args.mask_rois) < 1:
            parser.error("fixed box and mask RoI counts must be positive")
    elif args.detector_scope is not None:
        parser.error("--detector-scope requires --task detection")
    try:
        device = torch.device(args.device)
    except (TypeError, RuntimeError) as exc:
        parser.error(str(exc))
    if device.type not in ("cpu", "cuda"):
        parser.error("--device must select CPU or CUDA")
    args.methods = tuple(dict.fromkeys(args.methods or
                                      (CACHE_LEVELS if device.type == "cpu" else INFERENCE_METHODS)))
    if args.dry_run:
        scope = f"  {args.detector_scope}" if args.detector_scope else ""
        if args.detector_scope == "fixed-roi":
            scope += f"  {args.bbox_rois} box and {args.mask_rois} mask RoIs/image"
        print(f"{args.task}{scope}  B={args.batch_size}  HxW={height}x{width}  {device}  {args.precision}")
        for method in args.methods:
            for execution in executions:
                print(f"  {method:5}  {execution} copy={input_copy(execution, args.input_refresh)}")
        return
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("a visible CUDA GPU is required for this device")
    if device.type == "cpu" and ("Fused" in args.methods or has_graph or args.precision == "fp16"):
        parser.error("Fused, CUDA graphs and FP16 timing require a CUDA device")
    if "Fused" in args.methods and find_spec("triton") is None:
        parser.error("install the root requirements.txt to use Triton")
    if device.type == "cuda":
        torch.cuda.set_device(device if device.index is not None else torch.cuda.current_device())
        device = torch.device("cuda", torch.cuda.current_device())
    if args.checkpoint is not None and not args.checkpoint.is_file():
        parser.error(f"checkpoint file not found: {args.checkpoint}")
    if args.image is not None and not args.image.is_file():
        parser.error(f"input image not found: {args.image}")
    torch.set_num_threads(args.cpu_threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, backbone, checkpoint = load_model(args)
    if device.type == "cpu":
        replace_sync_batch_norm_for_cpu(model)
    if args.precision == "fp16" and args.task == "detection":
        from mmcv.runner import wrap_fp16_model

        # Activate MMDetection's FP32 decorators for box decoding and NMS.
        wrap_fp16_model(model)
    model = model.to(device).eval()
    image = model_input(args, height, width, device)
    print(f"{args.task} {checkpoint}  B={args.batch_size}  HxW={height}x{width}  "
          f"{device}  {args.precision}  {args.execution}  {args.detector_scope or ''} refresh={args.input_refresh}", flush=True)
    rows = run_methods(model, backbone, image, args, checkpoint)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    if any(row["status"] != "success" for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
