"""Evaluate one ImageNet-1K classifier on one device or under torchrun."""

import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode

from models import MODEL_VARIANTS, create_model
from models.ragc import INFERENCE_METHODS


# Sec. 4.1, Table 2. Evaluate the same checkpoint across these square
# resolutions. Appendix B.3 extends the comparison across model sizes.
PAPER_SIZES = [(s, s) for s in (224, 256, 320, 384, 448, 512, 560)]
ORIGINAL_GRID = [(s, s) for s in (128, 160, 192)] + PAPER_SIZES + [
    (160, 224), (224, 160), (224, 320), (320, 224),
    (160, 320), (320, 160), (384, 512), (512, 384),
]


def parse_size(value):
    try:
        sides = [int(side) for side in value.lower().split("x")]
    except ValueError:
        raise argparse.ArgumentTypeError("use an integer or HxW") from None
    if len(sides) not in (1, 2) or min(sides) < 1:
        raise argparse.ArgumentTypeError("use a positive integer or HxW")
    return tuple(sides * 2 if len(sides) == 1 else sides)


def make_transform(height, width):
    interpolation = InterpolationMode.BICUBIC
    target = (height, width)
    # Appendix H.2. Preserve aspect ratio for small squares before cropping.
    # For rectangles, apply the 0.875 crop rule independently to short sides.
    if height == width and height <= 224:
        spatial = [transforms.Resize(int(height / .875), interpolation), transforms.CenterCrop(target)]
    else:
        resized = tuple(int(side / .875) if side <= 224 else side for side in target)
        spatial = [transforms.Resize(resized, interpolation)]
        if resized != target:
            spatial.append(transforms.CenterCrop(target))
    return transforms.Compose(spatial + [
        transforms.ToTensor(),
        transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
    ])


def batch_for_size(batch_size, height, width):
    longest = max(height, width)
    if longest > 512:
        return max(batch_size // 4, 1)
    if longest > 384:
        return max(batch_size // 2, 1)
    return batch_size


@torch.no_grad()
def evaluate(model, loader, device):
    tally = torch.zeros(3, device=device, dtype=torch.int64)
    for images, labels in loader:
        logits = model(images.to(device, non_blocking=True))
        labels = labels.to(device, non_blocking=True)
        tally[0] += logits.argmax(dim=1).eq(labels).sum()
        top5 = logits.softmax(dim=1).topk(5).indices
        tally[1] += top5.eq(labels[:, None]).any(dim=1).sum()
        tally[2] += labels.numel()
    if dist.is_initialized():
        dist.all_reduce(tally, op=dist.ReduceOp.SUM)
    return tally.tolist()


def run(args, device, rank, world_size):
    model = create_model(args.model, pretrained=args.pretrained,
                         checkpoint=args.checkpoint, dense_init=args.dense_init)
    model.to(device).eval().set_inference_method(args.cache)
    for height, width in args.sizes:
        dataset = datasets.ImageFolder(args.val_dir, transform=make_transform(height, width))
        if len(dataset.classes) != 1000:
            raise ValueError(f"expected 1,000 class folders, found {len(dataset.classes)}")
        batch = batch_for_size(args.batch_size, height, width)
        # A rank-strided sampler covers the dataset once, without padding.
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=batch, num_workers=args.workers, drop_last=False,
            pin_memory=device.type == "cuda", sampler=range(rank, len(dataset), world_size),
        )
        correct1, correct5, total = evaluate(model, loader, device)
        if total != len(dataset):
            raise RuntimeError(f"counted {total} samples, expected {len(dataset)}")
        if rank == 0:
            print(f"{height}x{width}  n={total}  batch/device={batch}  "
                  f"Top-1={100 * correct1 / total:.2f}  Top-5={100 * correct5 / total:.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_VARIANTS, default="ragc_t")
    parser.add_argument("--dense-init", "--dense_init", action="store_true",
                        help="use the three-tap RAGC-T ImageNet initializer")
    parser.add_argument("--val-dir", required=True, type=Path, help="ImageNet-1K val/ class folders")
    weights = parser.add_mutually_exclusive_group(required=True)
    weights.add_argument("--checkpoint", type=Path)
    weights.add_argument("--pretrained", action="store_true")
    sizes = parser.add_mutually_exclusive_group()
    sizes.add_argument("--sizes", nargs="+", type=parse_size)
    sizes.add_argument("--preset", choices=("paper", "original"),
                       help="Table 2 squares or the full 18-size evaluation grid")
    parser.add_argument("--batch-size", type=int, default=64, help="base batch size per device")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--method", "--cache", dest="cache", choices=INFERENCE_METHODS, default="C1")
    parser.add_argument("--no-tf32", action="store_true", help="disable PyTorch CUDA TF32 backends")
    parser.add_argument("--local-rank", "--local_rank", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("batch size must be positive and worker count must be nonnegative")
    if args.dense_init and args.model != "ragc_t":
        parser.error("--dense-init requires --model ragc_t")
    args.sizes = args.sizes or {"paper": PAPER_SIZES, "original": ORIGINAL_GRID}.get(args.preset, [(224, 224)])

    device = torch.device(args.device)
    if args.cache == "Fused" and (device.type != "cuda" or not torch.cuda.is_available()):
        parser.error("Fused requires a visible CUDA GPU and Triton")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if device.type == "cuda":
        if world_size > 1 or device.index is None:
            device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", args.local_rank)))
        torch.cuda.set_device(device)
        if args.no_tf32:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        if rank == 0:
            print(f"TF32 matmul={torch.backends.cuda.matmul.allow_tf32} "
                  f"cuDNN={torch.backends.cudnn.allow_tf32}", flush=True)
    if world_size > 1:
        dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")
    try:
        run(args, device, rank, world_size)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
