"""Evaluate the released RAGC-T UPerNet checkpoint on the ADE20K validation split."""

import argparse
from pathlib import Path

import torch
from mmseg.apis import single_gpu_test
from mmseg.datasets import build_dataloader, build_dataset
from mmseg.utils import build_dp

from models.checkpoints import SEGMENTATION_FILE, download_checkpoint
from models.ragc import INFERENCE_METHODS
from .workflow import load_config, make_segmentor, set_fp32


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    weights = parser.add_mutually_exclusive_group(required=True)
    weights.add_argument("--checkpoint", type=Path)
    weights.add_argument("--pretrained", action="store_true")
    parser.add_argument("--multi-scale", action="store_true")
    parser.add_argument("--method", choices=INFERENCE_METHODS, default="C1")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("ADE20K evaluation requires a visible CUDA GPU in this entry point")

    torch.cuda.set_device(args.gpu_id)
    set_fp32()
    cfg = load_config(args.data_root, args.multi_scale)
    checkpoint = download_checkpoint(SEGMENTATION_FILE) if args.pretrained else args.checkpoint
    model = make_segmentor(cfg, checkpoint).eval()
    model.backbone.set_inference_method(args.method)
    dataset = build_dataset(cfg.data.test)
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=args.workers,
                              dist=False, shuffle=False)
    model.CLASSES = dataset.CLASSES
    model.PALETTE = dataset.PALETTE
    wrapped = build_dp(model, "cuda", device_ids=[args.gpu_id])
    results = single_gpu_test(wrapped, loader, pre_eval=True)
    dataset.evaluate(results, metric="mIoU")


if __name__ == "__main__":
    main()
