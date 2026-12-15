"""Evaluate the released RAGC-T Cascade Mask R-CNN on COCO val2017."""

import argparse
from pathlib import Path

import torch
from mmcv.parallel import MMDataParallel
from mmdet.apis import single_gpu_test
from mmdet.datasets import build_dataloader, build_dataset

from models.checkpoints import DETECTION_FILE, download_checkpoint
from models.ragc import INFERENCE_METHODS
from .workflow import load_config, make_detector, set_fp32


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    weights = parser.add_mutually_exclusive_group(required=True)
    weights.add_argument("--checkpoint", type=Path)
    weights.add_argument("--pretrained", action="store_true")
    parser.add_argument("--method", choices=INFERENCE_METHODS, default="C1")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("COCO evaluation requires a visible CUDA GPU in this entry point")

    torch.cuda.set_device(args.gpu_id)
    set_fp32()
    cfg = load_config(args.data_root)
    cfg.data.test.test_mode = True
    cfg.model.train_cfg = None
    checkpoint = download_checkpoint(DETECTION_FILE) if args.pretrained else args.checkpoint
    model = make_detector(cfg, checkpoint).eval()
    model.backbone.set_inference_method(args.method)
    dataset = build_dataset(cfg.data.test)
    model.CLASSES = dataset.CLASSES
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=args.workers,
                              dist=False, shuffle=False)
    wrapped = MMDataParallel(model.cuda(args.gpu_id), device_ids=[args.gpu_id])
    outputs = single_gpu_test(wrapped, loader)
    print(dataset.evaluate(outputs, metric=["bbox", "segm"]))


if __name__ == "__main__":
    main()
