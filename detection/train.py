"""Fine-tune RAGC-T Cascade Mask R-CNN on COCO train2017."""

import argparse
from pathlib import Path

import torch
from mmcv.runner import get_dist_info, init_dist
from mmdet.apis import set_random_seed, train_detector
from mmdet.datasets import build_dataset
from mmdet.utils import setup_multi_processes

from models.checkpoints import DENSE_INIT_FILE, download_checkpoint
from .workflow import load_config, make_detector, set_fp32


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    weights = parser.add_mutually_exclusive_group(required=True)
    weights.add_argument("--backbone-checkpoint", type=Path)
    weights.add_argument("--pretrained", action="store_true", help="download the three-tap ImageNet initializer")
    weights.add_argument("--resume", type=Path)
    parser.add_argument("--local-rank", "--local_rank", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("training requires CUDA")

    set_fp32()
    cfg = load_config(args.data_root)
    setup_multi_processes(cfg)
    init_dist("pytorch", **cfg.dist_params)
    _, world_size = get_dist_info()
    checkpoint = download_checkpoint(DENSE_INIT_FILE) if args.pretrained else args.backbone_checkpoint
    cfg.model.backbone.pretrained = str(checkpoint) if checkpoint else None
    cfg.resume_from = str(args.resume) if args.resume else None
    cfg.gpu_ids = range(world_size)
    cfg.device = "cuda"
    cfg.seed = args.seed
    cfg.work_dir = str(args.work_dir)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    set_random_seed(args.seed)
    model = make_detector(cfg)
    model.init_weights()
    dataset = build_dataset(cfg.data.train)
    model.CLASSES = dataset.CLASSES
    cfg.checkpoint_config.meta = dict(CLASSES=dataset.CLASSES)
    train_detector(model, [dataset], cfg, distributed=True, validate=True)


if __name__ == "__main__":
    main()
