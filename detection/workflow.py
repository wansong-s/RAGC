"""Build the Tiny COCO model and resolve its dataset configuration."""

from pathlib import Path

import torch
from mmcv import Config
from mmdet.core import get_classes
from mmdet.models import build_detector

from models.checkpoints import load_checkpoint_file


CONFIG = Path(__file__).parent / "configs/coco/casc_mask_rcnn_ragc_t_in1k_fpn_3x_coco.py"


def load_config(data_root=None):
    cfg = Config.fromfile(str(CONFIG))
    if data_root is not None:
        for split, images in (("train", "train2017"), ("val", "val2017"), ("test", "val2017")):
            cfg.data[split].img_prefix = str(Path(data_root) / images)
            cfg.data[split].ann_file = str(Path(data_root) / "annotations" / f"instances_{images}.json")
    return cfg


def make_detector(cfg=None, checkpoint=None):
    cfg = load_config() if cfg is None else cfg
    model = build_detector(cfg.model)
    if checkpoint is not None:
        state, meta = load_checkpoint_file(checkpoint)
        model.load_state_dict(state, strict=True)
        model.CLASSES = meta.get("CLASSES", get_classes("coco"))
        model.PALETTE = meta.get("PALETTE")
    return model


def set_fp32():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
