"""Helpers for the RAGC-T UPerNet evaluation and training entry points."""

from pathlib import Path

import torch
from mmcv import Config
from mmcv.runner import DefaultOptimizerConstructor, OPTIMIZER_BUILDERS
from mmseg.models import build_segmentor

from models.checkpoints import load_state_file


CONFIG = Path(__file__).parent / "configs" / "upernet_ragc_t_512_160k_ade20k.py"


@OPTIMIZER_BUILDERS.register_module()
class RAGCAdamWConstructor(DefaultOptimizerConstructor):
    """Use the host's zero weight decay for biases and vectors (layer decay 1)."""

    def add_params(self, params, module, **kwargs):
        decay, no_decay = [], []
        for name, parameter in module.named_parameters():
            if parameter.requires_grad:
                group = no_decay if parameter.ndim == 1 or name.endswith(".bias") else decay
                group.append(parameter)
        params.extend([dict(params=decay), dict(params=no_decay, weight_decay=0.)])


def load_config(data_root=None, multi_scale=False):
    cfg = Config.fromfile(str(CONFIG))
    if data_root is not None:
        for split in ("train", "val", "test"):
            cfg.data[split].data_root = str(data_root)
    if multi_scale:
        cfg.data.test.pipeline[1].img_ratios = [.5, .75, 1., 1.25, 1.5, 1.75]
        cfg.data.test.pipeline[1].flip = True
    return cfg


def make_segmentor(cfg=None, checkpoint=None):
    cfg = load_config() if cfg is None else cfg
    model = build_segmentor(cfg.model)
    if checkpoint is not None:
        model.load_state_dict(load_state_file(checkpoint), strict=True)
    return model


def set_fp32():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
