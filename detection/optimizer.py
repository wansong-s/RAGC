# SPDX-License-Identifier: Apache-2.0
# Layer assignments follow the UniRepLKNet Cascade Mask R-CNN optimizer.

from mmcv.runner import DefaultOptimizerConstructor, OPTIMIZER_BUILDERS


def layer_id(name, last_backbone_layer):
    if name.startswith("backbone.downsample_layers."):
        stage = int(name.split(".")[2])
        return (0, 2, 3, last_backbone_layer)[stage]
    if name.startswith("backbone.stages."):
        _, _, stage, block, *_ = name.split(".")
        if int(stage) == 2:
            return 3 + int(block) // 3
        return (1, 2, 3, last_backbone_layer)[int(stage)]
    return last_backbone_layer + 1


@OPTIMIZER_BUILDERS.register_module()
class RAGCLayerDecayOptimizerConstructor(DefaultOptimizerConstructor):
    """Use the host's layer-wise decay and zero decay on biases and vectors."""

    def add_params(self, params, module, **kwargs):
        groups = {}
        last_backbone_layer = self.paramwise_cfg["num_layers"]
        decay_rate = self.paramwise_cfg["decay_rate"]
        for name, parameter in module.named_parameters():
            if not parameter.requires_grad:
                continue
            layer = layer_id(name, last_backbone_layer)
            use_decay = parameter.ndim != 1 and not name.endswith(".bias")
            key = (layer, use_decay)
            if key not in groups:
                scale = decay_rate ** (last_backbone_layer + 1 - layer)
                groups[key] = dict(params=[], lr=self.base_lr * scale,
                                   weight_decay=self.base_wd if use_decay else 0.)
            groups[key]["params"].append(parameter)
        params.extend(groups.values())
