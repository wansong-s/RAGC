"""Shared RAGC-T backbone for dense prediction."""

from .checkpoints import load_state_file
from .ragc import RAGC


class RAGCTinyDenseBackbone(RAGC):
    def __init__(self, drop_path_rate=.2, pretrained=None, with_cp=False):
        # RAGC, Sec. 4.2 and Appendix A.5. Both UPerNet and Cascade Mask R-CNN
        # consume the four stage outputs of the three-tap Stage-4 Tiny backbone.
        super().__init__("ragc_t", num_classes=None, use_sync_bn=True,
                         drop_path_rate=drop_path_rate, with_cp=with_cp)
        self.pretrained = pretrained

    def init_weights(self):
        if self.pretrained is None:
            return
        state = load_state_file(self.pretrained)
        # Keep the matching ImageNet mixer weights. The four output norms replace
        # the classifier normalization and head when transferring to dense tasks.
        classifier = {"norm.weight", "norm.bias", "head.weight", "head.bias"}
        state = {key: tensor for key, tensor in state.items() if key not in classifier}
        result = self.load_state_dict(state, strict=False)
        output_norms = {f"norm{i}.{name}" for i in range(4) for name in ("weight", "bias")}
        if not set(result.missing_keys).issubset(output_norms) or result.unexpected_keys:
            raise RuntimeError(f"expected the three-tap Tiny ImageNet initialization, got {result}")
