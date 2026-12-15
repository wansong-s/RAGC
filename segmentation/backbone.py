# SPDX-License-Identifier: Apache-2.0
from mmseg.models.builder import BACKBONES

from models.dense import RAGCTinyDenseBackbone


@BACKBONES.register_module()
class RAGCTinyBackbone(RAGCTinyDenseBackbone):
    """Register the shared three-tap Tiny backbone in MMSegmentation."""
