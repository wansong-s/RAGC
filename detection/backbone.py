# SPDX-License-Identifier: Apache-2.0
from mmdet.models.builder import BACKBONES

from models.dense import RAGCTinyDenseBackbone


@BACKBONES.register_module()
class RAGCTinyDetectionBackbone(RAGCTinyDenseBackbone):
    """Register the shared three-tap Tiny backbone in MMDetection."""
