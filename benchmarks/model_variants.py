"""Controlled substitutions for inference-only end-to-end measurements."""
from contextlib import contextmanager

import torch
from torch import nn

from models import create_model
from models.ragc import RAGCOperator, _geometry


def build_network(args, task):
    """Use the local architecture only. Never request a pretrained checkpoint."""
    if task == "classification":
        return create_model(args.model)
    if args.backend == "native":
        from .native_dense import UPerNet, CascadeMaskRCNN
        if task == "segmentation":
            return UPerNet()
        return CascadeMaskRCNN(args.bbox_rois, args.mask_rois, args.score_thr)
    if task == "segmentation":
        from segmentation import backbone  # register the backbone
        from segmentation.workflow import make_segmentor
        return make_segmentor()
    from detection import backbone  # register the backbone
    from detection.workflow import load_config, make_detector
    cfg = load_config()
    cfg.model.test_cfg.rpn.max_per_img = args.bbox_rois
    cfg.model.test_cfg.rcnn.max_per_img = args.mask_rois
    cfg.model.test_cfg.rcnn.score_thr = args.score_thr
    return make_detector(cfg=cfg)


def sites(backbone):
    """Return precisely the RAGC sites. A local support of 3 inside RAGC
    is distinct from an original 3x3 depthwise block."""
    result = []
    for i, stage in enumerate(backbone.stages):
        for j, block in enumerate(stage):
            if isinstance(block.dwconv, RAGCOperator):
                if not block.use_global:
                    raise ValueError("unexpected inactive RAGC block")
                result.append((i, j, block))
            elif (block.use_global or not isinstance(block.dwconv, nn.Conv2d)
                  or block.dwconv.kernel_size != (3, 3)):
                raise ValueError("unknown spatial block in the backbone")
    if not result:
        raise ValueError("no RAGC positions found")
    return result


class FrozenC3(nn.Module):
    """Precompute both matrices once for a frozen input shape and weights."""
    cache_level = "C3"

    def __init__(self, original, shape, geometry):
        super().__init__()
        self.shape = shape
        self.group_size, self.channels = original.group_size, original.channels
        # Algorithm 1, C3. Store the two Eq. (4) matrices including I before timing.
        mh, mw = original._matrices_with_residual(geometry, *shape[-2:])
        self.register_buffer("mh", mh, persistent=False)
        self.register_buffer("mw", mw, persistent=False)

    def _get_matrices(self, x, geometry):
        return self.mh, self.mw

    def forward(self, x, geometry):
        if x.shape != self.shape or self.training or torch.is_grad_enabled():
            raise RuntimeError("FrozenC3 requires the prepared shape in inference mode")
        return RAGCOperator.forward(self, x, geometry)


class FrozenFused(nn.Module):
    """Retain only compact tables and the selected launch for this model site."""
    def __init__(self, original, shape, geometry, dtype, graph, tune):
        super().__init__()
        from ._cuda import fused_triton as tr
        self.shape = shape
        # Sec. 3.4, Fused. Keep C*k*(2*H + 2*W - 2) taps for this block.
        # The selected kernel reconstructs Eq. (3) in tiles at execution time.
        th, tw = original._fused_tables(geometry, *shape[-2:], dtype)
        self.register_buffer("th", th, persistent=False)
        self.register_buffer("tw", tw, persistent=False)
        self.selection = tr._select(shape, th.device, dtype, original.group_size,
                                    False, False, tr.PATH, tune, tune and graph)
        self.plan = self.selection.winner

    def forward(self, x, geometry):
        if (x.shape != self.shape or self.training or torch.is_grad_enabled()
                or not x.is_cuda or x.device != self.th.device):
            raise RuntimeError("FrozenFused requires its prepared CUDA shape and device in inference mode")
        inp = x.to(self.th.dtype).contiguous()
        if self.plan is None:
            out = self.selection(inp, self.th, self.tw, self.th)
            self.plan = self.selection.winner
            return out
        return self.plan(inp, self.th, self.tw, self.th)


def _baseline(c, kernel, device, seed):
    # Construct on the CPU with a local RNG. A given site never depends on
    # iteration order, graph capture or another candidate's warm-up.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        op = nn.Conv2d(c, c, kernel, stride=1, padding=kernel//2, groups=c, bias=False)
    return op.to(device).eval()


@contextmanager
def substitute(backbone, method, image, precision, mode, tune=False, seed=42):
    """Modify only block.dwconv/use_global, restore even after a failed capture."""
    if backbone.training or torch.is_grad_enabled():
        raise RuntimeError("call model.eval() and disable gradients before substitution")
    dtype = torch.float16 if precision == "fp16" else torch.float32
    batch, _, height, width = image.shape
    stages, saved = {}, []
    desc = []
    try:
        # Appendix H.4, matched positions. Change only the spatial mixer at
        # global sites. The local blocks and prediction heads stay fixed.
        for i, j, block in sites(backbone):
            orig = block.dwconv
            saved.append((block, orig, orig.cache_level))
            orig.clear_cache()
            c, stride = orig.channels, 4 << i
            h, w = (height+stride-1)//stride, (width+stride-1)//stride
            shape = (batch, c, h, w)
            if method.startswith("dw"):
                kernel = int(method[2:])
                if kernel < 1 or kernel % 2 == 0:
                    raise ValueError("the depthwise kernel must be positive and odd")
                block.dwconv = _baseline(c, kernel, image.device, seed + i*1000 + j)
                block.use_global = False
            elif method in ("c1", "c2"):
                orig.set_inference_method(method.upper())
            else:
                if i not in stages:
                    stages[i] = _geometry(h, w, image.device, torch.float32)
                if method == "c3":
                    new = FrozenC3(orig, shape, stages[i])
                elif method == "fused":
                    if not image.is_cuda:
                        raise RuntimeError("Triton requires CUDA")
                    new = FrozenFused(orig, shape, stages[i], dtype, mode == "graph", tune)
                else:
                    raise ValueError("unknown comparison method")
                block.dwconv = new.eval()
            desc.append((i, j, h, w, orig.group_size, block.dwconv))
        yield desc
    finally:
        for block, orig, level in saved:
            block.dwconv = orig
            block.use_global = True
            orig.clear_cache()
            orig.set_inference_method(level)


def schedules(desc, method):
    result = []
    for stage, _, height, width, k, op in desc:
        kernel = op.plan.name if isinstance(op, FrozenFused) else method
        tag = f"S{stage+1}-{height}x{width}-k{k}-{kernel}"
        if tag not in result:
            result.append(tag)
    return "|".join(result)


def make_workload(model, image, task, scope, args):
    """Return a capturable forward, optional dynamic suffix and a reference probe."""
    if task == "classification":
        return model, None, model
    h, w = image.shape[-2:]
    if args.backend == "openmmlab":
        import numpy as np
        shape = (h, w, 3)
        metadata = [dict(img_shape=shape, ori_shape=shape, pad_shape=shape, flip=False,
                         scale_factor=np.ones(4, dtype=np.float32), batch_input_shape=(h, w))
                    for _ in range(image.shape[0])]
    if task == "segmentation":
        def segment_logits(x):
            return model(x) if args.backend == "native" else model.encode_decode(x, metadata)
        if args.seg_output == "labels":
            def segment_labels(x):
                return segment_logits(x).argmax(dim=1)
            return segment_labels, None, segment_logits
        return segment_logits, None, segment_logits
    if scope == "fixed-roi":
        from .fixed_roi import fixed_detector_forward
        fn = fixed_detector_forward(model, image, args.bbox_rois, args.mask_rois, args.seed)
        return fn, None, model.extract_feat
    if args.backend == "native":
        return model.prefix, lambda state: model.finish(state, (h, w)), model.extract_feat

    # Same split as simple_test_rpn and CascadeRoIHead.simple_test. All
    # variable-size results, including NMS and pasting, stay outside capture.
    def prefix(x):
        features = model.extract_feat(x)
        return features, model.rpn_head(features)

    def finish(state):
        features, proposals = state
        boxes = model.rpn_head.get_bboxes(*proposals, img_metas=metadata)
        return model.roi_head.simple_test(features, boxes, metadata, rescale=False)
    return prefix, finish, model.extract_feat


@contextmanager
def check_fused_stages(desc, precision):
    """Check the first sample at one actual fused site per stage before LayerScale.

    A tiny layer scale could hide a broken mixer in the final model logits.
    Reconstruct the dense C3 matrices from that site's exact compact tables.
    No hooks remain during capture or timing.
    """
    from ._cuda.toeplitz_reference import dense_reference

    expected, checked, handles = set(), set(), []

    def hook_for(stage, k):
        def check(op, inputs, output):
            x = inputs[0][:1].to(op.th.dtype)
            # Appendix A.5. The compact taps already include I. Expanding them
            # with another residual would count the Eq. (4) skip twice.
            ref = dense_reference(x, op.th.T, op.tw.T, k, residual=False)
            rtol, atol = (.01, .004) if precision == "fp16" else (.002, .0002)
            torch.testing.assert_close(output[:1], ref, rtol=rtol, atol=atol,
                                       msg=lambda msg: f"stage {stage+1} Fused vs C3\n{msg}")
            checked.add(stage)
        return check

    try:
        for stage, _, _, _, k, op in desc:
            if isinstance(op, FrozenFused) and stage not in expected:
                handles.append(op.register_forward_hook(hook_for(stage, k)))
                expected.add(stage)
        yield
        if expected != checked:
            raise RuntimeError("not all selected Fused stages were executed")
    finally:
        for handle in handles:
            handle.remove()
