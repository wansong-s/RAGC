# SPDX-License-Identifier: Apache-2.0
# Adapted from the authors' DSGFE implementation and UniRepLKNet.
"""RAGC operators and ImageNet, ADE20K and COCO backbones."""

from collections import OrderedDict
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from timm.models.layers import DropPath, trunc_normal_


# RAGC, Appendix A.1, Table S1 and Algorithm S1. Each variant lists stage widths
# and block types. Tag 13 selects full-axis RAGC and 3 selects local DW 3x3.
MODEL_SPECS = {
    "ragc_p": ((64, 128, 256, 512), ((13, 3), (13, 3), (13, 3) * 3, (13, 3))),
    "ragc_n": ((80, 160, 320, 640), ((13, 3), (13, 3), (13, 3) * 4, (13, 3))),
    "ragc_t": ((80, 160, 320, 640), ((13, 3, 13), (13, 3, 13), (13, 3) * 9, (13, 3, 13))),
    "ragc_s": ((96, 192, 384, 768), ((13, 3, 13), (13, 3, 13), (13, 3, 3) * 9, (13, 3, 13))),
}
CACHE_LEVELS = ("C1", "C2", "C3")
INFERENCE_METHODS = CACHE_LEVELS + ("Fused",)
CACHE_LIMIT = 4


def _cached(cache, key, build):
    # Appendix A.5, Table S4. Keep up to four keys per cache and evict the
    # least recently used one when a new shape or precision takes its place.
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    value = cache[key] = build()
    if len(cache) > CACHE_LIMIT:
        cache.popitem(last=False)
    return value


@torch.inference_mode(False)
@torch.no_grad()
def axis_geometry(length, device, dtype=torch.float32):
    # Algorithm 1, C1. Sample the 2N-1 signed offsets in increasing order.
    # For a singleton axis the sole offset is zero, so use a unit denominator.
    coordinates = torch.arange(1 - length, length, device=device, dtype=dtype)
    coordinates = (coordinates / max(length - 1, 1)).unsqueeze(-1)
    positions = torch.arange(length, device=device)
    # Eqs. (3)-(4). Input i contributes to output j through tap
    # r = j - i. Shifting by N - 1 turns r into a zero-based table index.
    indices = positions[None, :] - positions[:, None] + length - 1
    return coordinates, indices.flatten()


def _geometry(height, width, device, dtype):
    h = axis_geometry(height, device, dtype)
    # Algorithm S1, steps 4-9. Equal lengths share geometry. Each axis still
    # has its own learned weights, even on a square feature map.
    w = h if height == width else axis_geometry(width, device, dtype)
    return h, w


def _autocast_dtype(device_type):
    if device_type not in ("cpu", "cuda"):
        return None
    if hasattr(torch, "get_autocast_dtype"):
        return torch.get_autocast_dtype(device_type) if torch.is_autocast_enabled(device_type) else None
    if device_type == "cuda" and torch.is_autocast_enabled():
        return torch.get_autocast_gpu_dtype()
    if device_type == "cpu" and torch.is_autocast_cpu_enabled():
        return torch.get_autocast_cpu_dtype()
    return None


class RAGCOperator(nn.Module):
    """Apply two residual grouped axial mixers to a NCHW feature map."""

    def __init__(self, channels, group_size, reference_size, static_size):
        super().__init__()
        if channels <= 0 or group_size <= 0 or channels % group_size:
            raise ValueError("channels must be a positive multiple of group_size")
        if reference_size < 1 or static_size < 1 or static_size % 2 != 1:
            raise ValueError("reference_size must be positive and static_size must be positive and odd")
        self.channels = channels
        self.group_size = group_size
        # Sec. 3.2, Eq. (1). R fixes the MLP width at construction. Runtime N
        # sets the sample count. Each offset yields G*k*k = C*k channel pairs.
        hidden = 2 * reference_size - 1
        slots = channels * group_size
        self.cpb_mlp_h = nn.Sequential(nn.Linear(1, hidden), nn.ReLU(inplace=True),
                                       nn.Linear(hidden, slots, bias=False))
        self.cpb_mlp_w = nn.Sequential(nn.Linear(1, hidden), nn.ReLU(inplace=True),
                                       nn.Linear(hidden, slots, bias=False))
        # The trained checkpoints store [local offsets, channels * group_size].
        shape = (static_size, slots)
        self.relative_position_bias_table_h2 = nn.Parameter(torch.zeros(shape))
        self.relative_position_bias_table_w2 = nn.Parameter(torch.zeros(shape))
        self.cache_level = "C1"
        self._cache = OrderedDict()
        self._stamp = None

    def clear_cache(self):
        self._cache.clear()
        self._stamp = None

    def set_cache_level(self, level):
        if level not in CACHE_LEVELS:
            raise ValueError(f"cache level must be one of {CACHE_LEVELS}")
        self.set_inference_method(level)

    def set_inference_method(self, method):
        if method not in INFERENCE_METHODS:
            raise ValueError(f"inference method must be one of {INFERENCE_METHODS}")
        if self.training and method != "C1":
            raise RuntimeError("C2, C3 and Fused require eval mode")
        if method != self.cache_level:
            self.clear_cache()
            self.cache_level = method

    def train(self, mode=True):
        if mode:
            self.set_cache_level("C1")
        return super().train(mode)

    def _apply(self, fn, recurse=True):
        self.clear_cache()
        return super()._apply(fn) if recurse else super()._apply(fn, recurse=False)

    def _table(self, mlp, static, coords, length):
        # Eq. (1) and Lemma 1. Divide the generated taps by the k*N terms
        # in one output sum before adding the unscaled local correction.
        value = mlp(coords.to(mlp[0].weight.dtype))
        value = value / (self.group_size * length)
        # Eq. (2) and Appendix A.5, Eq. (S2). Align both zero offsets, trim
        # unreachable local taps on short axes and pad the rest with zeros.
        center_row = static.shape[0] // 2
        radius = min(center_row, length - 1)
        center = static[center_row - radius:center_row + radius + 1].to(value.dtype)
        pad = length - 1 - radius
        # Store B_a transposed as [C*k, 2*N-1] so each channel pair owns one row.
        return (value + F.pad(center, (0, 0, pad, pad))).transpose(0, 1)

    def tap_tables(self, height, width, geometry):
        h, w = geometry
        th = self._table(self.cpb_mlp_h, self.relative_position_bias_table_h2, h[0], height)
        tw = self._table(self.cpb_mlp_w, self.relative_position_bias_table_w2, w[0], width)
        return th, tw

    def _matrix(self, table, indices, length):
        # Eq. (3), Algorithm S2, steps 4-5. View the gather as [G, k, k, N, N]
        # per axis. Swap the output-channel and input-position axes to pair
        # each input channel with i and each output channel with j.
        k = self.group_size
        return (
            table.index_select(-1, indices)
            .reshape(*table.shape[:-2], self.channels // k, k, k, length, length)
            .transpose(-3, -2)
            .reshape(*table.shape[:-2], self.channels // k, k * length, k * length)
        )

    def _matrices(self, tables, geometry, height, width):
        th, tw = tables
        h, w = geometry
        # Appendix A.5, joint gather. Stack the completed tables only when
        # both axes can use the same flattened index map.
        if height == width:
            return self._matrix(torch.stack((th, tw)), h[1], height).unbind(0)
        return self._matrix(th, h[1], height), self._matrix(tw, w[1], width)

    def _matrices_with_residual(self, geometry, height, width):
        tables = self.tap_tables(height, width, geometry)
        matrices = self._matrices(tables, geometry, height, width)
        # Eq. (4). Cache M + I for C3 so the later product includes the skip once.
        for matrix in matrices:
            matrix.diagonal(dim1=-2, dim2=-1).add_(1)
        return matrices

    def _inference_cache(self, x, build):
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("C2, C3 and Fused require eval mode and disabled gradients")
        try:
            # Sec. 3.4 assumes frozen weights. Invalidate learned caches after
            # parameter replacement or an in-place update that changes the version.
            stamp = tuple((id(weight), weight._version) for weight in self.parameters())
        except RuntimeError:
            if not any(weight.is_inference() for weight in self.parameters()):
                raise
            # Inference tensors have no version counter for cache invalidation.
            self.clear_cache()
            return build()
        if stamp != self._stamp:
            self.clear_cache()
            self._stamp = stamp
        # The weights depend on resolution and numeric format, independently of
        # image content and batch size (Sec. 3.4).
        key = (*x.shape[-2:], x.device, x.dtype, _autocast_dtype(x.device.type))
        return _cached(self._cache, key, build)

    def _get_matrices(self, x, geometry):
        height, width = x.shape[-2:]
        # Algorithm 1 and Fig. 1. C1 rebuilds both learned branches for gradients.
        # C2 reuses B_a but still gathers. A C3 hit skips both generation and gather.
        if self.cache_level == "C1":
            return self._matrices(self.tap_tables(height, width, geometry), geometry, height, width)
        if self.cache_level == "C2":
            tables = self._inference_cache(x, lambda: self.tap_tables(height, width, geometry))
            return self._matrices(tables, geometry, height, width)
        return self._inference_cache(x, lambda: self._matrices_with_residual(geometry, height, width))

    def _fused_tables(self, geometry, height, width, dtype):
        from benchmarks._cuda.toeplitz_reference import fold_residual_into_slot_table

        # Fused (Sec. 3.4 and Appendix A.5) adds the identity at offset zero
        # only for matching input/output channels. No dense matrix is cached.
        th, tw = self.tap_tables(height, width, geometry)
        return tuple(
            fold_residual_into_slot_table(table.to(dtype), size, self.group_size, self.channels).contiguous()
            for table, size in ((th, height), (tw, width))
        )

    def _forward_fused(self, x, geometry):
        from benchmarks._cuda.fused_triton import forward

        height, width = x.shape[-2:]
        # Use the same operand precision as the dense C3 BMM under AMP.
        dtype = _autocast_dtype(x.device.type) or x.dtype
        # Secs. 3.4 and 4.3. On a hit, Triton reads the compact taps and reconstructs
        # the entries of Eq. (3) as each multiplication tile is consumed.
        th, tw = self._inference_cache(x, lambda: self._fused_tables(geometry, height, width, dtype))
        return forward(x.to(dtype).contiguous(), th, tw, self.group_size)

    def forward(self, x, geometry=None):
        batch, channels, height, width = x.shape
        if channels != self.channels:
            raise ValueError(f"expected {self.channels} channels, got {channels}")
        if geometry is None:
            coord_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
            geometry = _geometry(height, width, x.device, coord_dtype)
        if self.cache_level == "Fused":
            return self._forward_fused(x, geometry)
        mh, mw = self._get_matrices(x, geometry)
        k = self.group_size
        groups = channels // k
        # Eq. (4), Algorithm S2, steps 6-8. Each group multiplies B*H rows of
        # length k*W. C1 and C2 add the skip explicitly. C3 already includes it.
        y = x.reshape(batch, groups, k, height, width)
        y = y.permute(1, 0, 3, 2, 4).reshape(groups, batch * height, k * width)
        y = y @ mw if self.cache_level == "C3" else y @ mw + y
        # Algorithm S2, steps 9-12. Feed the width result into the height pass
        # as B*W rows of length k*H per group, then restore NCHW.
        y = y.reshape(groups, batch, height, k, width).transpose(-3, -1)
        y = y.reshape(groups, batch * width, k * height)
        y = y @ mh if self.cache_level == "C3" else y @ mh + y
        return y.reshape(groups, batch, width, k, height).permute(1, 0, 3, 4, 2).reshape(x.shape)


class LayerNorm2d(nn.LayerNorm):
    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)
        variance = (x - mean).square().mean(dim=1, keepdim=True)
        normalized = (x - mean) / torch.sqrt(variance + self.eps)
        return normalized * self.weight[:, None, None] + self.bias[:, None, None]


class SqueezeExcitation(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.down = nn.Conv2d(dim, dim // 4, 1)
        self.up = nn.Conv2d(dim // 4, dim, 1)

    def forward(self, x):
        pooled = F.adaptive_avg_pool2d(x, 1)
        return x * self.up(F.relu(self.down(pooled))).sigmoid()


class GlobalResponseNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, dim))

    def forward(self, x):
        norm = torch.norm(x, p=2, dim=(1, 2), keepdim=True)
        scale = norm / (norm.mean(dim=-1, keepdim=True) + 1e-6)
        return (self.gamma * scale + 1) * x + self.beta


class ToChannelsLast(nn.Module):
    def forward(self, x):
        return x.permute(0, 2, 3, 1)


class ToChannelsFirst(nn.Module):
    def forward(self, x):
        return x.permute(0, 3, 1, 2)


class RAGCBlock(nn.Module):
    def __init__(self, dim, kernel, stage, static_size,
                 drop_path, layer_scale, use_sync_bn, with_cp):
        super().__init__()
        self.use_global = kernel == 13
        self.with_cp = with_cp
        if self.use_global:
            # Sec. 3.4 and Table S2. With zero-based stage indices, doubling k
            # as R halves keeps k*R = 56 at the reference input size.
            self.dwconv = RAGCOperator(dim, 2 ** stage, 56 // (2 ** stage), static_size)
        else:
            self.dwconv = nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False)
        batch_norm = nn.SyncBatchNorm if use_sync_bn else nn.BatchNorm2d
        self.norm = batch_norm(dim)
        self.se = SqueezeExcitation(dim)
        hidden = 4 * dim
        self.pwconv1 = nn.Sequential(ToChannelsLast(), nn.Linear(dim, hidden))
        self.act = nn.Sequential(nn.GELU(), GlobalResponseNorm(hidden))
        self.pwconv2 = nn.Sequential(nn.Linear(hidden, dim, bias=False), ToChannelsFirst(), batch_norm(dim))
        self.gamma = nn.Parameter(layer_scale * torch.ones(dim)) if layer_scale and layer_scale > 0 else None
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def _forward(self, x, geometry):
        # Appendix A.1, Eq. (S1) and Algorithm S1. Both mixer types feed the
        # same BN, SE and FFN. The outer block skip is separate from Eq. (4).
        y = self.dwconv(x, geometry) if self.use_global else self.dwconv(x)
        y = self.pwconv2(self.act(self.pwconv1(self.se(self.norm(y)))))
        if self.gamma is not None:
            y = self.gamma.view(1, -1, 1, 1) * y
        return x + self.drop_path(y)

    def forward(self, x, geometry):
        if self.with_cp and self.training and x.requires_grad:
            return checkpoint(partial(self._forward, geometry=geometry), x, use_reentrant=False)
        return self._forward(x, geometry)


class RAGC(nn.Module):
    def __init__(self, variant, num_classes=1000, in_chans=3, drop_path_rate=0.,
                 layer_scale_init_value=1e-6, head_init_scale=1., with_cp=False,
                 use_sync_bn=False, dense_init=False):
        super().__init__()
        self.variant = variant
        dims, schedule = MODEL_SPECS[variant]
        self.out_channels = dims
        self.feature_extractor = num_classes is None
        dense_task = self.feature_extractor or dense_init
        if dense_task and variant != "ragc_t":
            raise ValueError("the released dense prediction backbone is RAGC-T")
        # Sec. 3.2, static taps. The dense backbone and its ImageNet initializer
        # share the three-tap Stage 4. The standard classifier uses five taps.
        self.static_support = (13, 13, 13, 3 if dense_task else 5)
        norm = partial(LayerNorm2d, eps=1e-6)
        self.downsample_layers = nn.ModuleList([
            nn.Sequential(nn.Conv2d(in_chans, dims[0] // 2, 3, stride=2, padding=1),
                          norm(dims[0] // 2), nn.GELU(),
                          nn.Conv2d(dims[0] // 2, dims[0], 3, stride=2, padding=1), norm(dims[0]))
        ])
        for low, high in zip(dims, dims[1:]):
            self.downsample_layers.append(nn.Sequential(nn.Conv2d(low, high, 3, stride=2, padding=1), norm(high)))
        rates = iter(torch.linspace(0, drop_path_rate, sum(map(len, schedule))).tolist())
        self.stages = nn.ModuleList()
        for stage, (dim, kernels, support) in enumerate(zip(dims, schedule, self.static_support)):
            self.stages.append(nn.Sequential(*[
                RAGCBlock(dim, kernel, stage, support, next(rates),
                          layer_scale_init_value, use_sync_bn, with_cp)
                for kernel in kernels
            ]))
        self._geometry = [OrderedDict() for _ in dims]
        if self.feature_extractor:
            for stage, dim in enumerate(dims):
                self.add_module(f"norm{stage}", norm(dim))
        else:
            self.norm = nn.LayerNorm(dims[-1], eps=1e-6)
            self.head = nn.Linear(dims[-1], num_classes)
            self.apply(self._init_weights)
            with torch.no_grad():
                self.head.weight.mul_(head_init_scale)
                self.head.bias.mul_(head_init_scale)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            trunc_normal_(module.weight, std=.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def _apply(self, fn, recurse=True):
        for cache in self._geometry:
            cache.clear()
        return super()._apply(fn) if recurse else super()._apply(fn, recurse=False)

    def set_cache_level(self, level):
        for module in self.modules():
            if isinstance(module, RAGCOperator):
                module.set_cache_level(level)
        return self

    def set_inference_method(self, method):
        for module in self.modules():
            if isinstance(module, RAGCOperator):
                module.set_inference_method(method)
        return self

    def forward(self, x):
        outputs = []
        for stage, (downsample, blocks, cache) in enumerate(zip(self.downsample_layers, self.stages, self._geometry)):
            x = downsample(x)
            height, width = x.shape[-2:]
            coord_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
            key = (height, width, x.device, coord_dtype)
            # Algorithm S1, steps 2-10. Cache C1 after downsampling so blocks at
            # this stage share the actual map geometry, including rectangular inputs.
            geometry = _cached(cache, key, lambda: _geometry(height, width, x.device, coord_dtype))
            for block in blocks:
                x = block(x, geometry)
            if self.feature_extractor:
                # Sec. 4.2 and Appendix A.5. Return a normalized feature per stage
                # to the dense head. Classification pools only the last stage.
                outputs.append(getattr(self, f"norm{stage}")(x))
        if self.feature_extractor:
            return tuple(outputs)
        return self.head(self.norm(x.mean((-2, -1))))
