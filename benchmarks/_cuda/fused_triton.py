"""Compact-table RAGC inference with shape-specific Triton launch plans."""
import os
from functools import lru_cache

import torch
import triton

from .axial_kernel import _both_axes, height_fused, width_fused
from .grouped_kernel import grouped_axes, plane_axis
from .launch_plan import GRAPH, Launch, choose
from .tiled_plane import tiled_plane

TUNE = os.getenv("RAGC_FUSED_TUNE") == "1"
# Triton 2.3.1 cannot lower reshape(transpose(reshape(...))) reliably.
PAIR_SUPPORTED = hasattr(triton.language, 'permute') and not triton.__version__.startswith(('2.', '3.0.', '3.1.'))
PATH = os.getenv('RAGC_FUSED_PATH', 'auto')
if PATH not in ('auto', 'two', 'single', 'planes', 'tiled'):
    raise ValueError("RAGC_FUSED_PATH must be auto, two, single, planes or tiled")


# RAGC, Sec. 3.4 and Appendix A.5. Every plan evaluates Eq. (4) from
# compact tables containing the residual. The two-launch path writes the
# width result to a workspace. Single-launch variants keep it on chip.
class _Plan:
    def __init__(self, name, shape, k, first, second=None, planes=False):
        self.name, self.first, self.second = name, first, second
        b, c, h, w = shape
        self.planes = planes
        self.workspace = shape if planes else (c // k, b*h, k*w)

    def __call__(self, x, th, tw, bias):
        out = torch.empty_like(x)
        if self.second is None:
            self.first(x, th, tw, out, bias)
        else:
            mid = x.new_empty(self.workspace)
            if self.planes:
                self.first(x, tw, mid, tw)
            else:
                self.first(x, tw, mid)
            self.second(mid, th, out, bias)
        return out


def _group_tiles(shape, k):
    b, c, h, w = shape
    # Limit the live dot operands and the intermediate to small tiles.
    if (k not in (2, 4, 8) or max(h, w) * k > 128 or
            (b + 1) * c * h * w + 65536 >= 2**31 or max(h, w) > 2 * min(h, w)):
        return []
    if PAIR_SUPPORTED and h <= 8 and w <= 8:
        return [(8, 8, 32, min(64, k*8), 4, True), (8, 8, 16, min(32, k*8), 2, True)]
    bh = max(16, triton.next_power_of_2(h))
    bw = min(max(16, triton.next_power_of_2(w)), 32 if k == 2 else 16)
    bo = 32 if k * bh > 64 else min(64, k*bh)
    options = [(bh, bw, 32, bo, 4, False)]
    if bw == 32:
        options.append((bh, 16, 32, bo, 4, False))
    else:
        options.append((bh, bw, 16, min(32, bo), 4, False))
    return options


def _plans(shape, k, tf32, has_bias, path, tune):
    b, c, h, w = shape
    wide = (b+64)*(c+64)*(h+64)*(w+64) >= 2**31
    prefix = (b, c, h, w, k, tf32)

    # Algorithm 1, steps 20-21. The two grids cover [B*H, k*W] then
    # [B*W, k*H] per group. Each kernel builds its own Eq. (3) tiles.
    def axial(tw, th):
        mw, nw, rw, ww = tw
        mh, nh, rh, wh = th
        width = Launch(width_fused, (triton.cdiv(b*h, mw), triton.cdiv(k*w, nw), c//k),
                       prefix+(wide, mw, nw, rw), ww, 2)
        height = Launch(height_fused, (triton.cdiv(b*w, mh), triton.cdiv(k*h, nh), c//k),
                        prefix+(has_bias, wide, mh, nh, rh), wh, 2)
        return _Plan("axial-%dx%dx%d-%dx%dx%d" % (tw[:3]+th[:3]), shape, k, width, height)

    def default_tile(rows, cols):
        m = 16 if rows <= 16 else 32
        n = min(64, max(16, triton.next_power_of_2(cols)))
        return m, n, min(n, 32), 2 if m*n <= 1024 else 4

    # The additional schedules below implement the same two products.
    # Tile sizes and selection thresholds are implementation choices.
    singles = []
    if (k == 1 and max(h, w) <= 64 and max(h, w) <= 2 * min(h, w)
            and b*c*h*w + 4096 < 2**31 and c * (2*max(h, w)-1) < 2**31):
        bh = max(16, triton.next_power_of_2(h))
        bw = max(16, triton.next_power_of_2(w))
        for warps in ((1, 2) if bh*bw <= 256 else (4, 8)):
            launch = Launch(_both_axes, (b*c,), (c, h, w, tf32, has_bias, bh, bw), warps)
            singles.append(_Plan(f"both-{warps}w", shape, k, launch))
    else:
        for bh, bw, bk, bo, warps, pair in _group_tiles(shape, k):
            grid = (triton.cdiv(b, 2 if pair else 1)*(c//k), triton.cdiv(w, bw))
            args = (c, h, w, k, tf32, has_bias, bh, bw, bk, bo, pair, b)
            name = f"grouped-{bh}x{bw}-r{bk}-o{bo}" + ("-paired" if pair else "")
            singles.append(_Plan(name, shape, k, Launch(grouped_axes, grid, args, warps)))

    if path == "single" and not singles:
        raise ValueError(f"single-kernel path unavailable for shape={shape}, k={k}")
    # Prefer NCHW planes for large 56x56 batches without tuning.
    # Both the grouped and plane kernels remain candidates when tuning.
    bulk = k == 2 and b >= 32 and h == w == 56
    if path == "single" or (path == "auto" and singles and not tune and not bulk):
        return singles if tune else singles[:1]
    planes = []
    if k > 1 and 16 <= min(h, w) and max(h, w) <= 64 and b*c*h*w + 4096 < 2**31:
        bh, bw = triton.next_power_of_2(h), triton.next_power_of_2(w)
        if 4*h >= 3*bh and 4*w >= 3*bw:
            for warps in ((4, 8) if bh*bw >= 2048 else (4,)):
                common = (c, h, w, k, tf32)
                kw = Launch(plane_axis, (b*c,), common+(False, bh, bw, False), warps)
                kh = Launch(plane_axis, (b*c,), common+(has_bias, bh, bw, True), warps)
                planes.append(_Plan(f"planes-{warps}w", shape, k, kw, kh, planes=True))
    if path == "planes" and not planes:
        raise ValueError(f"plane kernels unavailable for shape={shape}, k={k}")
    if path == "planes" or (path == "auto" and planes and not tune):
        return planes if tune else planes[:1]
    tiled = []
    # Bound all temporary offsets, including the last masked row/column.
    if (path == "tiled" or (path == "auto" and tune and (k >= 4 or max(h, w) > 64))) and (
            min(h, w) >= 16 and (b+1)*c*(h+64)*(w+64) < 2**31 and
            triton.cdiv(h, 32)*triton.cdiv(w, 32) <= 65535):
        def tile_axis(height, tile):
            m, n, r, warps = tile
            dims = (b*c, triton.cdiv(h, m) * triton.cdiv(w, n))
            meta = (c, h, w, k, tf32, height and has_bias, height, m, n, r)
            return Launch(tiled_plane, dims, meta, warps, 2)
        opts = [(32, 64, 32, 4), (64, 32, 32, 4), (64, 64, 32, 4)]
        if min(h, w) < 48:
            opts = [(32, 32, 16, 2), (32, 64, 32, 4)]
        for tile in opts:
            name = "tiled-%dx%dx%d-%dw" % tile
            tiled.append(_Plan(name, shape, k, tile_axis(False, tile), tile_axis(True, tile), planes=True))
    if path == "tiled":
        if not tiled:
            raise ValueError(f"tiled plane kernels unavailable for shape={shape}, k={k}")
        return tiled if tune else tiled[:1]

    base = axial(default_tile(b*h, k*w), default_tile(b*w, k*h))
    if not tune:
        return [base]
    others = [axial(t, t) for t in ((16, 32, 32, 2), (32, 64, 32, 4), (64, 64, 32, 4))]
    # Try different width and height tiles for larger groups and rectangles.
    if k >= 4 or h != w:
        a, b_tile, d = (32, 64, 32, 4), (64, 64, 32, 4), (64, 32, 32, 4)
        others += [axial(a, b_tile), axial(b_tile, a), axial(d, b_tile), axial(b_tile, d)]
    # The first candidate provides the reference output for validation.
    plans = ([base] + others if path == "two" else
             singles + [base] + others if k == 1 else [base] + singles + planes + others)
    return list({plan.name: plan for plan in plans + tiled}.values())


class _Selection:
    def __init__(self, choices, graph, tf32):
        self.choices, self.graph, self.tf32 = choices, graph, tf32
        self.winner = choices[0] if len(choices) == 1 else None

    def __call__(self, *args):
        if self.winner is None:
            self.winner = choose(self.choices, args, self.graph, self.tf32)
            self.choices = (self.winner,)
        return self.winner(*args)


@lru_cache(maxsize=256)
def _select(shape, device, dtype, k, tf32, has_bias, path, tune, graph):
    return _Selection(_plans(shape, k, tf32, has_bias, path, tune), graph, tf32)


def _launch(x, th, tw, k, output_bias, allow_tf32, *, tune=TUNE):
    # Sec. 4.3. Cache a launch choice independently of the learned taps.
    # When tuning, distinguish Eager timing from CUDA Graph replay.
    selected = _select(tuple(x.shape), x.device, x.dtype, k, allow_tf32,
                       output_bias is not None, PATH, tune, tune and GRAPH.get())
    return selected(x, th, tw, th if output_bias is None else output_bias)


def selected_path(x, k, graph=False, has_bias=False):
    tf32 = bool(x.dtype == torch.float32 and torch.backends.cuda.matmul.allow_tf32)
    selection = _select(tuple(x.shape), x.device, x.dtype, k, tf32, has_bias, PATH, TUNE, TUNE and graph)
    return selection.winner.name if selection.winner else "pending"


def forward(x, th, tw, k, output_bias=None):
    if not x.is_cuda or not x.is_contiguous():
        raise ValueError('fused RAGC requires contiguous CUDA NCHW')
    if x.dtype != th.dtype or x.dtype != tw.dtype:
        raise ValueError('fused RAGC dtype mismatch')
    if torch.is_grad_enabled() and (x.requires_grad or th.requires_grad or tw.requires_grad or
            (output_bias is not None and output_bias.requires_grad)):
        raise RuntimeError('fused RAGC is inference-only')
    b, c, h, w = tuple(x.shape)
    if k not in (1, 2, 4, 8) or c % k:
        raise ValueError('fused RAGC needs k in 1/2/4/8 and C divisible by k')
    # Sec. 3.4. Each of the C*k channel pairs has 2*N-1 signed offsets,
    # so both axes together store C*k*(2*H + 2*W - 2) coefficients.
    if tuple(th.shape) != (c*k, 2*h-1) or tuple(tw.shape) != (c*k, 2*w-1):
        raise ValueError('fused RAGC needs slot-major compact tables [C*k,2*S-1]')
    if any(t.device != x.device or not t.is_contiguous() for t in (th, tw)):
        raise ValueError('fused RAGC table device/layout mismatch')
    if output_bias is not None and (tuple(output_bias.shape) != (c,) or
            output_bias.dtype != x.dtype or output_bias.device != x.device or
            not output_bias.is_contiguous()):
        raise ValueError('fused RAGC bias shape/dtype/device/layout mismatch')
    if min(x.shape) < 1 or c // k > 65535 or max(th.numel(), tw.numel()) >= 2**31:
        raise ValueError('invalid shape or too many groups/table entries for fused RAGC')
    allow_tf32 = bool(x.dtype == torch.float32 and torch.backends.cuda.matmul.allow_tf32)
    if torch.cuda.current_device() == x.device.index:
        return _launch(x, th, tw, k, output_bias, allow_tf32)
    with torch.cuda.device(x.device):
        return _launch(x, th, tw, k, output_bias, allow_tf32)


class CompactFused:
    method = 'fused'
    cache_kind = 'compact_table'

    def __init__(self, th, tw, shape, k, output_bias=None):
        self._Mh, self._Mw = th, tw
        self.shape, self.k = tuple(shape), k
        self.input_dtype, self.output_bias = th.dtype, output_bias

    @property
    def weight_bytes(self):
        return sum(t.numel()*t.element_size() for t in (self._Mh, self._Mw))

    def metadata(self):
        tf32 = bool(self.input_dtype == torch.float32 and torch.backends.cuda.matmul.allow_tf32)
        sel = _select(self.shape, self._Mh.device, self.input_dtype, self.k, tf32,
                      self.output_bias is not None, PATH, TUNE, TUNE and GRAPH.get())
        plan = sel.winner
        count = None if plan is None else 1 + int(plan.second is not None)
        return dict(backend='Fused Triton Toeplitz BMM', schedule=plan.name if plan else 'pending',
                    weight_cache_bytes=self.weight_bytes, transient_panel_bytes=0, tuned=TUNE,
                    kernel_count=count, full_activation_buffers=count, output_layout='contiguous NCHW',
                    bn_bias_in_height_epilogue=self.output_bias is not None)

    def __call__(self, x):
        if tuple(x.shape[1:]) != self.shape[1:] or x.dtype != self.input_dtype or x.device != self._Mh.device:
            raise ValueError('CompactFused shape/dtype/device mismatch')
        return forward(x, self._Mh, self._Mw, self.k, self.output_bias)
