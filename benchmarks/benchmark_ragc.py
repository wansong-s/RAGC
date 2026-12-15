"""Time RAGC, depthwise convolution and cascaded 1D in Eager and CUDA Graph modes.

Use --batch-sizes, --feature-sizes, --precisions and --ragc-k to choose the
test grid. The defaults give the paper's batches, feature sizes and precisions.
"""

import os
import gc
import csv
import time
import datetime
import argparse
from dataclasses import dataclass
from queue import Empty
from typing import List, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.multiprocessing as mp

if __package__:
    from ._cuda.compact_taps import _compute_bias_and_add_local, compact_tables
    from ._cuda.cufft_xt import NativeFFTResourceLimit, NativeFFTUnsupported, clear_plan_cache
    from .compact_operators import COMPACT_METHODS, CompactOperatorUnavailableError, PreparedCompactRAGC
    from .execution import EXECUTIONS, MeasuredOp, execution_modes, REFRESH, input_copy, prepare_execution
    from .igemm import IGEMMUnavailableError, igemm_available, require_igemm
else:
    from _cuda.compact_taps import _compute_bias_and_add_local, compact_tables
    from _cuda.cufft_xt import NativeFFTResourceLimit, NativeFFTUnsupported, clear_plan_cache
    from compact_operators import COMPACT_METHODS, CompactOperatorUnavailableError, PreparedCompactRAGC
    from execution import EXECUTIONS, MeasuredOp, execution_modes, REFRESH, input_copy, prepare_execution
    from igemm import IGEMMUnavailableError, igemm_available, require_igemm


# ============================================================================
# Paper-fixed constants
# ============================================================================

# RAGC, Eq. (1) and Appendix A.1, Table S2.
# cpb_mlp hidden width = 2R-1, R the reference resolution of the stage that
# uses grouping factor k (k=[1,2,4,8] <-> stages 1..4 <-> R in {56,28,14,7}).
# FIXED at design time, independent of the resolution actually evaluated.
RAGC_K_TO_STAGE_R = {1: 56, 2: 28, 4: 14, 8: 7}

# Default kernel sizes for the convolution baselines.
LARGE_KERNEL = 13

S1D_KERNEL = 13
S1D_KERNELS = (13, 31, 51, 101)

DEFAULT_METHODS = ('c1', 'c2', 'c3', 'dw13', 'igemm', 'serial1d')
OPERATOR_METHODS = DEFAULT_METHODS + tuple(COMPACT_METHODS.values())
RAGC_METHOD_LABELS = {
    'c1': 'RAGC-C1',
    'c2': 'RAGC-C2',
    'c3': 'RAGC-C3',
    **{name: label for label, name in COMPACT_METHODS.items()},
}

# --- Precision sweep -------------------------------------------------------
PRECISIONS = ['fp32', 'tf32', 'fp16', 'bf16']

DTYPE_MAP = {
    'fp32': torch.float32,
    'tf32': torch.float32,   # same storage dtype as fp32; TF32 is a compute mode
    'fp16': torch.float16,
    'bf16': torch.bfloat16,
}

# Bytes-per-element, used only for the pre-launch OOM memory estimate.
ELEM_BYTES = {
    'fp32': 4,
    'tf32': 4,
    'fp16': 2,
    'bf16': 2,
}


def mlp_hidden_for_k(k: int) -> int:
    if k not in RAGC_K_TO_STAGE_R:
        raise ValueError(
            f"k={k} has no defined stage reference R "
            f"(defined for k in {sorted(RAGC_K_TO_STAGE_R)})")
    return 2 * RAGC_K_TO_STAGE_R[k] - 1


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class BenchmarkConfig:
    feature_sizes: List[Tuple[int, int]] = None
    channels: int = 256
    batch_sizes: List[int] = None
    ragc_k_values: List[int] = None            # RAGC k schedule: 1,2,4,8
    dwconv_kernel_sizes_large: List[int] = None
    serial1d_kernel_size: int = S1D_KERNEL
    serial1d_k_values: List[int] = None        # 1,2,4,8
    precisions: List[str] = None               # fp32, tf32, fp16, bf16

    warmup_iters: int = 100
    benchmark_iters: int = 100
    num_runs: int = 5
    stability_threshold: float = 0.05
    outlier_removal: bool = True
    num_gpus: int = 8
    random_seed: int = 42
    output_dir: str = 'benchmark_results_ragc'
    mem_safety_factor: float = 0.70
    mem_profile_iters: int = 50
    execution: str = 'eager'
    input_refresh: str = 'graph'
    methods: Tuple[str, ...] = DEFAULT_METHODS
    serial1d_kernel_sizes: Optional[List[int]] = None

    def __post_init__(self):
        if self.feature_sizes is None:
            self.feature_sizes = [
                (7, 7), (14, 14), (28, 28), (56, 56),
                (112, 112), (224, 224),
            ]
        if self.batch_sizes is None:
            self.batch_sizes = [128]
        if self.ragc_k_values is None:
            self.ragc_k_values = [1, 2, 4, 8]
        if self.dwconv_kernel_sizes_large is None:
            self.dwconv_kernel_sizes_large = [LARGE_KERNEL]
        if self.serial1d_k_values is None:
            self.serial1d_k_values = [1, 2, 4, 8]
        if self.precisions is None:
            self.precisions = list(PRECISIONS)

    @property
    def serial_lengths(self):
        return self.serial1d_kernel_sizes if self.serial1d_kernel_sizes is not None else [self.serial1d_kernel_size]

    def get_csv_file(self, batch_size: int) -> str:
        os.makedirs(self.output_dir, exist_ok=True)
        return os.path.join(self.output_dir, f'benchmark_batch{batch_size}.csv')

    def get_combined_csv_file(self) -> str:
        os.makedirs(self.output_dir, exist_ok=True)
        return os.path.join(self.output_dir, 'benchmark_all.csv')


# ============================================================================
# Utility Functions
# ============================================================================

def set_random_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def configure_cuda_backends(allow_tf32: bool = False):
    """allow_tf32=True should only be used for the 'tf32' precision task;
    every other precision (fp32/fp16/bf16) runs with it OFF."""
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    if hasattr(torch.backends.cuda, 'matmul'):
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32


def trunc_normal_(tensor, mean=0., std=1.):
    with torch.no_grad():
        return tensor.normal_(mean, std).clamp_(-2 * std, 2 * std)


def remove_outliers_iqr(data: np.ndarray, k: float = 1.5) -> np.ndarray:
    q1, q3 = np.percentile(data, [25, 75])
    iqr = q3 - q1
    mask = (data >= q1 - k * iqr) & (data <= q3 + k * iqr)
    return data[mask]


def get_gpu_total_memory(device: torch.device) -> int:
    props = torch.cuda.get_device_properties(device)
    if hasattr(props, 'total_memory'):
        return props.total_memory
    elif hasattr(props, 'total_mem'):
        return props.total_mem
    else:
        return 80 * 1024 * 1024 * 1024


def gpu_warmup(device: torch.device, seconds: float = 3.0):
    print(f"  [{device}] Warming up GPU for {seconds}s...")
    a = torch.randn(2048, 2048, device=device)
    b = torch.randn(2048, 2048, device=device)
    t0 = time.time()
    while time.time() - t0 < seconds:
        _ = torch.mm(a, b)
        torch.cuda.synchronize(device)
    del a, b
    torch.cuda.empty_cache()
    gc.collect()


def clear_gpu_memory(device: torch.device):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)


def bytes_to_mb(b: int) -> float:
    return b / (1024 * 1024)


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def count_buffers_bytes(module: nn.Module) -> int:
    total = 0
    for buf in module.buffers():
        total += buf.nelement() * buf.element_size()
    return total


# ============================================================================
# GPU memory profiler
# ============================================================================

class AcademicMemoryProfiler:
    def __init__(self, device: torch.device):
        self.device = device
        self.metrics = {}

    def measure_static(self, module: nn.Module, input_tensor: torch.Tensor):
        self.metrics['param_count'] = count_parameters(module)
        param_bytes = sum(p.numel() * p.element_size()
                           for p in module.parameters())
        self.metrics['param_mem_MB'] = bytes_to_mb(param_bytes)
        self.metrics['buffer_mem_bytes'] = count_buffers_bytes(module)
        self.metrics['buffer_mem_MB'] = bytes_to_mb(
            self.metrics['buffer_mem_bytes'])
        self.metrics['input_mem_MB'] = bytes_to_mb(
            input_tensor.nelement() * input_tensor.element_size())

    def measure_inference_peak(self, module: nn.Module,
                                input_tensor: torch.Tensor,
                                num_iters: int = 50):
        module.eval()
        torch.cuda.synchronize(self.device)
        gc.collect()
        torch.cuda.empty_cache()

        torch.cuda.synchronize(self.device)
        baseline_allocated = torch.cuda.memory_allocated(self.device)
        baseline_reserved = torch.cuda.memory_reserved(self.device)
        self.metrics['static_allocated_MB'] = bytes_to_mb(baseline_allocated)
        self.metrics['static_reserved_MB'] = bytes_to_mb(baseline_reserved)

        torch.cuda.reset_peak_memory_stats(self.device)

        with torch.no_grad():
            for _ in range(num_iters):
                _ = module(input_tensor)

        torch.cuda.synchronize(self.device)
        peak_allocated = torch.cuda.max_memory_allocated(self.device)
        peak_reserved = torch.cuda.max_memory_reserved(self.device)

        self.metrics['peak_allocated_MB'] = bytes_to_mb(peak_allocated)
        self.metrics['peak_reserved_MB'] = bytes_to_mb(peak_reserved)
        self.metrics['activation_peak_MB'] = max(
            0, bytes_to_mb(peak_allocated - baseline_allocated))

    def report(self) -> Dict[str, float]:
        return dict(self.metrics)


# ============================================================================
# Universal Memory Estimation (pre-launch OOM check)
# ============================================================================

def estimate_task_memory_bytes(method: str, param: int,
                                feat_h: int, feat_w: int,
                                batch_size: int, channels: int,
                                precision: str = 'fp32') -> int:
    B, C, H, W = batch_size, channels, feat_h, feat_w
    elem = ELEM_BYTES.get(precision, 4)

    input_bytes = B * C * H * W * elem
    output_bytes = input_bytes
    param_bytes = 10 * 1024 * 1024

    workspace = 0
    if method == 'RAGC-Fused':
        workspace = input_bytes + C * param * (2 * H + 2 * W - 2) * elem
    elif method in COMPACT_METHODS:
        # The FFT kernels chunk their work, and cuFFT plans allocate scratch.
        # This is a rough filter. The runner also records actual allocation failures.
        workspace = 3 * input_bytes
    elif method.startswith('RAGC-'):
        k = param
        mh_bytes = (C // k) * (k * H) * (k * H) * elem
        mw_bytes = (C // k) * (k * W) * (k * W) * elem
        intermediate = input_bytes
        workspace = mh_bytes + mw_bytes + intermediate
    elif 'DWConv' in method or 'Serial1D' in method:
        workspace = int(input_bytes * 1.5)

    total = input_bytes + output_bytes + param_bytes + workspace
    return total


def should_skip_oom(method: str, param: int,
                     feat_h: int, feat_w: int,
                     batch_size: int, channels: int, gpu_mem: int,
                     safety_factor: float = 0.70,
                     precision: str = 'fp32') -> Optional[str]:
    est = estimate_task_memory_bytes(method, param, feat_h, feat_w,
                                      batch_size, channels, precision)
    limit = int(gpu_mem * safety_factor)
    if est > limit:
        est_gb = est / (1024 ** 3)
        limit_gb = limit / (1024 ** 3)
        return f'OOM_predicted({est_gb:.1f}GB>{limit_gb:.1f}GB)'
    return None


# ============================================================================
# Geometry / bias-table helpers
# ============================================================================

def _compute_coords_and_relpos(H, W, device, dtype=torch.float32):
    """Normalized coordinates and Toeplitz gather indices. relpos stays
    int64 (index tensor) regardless of the compute precision; only the
    coordinate tensors fed into cpb_mlp follow `dtype`."""
    # Algorithm 1, C1. Sample each axis independently and flatten Pi_N in
    # input-major order so a row-vector product uses r = output - input.
    coords_h = torch.arange(-(H - 1), H, dtype=dtype, device=device)
    coords_h = coords_h / max(H - 1, 1)
    coords_w = torch.arange(-(W - 1), W, dtype=dtype, device=device)
    coords_w = coords_w / max(W - 1, 1)

    pos_h = torch.arange(H, dtype=torch.long, device=device)
    relpos_h = (pos_h[None, :] - pos_h[:, None] + (H - 1)).reshape(-1)
    pos_w = torch.arange(W, dtype=torch.long, device=device)
    relpos_w = (pos_w[None, :] - pos_w[:, None] + (W - 1)).reshape(-1)

    return coords_h, coords_w, relpos_h, relpos_w


def _add_residual_(M: torch.Tensor) -> torch.Tensor:
    """In place: Ma -> Ma + I (effective per-axis transform is X(Ma+I)).
    Adds 1.0 to the diagonal of every (kN, kN) matrix in the batch."""
    # Eq. (4). These microbenchmarks fold the skip when a matrix is built,
    # on each C1/C2 call or once during C3 setup.
    M.diagonal(dim1=-2, dim2=-1).add_(1.0)
    return M


def _decomp_forward_square(x, bh_merged, bw_merged, relpos, C, k, H):
    """Residual decomposed forward, H==W. Fused cat + single index_select,
    followed by two residual BMMs."""
    B = x.shape[0]
    W = H  # square

    # Algorithm S2, steps 4-5. One shared Pi_N gathers both axes. For k=1
    # each channel is a group and its entire matrix is one Toeplitz block.
    bias_hw = torch.cat([bh_merged, bw_merged], dim=-1)
    selected = torch.index_select(bias_hw.t(), 1, relpos)

    if k == 1:
        sel_h, sel_w = selected[:C], selected[C:]
        Mh = sel_h.view(C, H, H)
        Mw = sel_w.view(C, W, W)
        _add_residual_(Mh); _add_residual_(Mw)

        x = x.permute(1, 0, 2, 3).reshape(C, B * H, W)
        x = x @ Mw
        x = x.reshape(C, B, H, W).permute(0, 1, 3, 2).reshape(C, B * W, H)
        x = x @ Mh
        x = x.reshape(C, B, W, H).permute(1, 0, 3, 2)
    else:
        # Eq. (3). For k>1, pair the first channel index with the input position
        # and the second with the output position before flattening the blocks.
        Ck = C * k
        sel_h, sel_w = selected[:Ck], selected[Ck:]
        Mh = sel_h.view(C // k, k, k, H, H).transpose(-3, -2).reshape(
            C // k, k * H, k * H)
        Mw = sel_w.view(C // k, k, k, W, W).transpose(-3, -2).reshape(
            C // k, k * W, k * W)
        _add_residual_(Mh); _add_residual_(Mw)

        # Eq. (4). Mix B*H rows of length k*W, then B*W rows of length k*H.
        # Both matrices already include their respective identities.
        x = x.reshape(B, C // k, k, H, W).permute(
            1, 0, 3, 2, 4).reshape(C // k, B * H, k * W)
        x = x @ Mw
        x = x.reshape(C // k, B, H, k, W).transpose(
            -3, -1).reshape(C // k, B * W, k * H)
        x = x @ Mh
        x = x.reshape(C // k, B, W, k, H).permute(
            1, 0, 3, 4, 2).reshape(B, C, H, W)
    return x


def _decomp_forward_rect(x, bh, bw, relpos_h, relpos_w, C, k, H, W):
    """Residual decomposed forward for rectangular (H!=W) feature maps."""
    B = x.shape[0]

    if k == 1:
        # Appendix A.5. On rectangles Eq. (3) uses separate H and W indices
        # for both depthwise and grouped mixing. Eq. (4) still runs width first.
        Mh = torch.index_select(bh.t(), 1, relpos_h).view(C, H, H)
        Mw = torch.index_select(bw.t(), 1, relpos_w).view(C, W, W)
        _add_residual_(Mh); _add_residual_(Mw)

        x = x.permute(1, 0, 2, 3).reshape(C, B * H, W)
        x = x @ Mw
        x = x.reshape(C, B, H, W).permute(0, 1, 3, 2).reshape(C, B * W, H)
        x = x @ Mh
        x = x.reshape(C, B, W, H).permute(1, 0, 3, 2)
    else:
        Mh = torch.index_select(bh.t(), 1, relpos_h).view(
            C // k, k, k, H, H).transpose(-3, -2).reshape(C // k, k * H, k * H)
        Mw = torch.index_select(bw.t(), 1, relpos_w).view(
            C // k, k, k, W, W).transpose(-3, -2).reshape(C // k, k * W, k * W)
        _add_residual_(Mh); _add_residual_(Mw)

        x = x.reshape(B, C // k, k, H, W).permute(
            1, 0, 3, 2, 4).reshape(C // k, B * H, k * W)
        x = x @ Mw
        x = x.reshape(C // k, B, H, k, W).transpose(
            -3, -1).reshape(C // k, B * W, k * H)
        x = x @ Mh
        x = x.reshape(C // k, B, W, k, H).permute(
            1, 0, 3, 4, 2).reshape(B, C, H, W)
    return x


# ============================================================================
# RAGC — C1 (geometry cached; only level valid during training)
# ============================================================================

# Algorithm 1 and Appendix C.2. The isolated operators below use 13 local
# rows for each k. The backbone selects local support by stage and task.
class RAGCDecompC1(nn.Module):
    """Cache level C1: coordinates and Toeplitz gather index memoized per
    (stage, resolution); MLP + bake + gather + BMM still run every call."""
    def __init__(self, dim: int, k: int = 1):
        super().__init__()
        self.k = k
        self.dim = dim
        hidden = mlp_hidden_for_k(k)
        self.cpb_mlp_h = nn.Sequential(
            nn.Linear(1, hidden, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, dim * k, bias=False))
        self.cpb_mlp_w = nn.Sequential(
            nn.Linear(1, hidden, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, dim * k, bias=False))
        self.bias_h2 = nn.Parameter(torch.zeros(13, dim * k))
        self.bias_w2 = nn.Parameter(torch.zeros(13, dim * k))
        trunc_normal_(self.bias_h2, std=.02)
        trunc_normal_(self.bias_w2, std=.02)
        self._prepared = False

    def prepare(self, H: int, W: int, device: torch.device,
                dtype: torch.dtype = torch.float32):
        coords_h, coords_w, relpos_h, relpos_w = _compute_coords_and_relpos(
            H, W, device, dtype=dtype)
        self.register_buffer('_coords_h', coords_h.unsqueeze(-1),
                             persistent=False)
        if H != W:
            self.register_buffer('_coords_w', coords_w.unsqueeze(-1),
                                 persistent=False)
        self.register_buffer('_relpos_h', relpos_h, persistent=False)
        if H != W:
            self.register_buffer('_relpos_w', relpos_w, persistent=False)
        self._is_square = (H == W)
        self._prepared = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        k = self.k
        assert self._prepared, "call prepare(H, W, device, dtype) before forward"

        # C1, Eqs. (1)-(2). Regenerate and normalize global taps every call,
        # then align the local rows before gathering either axis.
        bh = self.cpb_mlp_h(self._coords_h).view(-1, C * k) / (k * H)
        bw = self.cpb_mlp_w(self._coords_h if self._is_square else self._coords_w).view(-1, C * k) / (k * W)

        bh, bw = _compute_bias_and_add_local(bh, bw, self.bias_h2,
                                              self.bias_w2, H, W, k)

        if self._is_square:
            return _decomp_forward_square(x, bh, bw, self._relpos_h, C, k, H)
        else:
            return _decomp_forward_rect(x, bh, bw, self._relpos_h,
                                        self._relpos_w, C, k, H, W)


# ============================================================================
# RAGC — C2 (fused table cached; MLP eliminated)
# ============================================================================

class RAGCDecompC2(nn.Module):
    """Cache level C2: fused bias table cached. Gather + BMM run every
    call. Default deployment mode."""
    def __init__(self, dim: int, k: int = 1):
        super().__init__()
        self.k = k
        self.dim = dim
        hidden = mlp_hidden_for_k(k)
        self.cpb_mlp_h = nn.Sequential(
            nn.Linear(1, hidden, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, dim * k, bias=False))
        self.cpb_mlp_w = nn.Sequential(
            nn.Linear(1, hidden, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, dim * k, bias=False))
        self.bias_h2 = nn.Parameter(torch.zeros(13, dim * k))
        self.bias_w2 = nn.Parameter(torch.zeros(13, dim * k))
        trunc_normal_(self.bias_h2, std=.02)
        trunc_normal_(self.bias_w2, std=.02)
        self._cached = False

    @torch.no_grad()
    def build_cache(self, H: int, W: int, device: torch.device,
                     dtype: torch.dtype = torch.float32):
        C, k = self.dim, self.k
        coords_h, coords_w, relpos_h, relpos_w = _compute_coords_and_relpos(
            H, W, device, dtype=dtype)

        merged_h = self.cpb_mlp_h(coords_h.unsqueeze(-1)).view(
            -1, C * k) / (k * H)
        merged_w = self.cpb_mlp_w(coords_h.unsqueeze(-1) if H == W else coords_w.unsqueeze(-1)).view(
            -1, C * k) / (k * W)

        merged_h, merged_w = _compute_bias_and_add_local(
            merged_h, merged_w, self.bias_h2, self.bias_w2, H, W, k)

        self._is_square = (H == W)
        # C2, Sec. 3.4. Save the combined tables from Eq. (2) and their indices.
        # The next call starts at the Toeplitz expansion in Eq. (3).
        self.register_buffer('_merged_h', merged_h, persistent=False)
        self.register_buffer('_merged_w', merged_w, persistent=False)
        self.register_buffer('_relpos_h', relpos_h, persistent=False)
        if H != W:
            self.register_buffer('_relpos_w', relpos_w, persistent=False)
        self._cached = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        k = self.k
        assert self._cached, "call build_cache(H, W, device, dtype) before forward"

        if self._is_square:
            return _decomp_forward_square(
                x, self._merged_h, self._merged_w, self._relpos_h, C, k, H)
        else:
            return _decomp_forward_rect(
                x, self._merged_h, self._merged_w,
                self._relpos_h, self._relpos_w, C, k, H, W)


# ============================================================================
# RAGC — C3 (materialized matrix cached; pure BMM)
# ============================================================================

class RAGCDecompC3(nn.Module):
    """Cache level C3: Mh, Mw materialized once (residual identity baked
    into the diagonal at cache-build time -- free at runtime). Forward is
    pure BMM, no gather."""
    def __init__(self, dim: int, k: int = 1):
        super().__init__()
        self.k = k
        self.dim = dim
        hidden = mlp_hidden_for_k(k)
        self.cpb_mlp_h = nn.Sequential(
            nn.Linear(1, hidden, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, dim * k, bias=False))
        self.cpb_mlp_w = nn.Sequential(
            nn.Linear(1, hidden, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, dim * k, bias=False))
        self.bias_h2 = nn.Parameter(torch.zeros(13, dim * k))
        self.bias_w2 = nn.Parameter(torch.zeros(13, dim * k))
        trunc_normal_(self.bias_h2, std=.02)
        trunc_normal_(self.bias_w2, std=.02)
        self._cached = False

    @torch.no_grad()
    def build_cache(self, H: int, W: int, device: torch.device,
                     dtype: torch.dtype = torch.float32):
        C, k = self.dim, self.k
        coords_h, coords_w, relpos_h, relpos_w = _compute_coords_and_relpos(
            H, W, device, dtype=dtype)

        merged_h = self.cpb_mlp_h(coords_h.unsqueeze(-1)).view(
            -1, C * k) / (k * H)
        merged_w = self.cpb_mlp_w(coords_h.unsqueeze(-1) if H == W else coords_w.unsqueeze(-1)).view(
            -1, C * k) / (k * W)

        merged_h, merged_w = _compute_bias_and_add_local(
            merged_h, merged_w, self.bias_h2, self.bias_w2, H, W, k)

        if H == W:
            # C3, Algorithm 1. Expand both Eq. (2) tables once using Eq. (3).
            # On a rectangle the two gathers below use different index maps.
            bias_hw = torch.cat([merged_h, merged_w], dim=-1)
            selected = torch.index_select(bias_hw.t(), 1, relpos_h)
            Ck = C * k
            sel_h, sel_w = selected[:Ck], selected[Ck:]

            if k == 1:
                Mh = sel_h.view(C, H, H)
                Mw = sel_w.view(C, W, W)
            else:
                Mh = sel_h.view(C // k, k, k, H, H).transpose(
                    -3, -2).reshape(C // k, k * H, k * H)
                Mw = sel_w.view(C // k, k, k, W, W).transpose(
                    -3, -2).reshape(C // k, k * W, k * W)
        else:
            if k == 1:
                Mh = torch.index_select(merged_h.t(), 1, relpos_h).view(C, H, H)
                Mw = torch.index_select(merged_w.t(), 1, relpos_w).view(C, W, W)
            else:
                Mh = torch.index_select(merged_h.t(), 1, relpos_h).view(
                    C // k, k, k, H, H).transpose(-3, -2).reshape(
                    C // k, k * H, k * H)
                Mw = torch.index_select(merged_w.t(), 1, relpos_w).view(
                    C // k, k, k, W, W).transpose(-3, -2).reshape(
                    C // k, k * W, k * W)

        _add_residual_(Mh)      # baked once here -> free at every forward()
        _add_residual_(Mw)

        # Sec. 3.4. The two cached transforms occupy C*k*(H*H + W*W) scalars.
        self.register_buffer('_Mh', Mh, persistent=False)
        self.register_buffer('_Mw', Mw, persistent=False)
        self._cached = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        k = self.k
        assert self._cached, "call build_cache(H, W, device, dtype) before forward"

        if k == 1:
            x = x.permute(1, 0, 2, 3).reshape(C, B * H, W)
            # Eq. (4). Repack the width output for height using the same group split.
            x = x @ self._Mw
            x = x.reshape(C, B, H, W).permute(0, 1, 3, 2).reshape(C, B * W, H)
            x = x @ self._Mh
            x = x.reshape(C, B, W, H).permute(1, 0, 3, 2)
        else:
            x = x.reshape(B, C // k, k, H, W).permute(
                1, 0, 3, 2, 4).reshape(C // k, B * H, k * W)
            # Eq. (4). Repack the width output for height using the same group split.
            x = x @ self._Mw
            x = x.reshape(C // k, B, H, k, W).transpose(
                -3, -1).reshape(C // k, B * W, k * H)
            x = x @ self._Mh
            x = x.reshape(C // k, B, W, k, H).permute(
                1, 0, 3, 4, 2).reshape(B, C, H, W)
        return x


# ============================================================================
# Baseline: Depthwise Conv 2D  (DW-Std / DW-Acc), K=13 only
# ============================================================================

class DWConv2D(nn.Module):
    """DW-Std ("无加速") / DW-Acc ("有加速") baseline, deploy form
    (bias=True). Kernel size is fixed at 13 by the task grid."""
    def __init__(self, dim: int, kernel_size: int, accelerated: bool = False):
        super().__init__()
        self.accelerated = accelerated
        if accelerated:
            if not igemm_available():
                raise IGEMMUnavailableError(
                    "depthwise_conv2d_implicit_gemm is not installed; "
                    "DW-Acc rows cannot be measured on this machine.")
            from depthwise_conv2d_implicit_gemm import DepthWiseConv2dImplicitGEMM
            self.conv = DepthWiseConv2dImplicitGEMM(dim, kernel_size, bias=True)
        else:
            self.conv = nn.Conv2d(dim, dim, kernel_size, 1, kernel_size // 2,
                                  groups=dim, bias=True)

    def forward(self, x):
        return self.conv(x)


# ============================================================================
# Cascaded 1D convolution
# ============================================================================

# Appendix D.1-D.3. This sliding baseline varies source length L.
# The C3 product above depends on the map dimensions and k (Corollary 2).
class Serial1DDWConv(nn.Module):
    """Apply a 1xK convolution followed by Kx1 with channels // k groups."""
    def __init__(self, dim: int, k: int = 1, kernel_size: int = S1D_KERNEL):
        super().__init__()
        assert dim % k == 0, f"dim={dim} not divisible by k={k}"
        self.k = k
        self.dim = dim
        self.kernel_size = kernel_size
        groups = dim // k
        self.conv_w = nn.Conv2d(
            dim, dim, kernel_size=(1, kernel_size),
            stride=1, padding=(0, kernel_size // 2),
            groups=groups, bias=True)
        self.conv_h = nn.Conv2d(
            dim, dim, kernel_size=(kernel_size, 1),
            stride=1, padding=(kernel_size // 2, 0),
            groups=groups, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_w(x)     # stage 1: 1xK, width axis
        x = self.conv_h(x)     # stage 2: Kx1, height axis (applied in series)
        return x


# ============================================================================
# Timing & Benchmarking
# ============================================================================

class CUDATimer:
    def __init__(self, device):
        self.device = device
        self.start_event = torch.cuda.Event(enable_timing=True)
        self.end_event = torch.cuda.Event(enable_timing=True)

    def start(self):
        torch.cuda.synchronize(self.device)
        self.start_event.record(torch.cuda.current_stream(self.device))

    def stop(self):
        self.end_event.record(torch.cuda.current_stream(self.device))
        self.end_event.synchronize()
        return self.start_event.elapsed_time(self.end_event)


def benchmark_single_run(module, x, warmup, iters, device):
    module.eval()
    timer = CUDATimer(device)
    replay = module.timed_call(x) if isinstance(module, MeasuredOp) and module.source is not None else None

    with torch.no_grad():
        for _ in range(warmup):
            _ = replay() if replay is not None else module(x)
        torch.cuda.synchronize(device)

    times = []
    with torch.no_grad():
        for _ in range(iters):
            timer.start()
            _ = replay() if replay is not None else module(x)
            elapsed = timer.stop()
            times.append(elapsed)
    return np.array(times)


def benchmark_stable(module, x, config: BenchmarkConfig, device):
    # Appendix G.2. Time warmed iterations with CUDA events, optionally filter
    # outliers by IQR and convert the pooled median latency to images/s.
    all_times = []
    run_medians = []

    for _ in range(config.num_runs):
        clear_gpu_memory(device)
        time.sleep(0.05)
        times = benchmark_single_run(
            module, x, config.warmup_iters,
            config.benchmark_iters, device)
        if config.outlier_removal:
            c = remove_outliers_iqr(times)
            if len(c) > 0:
                times = c
        all_times.extend(times.tolist())
        run_medians.append(np.median(times))

    all_times = np.array(all_times)
    if config.outlier_removal:
        c = remove_outliers_iqr(all_times)
        if len(c) > len(all_times) * 0.5:
            all_times = c

    med = np.median(all_times)
    mn = np.mean(all_times)
    std = np.std(all_times)
    cv = std / mn if mn > 0 else 0
    bs = x.shape[0]

    return {
        'median_time_ms': med,
        'fps': bs / (med / 1000.0),
        'mean_time_ms': mn,
        'fps_mean': bs / (mn / 1000.0),
        'std_time_ms': std,
        'cv': cv,
        'min_time_ms': float(np.min(all_times)),
        'max_time_ms': float(np.max(all_times)),
        'p25_time_ms': float(np.percentile(all_times, 25)),
        'p75_time_ms': float(np.percentile(all_times, 75)),
        'p95_time_ms': float(np.percentile(all_times, 95)),
        'p99_time_ms': float(np.percentile(all_times, 99)),
        'num_runs': config.num_runs,
        'total_samples': len(all_times),
        'run_median_std': float(np.std(np.array(run_medians))),
        'is_stable': cv < config.stability_threshold,
    }


# ============================================================================
# Module Factory — Decoupled Speed / Memory, precision-aware
# ============================================================================

def _create_raw_module(method: str, channels: int, param: int,
                       feat_h: int, feat_w: int) -> nn.Module:
    if method == 'RAGC-C1':
        return RAGCDecompC1(channels, k=param)
    elif method == 'RAGC-C2':
        return RAGCDecompC2(channels, k=param)
    elif method == 'RAGC-C3':
        return RAGCDecompC3(channels, k=param)
    elif method == 'DWConv2D-Std':
        return DWConv2D(channels, param, accelerated=False)
    elif method == 'DWConv2D-Acc':
        return DWConv2D(channels, param, accelerated=True)
    elif method.startswith('Serial1D-k'):
        k_val = int(method.split('k')[1])
        return Serial1DDWConv(channels, k=k_val, kernel_size=param)
    else:
        raise ValueError(f"Unknown method: {method}")


def _init_module_on_device(method: str, channels: int, param: int,
                            feat_h: int, feat_w: int,
                            batch_size: int,
                            device: torch.device,
                            precision: str = 'fp32',
                            execution: str = 'eager'):
    H, W = feat_h, feat_w
    dtype = DTYPE_MAP[precision]

    if method == 'DWConv2D-Acc':
        require_igemm(precision, execution)
    if method in COMPACT_METHODS:
        # Secs. 3.4 and 4.3. Reuse the C3 generator for Fused and FFT, stopping
        # at the compact taps. Prepare backend-specific caches outside timing.
        generator = RAGCDecompC3(channels, k=param).to(device=device, dtype=dtype)
        taps = compact_tables(generator, H, W, dtype)
        m = PreparedCompactRAGC(COMPACT_METHODS[method], taps,
                                (batch_size, channels, H, W), param, generator)
    else:
        m = _create_raw_module(method, channels, param, feat_h, feat_w)
        m = m.to(device=device, dtype=dtype)
        if hasattr(m, 'build_cache'):
            m.build_cache(H, W, device, dtype=dtype)
        if hasattr(m, 'prepare'):
            m.prepare(H, W, device, dtype=dtype)

    x = torch.randn(batch_size, channels, feat_h, feat_w,
                     device=device, dtype=dtype)
    return m, x


def run_speed_benchmark(method: str, channels: int, param: int,
                         feat_h: int, feat_w: int,
                         batch_size: int,
                         device: torch.device,
                         config: BenchmarkConfig,
                         precision: str = 'fp32',
                         execution: str = 'eager'):
    clear_gpu_memory(device)
    module = x = timed = None
    try:
        module, x = _init_module_on_device(
            method, channels, param, feat_h, feat_w, batch_size, device, precision, execution)
        module.eval()
        with torch.no_grad():
            timed = prepare_execution(module, x, execution, config.input_refresh)
            if execution == 'eager':
                timed(x)
        result = benchmark_stable(timed, x, config, device)
        if method == 'RAGC-Fused':
            if __package__:
                from ._cuda.fused_triton import selected_path
            else:
                from _cuda.fused_triton import selected_path
            result['schedule'] = selected_path(x, param, graph=execution == 'graph')
        return result
    finally:
        if method == 'RAGC-FFT-Native':
            torch.cuda.synchronize(device)
        del timed, module, x
        if method == 'RAGC-FFT-Native':
            clear_plan_cache()
        clear_gpu_memory(device)


def run_memory_profile(method: str, channels: int, param: int,
                        feat_h: int, feat_w: int,
                        batch_size: int,
                        device: torch.device,
                        mem_profile_iters: int = 50,
                        precision: str = 'fp32',
                         execution: str = 'eager', input_refresh: str = 'graph'):
    clear_gpu_memory(device)
    module = x = timed = None
    try:
        module, x = _init_module_on_device(
            method, channels, param, feat_h, feat_w, batch_size, device, precision, execution)
        module.eval()
        if execution == 'eager' and method in COMPACT_METHODS:
            with torch.no_grad():
                module(x)
        profiler = AcademicMemoryProfiler(device)
        profiler.measure_static(module, x)
        timed = prepare_execution(module, x, execution, input_refresh)
        profiler.measure_inference_peak(timed, x, num_iters=mem_profile_iters)
        return profiler.report()
    finally:
        if method == 'RAGC-FFT-Native':
            torch.cuda.synchronize(device)
        del timed, module, x
        if method == 'RAGC-FFT-Native':
            clear_plan_cache()
        clear_gpu_memory(device)


# ============================================================================
# Task Generation
# ============================================================================

def generate_tasks_for_feature_size(config: BenchmarkConfig, batch_size: int,
                                     feat_hw: Tuple[int, int]):
    tasks = []
    C = config.channels
    fh, fw = feat_hw

    for precision in config.precisions:
        for name, label in RAGC_METHOD_LABELS.items():
            if name not in config.methods:
                continue
            for k in config.ragc_k_values:
                if C % k != 0:
                    continue
                tasks.append((label, k, fh, fw, batch_size, precision))

        for ks in config.dwconv_kernel_sizes_large:
            if 'dw13' in config.methods:
                tasks.append(('DWConv2D-Std', ks, fh, fw, batch_size, precision))
            if 'igemm' in config.methods:
                tasks.append(('DWConv2D-Acc', ks, fh, fw, batch_size, precision))

        if 'serial1d' in config.methods:
            for kernel_size in config.serial_lengths:
                for k in config.serial1d_k_values:
                    if C % k == 0:
                        tasks.append((f'Serial1D-k{k}', kernel_size, fh, fw, batch_size, precision))

    return tasks


def generate_tasks(config: BenchmarkConfig, batch_size: int):
    tasks = []
    for fhw in sorted(config.feature_sizes, key=lambda hw: hw[0] * hw[1]):
        tasks.extend(
            generate_tasks_for_feature_size(config, batch_size, fhw))
    return tasks


# ============================================================================
# CSV I/O
# ============================================================================

CSV_HEADERS = [
    'timestamp', 'gpu_id', 'method', 'param', 'precision', 'feature_size',
    'feat_h', 'feat_w',
    'batch_size', 'channels', 'mlp_hidden',
    # --- Speed ---
    'fps', 'median_time_ms',
    'cv', 'is_stable', 'run_median_std',
    'mean_time_ms', 'std_time_ms', 'min_time_ms', 'max_time_ms',
    'p25_time_ms', 'p75_time_ms', 'p95_time_ms', 'p99_time_ms',
    'num_runs', 'total_samples',
    # --- Memory (MiB) ---
    'param_count',
    'param_mem_MB',
    'buffer_mem_MB',
    'input_mem_MB',
    'peak_allocated_MB',
    'peak_reserved_MB',
    'static_allocated_MB',
    'activation_peak_MB',
    # --- Status ---
    'status', 'error', 'execution', 'input_copy', 'schedule'
]

NUM_SPEED_COLS = 15
NUM_MEM_COLS = 8


def init_csv(filepath):
    with open(filepath, 'w', newline='') as f:
        csv.writer(f).writerow(CSV_HEADERS)


def _mlp_hidden_for_row(method: str, param) -> str:
    if isinstance(method, str) and method.startswith('RAGC-') and isinstance(param, int):
        try:
            return str(mlp_hidden_for_k(param))
        except ValueError:
            return ''
    return ''


def append_csv(filepath, result, channels: int):
    ts = datetime.datetime.now().isoformat()
    fh = result.get('feat_h', '')
    fw = result.get('feat_w', '')
    fs_str = f"{fh}x{fw}" if fh and fw else ''
    method = result.get('method', '')
    param = result.get('param', '')
    precision = result.get('precision', '')
    mlp_hidden = _mlp_hidden_for_row(method, param)

    if result['status'] == 'success':
        r = result
        mem = r.get('memory', {})
        row = [
            ts, r.get('gpu_id', ''), r['method'], r['param'], precision,
            fs_str, fh, fw,
            r['batch_size'], channels, mlp_hidden,
            f"{r['fps']:.2f}", f"{r['median_time_ms']:.4f}",
            f"{r['cv']:.4f}", r['is_stable'],
            f"{r.get('run_median_std', 0):.4f}",
            f"{r['mean_time_ms']:.4f}", f"{r['std_time_ms']:.4f}",
            f"{r.get('min_time_ms', 0):.4f}",
            f"{r.get('max_time_ms', 0):.4f}",
            f"{r.get('p25_time_ms', 0):.4f}",
            f"{r.get('p75_time_ms', 0):.4f}",
            f"{r.get('p95_time_ms', 0):.4f}",
            f"{r.get('p99_time_ms', 0):.4f}",
            r.get('num_runs', 0), r.get('total_samples', 0),
            mem.get('param_count', 0),
            f"{mem.get('param_mem_MB', 0):.2f}",
            f"{mem.get('buffer_mem_MB', 0):.2f}",
            f"{mem.get('input_mem_MB', 0):.2f}",
            f"{mem.get('peak_allocated_MB', 0):.2f}",
            f"{mem.get('peak_reserved_MB', 0):.2f}",
            f"{mem.get('static_allocated_MB', 0):.2f}",
            f"{mem.get('activation_peak_MB', 0):.2f}",
            'success', ''
        ]
    else:
        row = [
            ts, result.get('gpu_id', ''), method, param, precision,
            fs_str, fh, fw,
            result['batch_size'], channels, mlp_hidden
        ] + [''] * (NUM_SPEED_COLS + NUM_MEM_COLS) + [
            result['status'],
            result.get('error', result.get('reason', ''))
        ]
    with open(filepath, 'a', newline='') as f:
        csv.writer(f).writerow(row + [result.get('execution', 'eager'),
                                      result.get('input_copy', ''), result.get('schedule', '')])


# ============================================================================
# GPU Worker — Decoupled Speed / Memory, precision-aware
# ============================================================================

def gpu_worker(gpu_id: int, task_queue: mp.Queue, result_queue: mp.Queue,
               worker_cfg: dict):
    try:
        torch.cuda.set_device(gpu_id)
        device = torch.device(f'cuda:{gpu_id}')

        set_random_seed(worker_cfg['random_seed'] + gpu_id)
        configure_cuda_backends(allow_tf32=False)   # per-task override below

        print(f"[GPU {gpu_id}] Worker started: "
              f"{torch.cuda.get_device_name(gpu_id)}")
        print(f"  [{device}] cudnn.benchmark="
              f"{torch.backends.cudnn.benchmark}, "
              f"deterministic={torch.backends.cudnn.deterministic}")
        print(f"  [{device}] Precisions to sweep: {worker_cfg['precisions']}")
        gpu_warmup(device, seconds=3.0)

        gpu_mem = get_gpu_total_memory(device)
        print(f"[GPU {gpu_id}] Total memory: {gpu_mem / (1024**3):.1f} GB")
        if 'igemm' in worker_cfg['methods'] and not igemm_available():
            print(f"[GPU {gpu_id}] depthwise_conv2d_implicit_gemm not installed: "
                  f"DW-Acc rows -> status=unavailable")

        cfg = BenchmarkConfig(
            channels=worker_cfg['channels'],
            input_refresh=worker_cfg.get('input_refresh', 'graph'),
            warmup_iters=worker_cfg['warmup_iters'],
            benchmark_iters=worker_cfg['benchmark_iters'],
            num_runs=worker_cfg['num_runs'],
            outlier_removal=worker_cfg['outlier_removal'],
            stability_threshold=worker_cfg['stability_threshold'],
        )
        channels = worker_cfg['channels']
        safety_factor = worker_cfg.get('mem_safety_factor', 0.70)
        mem_profile_iters = worker_cfg.get('mem_profile_iters', 50)

        while True:
            try:
                job = task_queue.get(timeout=2)
            except Empty:
                continue
            if job is None:
                break

            task, execution = job
            method, param, feat_h, feat_w, batch_size, precision = task

            try:
                oom_reason = should_skip_oom(
                    method, param, feat_h, feat_w, batch_size, channels,
                    gpu_mem, safety_factor, precision)
                if oom_reason:
                    result_queue.put({
                        'gpu_id': gpu_id, 'method': method, 'param': param, 'execution': execution,
                        'precision': precision,
                        'feat_h': feat_h, 'feat_w': feat_w,
                        'batch_size': batch_size,
                        'status': 'skipped', 'reason': oom_reason
                    })
                    print(f"[GPU {gpu_id}] SKIP {method} p={param} "
                          f"prec={precision} {feat_h}x{feat_w} B={batch_size}: "
                          f"{oom_reason}")
                    continue

                set_random_seed(worker_cfg['random_seed'])

                # TF32 tensor cores are only relevant to the 'tf32' precision
                # task; every other precision runs with them OFF.
                configure_cuda_backends(allow_tf32=(precision == 'tf32'))

                # PHASE 1: SPEED
                speed_results = run_speed_benchmark(
                    method, channels, param, feat_h, feat_w,
                    batch_size, device, cfg, precision, execution)

                # PHASE 2: MEMORY
                set_random_seed(worker_cfg['random_seed'])
                mem_report = run_memory_profile(
                    method, channels, param, feat_h, feat_w,
                    batch_size, device,
                    mem_profile_iters=mem_profile_iters,
                    precision=precision, execution=execution, input_refresh=cfg.input_refresh)

                speed_results['memory'] = mem_report
                speed_results['input_copy'] = input_copy(execution, cfg.input_refresh)
                mark = "OK" if speed_results['is_stable'] else "UNSTABLE"

                result_queue.put({
                    'gpu_id': gpu_id, 'method': method, 'param': param, 'execution': execution,
                    'precision': precision,
                    'feat_h': feat_h, 'feat_w': feat_w,
                    'batch_size': batch_size,
                    'status': 'success', **speed_results
                })

                print(
                    f"[GPU {gpu_id}] {method} {execution} p={param} prec={precision} "
                    f"{feat_h}x{feat_w} B={batch_size}: "
                    f"{speed_results['fps']:.1f} FPS "
                    f"(med={speed_results['median_time_ms']:.3f}ms "
                    f"CV={speed_results['cv']*100:.1f}%) "
                    f"[peak={mem_report['peak_allocated_MB']:.0f}MB "
                    f"act={mem_report['activation_peak_MB']:.0f}MB] "
                    f"[{mark}] copy={speed_results['input_copy']} {speed_results.get('schedule', '')}")

                clear_gpu_memory(device)

            except (IGEMMUnavailableError, CompactOperatorUnavailableError,
                    NativeFFTUnsupported, NativeFFTResourceLimit) as e:
                result_queue.put({
                    'gpu_id': gpu_id, 'method': method, 'param': param, 'execution': execution,
                    'precision': precision,
                    'feat_h': feat_h, 'feat_w': feat_w,
                    'batch_size': batch_size,
                    'status': 'unavailable', 'reason': str(e),
                })
                print(f"[GPU {gpu_id}] UNAVAILABLE {method} {execution} p={param}: {e}")

            except Exception as e:
                # Older PyTorch releases do not define torch.cuda.OutOfMemoryError.
                try:
                    torch.cuda.empty_cache()
                    gc.collect()
                except Exception:
                    pass

                err_str = str(e)
                is_oom = (
                    'out of memory' in err_str.lower()
                    or type(e).__name__ == 'OutOfMemoryError'
                )
                error_label = 'CUDA_OOM' if is_oom else err_str

                result_queue.put({
                    'gpu_id': gpu_id, 'method': method, 'param': param, 'execution': execution,
                    'precision': precision,
                    'feat_h': feat_h, 'feat_w': feat_w,
                    'batch_size': batch_size,
                    'status': 'error', 'error': error_label
                })
                tag = 'OOM' if is_oom else 'ERROR'
                print(f"[GPU {gpu_id}] {tag} {method} {execution} p={param} prec={precision} "
                      f"{feat_h}x{feat_w} B={batch_size}: {err_str}")

        print(f"[GPU {gpu_id}] Worker finished")

    except Exception as e:
        print(f"[GPU {gpu_id}] FATAL worker error: {e}")
        import traceback
        traceback.print_exc()


# ============================================================================
# Main Runner
# ============================================================================

def _describe_grid(config):
    print(f"  Channels: {config.channels}")
    print(f"  Batch sizes: {config.batch_sizes}")
    print(f"  Methods: {', '.join(config.methods)}")
    print(f"  Precisions: {config.precisions}")
    print(f"  Resolutions: {config.feature_sizes}")
    if any(name in config.methods for name in RAGC_METHOD_LABELS):
        print(f"  RAGC grouping schedule k: {config.ragc_k_values}")
        hidden = {k: mlp_hidden_for_k(k) for k in config.ragc_k_values}
        print(f"  MLP hidden widths by group size: {hidden}")
    if 'dw13' in config.methods or 'igemm' in config.methods:
        print(f"  Depthwise kernels: {config.dwconv_kernel_sizes_large}")
    if 'igemm' in config.methods:
        print(f"  iGEMM available: {igemm_available()}")
    if 'serial1d' in config.methods:
        print(f"  Serial-1D kernels K: {config.serial_lengths}")
        print(f"  Serial-1D grouping factors k: {config.serial1d_k_values}")


def run_benchmark(config: BenchmarkConfig):
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available.")
        return
    ngpu = min(config.num_gpus, torch.cuda.device_count())
    if ngpu < 1:
        print("ERROR: no GPUs visible.")
        return

    print("=" * 90)
    print("RAGC operator benchmark")
    print("=" * 90)
    print(f"  GPUs: {ngpu}")
    _describe_grid(config)
    print("  Peak memory (MiB): allocated and reserved by the PyTorch CUDA allocator.")

    modes = execution_modes(config.execution)
    print(f"  Execution modes: {', '.join(modes)} | Input refresh: {config.input_refresh}")
    all_csv = config.get_combined_csv_file()
    init_csv(all_csv)
    failed = 0
    completed = 0

    for batch_size in config.batch_sizes:
        print(f"\n{'#' * 90}")
        print(f"# BATCH SIZE: {batch_size}")
        print(f"{'#' * 90}")

        per_csv = config.get_csv_file(batch_size)
        init_csv(per_csv)

        tasks = generate_tasks(config, batch_size)
        total = len(tasks) * len(modes)
        print(f"Total tasks: {total}")

        skip_count = 0
        for method, param, fh, fw, bs, precision in tasks:
            if should_skip_oom(method, param, fh, fw, bs, config.channels,
                               80 * 1024**3, config.mem_safety_factor, precision):
                skip_count += len(modes)
        print(f"  Estimated skips (80GB ref): {skip_count} | "
              f"Runnable: ~{total - skip_count}")

        try:
            mp.set_start_method('spawn', force=True)
        except RuntimeError:
            pass

        task_q = mp.Queue()
        result_q = mp.Queue()

        w_cfg = {
            'methods': config.methods,
            'channels': config.channels,
            'warmup_iters': config.warmup_iters,
            'input_refresh': config.input_refresh,
            'benchmark_iters': config.benchmark_iters,
            'num_runs': config.num_runs,
            'outlier_removal': config.outlier_removal,
            'stability_threshold': config.stability_threshold,
            'random_seed': config.random_seed,
            'mem_safety_factor': config.mem_safety_factor,
            'mem_profile_iters': config.mem_profile_iters,
            'precisions': config.precisions,
        }

        for task in tasks:
            for execution in modes:
                task_q.put((task, execution))
        for _ in range(ngpu):
            task_q.put(None)

        workers = []
        for gid in range(ngpu):
            p = mp.Process(target=gpu_worker,
                           args=(gid, task_q, result_q, w_cfg))
            p.start()
            workers.append(p)

        collected = 0
        try:
            while collected < total:
                try:
                    result = result_q.get(timeout=5)
                except Empty:
                    if not any(p.is_alive() for p in workers):
                        break
                    continue
                append_csv(per_csv, result, config.channels)
                append_csv(all_csv, result, config.channels)
                collected += 1
                failed += int(result["status"] == "error")
                completed += int(result["status"] == "success")
                if collected % 20 == 0:
                    print(f"  Progress: {collected}/{total}")
        finally:
            for p in workers:
                p.join(timeout=15)
                if p.is_alive():
                    p.terminate()
                    p.join()
        if collected != total:
            raise RuntimeError(f"Workers exited after {collected}/{total} results. See {per_csv}")
        print(f"\nBatch {batch_size} done -> {per_csv}")
        print(f"  Completed: {collected}/{total} tasks")

    print(f"\n{'=' * 90}")
    print(f"All results -> {all_csv}")
    print(f"{'=' * 90}")
    if failed or not completed:
        raise RuntimeError(f"{completed} successful measurements, {failed} errors. See {all_csv}")


# ============================================================================
# Entry Point
# ============================================================================

def parse_feature_sizes(args_list):
    result = []
    for s in args_list:
        if 'x' in s.lower():
            h, w = s.lower().split('x')
            result.append((int(h), int(w)))
        else:
            v = int(s)
            result.append((v, v))
    return result


def run_dry_run(config: BenchmarkConfig, gpu_mem_ref_gb: float = 80.0):
    """Preview the operator grid without timing or writing results."""
    print("RAGC operator benchmark — DRY RUN")
    _describe_grid(config)

    sample_tasks = generate_tasks_for_feature_size(
        config, config.batch_sizes[0], config.feature_sizes[0])
    print(f"Methods per (batch, resolution) cell: {len(sample_tasks)}")
    by_family = {}
    for method, param, fh, fw, bs, precision in sample_tasks:
        fam = 'Serial1D' if method.startswith('Serial1D-k') else method
        by_family.setdefault(fam, []).append((method, param, precision))
    for fam, items in sorted(by_family.items()):
        print(f"  {fam:15s}: {len(items):2d} configs")
    print("=" * 90)

    modes = execution_modes(config.execution)
    print(f"  Execution modes: {', '.join(modes)} | Input refresh: {config.input_refresh}")
    gpu_mem_ref = int(gpu_mem_ref_gb * 1024 ** 3)
    grand_total = 0
    grand_skip = 0
    for bs in config.batch_sizes:
        tasks = generate_tasks(config, bs)
        skips = [
            t for t in tasks
            if should_skip_oom(t[0], t[1], t[2], t[3], t[4], config.channels,
                               gpu_mem_ref, config.mem_safety_factor, t[5])
        ]
        print(f"  batch={bs:>4d}: {len(tasks) * len(modes):>4d} tasks, "
              f"{len(skips) * len(modes):>3d} predicted OOM-skip @ {gpu_mem_ref_gb:.0f}GB ref "
              f"(safety factor {config.mem_safety_factor})")
        grand_total += len(tasks) * len(modes)
        grand_skip += len(skips) * len(modes)

    print("=" * 90)
    print(f"  TOTAL: {grand_total} tasks "
          f"({len(sample_tasks)} per (batch,resolution) cell x "
          f"{len(config.feature_sizes)} resolutions x "
          f"{len(config.batch_sizes)} batch sizes x {len(modes)} execution modes)")
    print(f"  Predicted OOM-skips @ {gpu_mem_ref_gb:.0f}GB reference: {grand_skip}")
    print("Plan only. Use --run on a CUDA device to collect measurements.")


def main(argv=None, *, serial_only=False):
    parser = argparse.ArgumentParser(description=(
        "Cascaded 1D convolution benchmark" if serial_only else "RAGC operator benchmark"))
    parser.add_argument('--run', action='store_true',
                        help='Actually run the benchmark (needs a CUDA GPU). '
                             'Without this flag, only usage is printed.')
    parser.add_argument('--dry-run', action='store_true',
                        help='Build and print the task grid only -- no GPU '
                             'needed, no CSV written.')
    parser.add_argument('--dry-run-gpu-mem-gb', type=float, default=80.0,
                        help='Reference GPU memory (GB) used only for the '
                             '--dry-run OOM-skip estimate (default: 80, an A800)')
    parser.add_argument('--num-gpus', type=int, default=8)
    parser.add_argument('--channels', type=int, default=256)
    parser.add_argument('--batch-sizes', type=int, nargs='+', default=[1, 128],
                        help='Batch sizes to test (default: 1 128)')
    parser.add_argument('--feature-sizes', type=str, nargs='+',
                        default=['7x7', '14x14', '28x28', '56x56', '112x112', '224x224'],
                        help='HxW pairs, e.g. 7x7 56x56 224x224')
    if serial_only:
        parser.set_defaults(methods=('serial1d',), ragc_k=[], dwconv_large=[], tune=False)
    else:
        parser.add_argument('--ragc-k', type=int, nargs='+', default=[1, 2, 4, 8],
                            help='Channels per group in RAGC (default: 1 2 4 8)')
        parser.add_argument('--dwconv-large', type=int, nargs='+', default=[LARGE_KERNEL],
                            help='Depthwise kernel sizes (default: 13)')
        parser.add_argument('--methods', nargs='+', type=str.lower,
                            choices=('all',) + OPERATOR_METHODS, default=DEFAULT_METHODS,
                            help='Use all to include Fused and both FFT backends.')
        parser.add_argument('--tune', action='store_true', help='Tune RAGC-Fused before timing')
    parser.add_argument('--serial1d-kernels', '--serial1d-kernel', type=int, nargs='+',
                        default=list(S1D_KERNELS) if serial_only else [S1D_KERNEL],
                        help='Cascaded 1D kernel lengths')
    parser.add_argument('--serial1d-k', type=int, nargs='+', default=[1, 2, 4, 8],
                        help='Serial-1D grouping factors (default: 1 2 4 8)')
    parser.add_argument('--precisions', type=str, nargs='+',
                        default=list(PRECISIONS), choices=PRECISIONS,
                        help='Numeric precisions to sweep (default: '
                             'fp32 tf32 fp16 bf16)')
    parser.add_argument('--input-refresh', choices=REFRESH, default='graph',
                        help='Device input copy in graph only (default), neither (none), or both')
    parser.add_argument('--execution', choices=EXECUTIONS, default='eager',
                        help='Time Eager, CUDA Graph, or both in separate CSV rows.')
    parser.add_argument('--warmup', type=int, default=100)
    parser.add_argument('--benchmark-iters', type=int, default=100)
    parser.add_argument('--num-runs', type=int, default=5)
    parser.add_argument('--stability-threshold', type=float, default=0.05)
    parser.add_argument('--no-outlier-removal', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output-dir', type=str,
                        default='benchmark_results_cascaded_1d' if serial_only else 'benchmark_results_ragc')
    parser.add_argument('--mem-safety-factor', type=float, default=0.70)
    parser.add_argument('--mem-profile-iters', type=int, default=50)

    args = parser.parse_args(argv)
    if args.tune:
        os.environ['RAGC_FUSED_TUNE'] = '1'

    bad_k = [k for k in args.ragc_k if k not in RAGC_K_TO_STAGE_R]
    if bad_k:
        parser.error(f"--ragc-k values {bad_k} have no defined stage "
                     f"reference R; supported: {sorted(RAGC_K_TO_STAGE_R)}")

    try:
        feature_sizes = parse_feature_sizes(args.feature_sizes)
    except ValueError:
        parser.error("--feature-sizes expects integers or HxW pairs")
    if (min(args.batch_sizes + [args.num_gpus, args.channels, args.benchmark_iters, args.num_runs,
                               args.mem_profile_iters]) <= 0 or args.warmup < 0
            or min(side for shape in feature_sizes for side in shape) < 1):
        parser.error("sizes, GPU count and iteration counts must be positive, warmup nonnegative")
    if min(args.serial1d_k) <= 0:
        parser.error("--serial1d-k values must be positive")
    if any(k <= 0 or k % 2 == 0 for k in args.serial1d_kernels + args.dwconv_large):
        parser.error("kernel sizes must be positive odd integers")
    config = BenchmarkConfig(
        feature_sizes=feature_sizes,
        channels=args.channels,
        batch_sizes=args.batch_sizes,
        ragc_k_values=args.ragc_k,
        dwconv_kernel_sizes_large=args.dwconv_large,
        serial1d_kernel_size=args.serial1d_kernels[0],
        serial1d_kernel_sizes=args.serial1d_kernels,
        serial1d_k_values=args.serial1d_k,
        precisions=args.precisions,
        warmup_iters=args.warmup,
        benchmark_iters=args.benchmark_iters,
        num_runs=args.num_runs,
        stability_threshold=args.stability_threshold,
        outlier_removal=not args.no_outlier_removal,
        num_gpus=args.num_gpus,
        random_seed=args.seed,
        output_dir=args.output_dir,
        mem_safety_factor=args.mem_safety_factor,
        mem_profile_iters=args.mem_profile_iters,
        execution=args.execution,
        input_refresh=args.input_refresh,
        methods=OPERATOR_METHODS if 'all' in args.methods else tuple(args.methods),
    )

    if args.dry_run:
        run_dry_run(config, gpu_mem_ref_gb=args.dry_run_gpu_mem_gb)
        return

    if not args.run:
        parser.print_help()
        return

    if not torch.cuda.is_available():
        parser.error("--run requires a visible NVIDIA CUDA GPU. Use --dry-run to inspect the task grid.")

    run_benchmark(config)


if __name__ == '__main__':
    main()
