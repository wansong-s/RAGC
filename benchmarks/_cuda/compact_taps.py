"""Build compact offset taps from the same parameters as the dense C3 benchmark."""
import torch
from .toeplitz_reference import fold_residual_into_table, slot_major


def _compute_bias_and_add_local(bh, bw, bias_h2, bias_w2, H, W, k):
    """Apply the learnable local correction to the central rows of the
    dynamic table. Unrelated to the residual identity."""
    # Eq. (2) and Appendix A.5, Eq. (S2). Align the zero offsets before
    # clipping both sides to the offsets that can affect this axis.
    for table, local, length in ((bh, bias_h2, H), (bw, bias_w2, W)):
        zero_offset = length - 1
        local_center = local.shape[0] // 2
        radius = min(local_center, zero_offset)
        rows = slice(zero_offset - radius, zero_offset + radius + 1)
        local_rows = slice(local_center - radius, local_center + radius + 1)
        table[rows] = table[rows] + local[local_rows]
    return bh, bw


@torch.no_grad()
def compact_tables(model, height, width, dtype):
    device = model.bias_h2.device
    # Algorithm 1, steps 2 and 13. Each axis samples its own Eq. (1) MLP
    # and divides by k*N before the local addition.
    ch = torch.arange(-(height - 1), height, dtype=dtype, device=device) / max(height - 1, 1)
    cw = ch if height == width else (
        torch.arange(-(width - 1), width, dtype=dtype, device=device) / max(width - 1, 1))
    th = model.cpb_mlp_h(ch.unsqueeze(-1)).view(-1, model.dim * model.k) / (model.k * height)
    tw = model.cpb_mlp_w(cw.unsqueeze(-1)).view(-1, model.dim * model.k) / (model.k * width)
    th, tw = _compute_bias_and_add_local(th, tw, model.bias_h2, model.bias_w2, height, width, model.k)
    # Appendix A.5. Include the Eq. (4) skip once per axis, then make
    # offsets contiguous for Fused tiles and the FFT embedding.
    th = fold_residual_into_table(th, height, model.k, model.dim)
    tw = fold_residual_into_table(tw, width, model.k, model.dim)
    return slot_major(th), slot_major(tw)
