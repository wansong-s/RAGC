"""Compact weights and a dense RAGC reference for correctness tests.

For an axis of length S and k channels per group, the matrix entry
M[g, a*S+i, b*S+j] is T[j-i+S-1, (g*k+a)*k+b]. Adding one at zero
offset for a == b folds the axial residual into the compact table.
"""
import torch


def relative_position_index(size, device=None):
    """Flattened ``[size*size]`` index with ``idx[i, j] = j - i + size - 1``."""
    # RAGC, Sec. 3.2, Eq. (3). Flatten Pi_N in the order used by index_select.
    positions = torch.arange(size, dtype=torch.long, device=device)
    relative = positions[None, :] - positions[:, None]
    return (relative + (size - 1)).reshape(-1)


def centre_row(size):
    """Row of the compact table that carries the zero relative offset."""
    return size - 1


def diagonal_channels(channels, k, device=None):
    """Channel slots ``(g*k + a)*k + a`` -- the ``a == b`` diagonal blocks."""
    groups = channels // k
    g = torch.arange(groups, dtype=torch.long, device=device)
    a = torch.arange(k, dtype=torch.long, device=device)
    return ((g[:, None] * k + a[None, :]) * k + a[None, :]).reshape(-1)


def fold_residual_into_table(table, size, k, channels):
    """Return a table whose generated matrix equals ``M + I``.

    ``x @ M + x == x @ (M + I)``.  Because the identity only touches the
    diagonal of the diagonal blocks, and because those entries are exactly
    the ones that read the centre row of the table, the whole residual
    collapses into ``C`` scalar additions.
    """
    # Eq. (4) and Appendix A.5. Only equal channels at equal positions
    # belong to the identity. The same rule applies to both table layouts.
    folded = table.clone()
    index = diagonal_channels(channels, k, table.device)
    folded[centre_row(size), index] += 1.0
    return folded


def slot_major(table):
    """``[2S-1, C*k]`` -> contiguous ``[C*k, 2S-1]``.

    Inside a GEMM tile the fastest-moving index walks the Toeplitz diagonal,
    so the relative offset changes by one per lane while the channel slot is
    constant. This layout gives unit-stride reads along the offset axis.
    """
    return table.transpose(0, 1).contiguous()


def fold_residual_into_slot_table(table_slot, size, k, channels):
    """:func:`fold_residual_into_table` for the slot-major layout."""
    # The slot-major form of Eq. (4) places the zero offset in column N-1.
    folded = table_slot.clone()
    index = diagonal_channels(channels, k, table_slot.device)
    folded[index, centre_row(size)] += 1.0
    return folded


def dense_matrix_from_table(table, size, k, channels):
    """Expand a compact table to a dense matrix of shape ``[C//k, k*S, k*S]``."""
    groups = channels // k
    index = relative_position_index(size, table.device)
    # Eq. (3), Algorithm S2, steps 4-5. Turn each channel pair into an N x N
    # Toeplitz block before flattening the two channel-position pairs.
    matrix = torch.index_select(table.transpose(0, 1), 1, index)
    matrix = matrix.view(groups, k, k, size, size).transpose(-3, -2)
    return matrix.reshape(groups, k * size, k * size)


def _reference_product(x, weight, residual):
    # PyTorch 1.13 has no CPU Half BMM. Match the interpreter's FP32
    # accumulation and round after EACH pass, including the width intermediate.
    if x.device.type == "cpu" and x.dtype == torch.float16:
        value = torch.bmm(x.float(), weight.float())
        return (value + x if residual else value).to(x.dtype)
    return torch.baddbmm(x, x, weight) if residual else torch.bmm(x, weight)


def dense_reference(x, table_h, table_w, k, residual=True):
    """Apply the width and height products, optionally adding each residual."""
    batch, channels, height, width = x.shape
    groups = channels // k
    # Eqs. (4)-(5). Pass residual=False for tables that already include I.
    # For static conversion with residual=True, subtract one from each
    # diagonal center tap before calling this helper (Eq. (6), Corollary 1).
    matrix_w = dense_matrix_from_table(table_w, width, k, channels).to(x.dtype)
    matrix_h = dense_matrix_from_table(table_h, height, k, channels).to(x.dtype)

    # Algorithm 1, steps 20-22. Apply width to rows, then height to the
    # resulting columns. The final permutation restores the original layout.
    z = x.reshape(batch, groups, k, height, width)
    z = z.permute(1, 0, 3, 2, 4).reshape(groups, batch * height, k * width)
    z = _reference_product(z, matrix_w, residual)

    z = z.reshape(groups, batch, height, k, width)
    z = z.transpose(-3, -1).reshape(groups, batch * width, k * height)
    z = _reference_product(z, matrix_h, residual)

    z = z.reshape(groups, batch, width, k, height)
    return z.permute(1, 0, 3, 4, 2).reshape(batch, channels, height, width)
