"""NCHW axial products for channel groups and high-resolution feature maps."""
import triton
import triton.language as tl


@triton.jit
def tiled_plane(X, TABLE, Y, BIAS, C: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
                K: tl.constexpr, TF32: tl.constexpr, HAS_BIAS: tl.constexpr,
                HEIGHT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BR: tl.constexpr):
    # Adjacent CTAs visit tiles in the same plane. Unlike plane_axis we
    # reduce K*length in one stream, so the last partial tile of each
    # channel can share a tensor-core tile with the next channel.
    # Algorithm 1, steps 20-22. Each invocation computes a spatial tile of
    # one axial pass. The caller schedules width before height.
    tile = tl.program_id(1)
    plane = tl.program_id(0)
    co = plane % K
    channel = plane % C
    start = (plane - co) * (H * W)
    i = (tile // tl.cdiv(W, BN)) * BM + tl.arange(0, BM)
    j = (tile % tl.cdiv(W, BN)) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    # Eq. (3). Each slot represents one within-group channel pair. The
    # height tile uses output row i minus hi, the width tile column j minus wi.
    # Both tables already contain the residual from Eq. (4).
    if HEIGHT:
        for step in range(tl.cdiv(K * H, BR)):
            p = step * BR + tl.arange(0, BR)
            ci, hi = p // H, p % H
            src = start + p[:, None] * W + j[None, :]
            x = tl.load(X + src, (p[:, None] < K * H) & (j[None, :] < W), other=0.)
            slot = (channel - co + ci) * K + co
            idx = (slot * (2 * H - 1) + H - 1 - hi)[None, :] + i[:, None]
            t = tl.load(TABLE + idx, (i[:, None] < H) & (p[None, :] < K * H), other=0.)
            acc = tl.dot(t, x, acc, allow_tf32=TF32)
    else:
        for step in range(tl.cdiv(K * W, BR)):
            p = step * BR + tl.arange(0, BR)
            ci, wi = p // W, p % W
            src = start + i[:, None] * W + (ci * (H * W) + wi)[None, :]
            x = tl.load(X + src, (i[:, None] < H) & (p[None, :] < K * W), other=0.)
            slot = (channel - co + ci) * K + co
            idx = (slot * (2 * W - 1) + W - 1 - wi)[:, None] + j[None, :]
            t = tl.load(TABLE + idx, (p[:, None] < K * W) & (j[None, :] < W), other=0.)
            acc = tl.dot(x, t, acc, allow_tf32=TF32)
    if HAS_BIAS:
        acc = tl.tensor.to(acc, Y.dtype.element_ty) + tl.zeros((BM, BN), dtype=tl.float32)
        acc += tl.load(BIAS + channel)
    dst = plane * (H * W) + i[:, None] * W + j[None, :]
    tl.store(Y + dst, acc, (i[:, None] < H) & (j[None, :] < W))
