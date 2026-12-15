"""One CUDA program per (sample, group, output-column strip), compact taps only."""
import triton
import triton.language as tl


@triton.jit
def grouped_axes(X, TH, TW, Y, BIAS, C: tl.constexpr, H: tl.constexpr,
                 W: tl.constexpr, K: tl.constexpr, TF32: tl.constexpr,
                 HAS_BIAS: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr,
                 BK: tl.constexpr, BO: tl.constexpr, PAIR: tl.constexpr, BATCH: tl.constexpr):
    # X and Y are NCHW. One program owns all output channels of this
    # group for its column strip, so the two products need no global barrier.
    plane = tl.program_id(0)
    start = tl.program_id(1) * BW
    channel = (plane % (C // K)) * K
    base = plane * (K * H * W)
    # For tiny maps combine up to two samples from the same group. This
    # makes both matmuls at least 16 wide without padding each side to 16.
    if PAIR:
        sample = plane // (C // K) * 2
        base = ((sample * C) + channel) * (H * W)
        t = tl.arange(0, 2 * BH)
        ih = t % BH
        row_src = (t // BH) * (C * H * W) + ih * W
        enabled = (ih < H) & (sample + t // BH < BATCH)
        mid = tl.zeros((2 * BH, K * BW), dtype=tl.float32)
    else:
        ih = tl.arange(0, BH)
        row_src = ih * W
        enabled = ih < H
        mid = tl.zeros((BH, K * BW), dtype=tl.float32)
    # Eq. (4), width pass. Compute the strip for all k intermediate channels
    # so each height output can use the complete group.
    j = tl.arange(0, K * BW)
    cm, ow = j // BW, start + j % BW
    for step in range(tl.cdiv(K * W, BK)):
        r = step * BK + tl.arange(0, BK)
        ci, iw = r // W, r % W
        src = base + row_src[:, None] + (ci * (H * W) + iw)[None, :]
        a = tl.load(X + src, enabled[:, None] & (r[None, :] < K * W), other=0.)
        # Eq. (3). Within each (input, intermediate) slot, gather by ow - iw.
        slot_w = (channel + ci[:, None]) * K + cm[None, :]
        offset_w = slot_w * (2 * W - 1) + W - 1 + ow[None, :] - iw[:, None]
        tw = tl.load(TW + offset_w, (r[:, None] < K * W) & (ow[None, :] < W), other=0.)
        mid = tl.dot(a, tw, mid, allow_tf32=TF32)

    # [hi, cm * BW + w] -> [hi * K + cm, w]. Reindex the height
    # taps to follow this order, instead of transposing a global buffer.
    rounded = tl.tensor.to(mid, X.dtype.element_ty)
    if PAIR:
        # [sample, hi, cm, wo] -> [hi, cm, wo, sample]. A 2D transpose
        # also works with Triton versions without a general permute.
        pairs = tl.trans(tl.reshape(rounded, (2, BH * K * BW)))
        z = tl.reshape(pairs, (BH * K, BW * 2))
        v = tl.arange(0, BW * 2)
        wo = start + v // 2
        col_dst = (v % 2) * (C * H * W) + wo
        active = (wo < W) & (sample + v % 2 < BATCH)
    else:
        z = tl.reshape(rounded, (BH * K, BW))
        wo = start + tl.arange(0, BW)
        col_dst = wo
        active = wo < W
    # Eqs. (3)-(5). Sum over input height and intermediate channel at each
    # fixed output column. Both tap tables already include the identity.
    u = tl.arange(0, BH * K)
    hi, middle = u // K, u % K
    for block in range(tl.cdiv(K * H, BO)):
        row = block * BO + tl.arange(0, BO)
        co, ho = row // H, row % H
        slot_h = (channel + middle[None, :]) * K + co[:, None]
        offset_h = slot_h * (2 * H - 1) + H - 1 + ho[:, None] - hi[None, :]
        th = tl.load(TH + offset_h, (row[:, None] < K * H) & (hi[None, :] < H), other=0.)
        out = tl.dot(th, z, allow_tf32=TF32)
        if HAS_BIAS:
            # Match a store in the activation dtype before applying BN shift.
            out = tl.tensor.to(out, Y.dtype.element_ty) + tl.zeros((BO, BW * 2 if PAIR else BW), dtype=tl.float32)
            bias = tl.load(BIAS + channel + co, row < K * H, other=0.)
            out += bias[:, None]
        tl.store(Y + base + row[:, None] * W + col_dst[None, :], out,
                 (row[:, None] < K * H) & active[None, :])


@triton.jit
def plane_axis(X, T, Y, BIAS, C: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
               K: tl.constexpr, TF32: tl.constexpr, HAS_BIAS: tl.constexpr,
               BH: tl.constexpr, BW: tl.constexpr, HEIGHT: tl.constexpr):
    # For larger channel groups a complete group can be expensive to keep
    # live. One program owns a complete output plane for just one axis.
    plane = tl.program_id(0)
    channel = plane % C
    co = channel % K
    i = tl.arange(0, BH)
    j = tl.arange(0, BW)
    address = i[:, None] * W + j[None, :]
    live = (i[:, None] < H) & (j[None, :] < W)
    out = tl.zeros((BH, BW), dtype=tl.float32)
    # Sec. 3.3, Eq. (5). Accumulate one source plane per input channel in
    # this group. Multiply on the right for width and on the left by the
    # transposed height matrix for height.
    for ci in range(K):
        image = tl.load(X + (plane - co + ci) * (H * W) + address, live, other=0.)
        slot = (channel - co + ci) * K + co
        if HEIGHT:
            offset = slot * (2 * H - 1) + H - 1 + i[:, None] - i[None, :]
            a = tl.load(T + offset, (i[:, None] < H) & (i[None, :] < H), other=0.)
            out = tl.dot(a, image, out, allow_tf32=TF32)
        else:
            offset = slot * (2 * W - 1) + W - 1 + j[None, :] - j[:, None]
            a = tl.load(T + offset, (j[:, None] < W) & (j[None, :] < W), other=0.)
            out = tl.dot(image, a, out, allow_tf32=TF32)
    if HAS_BIAS:
        out = tl.tensor.to(out, Y.dtype.element_ty) + tl.zeros((BH, BW), dtype=tl.float32)
        out += tl.load(BIAS + channel)
    tl.store(Y + plane * (H * W) + address, out, live)
