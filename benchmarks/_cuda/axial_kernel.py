"""Triton products for packed axes and a single-channel, two-axis pass.

The tables include the residual. Width writes a packed intermediate for
height, which returns NCHW. A small single-channel plane can stay on chip.
"""
import triton
import triton.language as tl


@triton.jit
def width_fused(X, T, Y, BATCH: tl.constexpr, CHANNELS: tl.constexpr,
                HEIGHT: tl.constexpr, WIDTH: tl.constexpr, KSUB: tl.constexpr,
                ALLOW_TF32: tl.constexpr, WIDE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm, pn, g = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    m = pm * BM + tl.arange(0, BM)
    if WIDE:
        m = tl.tensor.to(m, tl.int64)
    n = pn * BN + tl.arange(0, BN)
    # Algorithm 1, step 20. Tile X_w with rows (batch, height) and output
    # columns (channel within group, width). Reduce over k*W input entries.
    b, h = m // HEIGHT, m % HEIGHT
    co, wo = n // WIDTH, n % WIDTH
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for step in range(tl.cdiv(KSUB * WIDTH, BK)):
        r = step * BK + rk
        ci, wi = r // WIDTH, r % WIDTH
        xp = ((b[:, None] * CHANNELS + g * KSUB + ci[None, :]) * HEIGHT
              + h[:, None]) * WIDTH + wi[None, :]
        a = tl.load(X + xp, (m[:, None] < BATCH * HEIGHT) & (r[None, :] < KSUB * WIDTH), other=0.)
        # Eq. (3). Flatten (group, input channel, output channel), then read
        # Pi_W[wi, wo] directly from that slot. The taps include I from Eq. (4).
        slot = (g * KSUB + ci[:, None]) * KSUB + co[None, :]
        rel = wo[None, :] - wi[:, None] + WIDTH - 1
        wt = tl.load(T + slot * (2 * WIDTH - 1) + rel,
                     (r[:, None] < KSUB * WIDTH) & (n[None, :] < KSUB * WIDTH), other=0.)
        acc += tl.dot(a, wt, allow_tf32=ALLOW_TF32)
    group = g
    if WIDE:
        group = tl.tensor.to(g, tl.int64)
    dest = (group * (BATCH * HEIGHT) + m)[:, None] * (KSUB * WIDTH) + n[None, :]
    tl.store(Y + dest, acc, (m[:, None] < BATCH * HEIGHT) & (n[None, :] < KSUB * WIDTH))


@triton.jit
def height_fused(YW, T, Y, BIAS, BATCH: tl.constexpr, CHANNELS: tl.constexpr,
                 HEIGHT: tl.constexpr, WIDTH: tl.constexpr, KSUB: tl.constexpr,
                 ALLOW_TF32: tl.constexpr, HAS_BIAS: tl.constexpr, WIDE: tl.constexpr,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm, pn, g = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    m = pm * BM + tl.arange(0, BM)
    if WIDE:
        m = tl.tensor.to(m, tl.int64)
    n = pn * BN + tl.arange(0, BN)
    b, w = m // WIDTH, m % WIDTH
    co, ho = n // HEIGHT, n % HEIGHT
    rk = tl.arange(0, BK)
    # Transposed accumulator makes the physical width dimension coalesced.
    group = g
    if WIDE:
        group = tl.tensor.to(g, tl.int64)
    acc = tl.zeros((BN, BM), dtype=tl.float32)
    for step in range(tl.cdiv(KSUB * HEIGHT, BK)):
        r = step * BK + rk
        ci, hi = r // HEIGHT, r % HEIGHT
        # Algorithm 1, step 21. Read the packed width result at fixed (b, w)
        # while reducing over (ci, hi), avoiding a separate transpose kernel.
        src = (((group * BATCH + b[None, :]) * HEIGHT + hi[:, None]) *
               (KSUB * WIDTH) + ci[:, None] * WIDTH + w[None, :])
        a = tl.load(YW + src, (m[None, :] < BATCH * WIDTH) & (r[:, None] < KSUB * HEIGHT), other=0.)
        # Eq. (3). Here the weight tile is transposed for the left operand
        # of dot. The signed offset remains output minus input.
        slot = (g * KSUB + ci[None, :]) * KSUB + co[:, None]
        rel = ho[:, None] - hi[None, :] + HEIGHT - 1
        wt = tl.load(T + slot * (2 * HEIGHT - 1) + rel,
                     (n[:, None] < KSUB * HEIGHT) & (r[None, :] < KSUB * HEIGHT), other=0.)
        acc += tl.dot(wt, a, allow_tf32=ALLOW_TF32)
    # Algorithm 1, step 22. Write the height product directly to NCHW.
    dest = ((b[None, :] * CHANNELS + g * KSUB + co[:, None]) * HEIGHT + ho[:, None]) * WIDTH + w[None, :]
    if HAS_BIAS:
        # The author reference first stores the height GEMM in input dtype,
        # then adds BN shift. Match that FP16/BF16 rounding, not acc+bias.
        # Call the class function with an explicit tensor argument. Unlike
        # tl.cast (absent in 2.3.1) or acc.to (unhashable bound receiver in
        # its legacy JIT), this resolves to a hashable builtin function.
        acc = tl.tensor.to(acc, Y.dtype.element_ty) + tl.zeros((BN, BM), dtype=tl.float32)
        bias = tl.load(BIAS + g * KSUB + co, n < KSUB * HEIGHT, other=0.)
        acc += bias[:, None]
    tl.store(Y + dest, acc, (n[:, None] < KSUB * HEIGHT) & (m[None, :] < BATCH * WIDTH))


@triton.jit
def _both_axes(X, TH, TW, OUT, BIAS, C: tl.constexpr, H: tl.constexpr,
               W: tl.constexpr, TF32: tl.constexpr, HAS_BIAS: tl.constexpr,
               BH: tl.constexpr, BW: tl.constexpr):
    # One (sample, channel) plane. Tables already contain the residual taps.
    # Sec. 3.3, full-grid coverage for k=1. Evaluate (I+M_h)^T Z (I+M_w)
    # inside one program, rounding the width result at the axis boundary.
    plane = tl.program_id(0)
    channel = plane % C
    i = tl.arange(0, BH)
    j = tl.arange(0, BW)
    index = plane * (H * W) + i[:, None] * W + j[None, :]
    valid = (i[:, None] < H) & (j[None, :] < W)
    image = tl.load(X + index, valid, other=0.)
    # M_w[input, output] and M_h.T[output, input] have opposite offsets.
    tw = tl.load(TW + channel * (2 * W - 1) + W - 1 + j[None, :] - j[:, None],
                 (j[:, None] < W) & (j[None, :] < W), other=0.)
    mid = tl.dot(image, tw, allow_tf32=TF32)
    mid = tl.tensor.to(mid, X.dtype.element_ty)
    th = tl.load(TH + channel * (2 * H - 1) + H - 1 + i[:, None] - i[None, :],
                 (i[:, None] < H) & (i[None, :] < H), other=0.)
    out = tl.dot(th, mid, allow_tf32=TF32)
    if HAS_BIAS:
        out = tl.tensor.to(out, OUT.dtype.element_ty) + tl.zeros((BH, BW), dtype=tl.float32)
        out += tl.load(BIAS + channel)
    tl.store(OUT + index, out, valid)
