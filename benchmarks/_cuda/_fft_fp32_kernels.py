"""Triton 2.3.1 compatible layouts and exact complex frequency mixing."""
import triton
import triton.language as tl


@triton.jit
def axis_copy(X, A, CHANNELS, HEIGHT, WIDTH, M_START, M_COUNT,
              KSUB: tl.constexpr, SIZE: tl.constexpr, PACK_STRIDE: tl.constexpr,
              HEIGHT_AXIS: tl.constexpr, UNPACK: tl.constexpr,
              BM: tl.constexpr, BN: tl.constexpr, NT: tl.constexpr):
    # Appendix H.3. Pack the axis rows of Eq. (4) for the FFT. On return,
    # visit only SIZE samples of each padded row using the physical stride.
    pid, g = tl.program_id(0), tl.program_id(1)
    lm = (pid // NT) * BM + tl.arange(0, BM)
    rm = M_START + lm + tl.zeros((BM,), dtype=tl.int64)
    rn = (pid % NT) * BN + tl.arange(0, BN)
    ci, s = rn // SIZE, rn % SIZE
    if HEIGHT_AXIS:
        # [N,M]: coalesced NCHW access along M (physical width).
        b, w = rm // WIDTH, rm % WIDTH
        nchw = ((b[None, :] * CHANNELS + g * KSUB + ci[:, None])
                * HEIGHT + s[:, None]) * WIDTH + w[None, :]
        packed = (((g * (M_COUNT + tl.zeros((BM,), dtype=tl.int64)) + lm)[None, :]
                   * KSUB + ci[:, None]) * PACK_STRIDE + s[:, None])
        mask = (lm[None, :] < M_COUNT) & (rn[:, None] < KSUB * SIZE)
    else:
        b, h = rm // HEIGHT, rm % HEIGHT
        nchw = ((b[:, None] * CHANNELS + g * KSUB + ci[None, :])
                * HEIGHT + h[:, None]) * WIDTH + s[None, :]
        packed = (((g * (M_COUNT + tl.zeros((BM,), dtype=tl.int64)) + lm)[:, None]
                   * KSUB + ci[None, :]) * PACK_STRIDE + s[None, :])
        mask = (lm[:, None] < M_COUNT) & (rn[None, :] < KSUB * SIZE)
    if UNPACK:
        value = tl.load(A + packed, mask, other=0.0)
        tl.store(X + nchw, value, mask)
    else:
        value = tl.load(X + nchw, mask, other=0.0)
        tl.store(A + packed, value, mask)


@triton.jit
def complex_mix(A, T, Y, TOTAL, M_COUNT,
                KSUB: tl.constexpr, FREQ: tl.constexpr, BLOCK: tl.constexpr):
    # Complex64 is passed as interleaved float32 real/imaginary storage.
    # A/Y: [G,M,k,F], T: [G,k_in,k_out,F]. No GF-major transpose.
    wide = ((tl.program_id(0) + tl.zeros((BLOCK,), dtype=tl.int64)) * BLOCK
            + tl.arange(0, BLOCK))
    f = wide % FREQ
    co = (wide // FREQ) % KSUB
    m = (wide // (FREQ * KSUB)) % M_COUNT
    g = wide // (FREQ * KSUB) // M_COUNT
    real = tl.zeros((BLOCK,), dtype=tl.float32)
    imag = tl.zeros((BLOCK,), dtype=tl.float32)
    # Eq. (5). Fix group, output channel and frequency, then sum the k
    # complex products with the corresponding input-channel spectra.
    for ci in range(KSUB):
        ao = ((g * M_COUNT + m) * KSUB + ci) * FREQ + f
        to = ((g * KSUB + ci) * KSUB + co) * FREQ + f
        ar = tl.load(A + 2 * ao, wide < TOTAL, other=0.0)
        ai = tl.load(A + 2 * ao + 1, wide < TOTAL, other=0.0)
        tr = tl.load(T + 2 * to, wide < TOTAL, other=0.0)
        ti = tl.load(T + 2 * to + 1, wide < TOTAL, other=0.0)
        real += ar * tr - ai * ti
        imag += ar * ti + ai * tr
    tl.store(Y + 2 * wide, real, wide < TOTAL)
    tl.store(Y + 2 * wide + 1, imag, wide < TOTAL)
