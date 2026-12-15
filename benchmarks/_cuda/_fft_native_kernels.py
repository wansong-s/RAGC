"""Real-storage low-precision grouped FFT kernels.

Triton 2.3.1 cannot hash tensor-bound methods during visit_Call. Keep JIT
code free of tensor method calls, including .to(). Typed zero tensors promote
addresses before multiplication and low-precision values before arithmetic.
"""
import triton
import triton.language as tl


@triton.jit
def fft_pack(X, A, CHANNELS, HEIGHT, WIDTH, M_START, M_COUNT,
             KSUB: tl.constexpr, SIZE: tl.constexpr, LENGTH: tl.constexpr,
             HEIGHT_AXIS: tl.constexpr, BLOCK: tl.constexpr):
    i = ((tl.program_id(0) + tl.zeros((BLOCK,), dtype=tl.int64)) * BLOCK
         + tl.arange(0, BLOCK))
    n = i % LENGTH
    ci = (i // LENGTH) % KSUB
    m = (i // (LENGTH * KSUB)) % M_COUNT
    g = i // (LENGTH * KSUB * M_COUNT)
    rm = M_START + m
    if HEIGHT_AXIS:
        b, w = rm // WIDTH, rm % WIDTH
        source = ((b * CHANNELS + g * KSUB + ci) * HEIGHT + n) * WIDTH + w
    else:
        b, h = rm // HEIGHT, rm % HEIGHT
        source = ((b * CHANNELS + g * KSUB + ci) * HEIGHT + h) * WIDTH + n
    valid = i < (CHANNELS + tl.zeros((BLOCK,),tl.int64)) * M_COUNT * LENGTH
    # Appendix H.3. Fill positions N through L-1 with zero before the FFT.
    value = tl.load(X + source, valid & (n < SIZE), other=0)
    tl.store(A + i, value, valid)


@triton.jit
def fft_unpack(A, X, BIAS, CHANNELS, HEIGHT, WIDTH, M_START, M_COUNT,
               KSUB: tl.constexpr, SIZE: tl.constexpr, LENGTH: tl.constexpr,
               HEIGHT_AXIS: tl.constexpr, HAS_BIAS: tl.constexpr, BLOCK: tl.constexpr):
    i = ((tl.program_id(0) + tl.zeros((BLOCK,), dtype=tl.int64)) * BLOCK
         + tl.arange(0, BLOCK))
    # Appendix H.3. Return only the first N outputs of each length-L row.
    n = i % SIZE
    ci = (i // SIZE) % KSUB
    m = (i // (SIZE * KSUB)) % M_COUNT
    g = i // (SIZE * KSUB * M_COUNT)
    rm = M_START + m
    if HEIGHT_AXIS:
        b, w = rm // WIDTH, rm % WIDTH
        dest = ((b * CHANNELS + g * KSUB + ci) * HEIGHT + n) * WIDTH + w
    else:
        b, h = rm // HEIGHT, rm % HEIGHT
        dest = ((b * CHANNELS + g * KSUB + ci) * HEIGHT + h) * WIDTH + n
    source = ((g * M_COUNT + m) * KSUB + ci) * LENGTH + n
    valid = i < (CHANNELS + tl.zeros((BLOCK,),tl.int64)) * M_COUNT * SIZE
    value = tl.load(A + source, valid, other=0) + tl.zeros((BLOCK,), dtype=tl.float32)
    if HAS_BIAS:
        value += tl.load(BIAS + g * KSUB + ci, valid, other=0)
    tl.store(X + dest, value, valid)


@triton.jit
def fft_mix(A, T, Y, TOTAL, M_COUNT, SCALE: tl.constexpr,
            KSUB: tl.constexpr, FREQ: tl.constexpr, BLOCK: tl.constexpr):
    i = ((tl.program_id(0) + tl.zeros((BLOCK,), dtype=tl.int64)) * BLOCK
         + tl.arange(0, BLOCK))
    f = i % FREQ
    co = (i // FREQ) % KSUB
    m = (i // (FREQ * KSUB)) % M_COUNT
    g = i // (FREQ * KSUB * M_COUNT)
    real = tl.zeros((BLOCK,), tl.float32)
    imag = tl.zeros((BLOCK,), tl.float32)
    fp32_zero = tl.zeros((BLOCK,), dtype=tl.float32)
    # Eq. (5) in the frequency domain. Accumulate complex products across
    # the k source channels of this group at a fixed frequency and output.
    for ci in range(KSUB):
        a = ((g * M_COUNT + m) * KSUB + ci) * FREQ + f
        t = ((g * KSUB + ci) * KSUB + co) * FREQ + f
        ar = tl.load(A + 2 * a, i < TOTAL, other=0) + fp32_zero
        ai = tl.load(A + 2 * a + 1, i < TOTAL, other=0) + fp32_zero
        tr = tl.load(T + 2 * t, i < TOTAL, other=0) + fp32_zero
        ti = tl.load(T + 2 * t + 1, i < TOTAL, other=0) + fp32_zero
        real += ar * tr - ai * ti
        imag += ar * ti + ai * tr
    # cuFFT C2R requires exact real DC and Nyquist coefficients.
    imag = tl.where((f == 0) | (f == FREQ - 1), 0., imag)
    # Normalize BEFORE the unnormalized inverse to reduce FP16 overflow.
    tl.store(Y + 2 * i, real * SCALE, i < TOTAL)
    tl.store(Y + 2 * i + 1, imag * SCALE, i < TOTAL)
