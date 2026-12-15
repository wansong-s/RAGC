"""Exact grouped Toeplitz FFT with native FP16/BF16/FP32 cuFFT Xt.

Spectral storage matches transform precision. Complex channel products sum
in FP32, like reduced-precision GEMM accumulation. Native BF16 cuFFT itself
may use mixed FP32/BF16 arithmetic as documented by NVIDIA. No silent cast
to FP32 is performed by this backend.
"""
import os
from . import _fft_native_kernels as kernels
from .cufft_xt import get_plan


def fft_length(n):
    return max(2, 1 << (2*n-2).bit_length())


def row_plan(shape, k, axis, element_size):
    b, c, h, w = shape
    size, other = (h, w) if axis == 'h' else (w, h)
    length = fft_length(size)
    freq = length // 2 + 1
    budget = int(os.environ.get('RAGC_FFT_WORKSPACE_MIB', '512')) * 2**20
    if budget <= 0:
        raise ValueError('FFT workspace target must be positive')
    # real input/output plus complex input/output, all native precision.
    per_row = c * (2*length + 4*freq) * element_size
    rows = max(1, min(b*other, budget // max(per_row, 1)))
    if rows >= 64:
        rows = max(64, rows//64*64)
    return dict(axis=axis, fft_length=length, frequencies=freq, chunk_rows=rows,
                chunks=(b*other+rows-1)//rows, tensor_target_mib=budget/2**20,
                estimated_chunk_tensor_bytes=per_row*rows,
                note='Tensor target excludes cuFFT plan workspace, weights, input/output, Graph pools')


def make_spectrum(table, size, k):
    import torch
    g = table.shape[0] // (k*k)
    # Appendix H.3. Choose a transform length L >= 2*N-1 so all signed
    # offsets in Eq. (5) have distinct residues modulo L.
    length = fft_length(size)
    taps = table.reshape(g, k, k, 2*size-1)
    emb = torch.zeros((g, k, k, length), device=table.device, dtype=table.dtype)
    # Place nonnegative offsets at the front and negative offsets at the
    # end. Zero padding the input makes outputs 0 through N-1 linear.
    emb[..., :size] = taps[..., size-1:]
    if size > 1:
        emb[..., length-size+1:] = taps[..., :size-1]
    spectrum = torch.empty((g, k, k, length//2+1, 2), device=table.device, dtype=table.dtype)
    plan = get_plan(length, g*k*k, table.dtype, False, table.device)
    plan.execute(emb, spectrum)
    return spectrum, plan


class NativeFFT(object):
    def __init__(self, th, tw, shape, k, output_bias=None):
        self.shape, self.k, self.output_bias = tuple(shape), k, output_bias
        self._Mh, ph = make_spectrum(th, shape[2], k)
        self._Mw, pw = make_spectrum(tw, shape[3], k)
        self.plans = {('weight_h',): ph, ('weight_w',): pw}

    @property
    def weight_bytes(self):
        return sum(t.numel()*t.element_size() for t in (self._Mh, self._Mw))

    @property
    def cache_kind(self):
        return 'native_' + str(self._Mh.dtype).split('.')[-1] + '_complex_interleaved'

    def _plan(self, length, batch, inverse, tensor):
        import torch
        stream = torch.cuda.current_stream(tensor.device).cuda_stream
        key = (length, batch, inverse, stream)
        if key not in self.plans:
            self.plans[key] = get_plan(length, batch, tensor.dtype, inverse, tensor.device)
        return self.plans[key]

    def metadata(self):
        plans = {id(p): p for p in self.plans.values()}
        return dict(fft_compute_dtype=str(self._Mh.dtype).split('.')[-1] + '/native cuFFT Xt',
            fft_spectrum_storage_dtype=str(self._Mh.dtype), fft_mix_accumulation='float32',
            inverse_normalization='1/L in spectral mix before unnormalized C2R',
            fft_plan_workspace_mib=sum(p.workspace_bytes for p in plans.values())/2**20,
            fft_owned_plan_setup_wall_ms=sum(p.setup_wall_ms for p in plans.values()),
            cufft_library=next(iter(plans.values())).lib.path,
            cufft_version=next(iter(plans.values())).lib.version,
            native_bf16_note='cuFFT uses mixed single/BF16 internal arithmetic; no pure-BF16 claim')

    def axis(self, x, spectrum, axis, bias=None):
        import torch
        b, c, h, w = shape = tuple(x.shape)
        size, other = (h, w) if axis == 'h' else (w, h)
        p = row_plan(shape, self.k, axis, x.element_size())
        length, freq, g = p['fft_length'], p['frequencies'], c//self.k
        out = torch.empty_like(x)
        for m0 in range(0, b*other, p['chunk_rows']):
            count = min(p['chunk_rows'], b*other-m0)
            packed = torch.empty((g, count, self.k, length), device=x.device, dtype=x.dtype)
            kernels.fft_pack[(kernels.triton.cdiv(packed.numel(), 256),)](
                x, packed, c, h, w, m0, count, KSUB=self.k, SIZE=size, LENGTH=length,
                HEIGHT_AXIS=axis=='h', BLOCK=256, num_warps=4)
            af = torch.empty((g, count, self.k, freq, 2), device=x.device, dtype=x.dtype)
            self._plan(length, g*count*self.k, False, x).execute(packed, af)
            del packed
            yf = torch.empty_like(af)
            total = af.numel()//2
            # Eq. (5) in frequency space. Sum over k inputs per group and scale
            # by 1/L once because the native inverse transform is unnormalized.
            kernels.fft_mix[(kernels.triton.cdiv(total, 256),)](
                af, spectrum, yf, total, count, SCALE=1./length,
                KSUB=self.k, FREQ=freq, BLOCK=256, num_warps=4)
            del af
            real = torch.empty((g, count, self.k, length), device=x.device, dtype=x.dtype)
            self._plan(length, g*count*self.k, True, x).execute(yf, real)
            del yf
            kernels.fft_unpack[(kernels.triton.cdiv(c*count*size, 256),)](
                real, out, bias if bias is not None else out, c, h, w, m0, count,
                KSUB=self.k, SIZE=size, LENGTH=length, HEIGHT_AXIS=axis=='h',
                HAS_BIAS=bias is not None, BLOCK=256, num_warps=4)
            del real
        return out

    def __call__(self, x):
        import torch
        if tuple(x.shape[1:]) != self.shape[1:] or x.dtype != self._Mh.dtype or x.device != self._Mh.device:
            raise ValueError('native FFT prepared shape/dtype/device mismatch')
        if not x.is_cuda or not x.is_contiguous():
            raise ValueError('native FFT expects contiguous CUDA NCHW')
        if torch.is_grad_enabled() and x.requires_grad:
            raise RuntimeError('native FFT is inference-only')
        # Eq. (4). Feed the cropped width result to height, with both skips
        # already encoded in their respective spectra.
        return self.axis(self.axis(x, self._Mw, 'w'), self._Mh, 'h', self.output_bias)
