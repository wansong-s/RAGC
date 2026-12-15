"""Exact zero-padded grouped Toeplitz convolution through cuFFT.

FFT is float32/complex64 for ALL input dtypes. Each axis writes the input
dtype before the next axis, preserving the low-precision stage boundary.
The cached spectrum replaces compact T; compact T is not retained.
"""
import os
from . import _fft_fp32_kernels as kernels


def axis_copy(x, packed, k, axis, m0, count, unpack=False):
    """Pack or restore a chunk of rows for the selected FFT axis."""
    _, c, h, w = x.shape
    size = h if axis == "h" else w
    bm, bn = 32, 32
    nt = kernels.triton.cdiv(k * size, bn)
    kernels.axis_copy[(kernels.triton.cdiv(count, bm) * nt, c // k)](
        x, packed, c, h, w, m0, count, KSUB=k, SIZE=size, PACK_STRIDE=packed.shape[-1],
        HEIGHT_AXIS=axis == "h", UNPACK=unpack, BM=bm, BN=bn, NT=nt,
        num_warps=4, num_stages=1)


def fft_length(n):
    if n<1: raise ValueError('axis length must be positive')
    return 1 << (2*n-2).bit_length()


def make_spectrum(table, size, k):
    import torch
    groups=table.shape[0]//(k*k)
    length=fft_length(size)
    taps=table.float().reshape(groups,k,k,2*size-1)
    emb=torch.zeros((groups,k,k,length),device=table.device,dtype=torch.float32)
    # Appendix H.3 and Eq. (5). Map offset r to r modulo L with L >= 2*N-1.
    # The zero-offset tap starts the array and negative offsets occupy the tail.
    emb[...,:size]=taps[...,size-1:]
    if size>1: emb[...,length-size+1:]=taps[...,:size-1]
    return torch.fft.rfft(emb,n=length,dim=-1).contiguous()


def row_plan(shape,k,axis,budget_mib=None):
    b,c,h,w=shape
    size,other=(h,w) if axis=='h' else (w,h)
    length=fft_length(size)
    freq=length//2+1
    budget=int(os.environ.get('RAGC_FFT_WORKSPACE_MIB','2048')) if budget_mib is None else int(budget_mib)
    if budget<=0: raise ValueError('RAGC_FFT_WORKSPACE_MIB must be positive')
    # A conservative tensor target, not a bound on opaque cuFFT plan scratch.
    per_row=c*(4*size+12*length+16*freq)
    cap=max(1,budget*2**20//max(per_row,1))
    rows=min(b*other,cap)
    if rows>=64: rows=max(64,rows//64*64)
    return dict(axis=axis,fft_length=length,frequencies=freq,chunk_rows=rows,
        chunks=(b*other+rows-1)//rows,tensor_target_mib=budget,
        estimated_chunk_tensor_bytes=rows*per_row,
        note='Target excludes input/output, spectrum, cuFFT plan scratch and graph residency')


def frequency_mix(af,spectrum,k,implementation='triton'):
    import torch
    # At each frequency, Eq. (5) reduces to a k-by-k channel product per
    # group. The depthwise case has one scalar product per frequency.
    if implementation=='torch':
        if k==1:
            return af*spectrum[:,0,0,:][:,None,None,:]
        return torch.einsum('gmif,gijf->gmjf',af,spectrum).contiguous()
    if implementation!='triton': raise ValueError('FFT mix must be triton or torch')
    af=af.contiguous()
    yf=torch.empty_like(af)
    total=af.numel()
    kernels.complex_mix[(kernels.triton.cdiv(total,256),)](
        af.view(torch.float32),spectrum.view(torch.float32),yf.view(torch.float32),
        total,af.shape[1],KSUB=k,FREQ=af.shape[-1],BLOCK=256,num_warps=4)
    return yf


def axis_forward(x,spectrum,k,axis,implementation='triton'):
    import torch
    b,c,h,w=shape=tuple(x.shape)
    size,other=(h,w) if axis=='h' else (w,h)
    p=row_plan(shape,k,axis)
    g=c//k
    out=torch.empty_like(x)
    for m0 in range(0,b*other,p['chunk_rows']):
        count=min(p['chunk_rows'],b*other-m0)
        packed=torch.empty((g,count,k,size),device=x.device,dtype=torch.float32)
        axis_copy(x,packed,k,axis,m0,count)
        # Appendix H.3. The longer FFT zero-pads the input. The normalized
        # inverse and crop retain the first N samples of the Toeplitz product.
        af=torch.fft.rfft(packed,n=p['fft_length'],dim=-1)
        del packed
        yf=frequency_mix(af,spectrum,k,implementation)
        del af
        real=torch.fft.irfft(yf,n=p['fft_length'],dim=-1)
        del yf
        # Read the first SIZE positions with actual physical stride FFT_LENGTH.
        axis_copy(out,real,k,axis,m0,count,unpack=True)
        del real
    return out


def forward(x,fh,fw,k,implementation='triton'):
    import torch
    if not x.is_cuda or not x.is_contiguous():
        raise ValueError('FFT backend requires contiguous CUDA NCHW')
    if torch.is_grad_enabled() and x.requires_grad:
        raise RuntimeError('FP32 FFT is inference-only')
    # Eq. (4). Both spectra contain the skip. Round width before height.
    yw=axis_forward(x,fw,k,'w',implementation)
    return axis_forward(yw,fh,k,'h',implementation)
