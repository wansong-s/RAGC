"""Prepare the compact Fused and zero-padded FFT operator benchmarks."""

from importlib import import_module
from importlib.util import find_spec

from torch import nn


COMPACT_METHODS = {
    "RAGC-Fused": "fused",
    "RAGC-FFT-Native": "fft_native",
    "RAGC-FFT-FP32": "fft_fp32",
}

C3_TOLERANCES = {"fp32": (.002, .0002), "tf32": (.01, .004),
                 "fp16": (.01, .004), "bf16": (.04, .03)}


class CompactOperatorUnavailableError(RuntimeError):
    """The requested compact operator needs an optional backend."""


class PreparedCompactRAGC(nn.Module):
    """Hold the parameters and the cache that the selected forward uses."""

    def __init__(self, name, taps, shape, k, generator=None):
        super().__init__()
        if name not in COMPACT_METHODS.values():
            raise ValueError(f"Unknown compact operator: {name}")
        if find_spec("triton") is None:
            raise CompactOperatorUnavailableError("install the root requirements.txt to use Triton")
        # The module may also be loaded by a direct benchmark_ragc.py call.
        package = f"{__package__}._cuda" if __package__ else "_cuda"
        backend = import_module(f"{package}.{name if name != 'fused' else 'fused_triton'}")
        self.k = k
        self.generator = generator
        self.native_fft = None
        # Sec. 3.4 and Appendix H.3. Start with identical residual-folded taps.
        # Fused gathers tiles directly. Each FFT path caches a spectrum per axis.
        th, tw = taps
        if name == "fft_native":
            self.native_fft = backend.NativeFFT(th, tw, shape, k)
            th, tw = self.native_fft._Mh, self.native_fft._Mw
        else:
            self.run = backend.forward
            if name == "fft_fp32":
                th = backend.make_spectrum(th, shape[2], k)
                tw = backend.make_spectrum(tw, shape[3], k)
        self.register_buffer("height_cache", th, persistent=False)
        self.register_buffer("width_cache", tw, persistent=False)

    def forward(self, x):
        if self.native_fft is not None:
            return self.native_fft(x)
        return self.run(x, self.height_cache, self.width_cache, self.k)
