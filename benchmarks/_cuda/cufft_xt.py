"""cuFFT Xt without a PyTorch complex-half/bfloat16 dependency.

Real tensors store the complex arrays as [..., frequency, real_or_imag].
Only contiguous, out-of-place, single-GPU transforms are exposed. No dtype
fallback is allowed. Plans own their torch-allocated work area and are kept
alive by every prepared operator/graph that uses them.
"""
import ctypes as ct
import ctypes.util
import glob
import os
import time
from collections import OrderedDict


class NativeFFTUnsupported(RuntimeError):
    pass


class NativeFFTResourceLimit(RuntimeError):
    pass


_LIB = None
_PLANS = OrderedDict()
_DTYPES = {'float32': (0, 4), 'float16': (2, 6), 'bfloat16': (14, 15)}


def _dtype_name(dtype):
    name = str(dtype).split('.')[-1]
    if name not in _DTYPES:
        raise NativeFFTUnsupported('cuFFT dtype not implemented: ' + name)
    return name


class Library(object):
    def __init__(self):
        import torch
        paths = []
        forced = os.environ.get('RAGC_CUFFT_LIBRARY')
        if forced:
            paths.append(forced)
        else:
            # Prefer the library already loaded by this exact torch process.
            try:
                with open('/proc/self/maps') as f:
                    paths += sorted(set(line.split()[-1] for line in f
                                        if '/libcufft.so' in line))
            except OSError:
                pass
            root = os.path.dirname(torch.__file__)
            paths += glob.glob(os.path.join(root, 'lib', 'libcufft.so*'))
            paths += glob.glob(os.path.join(root, '..', 'nvidia', 'cufft', 'lib', 'libcufft.so*'))
            for folder in [os.path.join(os.environ.get('CONDA_PREFIX', ''), 'lib'),
                           os.path.join(os.environ.get('CUDA_HOME', '/usr/local/cuda'), 'lib64')]:
                paths += glob.glob(os.path.join(folder, 'libcufft.so*'))
            paths += [ctypes.util.find_library('cufft'), 'libcufft.so.10', 'libcufft.so.11', 'libcufft.so']
        errors = []
        for path in paths:
            if not path:
                continue
            try:
                self.dll = ct.CDLL(path)
                self.path = path
                break
            except OSError as exc:
                errors.append(str(exc))
        else:
            raise NativeFFTUnsupported('Cannot load cuFFT: ' + '; '.join(errors[-3:]))
        signatures = {
            'cufftCreate': [ct.POINTER(ct.c_int)],
            'cufftDestroy': [ct.c_int],
            'cufftGetVersion': [ct.POINTER(ct.c_int)],
            'cufftSetAutoAllocation': [ct.c_int, ct.c_int],
            'cufftSetWorkArea': [ct.c_int, ct.c_void_p],
            'cufftSetStream': [ct.c_int, ct.c_void_p],
            'cufftXtMakePlanMany': [ct.c_int, ct.c_int, ct.POINTER(ct.c_longlong),
                ct.POINTER(ct.c_longlong), ct.c_longlong, ct.c_longlong, ct.c_int,
                ct.POINTER(ct.c_longlong), ct.c_longlong, ct.c_longlong, ct.c_int,
                ct.c_longlong, ct.POINTER(ct.c_size_t), ct.c_int],
            'cufftXtExec': [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int],
        }
        for name, args in signatures.items():
            try:
                fn = getattr(self.dll, name)
            except AttributeError:
                raise NativeFFTUnsupported('Loaded cuFFT has no ' + name)
            fn.argtypes, fn.restype = args, ct.c_int
        version = ct.c_int()
        self.check(self.dll.cufftGetVersion(ct.byref(version)), 'cufftGetVersion')
        self.version = version.value

    @staticmethod
    def check(status, call):
        if status:
            message = '{} returned cuFFT status {}'.format(call, status)
            if status in (3, 4, 8, 14, 16):
                raise NativeFFTUnsupported(message)
            if status == 2:
                raise NativeFFTResourceLimit(message)
            raise RuntimeError(message)


def library():
    global _LIB
    if _LIB is None:
        _LIB = Library()
    return _LIB


class Plan(object):
    def __init__(self, length, batch, dtype, inverse, device, stream):
        import torch
        if length < 2 or length & (length - 1):
            raise NativeFFTUnsupported('native real FFT requires power-of-two length >= 2')
        if batch < 1 or length * batch >= 2 ** 32:
            raise NativeFFTUnsupported('cuFFT transform batch exceeds native element limit')
        name = _dtype_name(dtype)
        capability = torch.cuda.get_device_capability(device)
        if name == 'bfloat16' and capability[0] < 8:
            raise NativeFFTUnsupported('BF16 cuFFT requires SM80 or newer')
        self.lib, self.handle = library(), ct.c_int(0)
        self.length, self.batch, self.dtype = length, batch, dtype
        self.inverse, self.device, self.stream = inverse, device, stream
        self.workspace = None
        start = time.perf_counter()
        try:
            self.lib.check(self.lib.dll.cufftCreate(ct.byref(self.handle)), 'cufftCreate')
            self.lib.check(self.lib.dll.cufftSetAutoAllocation(self.handle, 0), 'cufftSetAutoAllocation')
            dims = (ct.c_longlong * 1)(length)
            real, comp = _DTYPES[name]
            input_type, output_type = (comp, real) if inverse else (real, comp)
            work = ct.c_size_t()
            # NULL embedding means contiguous transforms; distances are in
            # the input/output element types, not bytes or scalar halves.
            self.lib.check(self.lib.dll.cufftXtMakePlanMany(
                self.handle, 1, dims, None, 1, length // 2 + 1 if inverse else length,
                input_type, None, 1, length if inverse else length // 2 + 1,
                output_type, batch, ct.byref(work), comp), 'cufftXtMakePlanMany')
            cap = int(os.environ.get('RAGC_CUFFT_PLAN_MAX_MIB', '2048')) * 2 ** 20
            if work.value > cap:
                raise NativeFFTResourceLimit('cuFFT plan workspace {} bytes exceeds {} bytes'.format(work.value, cap))
            self.workspace = torch.empty((max(1, work.value),), device=device, dtype=torch.uint8)
            self.workspace_bytes = work.value
            self.lib.check(self.lib.dll.cufftSetWorkArea(self.handle, self.workspace.data_ptr()), 'cufftSetWorkArea')
            self.lib.check(self.lib.dll.cufftSetStream(self.handle, stream), 'cufftSetStream')
        except Exception:
            self.close()
            raise
        self.setup_wall_ms = (time.perf_counter() - start) * 1000

    def execute(self, src, dst):
        import torch
        if (src.dtype != self.dtype or dst.dtype != self.dtype or not src.is_contiguous()
                or not dst.is_contiguous() or src.device != dst.device):
            raise ValueError('cuFFT requires contiguous matching real-storage tensors')
        if src.device.index != self.device:
            raise ValueError('cuFFT plan used on a different CUDA device')
        stream = torch.cuda.current_stream(src.device).cuda_stream
        if stream != self.stream:
            raise ValueError('cuFFT plan used on a different stream; warm this stream before capture')
        real_count = self.batch * self.length
        complex_count = self.batch * (self.length // 2 + 1) * 2
        expected = (complex_count, real_count) if self.inverse else (real_count, complex_count)
        if (src.numel(), dst.numel()) != expected:
            raise ValueError('cuFFT plan/tensor element counts do not match')
        self.lib.check(self.lib.dll.cufftXtExec(self.handle, src.data_ptr(), dst.data_ptr(),
                                             1 if self.inverse else -1), 'cufftXtExec')

    def close(self):
        if getattr(self, 'handle', None) is not None and self.handle.value:
            try:
                self.lib.dll.cufftDestroy(self.handle)
            except Exception:
                pass
            self.handle = ct.c_int(0)
        self.workspace = None

    def __del__(self):
        self.close()


def get_plan(length, batch, dtype, inverse, device):
    import torch
    device = torch.device(device).index
    if device is None:
        device = torch.cuda.current_device()
    stream = torch.cuda.current_stream(device).cuda_stream
    # Appendix H.3 uses cuFFT for the zero-padded comparison. Reuse a plan
    # only on its owning stream with matching transform shape and direction.
    key = (device, stream, _dtype_name(dtype), length, batch, bool(inverse))
    if key in _PLANS:
        value = _PLANS.pop(key)
        _PLANS[key] = value
        return value
    if hasattr(torch.cuda, 'is_current_stream_capturing') and torch.cuda.is_current_stream_capturing():
        raise RuntimeError('cuFFT plan missing during capture; execute a side-stream warmup first')
    value = Plan(length, batch, dtype, inverse, device, stream)
    _PLANS[key] = value
    max_keys = int(os.environ.get('RAGC_CUFFT_PLAN_KEYS', '128'))
    budget = int(os.environ.get('RAGC_CUFFT_PLAN_CACHE_MIB', '1024')) * 2 ** 20
    while len(_PLANS) > max_keys or (len(_PLANS) > 1 and sum(p.workspace_bytes for p in _PLANS.values()) > budget):
        # Active operators keep a strong reference. Do not close pinned plans.
        _PLANS.popitem(last=False)
    return value


def clear_plan_cache():
    """Call only after timed graphs/operators have been released and synchronized."""
    _PLANS.clear()


def plan_cache_info():
    return dict(plan_keys=len(_PLANS), workspace_bytes=sum(p.workspace_bytes for p in _PLANS.values()),
                cufft_library=library().path, cufft_version=library().version)
