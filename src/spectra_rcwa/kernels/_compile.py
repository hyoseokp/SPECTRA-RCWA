"""Runtime compilation of the kernels with NVRTC, which comes inside the torch wheel.  The kernels use only what NVRTC has built in, so no CUDA toolkit is needed; torch still asks for a CUDA home to build its include path and raises without one, so a folder without headers stands in for that call."""
import ctypes
import functools
import os
import struct
import threading
from pathlib import Path

import torch

_LOCK = threading.Lock()


def _library():
    return ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")


@functools.lru_cache
def fp64_ratio(device):
    """The FP32 rate of a GPU over its FP64 rate, as the driver states it: 2 for the data-centre cards with many FP64 units, 64 for the others."""
    lib, handle, ratio = _library(), ctypes.c_int(), ctypes.c_int(64)
    lib.cuDeviceGet(ctypes.byref(handle), device)
    lib.cuDeviceGetAttribute(ctypes.byref(ratio), 87, handle)              # CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO
    return ratio.value


class Launcher:
    """A kernel of torch.cuda._compile_kernel, launched in a fifth of the time: the driver library is opened once, and the arguments go to it in one buffer."""
    _driver = None

    def __init__(self, kernel):
        self.kernel, self.function, self.layouts = kernel, kernel.func, {}
        if Launcher._driver is None:
            p, u = ctypes.c_void_p, ctypes.c_uint
            Launcher._driver = staticmethod(ctypes.CFUNCTYPE(ctypes.c_int, p, u, u, u, u, u, u, u, p, p, p)(("cuLaunchKernel", _library())))

    def __call__(self, grid=(1, 1, 1), block=(1, 1, 1), args=(), shared_mem=0):
        kinds = tuple(map(type, args))
        if kinds not in self.layouts:                                     # tensors as pointers, int as int, float as double, aligned as in C
            if not all(issubclass(k, (torch.Tensor, int, float)) for k in kinds):
                raise TypeError(f"the arguments of a kernel must be tensors, int or float, not {kinds}")
            self.layouts[kinds] = (struct.Struct("@" + "".join("d" if issubclass(k, float) else "i" if issubclass(k, int) else "P" for k in kinds)),
                                   [i for i, k in enumerate(kinds) if issubclass(k, torch.Tensor)])
        layout, tensors = self.layouts[kinds]
        values = list(args)
        for i in tensors:
            if not values[i].is_cuda:
                raise ValueError("the arguments of a kernel must be CUDA tensors")
            values[i] = values[i].data_ptr()
        buffer, size = ctypes.create_string_buffer(layout.pack(*values), layout.size), ctypes.c_size_t(layout.size)
        extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(buffer), 2, ctypes.addressof(size), 0)              # CU_LAUNCH_PARAM_BUFFER_POINTER, _BUFFER_SIZE, _END
        stream = torch._C._cuda_getCurrentStream(torch.cuda.current_device())[0] and torch.cuda.current_stream().cuda_stream          # 0: the default stream
        error = self._driver(self.function, *grid, *block, shared_mem, stream, None, extra)
        if error:
            raise RuntimeError(f"cuLaunchKernel returned error {error} (grid {grid}, block {block}, shared memory {shared_mem})")


def compile_kernel(src, name, **kw):
    if not hasattr(torch.cuda, "_compile_kernel"):
        raise RuntimeError(f"spectra_rcwa: complex64 on CUDA compiles its kernels with torch.cuda._compile_kernel, which needs torch 2.8 or newer "
                           f"(found {torch.__version__}); upgrade torch, or use dtype=torch.complex128 or device='cpu'")
    import torch.utils.cpp_extension as cx
    if torch.__version__.startswith("2.8.") and os.name != "nt":           # it opens libnvrtc.so, a name that only a CUDA toolkit has; the library of the wheel has a number and is in torch/lib or already loaded
        nvrtc = "libnvrtc.so." + str(torch.version.cuda).split(".")[0]
        lib = Path(torch.__file__).parent / "lib" / nvrtc
        torch.cuda._utils._get_nvrtc_library = lambda: ctypes.CDLL(str(lib) if lib.exists() else nvrtc)
    with _LOCK:
        home = cx.CUDA_HOME
        if home is None:
            cx.CUDA_HOME = str(Path(__file__).parent)
        try:
            kernel = torch.cuda._compile_kernel("\n" + src, name, **kw)           # torch 2.8 and 2.9 put extern "C" before the source, and behind it a #define is no directive
        finally:
            cx.CUDA_HOME = home
    return Launcher(kernel) if isinstance(getattr(kernel, "func", None), ctypes.c_void_p) else kernel
