"""Run simple CUDA kernels on the CPU, for tests on machines without a GPU.

The kernel source is compiled as C++ with the CUDA keywords defined away, and each kernel is
called once per thread index, one after the other. This checks the arithmetic of a kernel, not
its behaviour under parallel execution, so it does not replace a run on a GPU."""
from __future__ import annotations

import ctypes
import re
import shutil
import subprocess
import types

import numpy as np

_PRE = """#include <cmath>
#include <algorithm>
#define __device__
#define __forceinline__ inline
#define __restrict__
#define __global__
#define __constant__ static const
using namespace std;
struct I3 { int x; };
static I3 blockIdx, blockDim, threadIdx;
// some math.h versions declare rsqrt themselves
#define rsqrtf k_rsqrtf
#define rsqrt k_rsqrt
static inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
static inline double rsqrt(double x) { return 1.0 / std::sqrt(x); }
template<typename A, typename B> static inline A atomicAdd(A* p, B v) { A o = *p; *p += (A)v; return o; }
"""


def have_compiler() -> bool:
    return shutil.which("g++") is not None


class Module:
    """Compiled kernels: ``Module(source, workdir).get_function(name)(grid, block, args)``.
    ``instances`` = {kernel: "kernel<double>"} for kernel templates."""

    def __init__(self, code, workdir, instances=None):
        args = {n: a for n, a in re.findall(r"__global__ void (\w+)\((.*?)\)\s*\{", code, re.S)}
        post = 'extern "C" {\n'
        for name, a in args.items():
            if instances is not None and name not in instances:
                continue
            ps = [re.sub(r"\s+", " ", re.sub(r"//.*", "", x)).replace("__restrict__", "").strip()
                  for x in a.split(",")]
            real = "float" if instances and "float" in instances[name] else "double"
            ps = [re.sub(r"\bREAL\b", real, x) for x in ps]
            ids = [re.search(r"(\w+)$", x).group(1) for x in ps]
            call = (instances or {}).get(name, name)
            post += (f"void run_{name}(int n_threads, {', '.join(ps)}) {{ blockDim.x = 1; threadIdx.x = 0;\n"
                     f"  for (int q = 0; q < n_threads; ++q) {{ blockIdx.x = q; {call}({', '.join(ids)}); }} }}\n")
        src, lib = workdir / "kernels.cpp", workdir / "kernels.so"
        src.write_text(_PRE + code + post + "}\n")
        subprocess.run(["g++", "-O2", "-w", "-std=c++14", "-shared", "-fPIC", "-o", str(lib), str(src)], check=True)
        self._lib = ctypes.CDLL(str(lib))

    def get_function(self, name):
        fn = getattr(self._lib, "run_" + name)

        def call(grid, block, args):
            conv = []
            for x in args:
                if isinstance(x, np.ndarray):
                    assert x.flags["C_CONTIGUOUS"]
                    conv.append(x.ctypes.data_as(ctypes.c_void_p))
                elif isinstance(x, np.float32):
                    conv.append(ctypes.c_float(float(x)))
                elif isinstance(x, (float, np.float64)):
                    conv.append(ctypes.c_double(float(x)))
                else:
                    conv.append(ctypes.c_int(int(x)))
            fn(ctypes.c_int(int(np.prod(grid)) * int(np.prod(block))), *conv)
        return call


def fake_cupy(workdir):
    """A stand-in for the few CuPy calls of the powder-bed printer, on NumPy arrays."""
    cp = types.ModuleType("cupy")
    for k in ("asarray", "full", "empty_like", "zeros", "empty", "where", "float32", "float64", "int8", "int32"):
        setattr(cp, k, getattr(np, k))
    cp.RawModule = lambda code: Module(code, workdir)
    cp.cuda = types.SimpleNamespace(runtime=types.SimpleNamespace(
        getDeviceProperties=lambda i: dict(name="CPU stand-in"), getDeviceCount=lambda: 0))
    return cp
