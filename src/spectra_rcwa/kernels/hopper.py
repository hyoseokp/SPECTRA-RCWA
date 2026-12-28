"""Products of complex FP16 matrices with the warpgroup tensor-core instruction of Hopper GPUs (wgmma, H100, H200 and GH200), which :func:`spectra_rcwa.kernels.half.gemm` takes for large matrices.

wgmma takes 64 real rows from registers and N columns from shared memory.  Here the 64 rows are 32 complex columns of B, each as (re, -im) and (im, re), and the N columns are rows of A, which
lie in shared memory as they come from memory: the 32 terms of a stage are the 128 bytes of a line, swizzled as wgmma expects.  So the product that runs is C^T.
"""
from __future__ import annotations

import ctypes

import torch

from ._compile import _library, compile_kernel

_WG = r"""
__device__ __forceinline__ u32 sptr(const void* p) { u32 s; asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(s) : "l"(p)); return s; }
// the loops of LOAD are not unrolled and start at a value the compiler cannot see: otherwise it computes their addresses ahead and keeps them in registers
__device__ __forceinline__ int hide(int x) { asm volatile("" : "+r"(x)); return x; }
__device__ __forceinline__ void cpy16(u32 s, const u32* g) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s), "l"(g)); }
#define PAD(n) ((n) % 32 == 8 || (n) % 32 == 24 ? (n) : (n) + 8)
#define ROT(v, g) (((g) & 1) ? (((v) << 16) | ((v) >> 16)) : ((v) ^ 0x80000000u))
#define NB (32 * WG)
#define NTH (128 * WG)
#define SBS PAD(NB)
@WGMMA@
extern "C" __global__ void gemm(const u32* __restrict__ A0, const u32* __restrict__ B0, const u32* D0, u32* C0, const int* ia, const int* ib, int m, int k, int n,
                                int lda, int ldb, int ldd, int ldc, int sa, int sb_, int sd, int sc_, double alpha_, double beta_, double gamma_)
{
    const float alpha = (float)alpha_, beta = (float)beta_, gamma = (float)gamma_;
    // ST stages of A, 128-byte swizzle: the 32 terms of a row are one line of shared memory; behind them ST stages of B.  The size is given at launch: the compilers of CUDA 12.8 and 12.9 allow a kernel
    // for sm_90a 48 KB of static shared memory, and this one takes up to 144
    extern __shared__ __align__(1024) u32 SA[][NR * KC];
    u32 (*const SB)[KC * SBS] = (u32 (*)[KC * SBS])SA[ST];
    const int nbm = (m + NR - 1) / NR, nbn = (n + NB - 1) / NB, item = blockIdx.x / (nbm * nbn), part = blockIdx.x % (nbm * nbn);
    const int r0 = (part % nbm) * NR, c0 = (part / nbm) * NB;
    const u32* A = A0 + (long long)ia[item] * sa + (long long)r0 * lda; const u32* B = B0 + (long long)ib[item] * sb_ + c0;
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, wg = w >> 2, w4 = w & 3, g = lane >> 2, q = lane & 3;
    const int mv = min(NR, m - r0), nv = min(NB, n - c0), stages = (k + KC - 1) / KC;
    const u32 pSA = sptr(&SA[0][0]), pSB = sptr(&SB[0][0]);
    @DECLARE@                                                              // the sums are registers named in PTX
    const int na = NR * KC / 4, nb = NB * KC / 4;
#define ZERO4(p) { (p)[0] = 0u; (p)[1] = 0u; (p)[2] = 0u; (p)[3] = 0u; }
#define LOAD(i) if ((i) < stages) { const int kc = (i) * KC, s = (i) % ST; \
    _Pragma("unroll 1") for (int e = hide(t); e < na; e += NTH) { const int r = e >> 3, c = e & 7, to = r * 32 + ((c ^ r) & 7) * 4; \
        if (r < mv) { if (kc + 4 * c < k) cpy16(pSA + 4 * (s * NR * KC + to), A + (long long)r * lda + kc + 4 * c); else ZERO4(&SA[s][to]) } } \
    _Pragma("unroll 1") for (int e = hide(t); e < nb; e += NTH) { const int r = e / (NB / 4), c = (e % (NB / 4)) * 4; \
        if (c < nv) { if (kc + r < k) cpy16(pSB + 4 * (s * KC * SBS + r * SBS + c), B + (long long)(kc + r) * ldb + c); else ZERO4(&SB[s][r * SBS + c]) } } } \
    asm volatile("cp.async.commit_group;");
    const int idle = 32 * wg >= nv;                                        // these run as well: with a branch around them ptxas makes every wgmma wait for the one before (C7518)
    u32 a[2][KC / 16][4];
    // half a stage: its products use the registers of the half before the last one, which is done, while those of the last one may still run
#define HALF(h) { \
        asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); \
        _Pragma("unroll") for (int ks = 0; ks < KC / 16; ++ks) \
            _Pragma("unroll") for (int x = 0; x < 4; ++x) { const u32 v = pB[(8 * (ks + h * (KC / 16)) + (x >> 1) * 4) * SBS + (x & 1) * 4]; a[h][ks][x] = ROT(v, g); } \
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); \
        _Pragma("unroll") for (int ks = 0; ks < KC / 16; ++ks) \
            wgmma(a[h][ks], (unsigned long long)(((at + (ks + h * (KC / 16)) * 32) & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62)); \
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
    #pragma unroll
    for (int i = 0; i < ST - 2; ++i) { LOAD(i) }
    // stage i: its data are there, and the products of stage i - 2 are done (at most the two halves of stage i - 1 run), so that their buffer takes stage i + ST - 2
    for (int i = 0; i < stages; ++i) {
        asm volatile("cp.async.wait_group %0;" :: "n"(ST - 3));
        asm volatile("fence.proxy.async;" ::: "memory");
        __syncthreads();
        LOAD(i + ST - 2)
        const int s = i % ST; const u32* pB = &SB[s][q * SBS + 32 * wg + 8 * w4 + (g >> 1)]; const u32 at = pSA + 4 * (s * NR * KC);
        HALF(0) HALF(1)
    }
    asm volatile("cp.async.wait_all;");
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    if (idle) return;
    float acc[NR / 2];
    @READ@
    const int real = 16 * w4 + g, im = g & 1;
    #pragma unroll
    for (int j = 0; j < NR / 8; ++j)
        #pragma unroll
        for (int x = 0; x < 4; ++x) {
            const int r = r0 + 8 * j + 2 * q + (x & 1), c = c0 + 32 * wg + ((real + 8 * (x >> 1)) >> 1);
            if (r < m && c < n) {
                float v = alpha * acc[4 * j + x];
                if (beta != 0.f) v += beta * h2f(((const unsigned short*)D0)[2 * ((long long)item * sd + (long long)r * ldd + c) + im]);
                if (r == c && !im) v += gamma;
                ((unsigned short*)C0)[2 * ((long long)item * sc_ + (long long)r * ldc + c) + im] = (unsigned short)f2h(v);
            }
        }
}
"""


def _source(nr):
    """The kernel for 64 x nr sums per warpgroup, nr / 2 of them in the registers of a thread."""
    d = range(nr // 2); regs = ", ".join(f"wacc{i}" for i in d)
    mma = (f'__device__ __forceinline__ void wgmma(const u32* a, unsigned long long b) {{ asm volatile("wgmma.mma_async.sync.aligned.m64n{nr}k16.f32.f16.f16 {{{regs}}}, {{%0, %1, %2, %3}}, %4, 1, 1, 1, 0;" '
           ':: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b)); }')
    declare = f'asm volatile(".reg .f32 wacc<{nr // 2}>; ' + " ".join(f"mov.f32 wacc{i}, 0f00000000;" for i in d) + '");'
    read = " ".join(f'asm volatile("mov.f32 %0, wacc{i};" : "=f"(acc[{i}]));' for i in d)
    return _WG.replace("@WGMMA@", mma).replace("@DECLARE@", declare).replace("@READ@", read)


_CACHE: dict = {}


def shape(m, n):
    """(NR, WG): the rows of C and the warpgroups (32 columns of C each) of a block, so that few cells of the blocks at the edges are empty."""
    rows = -(-m // -(-m // 152))
    cols = -(-n // 32)
    return -(-rows // 8) * 8, -(-cols // -(-cols // 4))


def kernel(head, m, n):
    """(kernel, NR, WG, bytes of shared memory to launch it with) for products of m x n cells, or None where the compiler refuses it or this GPU cannot launch it.  ``head``: the conversions of :mod:`half`."""
    if torch.cuda.get_device_capability() != (9, 0):                      # code for sm_90a runs on compute capability 9.0 alone, not on later ones
        return None
    nr, wg = shape(m, n)
    if (nr, wg) not in _CACHE:
        threads = ctypes.c_int()
        try:
            k = compile_kernel(f"#define NR {nr}\n#define WG {wg}\n#define KC 32\n#define ST 4\n" + head + _source(nr), "gemm", compute_capability="90a", nvcc_options=["--use_fast_math"])
        except RuntimeError:
            k = None
        shared = 4 * 4 * 32 * (nr + 32 * wg + 8)                          # bytes: ST stages, each NR rows of KC elements of A and KC rows of SBS elements of B
        if hasattr(k, "function"):                                        # the most threads of a block, less than asked for if a compiler gives a thread more than 128 registers
            _library().cuFuncGetAttribute(ctypes.byref(threads), 0, k.function)
            _library().cuFuncSetAttribute(k.function, 8, shared)          # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, which is 48 KB unless set
        _CACHE[nr, wg] = (k, nr, wg, shared) if threads.value >= 128 * wg else None
    return _CACHE[nr, wg]
