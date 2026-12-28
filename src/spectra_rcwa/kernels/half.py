"""Batches of complex FP16 matrices on the tensor cores of a GPU (compute capability 8.0 or newer), for :mod:`spectra_rcwa.mixed`.

An element is (re, im) in 4 bytes: a batch is a torch.float16 tensor [B, m, n, 2].  :func:`gemm` and :func:`inverse` take views of a batch, the others whole batches.  Rows start at
multiples of 16 bytes, so dimensions are multiples of 4.  Products run as mma.sync on FP16 inputs with FP32 sums, and larger ones on Hopper GPUs as wgmma (:mod:`hopper`).
"""
from __future__ import annotations

import torch

from . import hopper
from ._compile import compile_kernel

_HEAD = r"""
typedef unsigned int u32;
__device__ __forceinline__ u32 f2h(float x) { unsigned short h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x)); return h; }
__device__ __forceinline__ float h2f(u32 v) { unsigned short h = (unsigned short)v; float x; asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h)); return x; }
__device__ __forceinline__ float2 ld(u32 v) { return make_float2(h2f(v), h2f(v >> 16)); }
__device__ __forceinline__ u32 st(float2 v) { return f2h(v.x) | (f2h(v.y) << 16); }
__device__ __forceinline__ float2 cm(float2 a, float2 b) { return make_float2(a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x); }
__device__ __forceinline__ float2 ad(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }
__device__ __forceinline__ float2 sb(float2 a, float2 b) { return make_float2(a.x - b.x, a.y - b.y); }
__device__ __forceinline__ float2 sc(float s, float2 a) { return make_float2(s * a.x, s * a.y); }
#define EACH(total) for (long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x; id < (total); id += (long long)gridDim.x * blockDim.x)
"""
_MMA = r"""
// one tile of 16 x 8 real sums over 16 terms.  A complex row of A makes two real rows, (re, -im) and (im, re), against the columns of B as they are
__device__ __forceinline__ void mma(float* d, const u32* a, const u32* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ u32 sptr(const void* p) { u32 s; asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(s) : "l"(p)); return s; }
__device__ __forceinline__ void cpy16(u32 s, const u32* g) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s), "l"(g)); }
#define PAD(n) ((n) % 32 == 8 || (n) % 32 == 24 ? (n) : (n) + 8)              // row length in shared memory without bank conflicts for multiples of 8
#define ROT(v, g) (((g) & 1) ? (((v) << 16) | ((v) >> 16)) : ((v) ^ 0x80000000u))
"""

# C = alpha A B + beta D + gamma I.  A block of 32 WM WN threads makes MB x NB elements of C; each warp keeps MT x NT tiles and reads A and B in stages of KC terms, one of them ahead, in ST buffers in turn
_GEMM = r"""
#define MB (8 * MT * WM)
#define NB (8 * NT * WN)
#define SAS PAD(KC)
#define SBS PAD(NB)
#define NTH (32 * WM * WN)
extern "C" __global__ void gemm(const u32* __restrict__ A0, const u32* __restrict__ B0, const u32* D0, u32* C0, const int* ia, const int* ib, int m, int k, int n,
                                int lda, int ldb, int ldd, int ldc, int sa, int sb_, int sd, int sc_, double alpha_, double beta_, double gamma_)
{
    const float alpha = (float)alpha_, beta = (float)beta_, gamma = (float)gamma_;
    __shared__ __align__(16) u32 SA[ST][MB * SAS];
    __shared__ __align__(16) u32 SB[ST][KC * SBS];
    const int nbm = (m + MB - 1) / MB, nbn = (n + NB - 1) / NB, item = blockIdx.x / (nbm * nbn), part = blockIdx.x % (nbm * nbn);
    const int r0 = (part % nbm) * MB, c0 = (part / nbm) * NB;
    const u32* A = A0 + (long long)ia[item] * sa + (long long)r0 * lda; const u32* B = B0 + (long long)ib[item] * sb_ + c0;
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, wr = w / WN, wc = w % WN, g = lane >> 2, q = lane & 3;
    const int mv = min(MB, m - r0), nv = min(NB, n - c0);
    float acc[MT][NT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j)
            #pragma unroll
            for (int x = 0; x < 4; ++x) acc[i][j][x] = 0.f;
    const u32 pSA = sptr(&SA[0][0]), pSB = sptr(&SB[0][0]);
    const int na = MB * KC / 4, nb = NB * KC / 4;
#define ZERO4(p) { (p)[0] = 0u; (p)[1] = 0u; (p)[2] = 0u; (p)[3] = 0u; }
#define LOAD(kc, s) { \
    _Pragma("unroll") for (int e = t; e < na; e += NTH) { int r = e / (KC / 4), c = (e % (KC / 4)) * 4; \
        if (r < mv) { if ((kc) + c < k) cpy16(pSA + 4 * ((s) * MB * SAS + r * SAS + c), A + (long long)r * lda + (kc) + c); else ZERO4(&SA[s][r * SAS + c]) } } \
    _Pragma("unroll") for (int e = t; e < nb; e += NTH) { int r = e / (NB / 4), c = (e % (NB / 4)) * 4; \
        if (c < nv) { if ((kc) + r < k) cpy16(pSB + 4 * ((s) * KC * SBS + r * SBS + c), B + (long long)((kc) + r) * ldb + c); else ZERO4(&SB[s][r * SBS + c]) } } \
    asm volatile("cp.async.commit_group;"); }
    LOAD(0, 0)
    int stage = 0;
    const int idle = wr * 8 * MT >= mv || wc * 8 * NT >= nv;
    for (int kc = 0; kc < k; kc += KC) {
        const int next = stage + 1 == ST ? 0 : stage + 1;
        if (kc + KC < k) { LOAD(kc + KC, next) asm volatile("cp.async.wait_group 1;"); } else { asm volatile("cp.async.wait_group 0;"); }
        __syncthreads();
        if (!idle) {
            #pragma unroll
            for (int ks = 0; ks < KC / 8; ++ks) {
                if (ks > 0 && kc + 8 * ks >= k) break;
                u32 a[MT][4], b[NT][2];
                const u32* pA = &SA[stage][(wr * 8 * MT + (g >> 1)) * SAS + 8 * ks + q];
                const u32* pB = &SB[stage][(8 * ks + q) * SBS + wc * 8 * NT + g];
                #pragma unroll
                for (int i = 0; i < MT; ++i)
                    #pragma unroll
                    for (int x = 0; x < 4; ++x) { u32 v = pA[(i * 8 + (x & 1) * 4) * SAS + (x >> 1) * 4]; a[i][x] = ROT(v, g); }
                #pragma unroll
                for (int j = 0; j < NT; ++j) { b[j][0] = pB[j * 8]; b[j][1] = pB[j * 8 + 4 * SBS]; }
                #pragma unroll
                for (int i = 0; i < MT; ++i)
                    #pragma unroll
                    for (int j = 0; j < NT; ++j) mma(acc[i][j], a[i], b[j]);
            }
        }
        stage = next;
    }
    if (idle) return;
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j)
            #pragma unroll
            for (int x = 0; x < 4; ++x) {
                int r = r0 + wr * 8 * MT + i * 8 + (x >> 1) * 4 + (g >> 1), c = c0 + wc * 8 * NT + j * 8 + 2 * q + (x & 1);
                if (r < m && c < n) {
                    float v = alpha * acc[i][j][x];
                    if (beta != 0.f) v += beta * h2f(((const unsigned short*)D0)[2 * ((long long)item * sd + (long long)r * ldd + c) + (g & 1)]);
                    if (r == c && !(g & 1)) v += gamma;
                    ((unsigned short*)C0)[2 * ((long long)item * sc_ + (long long)r * ldc + c) + (g & 1)] = (unsigned short)f2h(v);
                }
            }
}
"""

# Inverse of small matrices (at most BASE) without pivoting: Gauss-Jordan in FP32 in shared memory, one block per matrix, NBK pivots per step
_BASE_INVERSE = r"""
#define NBK 4
extern "C" __global__ void base_inverse(const u32* __restrict__ In, u32* __restrict__ Out, int n, int lda, int sa, int ldo, int so)
{
    extern __shared__ float2 S[];
    const int t = threadIdx.x, nt = blockDim.x, nn = n * n;
    float2* F = S + nn;                                                   // [n, NBK] the pivot columns
    const u32* A = In + (long long)blockIdx.x * sa; u32* O = Out + (long long)blockIdx.x * so;
    const float2 zero = make_float2(0.f, 0.f);
    for (int q = t; q < nn; q += nt) S[q] = ld(A[(q / n) * lda + q % n]);
    __syncthreads();
    for (int k0 = 0; k0 < n; k0 += NBK) {
        float2 P[NBK][NBK];                                               // inverse of the diagonal block
        #pragma unroll
        for (int i = 0; i < NBK; ++i)
            #pragma unroll
            for (int j = 0; j < NBK; ++j) P[i][j] = S[(k0 + i) * n + k0 + j];
        #pragma unroll
        for (int k = 0; k < NBK; ++k) {
            float2 d = P[k][k]; float m = 1.f / (d.x*d.x + d.y*d.y); float2 w = make_float2(d.x * m, -d.y * m);
            #pragma unroll
            for (int j = 0; j < NBK; ++j) P[k][j] = j == k ? w : cm(w, P[k][j]);
            #pragma unroll
            for (int i = 0; i < NBK; ++i) if (i != k) {
                float2 f = P[i][k];
                #pragma unroll
                for (int j = 0; j < NBK; ++j) P[i][j] = sb(j == k ? zero : P[i][j], cm(f, P[k][j]));
            }
        }
        for (int i = t; i < n; i += nt)
            #pragma unroll
            for (int k = 0; k < NBK; ++k) F[i * NBK + k] = S[i * n + k0 + k];
        __syncthreads();
        for (int c = t; c < n; c += nt) {                                 // the pivot rows
            float2 r[NBK], s[NBK];
            const int own = c >= k0 && c < k0 + NBK;
            #pragma unroll
            for (int k = 0; k < NBK; ++k) s[k] = S[(k0 + k) * n + c];
            #pragma unroll
            for (int k = 0; k < NBK; ++k) {
                float2 v = zero;
                #pragma unroll
                for (int j = 0; j < NBK; ++j) v = ad(v, cm(P[k][j], s[j]));
                r[k] = own ? P[k][c - k0] : v;
            }
            #pragma unroll
            for (int k = 0; k < NBK; ++k) S[(k0 + k) * n + c] = r[k];
        }
        __syncthreads();
        for (int q = t; q < nn; q += nt) {
            const int i = q / n, c = q - i * n;
            if (i >= k0 && i < k0 + NBK) continue;
            float2 v = c >= k0 && c < k0 + NBK ? zero : S[q];
            #pragma unroll
            for (int k = 0; k < NBK; ++k) v = sb(v, cm(F[i * NBK + k], S[(k0 + k) * n + c]));
            S[q] = v;
        }
        __syncthreads();
    }
    for (int q = t; q < nn; q += nt) O[(q / n) * ldo + q % n] = st(S[q]);
}
"""

# y[cy] = sign op(M) x[cx] + z[cz] for a few complex64 columns: the tensor cores take the columns rounded to FP16 and sum in FP32.  op(M) = M or, with ADJ, M^H.
# Vectors are [W][row][R][column], and solve w R + r has the matrix M[w R + r].  The matrix streams through shared memory in stages of KC rows or columns, AH of them ahead
_MATVEC = r"""
#define ST (AH + 2)
#define NTH (32 * WW)
#define OUT (8 * TT * WW)                                                 // elements of the result per block
#define CS (CT * 8)
#if ADJ
#define SMS PAD(OUT)
#define SM_SIZE (KC * SMS)
#else
#define SMS PAD(KC)
#define SM_SIZE (OUT * SMS)
#endif
#define WAIT(P) asm volatile("cp.async.wait_group %0;" :: "n"(P));
extern "C" __global__ void matvec(const u32* __restrict__ M0, const float2* x, float2* y, const float2* z, const int* cx, const int* cy, const int* cz, int cn, int n, int R,
                                  int TX, int TY, int TZ, int sign)
{
    __shared__ __align__(16) u32 SM[ST][SM_SIZE];
    __shared__ __align__(16) u32 SX[ST][KC * CS];
    const int t = threadIdx.x, lane = t & 31, ww = t >> 5, g = lane >> 2, q = lane & 3, nbo = (n + OUT - 1) / OUT, b = blockIdx.x / nbo, w = b / R, r = b - w * R;
    const u32* M = M0 + (long long)b * n * n;
    const float2* X = x + ((long long)w * n * R + r) * TX; float2* Y = y + ((long long)w * n * R + r) * TY; const float2* Z = z + ((long long)w * n * R + r) * TZ;
    const long long rx = (long long)R * TX, ry = (long long)R * TY, rz = (long long)R * TZ;                       // from one row of the vectors to the next
    const int o0 = (blockIdx.x % nbo) * OUT, ov = min(OUT, n - o0);
    float acc[TT][CT][4];
    #pragma unroll
    for (int i = 0; i < TT; ++i)
        #pragma unroll
        for (int j = 0; j < CT; ++j)
            #pragma unroll
            for (int v = 0; v < 4; ++v) acc[i][j][v] = 0.f;
    const u32 pM = sptr(&SM[0][0]);
#define ZERO4(p) { (p)[0] = 0u; (p)[1] = 0u; (p)[2] = 0u; (p)[3] = 0u; }
#if ADJ
#define LOADM(kc, s) _Pragma("unroll") for (int e = t; e < KC * OUT / 4; e += NTH) { const int a = e / (OUT / 4), c = (e % (OUT / 4)) * 4; \
        if (c < ov) { if ((kc) + a < n) cpy16(pM + 4 * ((s) * SM_SIZE + a * SMS + c), M + (long long)((kc) + a) * n + o0 + c); else ZERO4(&SM[s][a * SMS + c]) } }
#define PUTX(s, k, c, v) SX[s][(c) * KC + (k)] = (v)
#else
#define LOADM(kc, s) _Pragma("unroll") for (int e = t; e < OUT * KC / 4; e += NTH) { const int a = e / (KC / 4), c = (e % (KC / 4)) * 4; \
        if (a < ov) { if ((kc) + c < n) cpy16(pM + 4 * ((s) * SM_SIZE + a * SMS + c), M + (long long)(o0 + a) * n + (kc) + c); else ZERO4(&SM[s][a * SMS + c]) } }
#define PUTX(s, k, c, v) SX[s][(k) * CS + (c)] = (v)
#endif
#define LOAD(kc, s) { LOADM(kc, s) for (int e = t; e < KC * CS; e += NTH) { const int k = e / CS, c = e - k * CS; \
        u32 v = 0u; if (c < cn && (kc) + k < n) { float2 f = X[((kc) + k) * rx + cx[c]]; if (ADJ) f.y = -f.y; v = st(f); } PUTX(s, k, c, v); } \
        asm volatile("cp.async.commit_group;"); }
    for (int p = 0; p < AH; ++p) if (p * KC < n) LOAD(p * KC, p)
    int stage = 0;
    const int idle = ww * 8 * TT >= ov;
    for (int kc = 0; kc < n; kc += KC) {
        const int next = stage + AH >= ST ? stage + AH - ST : stage + AH, left = (n - kc - 1) / KC;             // stages still to come after this one
        if (left >= AH) LOAD(kc + AH * KC, next)
        if (left >= AH) WAIT(AH) else if (left == 1) WAIT(1) else WAIT(0)
        __syncthreads();
        if (!idle) {
            #pragma unroll
            for (int ks = 0; ks < KC / 8; ++ks) {
                u32 a[4], h[2];
#if ADJ
                #pragma unroll
                for (int j = 0; j < CT; ++j) {                                     // the rows are the conjugated columns of x, the columns those of M
                    const u32* pA = &SX[stage][(j * 8 + (g >> 1)) * KC + 8 * ks + q];
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) { u32 e = pA[(v & 1) * 4 * KC + (v >> 1) * 4]; a[v] = ROT(e, g); }
                    #pragma unroll
                    for (int i = 0; i < TT; ++i) { const u32* pB = &SM[stage][(8 * ks + q) * SMS + ww * 8 * TT + i * 8 + g]; h[0] = pB[0]; h[1] = pB[4 * SMS]; mma(acc[i][j], a, h); }
                }
#else
                #pragma unroll
                for (int i = 0; i < TT; ++i) {
                    const u32* pA = &SM[stage][(ww * 8 * TT + i * 8 + (g >> 1)) * SMS + 8 * ks + q];
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) { u32 e = pA[(v & 1) * 4 * SMS + (v >> 1) * 4]; a[v] = ROT(e, g); }
                    #pragma unroll
                    for (int j = 0; j < CT; ++j) { const u32* pB = &SX[stage][(8 * ks + q) * CS + j * 8 + g]; h[0] = pB[0]; h[1] = pB[4 * CS]; mma(acc[i][j], a, h); }
                }
#endif
            }
        }
        stage = stage + 1 == ST ? 0 : stage + 1;
    }
    if (idle) return;
    #pragma unroll
    for (int i = 0; i < TT; ++i)
        #pragma unroll
        for (int j = 0; j < CT; ++j)
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
#if ADJ
                const int c = j * 8 + (v >> 1) * 4 + (g >> 1), o = o0 + ww * 8 * TT + i * 8 + 2 * q + (v & 1);
#else
                const int o = o0 + ww * 8 * TT + i * 8 + (v >> 1) * 4 + (g >> 1), c = j * 8 + 2 * q + (v & 1);
#endif
                if (o < n && c < cn) {
                    float f = sign * acc[i][j][v];
                    if (ADJ && (g & 1)) f = -f;
                    if (z) f += ((const float*)Z)[2 * (o * rz + cz[c]) + (g & 1)];
                    ((float*)Y)[2 * (o * ry + cy[c]) + (g & 1)] = f;
                }
            }
}
"""

# Z = s A for the R solves that share a row of permittivity matrices.  E [W, 6, N, N]: E_xx, E_yy, E^-1 E_xx, E^-1 gx E_xx, E^-1 E_yy, E^-1 gy E_yy, with kx = kx0 + gx
_LAYER_MATRIX = r"""
extern "C" __global__ void layer_matrix(const float2* __restrict__ E, const float* __restrict__ kx0, const float* __restrict__ ky0, const float* __restrict__ gx, const float* __restrict__ gy,
                                        const float* __restrict__ s, u32* __restrict__ Z, int W, int N, int R)
{
    const int n = 2 * N; const long long nn = (long long)n * n;
    EACH((long long)W * N * N) {
        const int w = (int)(id / (N * N)), ij = (int)(id - (long long)w * N * N), i = ij / N, j = ij - i * N;
        const float2* e = E + (long long)w * 6 * N * N + ij;
        const float2 xx = e[0], yy = e[N * N], m1 = e[2 * N * N], m1x = e[3 * N * N], m2 = e[4 * N * N], m2y = e[5 * N * N];
        for (int r = 0; r < R; ++r) {
            const int b = w * R + r; const float a = kx0[b], c = ky0[b], kx = a + gx[w * N + i], ky = c + gy[w * N + i], f = s[b];
            float2 p = ad(sc(a, m1), m1x), q = ad(sc(c, m2), m2y);
            float2 a11 = sb(xx, sc(kx, p)), a12 = sc(-kx, q), a21 = sc(-ky, p), a22 = sb(yy, sc(ky, q));
            if (i == j) { a11.x -= ky * ky; a22.x -= kx * kx; a12.x += kx * ky; a21.x += kx * ky; }
            u32* z = Z + b * nn + (long long)i * n + j;
            z[0] = st(sc(f, a11)); z[N] = st(sc(f, a12)); z[(long long)N * n] = st(sc(f, a21)); z[(long long)N * n + N] = st(sc(f, a22));
        }
    }
}
"""
# O = c0 I + c1 Z1 + c2 Z2
_COMBINE = r"""
extern "C" __global__ void combine(const u32* __restrict__ Z1, const u32* __restrict__ Z2, u32* __restrict__ O, int n, int B, double c0, double c1, double c2)
{
    const long long nn = (long long)n * n; const float f0 = (float)c0, f1 = (float)c1, f2 = (float)c2;
    EACH(nn * B) {
        const int rem = (int)(id % nn);
        float2 v = make_float2(rem / n == rem % n ? f0 : 0.f, 0.f);
        O[id] = st(ad(v, ad(sc(f1, ld(Z1[id])), sc(f2, ld(Z2[id])))));
    }
}
"""
# U = X1 kx + X2 ky, V = Y1 kx + Y2 ky on the columns: [B, n, N]
_PROJECT = r"""
extern "C" __global__ void project(const u32* __restrict__ X, const u32* __restrict__ Y, const float* __restrict__ kx, const float* __restrict__ ky, u32* __restrict__ U, u32* __restrict__ V, int N, int B)
{
    const int n = 2 * N;
    EACH((long long)n * N * B) {
        const int b = (int)(id / ((long long)n * N)), rem = (int)(id - (long long)b * n * N), r = rem / N, j = rem - r * N;
        const long long at = ((long long)b * n + r) * n + j; const float x = kx[b * N + j], y = ky[b * N + j];
        U[id] = st(ad(sc(x, ld(X[at])), sc(y, ld(X[at + N]))));
        V[id] = st(ad(sc(x, ld(Y[at])), sc(y, ld(Y[at + N]))));
    }
}
"""
# L = G P = [z ky - G2, G1 - z kx] and M = L Y, with z = (G1 kx + G2 ky) E^-1.  The large terms of P Y cancel in FP32, before M is rounded
_LIFT = r"""
extern "C" __global__ void lift(const u32* __restrict__ G, const u32* __restrict__ z, const float* __restrict__ kx, const float* __restrict__ ky, const float2* __restrict__ Y,
                                u32* __restrict__ L, u32* __restrict__ M, int N, int B)
{
    const int n = 2 * N;
    EACH((long long)n * N * B) {
        const int b = (int)(id / ((long long)n * N)), rem = (int)(id - (long long)b * n * N), r = rem / N, j = rem - r * N;
        const long long at = ((long long)b * n + r) * n + j; const float x = kx[b * N + j], y = ky[b * N + j];
        const float2* m = Y + (long long)b * 4 * N + j;
        const float2 zz = ld(z[id]), g1 = ld(G[at]), g2 = ld(G[at + N]), l1 = sb(sc(y, zz), g2), l2 = sb(g1, sc(x, zz));
        L[at] = st(l1); L[at + N] = st(l2);
        M[at] = st(ad(cm(l1, m[0]), cm(l2, m[2 * N]))); M[at + N] = st(ad(cm(l1, m[N]), cm(l2, m[3 * N])));
    }
}
"""
# Half a step seen from its middle, in the wave basis of Y (Z = Y^-1), with s = w h, C = I + s^2 G A, C' = I + s^2 Z Q G P Y, p = i s S P Y, q = i s Z Q S:
#     C - p,  C' - q   (and C - q,  C' - p  for the adjoint),  q,  p
# from S, zs = (S1 kx + S2 ky) E^-1, F = [E_xx S1; E_yy S2], M = G P Y, H = [E_xx M1; E_yy M2], G and K = [L2 E_xx, L1 E_yy].  G A = L Q = K' - (G1 ky - G2 kx) [ky, -kx]
_HALF_STEP = r"""
extern "C" __global__ void half_step(const u32* __restrict__ G, const u32* __restrict__ K, const u32* __restrict__ S, const u32* __restrict__ zs, const u32* __restrict__ F,
                                     const u32* __restrict__ M, const u32* __restrict__ H, const float2* __restrict__ Y, const float2* __restrict__ Zz, const float* __restrict__ kx,
                                     const float* __restrict__ ky, const float* __restrict__ wh, u32* CQ, u32* DP, u32* __restrict__ CP, u32* __restrict__ DQ, u32* __restrict__ Qo,
                                     u32* __restrict__ Po, int N, int B)
{
    const int n = 2 * N;
    EACH((long long)N * N * B) {
        const int b = (int)(id / ((long long)N * N)), rem = (int)(id - (long long)b * N * N), i = rem / N, j = rem - i * N;
        const long long o = (long long)b * n * n, r1 = o + (long long)i * n + j, r2 = o + (long long)(i + N) * n + j;
        const float s = wh[b], g = s * s, xi = kx[b * N + i], yi = ky[b * N + i], xj = kx[b * N + j], yj = ky[b * N + j], d = i == j ? 1.f : 0.f;
        const float2* y = Y + (long long)b * 4 * N + j; const float2* z = Zz + (long long)b * 4 * N + i;
        const float2 ya = y[0], yb = y[N], yc = y[2 * N], yd = y[3 * N], za = z[0], zb = z[N], zc = z[2 * N], zd = z[3 * N];
        const float2 s11 = ld(S[r1]), s12 = ld(S[r1 + N]), s21 = ld(S[r2]), s22 = ld(S[r2 + N]);
        const long long zr = (long long)b * n * N + j; const float2 z1 = ld(zs[zr + (long long)i * N]), z2 = ld(zs[zr + (long long)(i + N) * N]);
        // S P Y
        const float2 p11 = sb(sc(yj, z1), s12), p12 = sb(s11, sc(xj, z1)), p21 = sb(sc(yj, z2), s22), p22 = sb(s21, sc(xj, z2));
        const float2 a11 = ad(cm(p11, ya), cm(p12, yc)), a12 = ad(cm(p11, yb), cm(p12, yd)), a21 = ad(cm(p21, ya), cm(p22, yc)), a22 = ad(cm(p21, yb), cm(p22, yd));
        // Z Q X for X = S and X = M, from X and [E_xx X1; E_yy X2]
#define ZQ(x11, x12, x21, x22, X, o11, o12, o21, o22) { \
        const float2 w1 = sb(sc(yi, x11), sc(xi, x21)), w2 = sb(sc(yi, x12), sc(xi, x22)); \
        const float2 u11 = sc(-1.f, ad(sc(xi, w1), ld(X[r2]))), u12 = sc(-1.f, ad(sc(xi, w2), ld(X[r2 + N]))), u21 = sb(ld(X[r1]), sc(yi, w1)), u22 = sb(ld(X[r1 + N]), sc(yi, w2)); \
        o11 = ad(cm(za, u11), cm(zb, u21)); o12 = ad(cm(za, u12), cm(zb, u22)); o21 = ad(cm(zc, u11), cm(zd, u21)); o22 = ad(cm(zc, u12), cm(zd, u22)); }
        float2 b11, b12, b21, b22, c11, c12, c21, c22;
        ZQ(s11, s12, s21, s22, F, b11, b12, b21, b22)
        const float2 m11 = ld(M[r1]), m12 = ld(M[r1 + N]), m21 = ld(M[r2]), m22 = ld(M[r2 + N]);
        ZQ(m11, m12, m21, m22, H, c11, c12, c21, c22)
        // G A
        const float2 v1 = sb(sc(yj, ld(G[r1])), sc(xj, ld(G[r1 + N]))), v2 = sb(sc(yj, ld(G[r2])), sc(xj, ld(G[r2 + N])));
        const float2 e11 = sb(ld(K[r1]), sc(yj, v1)), e12 = sb(sc(xj, v1), ld(K[r1 + N])), e21 = sb(ld(K[r2]), sc(yj, v2)), e22 = sb(sc(xj, v2), ld(K[r2 + N]));
#define OUT(at, e, c, a, q, dd) { const float2 p = make_float2(-s * a.y, s * a.x), u = make_float2(-s * q.y, s * q.x); \
        CP[at] = st(make_float2(dd + g * e.x - p.x, g * e.y - p.y)); DQ[at] = st(make_float2(dd + g * c.x - u.x, g * c.y - u.y)); Qo[at] = st(u); Po[at] = st(p); \
        if (CQ) { CQ[at] = st(make_float2(dd + g * e.x - u.x, g * e.y - u.y)); DP[at] = st(make_float2(dd + g * c.x - p.x, g * c.y - p.y)); } }
        OUT(r1, e11, c11, a11, b11, d) OUT(r1 + N, e12, c12, a12, b12, 0.f) OUT(r2, e21, c21, a21, b21, 0.f) OUT(r2 + N, e22, c22, a22, b22, d)
    }
}
"""
# O = gamma I + alpha (left ? D X : X D), D [B, 4, N] with diagonal blocks (a, b, c, d)
_DIAGONAL = r"""
extern "C" __global__ void diagonal(const u32* __restrict__ X, const float2* __restrict__ D, u32* __restrict__ O, int N, int B, int left, int alpha, int gamma)
{
    const int n = 2 * N; const float al = (float)alpha;
    EACH((long long)N * n * B) {
        const int b = (int)(id / ((long long)N * n)), rem = (int)(id - (long long)b * N * n);
        const long long o = (long long)b * n * n; const float2* d = D + (long long)b * 4 * N;
        if (left) {
            const int i = rem / n, c = rem - i * n; const long long r1 = o + (long long)i * n + c, r2 = r1 + (long long)N * n;
            const float2 x1 = ld(X[r1]), x2 = ld(X[r2]);
            float2 y1 = sc(al, ad(cm(d[i], x1), cm(d[N + i], x2))), y2 = sc(al, ad(cm(d[2 * N + i], x1), cm(d[3 * N + i], x2)));
            if (c == i) y1.x += gamma;
            if (c == i + N) y2.x += gamma;
            O[r1] = st(y1); O[r2] = st(y2);
        } else {
            const int r = rem / N, j = rem - r * N; const long long c1 = o + (long long)r * n + j;
            const float2 x1 = ld(X[c1]), x2 = ld(X[c1 + N]);
            float2 y1 = sc(al, ad(cm(x1, d[j]), cm(x2, d[2 * N + j]))), y2 = sc(al, ad(cm(x1, d[N + j]), cm(x2, d[3 * N + j])));
            if (r == j) y1.x += gamma;
            if (r == j + N) y2.x += gamma;
            O[c1] = st(y1); O[c1 + N] = st(y2);
        }
    }
}
"""
_FLAT = dict(layer_matrix=_LAYER_MATRIX, combine=_COMBINE, project=_PROJECT, lift=_LIFT, half_step=_HALF_STEP, diagonal=_DIAGONAL)

BASE = 76                                                                 # largest matrix that is inverted in shared memory
LARGE_FROM = 200                                                          # smallest dimension of a product above which the large tiles, or wgmma, are used
_TILES = (dict(MT=3, NT=6, WM=4, WN=2, KC=16, ST=3), dict(MT=3, NT=5, WM=2, WN=2, KC=16, ST=3))      # large and small products
_STREAM = {False: dict(TT=1, WW=8, KC=40, AH=1), True: dict(TT=2, WW=4, KC=16, AH=2)}                          # of the matrix: for M and for M^H
_CACHE: dict = {}
NULL = None                                                               # an empty tensor, which reaches a kernel as a null pointer


def available() -> bool:
    """Whether the current GPU and torch can run these kernels."""
    return torch.version.cuda is not None and torch.cuda.is_available() and hasattr(torch.cuda, "_compile_kernel") and torch.cuda.get_device_capability() >= (8, 0)


def kernel(name, source, **defines):
    key = (name, *defines.values())
    if key not in _CACHE:
        _CACHE[key] = compile_kernel("".join(f"#define {k} {int(v)}\n" for k, v in defines.items()) + _HEAD + source, name, nvcc_options=["--use_fast_math"])
    return _CACHE[key]


def null():
    global NULL
    if NULL is None:
        NULL = torch.empty(0, device="cuda")
    return NULL


def grid(total):
    return (min((total + 255) // 256, 65535 * 4), 1, 1)


def flat(name, total, args):
    """One elementwise pass over ``total`` items."""
    kernel(name, _FLAT[name])(grid=grid(total), block=(256, 1, 1), args=[null() if a is None else a for a in args])


def new(b, m, n):
    return torch.empty(b, m, n, 2, dtype=torch.float16, device="cuda")


def combine(c0, c1, x, c2, y):
    """c0 I + c1 x + c2 y."""
    out = torch.empty_like(x)
    flat("combine", x.shape[0] * x.shape[1] ** 2, [x, y, out, x.shape[1], x.shape[0], float(c0), float(c1), float(c2)])
    return out


def index(items):
    """A tuple of ints as an int32 tensor on the GPU."""
    items = tuple(items)
    if items not in _CACHE:
        _CACHE[items] = torch.tensor(items, dtype=torch.int32, device="cuda")
    return _CACHE[items]


def _count(b):
    if ("count", b) not in _CACHE:
        _CACHE["count", b] = torch.arange(b, dtype=torch.int32, device="cuda")
    return _CACHE["count", b]


def _layout(x):
    """(row stride, matrix stride) in elements."""
    return x.stride(1) // 2, x.stride(0) // 2


def gemm(a, b, out=None, alpha=1.0, plus=None, beta=1.0, gamma=0.0, ia=None, ib=None):
    """alpha a b + beta plus + gamma I.  ``ia``, ``ib``: the matrix of ``a`` or ``b`` that each product takes (int32)."""
    n_b = a.shape[0] if ia is None else ia.shape[0]
    m, k, n = a.shape[1], a.shape[2], b.shape[2]
    out = new(n_b, m, n) if out is None else out
    d = out if plus is None else plus
    (lda, sa), (ldb, sb), (ldd, sd), (ldc, sc) = map(_layout, (a, b, d, out))
    fast = hopper.kernel(_HEAD, m, n) if min(m, n) > LARGE_FROM else None
    if fast:
        launch, mb, nb, threads, shared = fast[0], fast[1], 32 * fast[2], 128 * fast[2], fast[3]
    else:
        t = _TILES[0 if min(m, n) > LARGE_FROM else 1]
        launch, mb, nb, threads, shared = kernel("gemm", _MMA + _GEMM, **t), 8 * t["MT"] * t["WM"], 8 * t["NT"] * t["WN"], 32 * t["WM"] * t["WN"], 0
    launch(grid=(((m + mb - 1) // mb) * ((n + nb - 1) // nb) * n_b, 1, 1), block=(threads, 1, 1), shared_mem=shared,
        args=[a, b, d, out, _count(n_b) if ia is None else ia, _count(n_b) if ib is None else ib, m, k, n, lda, ldb, ldd, ldc, sa, sb, sd, sc,
              float(alpha), 0.0 if plus is None else float(beta), float(gamma)])
    return out


def inverse(a, out=None):
    """Inverse by blocks without pivoting, for matrices whose leading blocks are well conditioned."""
    b, n = a.shape[0], a.shape[1]
    out = new(b, n, n) if out is None else out
    if n <= BASE:
        kernel("base_inverse", _BASE_INVERSE)(grid=(b, 1, 1), block=(192, 1, 1), shared_mem=(n * n + 4 * n) * 8, args=[a, out, n, *_layout(a), *_layout(out)])
        return out
    h = (n // 2 + 3) // 4 * 4
    a12, a21 = a[:, :h, h:], a[:, h:, :h]
    o11, o12, o21, o22 = out[:, :h, :h], out[:, :h, h:], out[:, h:, :h], out[:, h:, h:]
    x = inverse(a[:, :h, :h])
    t = gemm(a21, x)
    inverse(gemm(t, a12, alpha=-1.0, plus=a[:, h:, h:]), o22)
    gemm(gemm(x, a12), o22, o12, alpha=-1.0)
    gemm(o22, t, o21, alpha=-1.0)
    gemm(o12, t, o11, alpha=-1.0, plus=x)
    return out


def width(x) -> int:
    """The columns from one solve to the next in vectors [W, n, R, columns] or a view of some columns.  (The stride of an R of 1 can be anything.)"""
    return x.stride(1) // x.shape[2]


def matvec(m, x, z=None, sign=1, adjoint=False, cx=None, cz=None, out=None, cy=None):
    """z + sign op(m) x on complex64 columns [W, n, R, columns]; op(m) = m or m^H.  cx, cz, cy: the columns of x, z and the result, by default all of them."""
    w, n, r, _ = x.shape
    cx = range(x.shape[3]) if cx is None else cx
    out = torch.empty(w, n, r, len(cx), dtype=torch.complex64, device=x.device) if out is None else out
    cy = range(len(cx)) if cy is None else cy
    cz = range(len(cx)) if cz is None else cz
    if len(cx) > 16:                                                      # the shared memory holds 16 columns
        for i in range(0, len(cx), 16):
            matvec(m, x, z, sign, adjoint, cx[i:i + 16], cz[i:i + 16], out, cy[i:i + 16])
        return out
    s = _STREAM[adjoint]
    size = 8 * s["TT"] * s["WW"]
    kernel("matvec", _MMA + _MATVEC, **s, CT=(len(cx) + 7) // 8, ADJ=adjoint)(
        grid=((n + size - 1) // size * m.shape[0], 1, 1), block=(32 * s["WW"], 1, 1),
        args=[m, x, out, null() if z is None else z, index(cx), index(cy), index(cz), len(cx), n, r, width(x), width(out), 0 if z is None else width(z), sign])
    return out
