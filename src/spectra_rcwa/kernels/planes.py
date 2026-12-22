"""Fields on the planes between the steps of a layer, for :mod:`spectra_rcwa.mixed`: from waves to fields, terms of their Taylor series in P and Q, the jumps in the
middle of the steps, and the terms at the nodes of the adjoint integral.  One pass each, in single or double precision (``combined``: single), no autograd.

Waves V are [W][2 N][R][columns], solve w R + r with row w of the permittivity matrices; the columns of a layer of K steps are its K + 1 planes times c polarisations for
the waves a that go down, then the same for b that go up.  Fields are [parts][W][N][R][(K + 1) c].
"""
from __future__ import annotations

import re

import torch

from ._compile import compile_kernel
from .half import grid, null, width

_SRC = r"""
__device__ __forceinline__ real2 mk(real x, real y) { real2 v; v.x = x; v.y = y; return v; }
__device__ __forceinline__ real2 cm(real2 a, real2 b) { return mk(a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x); }
__device__ __forceinline__ real2 ad(real2 a, real2 b) { return mk(a.x + b.x, a.y + b.y); }
__device__ __forceinline__ real2 sb(real2 a, real2 b) { return mk(a.x - b.x, a.y - b.y); }
__device__ __forceinline__ real2 sc(real s, real2 a) { return mk(s * a.x, s * a.y); }
#define EACH(total) for (long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x; id < (total); id += (long long)gridDim.x * blockDim.x)
// column k, solve r of row w, order i
#define WHERE(C) const int k = (int)(id % (C)); const long long u = id / (C); const int r = (int)(u % R); const long long v = u / R; const int i = (int)(v % N), w = (int)(v / N), b = w * R + r;
// row o of the diagonal 2 x 2 blocks q = 0 .. 3 at m, times (u, v)
#define ROW(q, u, v, o) ad(cm(m[(4 * (q) + 2 * (o)) * N], u), cm(m[(4 * (q) + 2 * (o) + 1) * N], v))

// fields (e, h) of the waves on every plane.  P: ky h1 - kx h2, e1, e2, the parts that are multiplied by E^-1, E_xx, E_yy; H: h1, h2; S: even and odd sums of e1, e2, h1, h2
extern "C" __global__ void fields(const real2* __restrict__ V, const real2* __restrict__ A, const real* __restrict__ kx, const real* __restrict__ ky, real2* __restrict__ P, real2* __restrict__ H,
                                  real2* S, int W, int N, int R, int C, int stride)
{
    const long long tot = (long long)W * N * R * C;
    EACH(tot) { WHERE(C)
        const real2* x1 = V + (((long long)w * 2 * N + i) * R + r) * stride + k; const real2* x2 = x1 + (long long)N * R * stride;
        const real2 a1 = x1[0], a2 = x2[0], b1 = x1[C], b2 = x2[C]; const real2* m = A + ((long long)b * 16) * N + i;
        const real2 e1 = ad(ROW(0, a1, a2, 0), ROW(1, b1, b2, 0)), e2 = ad(ROW(0, a1, a2, 1), ROW(1, b1, b2, 1)), h1 = ad(ROW(2, a1, a2, 0), ROW(3, b1, b2, 0)), h2 = ad(ROW(2, a1, a2, 1), ROW(3, b1, b2, 1));
        P[id] = sb(sc(ky[b * N + i], h1), sc(kx[b * N + i], h2)); P[tot + id] = e1; P[2 * tot + id] = e2; H[id] = h1; H[tot + id] = h2;
        if (S) { S[id] = e1; S[tot + id] = e2; S[2 * tot + id] = h1; S[3 * tot + id] = h2; for (int q = 4; q < 8; ++q) S[q * tot + id] = mk(0, 0); }
    }
}
// the next term, i f [kx z + h2, ky z - h1] and i f [-kx x - u1, u2 - ky x] with x = ky e1 - kx e2, from G = (z, u2, u1) = (E^-1, E_xx, E_yy) P; f [W] has the 1 / j.  S: the sums of its parity
extern "C" __global__ void term(const real2* __restrict__ G, const real* __restrict__ kx, const real* __restrict__ ky, const real* __restrict__ s, const real2* P, real2* Pn, real2* H, real2* S,
                                int W, int N, int R, int C, int last)
{
    const long long tot = (long long)W * N * R * C;
    EACH(tot) { WHERE(C) (void)k;
        const real x = kx[b * N + i], y = ky[b * N + i], f = s[w];
        const real2 z = G[id], u2 = G[tot + id], u1 = G[2 * tot + id], e1 = P[tot + id], e2 = P[2 * tot + id], h1 = H[id], h2 = H[tot + id], we = sb(sc(y, e1), sc(x, e2));
        real2 n1 = ad(sc(x, z), h2), n2 = sb(sc(y, z), h1), g1 = sc(-1, ad(sc(x, we), u1)), g2 = sb(u2, sc(y, we));
        n1 = mk(-f * n1.y, f * n1.x); n2 = mk(-f * n2.y, f * n2.x); g1 = mk(-f * g1.y, f * g1.x); g2 = mk(-f * g2.y, f * g2.x);
        if (S) { S[id] = ad(S[id], n1); S[tot + id] = ad(S[tot + id], n2); S[2 * tot + id] = ad(S[2 * tot + id], g1); S[3 * tot + id] = ad(S[3 * tot + id], g2); }
        if (!last) { Pn[id] = sb(sc(y, g1), sc(x, g2)); Pn[tot + id] = n1; Pn[2 * tot + id] = n2; H[id] = g1; H[tot + id] = g2; }
    }
}
// jumps in the middle of the K steps, (even - odd) from the plane below less (even + odd) from the plane above, turned by B into the sources of the step.  O: K c columns of e, K c of h
extern "C" __global__ void jumps(const real2* __restrict__ S, const real2* __restrict__ B, real2* __restrict__ O, int W, int N, int R, int K, int c, int stride)
{
    const int KC = K * c, C = KC + c; const long long all = (long long)W * N * R * C;
    EACH((long long)W * N * R * KC) { WHERE(KC)
        const real2* p = S + u * C + k; real2 q[4];
        for (int j = 0; j < 4; ++j) { const real2* a = p + j * all; const real2* o = a + 4 * all; q[j] = sb(sb(a[c], o[c]), ad(a[0], o[0])); }
        const real2* m = B + ((long long)b * 16) * N + i; real2* o1 = O + (((long long)w * 2 * N + i) * R + r) * stride + k; real2* o2 = o1 + (long long)N * R * stride;
        o1[0] = sc(-1, ad(ROW(0, q[0], q[1], 0), ROW(1, q[2], q[3], 0))); o2[0] = sc(-1, ad(ROW(0, q[0], q[1], 1), ROW(1, q[2], q[3], 1)));
        o1[KC] = ad(ROW(2, q[0], q[1], 0), ROW(3, q[2], q[3], 0)); o2[KC] = ad(ROW(2, q[0], q[1], 1), ROW(3, q[2], q[3], 1));
    }
}
// sum over j of T[j] t^j at the nodes +-t below and above each plane, times the weights: Q [parts][W][N][R][K c 2 nodes], T [J + 1][parts][W][N][R][(K + 1) c]
extern "C" __global__ void nodes(const real2* __restrict__ T, const real* __restrict__ power, const real2* __restrict__ weight, real2* __restrict__ Q, int W, int N, int R, int K, int c, int J, int nh)
{
    const int C = (K + 1) * c; const long long tot = 3LL * W * N * R * C, nc = (long long)K * c * 2 * nh;
    EACH(tot) {
        const int k = (int)(id % C); const long long u = id / C; const int w = (int)((u / ((long long)N * R)) % W);
        real2 e[16], o[16];
        for (int h = 0; h < nh; ++h) e[h] = o[h] = mk(0, 0);
        for (int j = 0; j <= J; ++j) { const real2 v = T[j * tot + id]; for (int h = 0; h < nh; ++h) { real2* a = (j & 1) ? o : e; a[h].x += power[j * nh + h] * v.x; a[h].y += power[j * nh + h] * v.y; } }
        real2* q = Q + u * nc; const int p = k / c, q0 = k - p * c;
        for (int h = 0; h < nh; ++h) {
            const real2 f = weight[w * nh + h];
            if (p < K) q[((p * 2) * c + q0) * nh + h] = cm(f, ad(e[h], o[h]));
            if (p > 0) q[((p * 2 - 1) * c + q0) * nh + h] = cm(f, sb(e[h], o[h]));
        }
    }
}
// y = z + sign op(D) x for D [B, 4, N] with diagonal blocks (a, b, c, d), op(D) = D or D^H, on c columns
extern "C" __global__ void diagonal_vectors(const real2* __restrict__ D, const real2* x, const real2* z, real2* y, int W, int N, int R, int c, int sx, int sz, int sy, int sign, int adjoint)
{
    EACH((long long)W * N * R * c) { WHERE(c)
        const long long row = ((long long)w * 2 * N + i) * R + r, down = (long long)N * R; const real2* d = D + (long long)b * 4 * N + i;
        real2 p = d[0], q = d[N], s = d[2 * N], t = d[3 * N];
        if (adjoint) { const real2 q_ = q; p.y = -p.y; t.y = -t.y; q = mk(s.x, -s.y); s = mk(q_.x, -q_.y); }
        const real2 x1 = x[row * sx + k], x2 = x[(row + down) * sx + k];
        real2 y1 = sc(sign, ad(cm(p, x1), cm(q, x2))), y2 = sc(sign, ad(cm(s, x1), cm(t, x2)));
        if (z) { y1 = ad(y1, z[row * sz + k]); y2 = ad(y2, z[(row + down) * sz + k]); }
        y[row * sy + k] = y1; y[(row + down) * sy + k] = y2;
    }
}
"""
_COMBINED = r"""
// for each solve and polarisation (columns k with the same k % c, c <= 2) the combination x_m + sum of g_j (x_j - x_m), j < m, of the iterates whose correction
// d_m + sum of g_j (d_j - d_m) is smallest.  X, D [m + 1][W][n][R][C]: the iterates and their corrections, the newest last
#define PAIRS (HISTORY * (HISTORY + 1) / 2 - 1)
#define SUMS (2 * PAIRS)
extern "C" __global__ void combined(const real2* __restrict__ X, const real2* __restrict__ D, real2* __restrict__ O, int W, int n, int R, int C, int c, int m)
{
    __shared__ real S[128][2 * SUMS]; __shared__ real2 G[2][HISTORY];
    const int b = blockIdx.x, w = b / R, r = b - w * R, t = threadIdx.x; const long long all = (long long)W * n * R * C;
    real a[2 * SUMS];
    for (int q = 0; q < 2 * SUMS; ++q) a[q] = 0;
#define ENTRIES for (long long e = t; e < (long long)n * C; e += 128) { const int i = (int)(e / C), k = (int)(e - (long long)i * C), p = k % c; const long long at = (((long long)w * n + i) * R + r) * C + k;
    ENTRIES
        real* s = a + p * SUMS; real2 d[HISTORY];
        for (int j = 0; j <= m; ++j) d[j] = D[j * all + at];
        for (int j = 0; j < m; ++j) d[j] = sb(d[j], d[m]);
        for (int j = 0; j < m; ++j) for (int l = j; l <= m; ++l, s += 2) { s[0] += d[j].x * d[l].x + d[j].y * d[l].y; s[1] += d[j].x * d[l].y - d[j].y * d[l].x; }
    }
    for (int q = 0; q < 2 * SUMS; ++q) S[t][q] = a[q];
    __syncthreads();
    if (t < 2 * SUMS) { real v = 0; for (int q = 0; q < 128; ++q) v += S[q][t]; S[0][t] = v; }
    __syncthreads();
    if (t < c) {                                                          // the normal equations by Gauss-Jordan elimination: Hermitian and positive
        double A[HISTORY][HISTORY + 1][2]; const real* s = S[0] + t * SUMS;
        for (int j = 0; j < m; ++j) for (int l = j; l <= m; ++l, s += 2) { A[j][l][0] = s[0]; A[j][l][1] = s[1]; if (l < m) { A[l][j][0] = s[0]; A[l][j][1] = -(double)s[1]; } }
        for (int k = 0; k < m; ++k) A[k][k][0] = A[k][k][0] * (1 + 1e-6) + 1e-300;       // more than the rounding of the sums
        for (int k = 0; k < m; ++k) {
            const double f = 1 / A[k][k][0];                              // the pivots stay real
            for (int l = 0; l <= m; ++l) { A[k][l][0] *= f; A[k][l][1] *= f; }
            for (int j = 0; j < m; ++j) if (j != k) { const double x = A[j][k][0], y = A[j][k][1]; for (int l = k; l <= m; ++l) { const double u = A[k][l][0], v = A[k][l][1]; A[j][l][0] -= x * u - y * v; A[j][l][1] -= x * v + y * u; } }
        }
        for (int j = 0; j < m; ++j) G[t][j] = mk((real)-A[j][m][0], (real)-A[j][m][1]);
    }
    __syncthreads();
    ENTRIES
        const real2 last = X[m * all + at]; real2 v = last;
        for (int j = 0; j < m; ++j) v = ad(v, cm(G[p][j], sb(X[j * all + at], last)));
        O[at] = v;
    }
}
"""
HISTORY = 5                                                               # iterates that are combined
MAX_NODES = 16                                                            # on each side of a plane
_CACHE: dict = {}


def run(name, dtype, total, args, blocks=None):
    """One pass over ``total`` items for complex dtype, or ``blocks`` blocks of 128 threads."""
    if (name, dtype) not in _CACHE:
        real = "double" if dtype == torch.complex128 else "float"
        head, *kernels = re.split('(?=extern "C")', _SRC)
        source = _COMBINED if name == "combined" else next(k for k in kernels if f" {name}(" in k)
        _CACHE[name, dtype] = compile_kernel(f"typedef {real} real;\ntypedef {real}2 real2;\n#define HISTORY {HISTORY}\n" + head + source, name)
    _CACHE[name, dtype](grid=grid(total) if blocks is None else (blocks, 1, 1), block=(256 if blocks is None else 128, 1, 1), args=[null() if a is None else a for a in args])


def combined(iterates, corrections, c):
    """The combination [W, n, R, C] of the iterates with the smallest correction, for each solve and polarisation.  In complex64 only: the sums of complex128 do not fit in shared memory."""
    x, d = torch.stack(iterates), torch.stack(corrections)
    m, w, n, r, cols = x.shape
    out = torch.empty_like(iterates[0])
    run("combined", x.dtype, None, [x, d, out, w, n, r, cols, c, m - 1], blocks=w * r)
    return out


def diagonal(d, x, z=None, sign=1, adjoint=False):
    """z + sign op(d) x for d [B, 4, N] and columns x [W, 2N, R, c]."""
    w, n, r, c = x.shape
    y = torch.empty(w, n, r, c, dtype=x.dtype, device=x.device)
    run("diagonal_vectors", x.dtype, w * (n // 2) * r * c, [d, x, z, y, w, n // 2, r, c, width(x), 0 if z is None else width(z), c, sign, int(adjoint)])
    return y
