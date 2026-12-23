"""The default route on a GPU with tensor cores: factors in FP16, answers in FP32 (or FP64).

The tensor cores multiply FP16 matrices several times faster than the GPU multiplies FP32 ones, but an FP16 factorisation has errors of a percent.  Here it only
steers an iteration whose defect is computed in full precision: its errors set how fast that converges, and not to what.

Unknowns.  The waves a = (e + Z_0 h) / 2 (down) and b = (e - Z_0 h) / 2 (up) of the reference medium of :mod:`spectra_rcwa.blocks` on the planes between the steps of
every layer.  They satisfy one linear system: the fields continued from two neighbouring planes agree in the middle of the step between them, and the superstrate and the
substrate reflect with rho_i and rho_o.

Factors, in FP16 on the tensor cores (:mod:`spectra_rcwa.kernels.half`).  Polynomials in A = P Q give C, S and G of half a step; the S-matrix of the step seen from its middle
plane, where the parts that are even and odd in z separate, so that nothing cancels; doublings (:mod:`spectra_rcwa.blocks`).  The last doubling of a layer and the
layers of a stack are joined from both ends of the stack to its middle, for the two incident waves only.  The matrices are inverted without pivoting.

Defect, in full precision (:mod:`spectra_rcwa.kernels.planes`).  A Taylor series in P and Q continues the field from every plane to the middle of the steps on both sides.  That takes
products of the permittivity matrices with a few columns, once for all rays of a wavelength.

Corrections.  The factors turn the jumps, as sources in the middle of the steps, into a correction of the waves, and the iterates are combined with the smallest remaining
correction (GMRES).  Each correction reduces the error 10 to 200 times in most problems, and less in some thick layers, in some metals and near a resonance.  The solve stops when the
next one is predicted to be below TOLERANCE and the defect has become as small.  The solves of a batch that do not get there, near a sharp resonance for example, go to the FP32 route
(:mod:`spectra_rcwa.adjoint`), and all of the batch if they are many or the batch is small.  In complex128 the result is corrected further with the defect in FP64.
The defect takes time in proportion to the number of steps, the factors to its logarithm: stacks with many steps per layer take the FP32 route as well.

Gradient.  The adjoint field solves the conjugate transposed system with the same factors, and the Taylor terms of both fields give the integral of :mod:`spectra_rcwa.adjoint`.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import torch
from torch.autograd.function import once_differentiable

from . import adjoint, blocks
from .config import DEFAULT
from .geometry import BDD, homogeneous_v
from .matfun import tf32_products
from .adjoint import MOST_TERMS, _scale
from .kernels import half, planes
from .kernels._compile import fp64_ratio
from .kernels.half import gemm, inverse, matvec, new, width

C64, C128 = torch.complex64, torch.complex128
HALF_STEP = 4.5                                                           # largest w h k of half a step: the fields of the evanescent orders grow by cosh of it
DECAY = 2.0                                                               # the same for a decay of all orders, in a metal or beyond total reflection: what is left has the rounding of what entered
FIT = 1e-3                                                                # largest error of its polynomials of degree 4, relative to that growth
CORRECTIONS, MOST_CORRECTIONS = 2, 10
TOLERANCE = 1e-5                                                          # of the predicted next correction, relative to the waves on every plane
FASTEST = 0.03                                                            # the least that the prediction takes for the ratio of two corrections
FLOOR = 3e-4                                                              # corrections that no longer shrink are rounding if they are below this
LEVEL, SHRUNK = 1e-5, 1e-3                                                # and so is the defect, relative to the waves beside it or to the first one, which is large in a metal: the larger of both
FLOOR_INNER, SLOWEST = 1e-3, 0.1                                          # of waves that the defect in FP64 corrects further: the same, and the size from which they are given up
MOST_REFINEMENTS, TOLERANCE_64, FLOOR_64 = 6, 1e-14, 1e-11                    # the same for the corrections with the defect in FP64
TAIL = {C64: 1e-6, C128: 1e-15}                                           # largest size of the last term of the Taylor series, relative to the waves
SMALL = {C64: 2e8, C128: 1e7}                                             # solves times (2 N)^3 up to which the factors of the FP32 route mostly give a field in less time
SMALL_64 = 1e9                                                            # the same in complex128 on a GPU with many FP64 units, also for a field with its gradient
STEPS = lambda n2: max(8.0, n2 / 32)                                      # of a layer on the average for 2 N = n2: on a GH200 the planes of more steps mostly cost more than the factors save
WAVES = 15.0                                                              # and its thickness in the shortest wavelength inside the material: more of them take more corrections
SHARE, FEW = 0.5, 8e9                                                     # of a batch that goes to the FP32 route alone, beyond the solves times (2 N)^3 that take it about as long as one does
ATTEMPTS = 3                                                              # that fail in a row before a solve stays on the FP32 route
MOST_DIVISIONS = 256                                                      # that a geometry keeps
OPTIONS = ("max_step_phase", "cos_degree", "cos_theta", "block_from_steps", "block_step_phase", "adjoint_nodes", "adjoint_tol",
           "layer_inverse", "step_inverse", "top_inverse", "fused_kernels")            # of the configuration, for the FP32 route


def fits(fwd, e_all, layers, keep) -> bool:
    """Whether this route solves the stack ``layers`` of :meth:`RCWAForward._through_layers`: isotropic layers at a real frequency on a GPU with tensor cores.
    ``factors`` = "auto" leaves small problems to the FP32 route: fields without a gradient (``keep``), and in complex128 also with it where the GPU has many FP64 units;
    and everything if one of its OPTIONS is changed, which would have no effect here.  Thick layers go there in :func:`_solve`."""
    how, g = fwd.config.factors, layers[0][0]
    if how == "fp32" or not e_all.is_cuda or e_all.shape[1] != 2 or g.complex_frequency or not all(isinstance(d, float) and d > 0 for _, d in layers) or not half.available():
        return False
    if how == "auto" and any(getattr(fwd.config, k) != getattr(DEFAULT, k) for k in OPTIONS):
        return False
    size = g.kx.shape[0] * (2 * g.kx.shape[1]) ** 3
    if e_all.dtype == C128 and fp64_ratio(e_all.device.index) < 8:
        return how == "fp16" or size > SMALL_64
    return how == "fp16" or keep or size > SMALL[e_all.dtype]


def _four(m: BDD) -> torch.Tensor:
    return torch.stack((m.a, m.b, m.c, m.d), 1)


def _sinc(z):
    if abs(z) < 1e-4:
        return 1.0 - z / 6 + z * z / 120
    return math.sin(math.sqrt(z)) / math.sqrt(z) if z > 0 else math.sinh(math.sqrt(-z)) / math.sqrt(-z)


def _cosc(z):
    """(cos(z^(1/2)) - 1) / z."""
    return -0.5 * _sinc(z / 4) ** 2


def _fit(fn, low, high):
    """Coefficients of 1, z, .., z^4 for ``fn`` on [low, high] with the smallest largest error relative to max(|fn|, |fn(0)|) (Lawson's iteration), and that error."""
    t = np.cos(np.pi * (np.arange(100) + 0.5) / 100)
    y = np.array([fn(v) for v in (low + high) / 2 + (high - low) / 2 * t])
    size = np.maximum(np.abs(y), abs(fn(0.0)))
    basis, y, weight = np.polynomial.chebyshev.chebvander(t, 4) / size[:, None], y / size, np.full(100, 0.01)
    for _ in range(40):
        weighted = (basis * weight[:, None]).T
        c = np.linalg.solve(weighted @ basis, weighted @ y)
        error = np.abs(basis @ c - y)
        weight = weight * error / (weight @ error)
    return np.polynomial.Chebyshev(c, domain=[low, high]).convert(kind=np.polynomial.Polynomial).coef, error.max()


class Batch:
    """What the solves of a geometry need that does not depend on the design.  They are ordered as W rows of permittivity matrices with R solves each (R = 1 if the
    rows do not have equally many), and the orders are padded to a multiple of 4 with uncoupled ones."""

    def __init__(self, g):
        (b, n0), device = g.kx.shape, g.kx.device
        k = (g.kx.real.double() ** 2 + g.ky.real.double() ** 2).sqrt()
        lam, om, least, most = torch.stack((g.lam_index.double(), g.omega.real.double(), k.amin(1), k.amax(1))).cpu().numpy()
        self.w_max, self.k_min, self.k_max = float(om.max()), float((om * least).max()), float((om * most).max())        # w, and w k of the least and of the most evanescent order
        order, counts = np.argsort(lam, kind="stable"), np.unique(lam, return_counts=True)[1]
        r = int(counts[0])
        if (counts != r).any() or (om[order].reshape(-1, r) != om[order][::r, None]).any():
            order, r = np.arange(b), 1
        self.sorted = bool((order == np.arange(b)).all())
        self.rows = om[order][::r]                                               # w of each row
        self.omega, back, order = (torch.as_tensor(x, device=device) for x in (om[order], np.argsort(order), order))
        self.order, self.back = order, back
        self.b, self.r, self.w, self.n0, self.n = b, r, b // r, n0, (n0 + 3) // 4 * 4
        self.c = g.e_in.shape[2]
        mid = n0 // 2

        def pad(v):
            v = v[order].to(C128)
            return torch.cat((v, v[:, mid:mid + 1].expand(b, self.n - n0)), 1)

        kx, ky = pad(g.kx), pad(g.ky)
        vi, vo = (BDD(*(pad(q) for q in (m.a, m.b, m.c, m.d))) for m in (g.vi, g.vo))
        y0 = homogeneous_v(torch.as_tensor(blocks.EPS_REFERENCE, dtype=C128, device=device), kx, ky)
        z0 = y0.inverse()
        rho = [(y0 + v).inverse().matmul_bdd(y0 - v) for v in (vi, vo)]
        source = (y0 + vi).inverse().left(2.0 * vi.left(self._padded(g.e_in[order].to(C128))))
        one, zero = torch.ones_like(kx), torch.zeros_like(kx)
        eye, null, turn = BDD(one, zero, zero, one), BDD(zero, zero, zero, zero), BDD(zero, one, -one, zero)
        # (e, h) from (a, b), and the sources of a step from the jumps of (e, h) in its middle: forward, and for the adjoint field turned so that the same products apply to it
        zh, yt = turn.matmul_bdd(z0.mh()), y0.mh().matmul_bdd(turn)
        fields = [(eye, eye, y0, y0.scale(-1.0)), (zh.scale(-0.5), zh.scale(0.5), turn.scale(0.5), turn.scale(0.5))]
        waves = [(eye.scale(0.5), null, null, z0.scale(-0.5)), (null, turn, yt.scale(-1.0), null)]
        stacked = [[torch.stack([_four(q) for q in m], 1).reshape(b, 16, self.n) for m in ms] for ms in (fields, waves)]
        wide = SimpleNamespace(kx=kx.real.contiguous(), ky=ky.real.contiguous(), ends=[_four(m) for m in rho], source=self._vectors(source), fields=stacked[0], waves=stacked[1])

        def narrow(v):
            return [narrow(q) for q in v] if isinstance(v, list) else v.to(C64 if v.is_complex() else torch.float32).contiguous()

        self.tables = {C64: SimpleNamespace(**{k: narrow(v) for k, v in vars(wide).items()})}
        if g.kx.dtype == C128:
            self.tables[C128] = wide
        self.y0, self.z0 = narrow(_four(y0)), narrow(_four(z0))
        self.kx0, self.ky0 = narrow(kx.real[:, mid]), narrow(ky.real[:, mid])
        self.gx, self.gy = narrow((kx.real - kx.real[:, mid:mid + 1])[::r]), narrow((ky.real - ky.real[:, mid:mid + 1])[::r])
        self.row = (torch.arange(b, device=device) // r).int()
        self.steps, self.failures = {}, np.zeros((2, self.w, self.r), int)     # of every solve in a row, of its field and of its adjoint field

    def _padded(self, x):
        out = torch.zeros(self.b, 2 * self.n, x.shape[2], dtype=x.dtype, device=x.device)
        out[:, :self.n0], out[:, self.n:self.n + self.n0] = x[:, :self.n0], x[:, self.n0:]
        return out

    def _vectors(self, x):
        return x.reshape(self.w, self.r, 2 * self.n, -1).permute(0, 2, 1, 3).contiguous()

    def enter(self, x):
        """Columns [b, 2 N, c] of the solves, in the layout of the kernels."""
        return self._vectors(self._padded(x if self.sorted else x[self.order]))

    def leave(self, x):
        x = x.permute(0, 2, 1, 3).reshape(self.b, 2 * self.n, -1)
        x = torch.cat((x[:, :self.n0], x[:, self.n:self.n + self.n0]), 1)
        return x if self.sorted else x[self.back]

    def spare(self, dt):
        """The most solves that go to the FP32 route alone: with more of them, all take less time there."""
        few = FEW if dt == C64 else 2.0 * FEW / fp64_ratio(self.omega.device.index)              # an FP32 rate of twice the FP64 rate leaves it as it is
        return max(0.0, SHARE * (self.b - few / (2 * self.n) ** 3))

    def note(self, h, lost, before):
        """Counts the failures: ``lost``, a mask [W, R] of the solves, True for all or None, of which those in ``before`` were not tried."""
        lost, before = (x.cpu().numpy() if torch.is_tensor(x) else bool(x) for x in (lost, before))
        self.failures[h] = np.where(before, self.failures[h], (self.failures[h] + 1) * lost)

    def division(self, thickness, low, high, decay):
        key = (thickness, low, high, decay)
        if key not in self.steps:
            if len(self.steps) >= MOST_DIVISIONS:                                 # a thickness that is optimised
                self.steps.clear()
            self.steps[key] = Division(self, *key)
        return self.steps[key]


class Division:
    """The steps of a layer of one thickness and what goes with them.  The eigenvalues of w^2 A lie between ``low`` (the most evanescent order) and ``high`` (along z in the
    material of highest permittivity), with losses within these distances from 0, and a patterned metal can have some far outside: then more corrections, a longer Taylor series and
    more nodes make up for it.  ``decay``: of the fields in the most absorbing material, per length."""

    def __init__(self, batch, thickness, low, high, decay):
        self.halvings = max(1, math.ceil(math.log2(max(1.0, math.sqrt(-low) * thickness / HALF_STEP, decay * thickness / DECAY))))       # 2^halvings halves of a step
        while True:
            self.h = h = thickness / 2 ** self.halvings
            (self.sinc, e1), (self.cosc, e2) = (_fit(f, min(low * h * h, -1.0), max(high * h * h, 1.0)) for f in (_sinc, _cosc))
            if max(e1, e2) <= FIT:
                break
            self.halvings += 1
        self.count = 2 ** (self.halvings - 1)
        self.pieces = 2 if self.halvings > 1 else 1                             # in which the layer enters the elimination
        self.wh, self.rows = (batch.omega * h).float(), batch.rows * h
        self.x = math.sqrt(max(-low, high)) * h
        self._series = {}

    def series(self, dt, longer=0):
        """For fields of dtype ``dt``: the number of Taylor terms from a plane to the middle of a step, and their factors w h / j.  ``longer``: the terms to add to the ones in use."""
        if dt not in self._series or longer:
            if longer:
                order = min(self._series[dt].order + longer, MOST_TERMS)
            else:
                order, term, tol = 0, 1.0, 1e-8 if dt == C64 else 1e-17
                while term > tol * math.cosh(self.x):
                    order += 1
                    term *= self.x / order
            f = self.rows / np.arange(1, order + 1)[:, None]
            self._series[dt] = SimpleNamespace(order=order, factors=torch.as_tensor(np.stack((f, -f)), dtype=torch.float32 if dt == C64 else torch.float64, device=self.wh.device))
        return self._series[dt]

    def rule(self, dt, x):
        """The Gauss-Legendre rule for the integral of the gradient on each side of a plane, for Taylor series of scale ``x``: (nodes, powers of the nodes, weights of both fields)."""
        nodes = min(planes.MAX_NODES, math.ceil((6 if dt == C64 else 16) * max(1.0, x / adjoint.ADJOINT_STEP) / 2.0))
        if (dt, nodes) not in self._series:
            t, weight = adjoint._gauss(2 * nodes)
            device, real = self.wh.device, torch.float32 if dt == C64 else torch.float64
            self._series[dt, nodes] = (nodes, torch.as_tensor(np.asarray(t) ** np.arange(MOST_TERMS + 1)[:, None], dtype=real, device=device),
                                       [torch.ones(len(self.rows), nodes, dtype=dt, device=device), torch.as_tensor(-2j * self.rows[:, None] * np.asarray(weight), dtype=dt, device=device)])
        return self._series[dt, nodes]


class Layer:
    """A patterned layer: its permittivity matrices for the defect, and the FP16 factors of its steps and of its pieces."""

    def __init__(self, batch, division, e, einv, adjoint):
        self.batch, self.division = batch, division
        n0, n = batch.n0, batch.n
        full = torch.zeros(3, batch.w, n, n, dtype=e.dtype, device=e.device)
        full.diagonal(dim1=2, dim2=3)[..., n0:].fill_(1.0)
        full[0, :, :n0, :n0], full[1, :, :n0, :n0], full[2, :, :n0, :n0] = einv, e[:, 0], e[:, 1]
        self.matrices = {e.dtype: [full.reshape(-1, n, n), full.mH.reshape(-1, n, n).contiguous()]}
        if e.dtype != C64:
            self.matrices[C64] = [m.to(C64) for m in self.matrices[e.dtype]]
        self._factor(self.matrices[C64][0].reshape(3, batch.w, n, n), adjoint)

    def _factor(self, full, adjoint):
        p, s = self.batch, self.division
        b, N, n = p.b, p.n, 2 * p.n
        kx, ky, row = p.tables[C64].kx, p.tables[C64].ky, p.row
        ei, xx, yy = full
        products = torch.bmm(ei, torch.cat((xx, p.gx[:, :, None] * xx, yy, p.gy[:, :, None] * yy), 2)).chunk(4, 2)
        z = new(b, n, n)
        half.flat("layer_matrix", p.w * N * N, [torch.stack((xx, yy, *products), 1), p.kx0, p.ky0, p.gx, p.gy, s.wh * s.wh, z, p.w, N, p.r])
        ei, xx, yy = (torch.view_as_real(q.contiguous()).half() for q in full)
        z2 = gemm(z, z)

        def polynomial(c):
            return gemm(z2, half.combine(c[2], c[3], z, c[4], z2), plus=z, beta=c[1], gamma=c[0])

        sinc, cosc = polynomial(s.sinc), polynomial(s.cosc)
        del z, z2

        def e_left(x):
            out = new(b, n, n)
            gemm(xx, x[:, :N], out[:, :N], ia=row)
            gemm(yy, x[:, N:], out[:, N:], ia=row)
            return out

        u, v = new(b, n, N), new(b, n, N)
        half.flat("project", b * n * N, [sinc, cosc, kx, ky, u, v, N, b])
        zs, zg = gemm(u, ei, ib=row), gemm(v, ei, ib=row)
        l, m, k = new(b, n, n), new(b, n, n), new(b, n, n)
        half.flat("lift", b * n * N, [cosc, zg, kx, ky, p.y0, l, m, N, b])
        gemm(l[:, :, N:], xx, k[:, :, :N], ib=row)
        gemm(l[:, :, :N], yy, k[:, :, N:], ib=row)
        del u, v, zg, l
        odd, even, both = new(b, n, n), new(b, n, n), new(4 * b if adjoint else 2 * b, n, n)
        c_p, d_q, c_q, d_p = both.split(b) if adjoint else (*both.split(b), None, None)
        half.flat("half_step", b * N * N, [cosc, k, sinc, zs, e_left(sinc), m, e_left(m), p.y0, p.z0, kx, ky, s.wh, c_q, d_p, c_p, d_q, odd, even, N, b])
        del cosc, sinc, zs, m, k, c_p, d_q, c_q, d_p
        x = inverse(both).split(b)
        self.middle = x[:2], x[2:]                                              # of the forward and of the adjoint system
        del both
        y = gemm(self.middle[0][1], odd)
        t = gemm(self.middle[0][0], even, plus=y, gamma=1.0)                    # R + T = I + 2 (C' - q)^-1 q,  R - T = -I - 2 (C - p)^-1 p
        r = half.combine(1.0, 2.0, y, -1.0, t)
        del y, odd, even
        self.doublings = []
        for _ in range(s.halvings - 2):
            x = inverse(gemm(r, r, alpha=-1.0, gamma=1.0))
            f = gemm(x, t)
            self.doublings.append((t, r, x, f))
            t, r = gemm(t, f), gemm(t, gemm(r, f), plus=r)
        self.t, self.r = t, r

    # the columns of a layer: planes times polarisations
    def _columns(self, planes_, offset=0):
        c = self.batch.c
        return [offset + i * c + q for i in planes_ for q in range(c)]

    @staticmethod
    def _reflected(r, y, h, **out):
        """y +- op(r) y with the two halves of the columns swapped: the waves between two halves from those that enter there."""
        m = y.shape[3] // 2
        return matvec(r, y, y, -1 if h else 1, h, cx=[*range(m, 2 * m), *range(m)], **out)

    def gather(self, h, o):
        """What the sources ``o`` in the middle of the steps send out of the pieces: the waves inside to come back to in :meth:`spread`, and the columns
        (down, up) of each piece.  ``h``: of the adjoint system."""
        c, m = self.batch.c, self.division.count * self.batch.c
        g = torch.empty_like(o, memory_format=torch.contiguous_format)
        first, second = range(m), range(m, 2 * m)
        for matrix, columns in zip(self.middle[h], (first, second)):
            matvec(matrix, o, adjoint=h, cx=columns, out=g, cy=columns)
        plus, minus = g[..., m:] + g[..., :m], g[..., m:] - g[..., :m]
        u = torch.cat((minus, plus) if h else (plus, minus), 3)
        inside = []
        for t, r, x, _ in self.doublings:
            s = u.shape[3] // (2 * c)
            upper, lower = range(0, s, 2), range(1, s, 2)
            g = matvec(x, u, adjoint=h, cx=self._columns(upper) + self._columns(lower, s * c))
            inside.append(g)
            u = matvec(t, self._reflected(r, g, h), u, adjoint=h, cz=self._columns(lower) + self._columns(upper, s * c))
        return inside, u

    def spread(self, h, v, inside=None):
        """Fills the planes inside the pieces from the waves on their faces."""
        count, below = self.division.count, (self.division.count + 1) * self.batch.c
        for i in reversed(range(len(self.doublings))):
            t, r, x, f = self.doublings[i]
            size = 2 ** (i + 1)
            tops = range(0, count, size)
            faces = self._columns(tops) + self._columns([q + size for q in tops], below)
            g = None if inside is None else inside[i]
            y = matvec(x, matvec(t, v, adjoint=True, cx=faces), g, adjoint=True) if h else matvec(f, v, g, cx=faces)
            middle = [q + size // 2 for q in tops]
            self._reflected(r, y, h, out=v, cy=self._columns(middle) + self._columns(middle, below))

    def taylor(self, v, h, keep=False, jumps=None, last=False):
        """The Taylor terms of the fields on all planes (``keep``), [J + 1, 3, W, N, R (K + 1) c], or their jumps in the middle of the steps, written to ``jumps``,
        and the last term (``last``)."""
        p, s = self.batch, self.division
        dt, tab, series = v.dtype, p.tables[v.dtype], s.series(v.dtype)
        c, k = p.c, s.count
        cols = (k + 1) * c
        size, total = (p.w, p.n, p.r * cols), p.w * p.n * p.r * cols
        terms = torch.empty(series.order + 1 if keep else 1, 3, *size, dtype=dt, device=v.device)
        hh, product = torch.empty(2, *size, dtype=dt, device=v.device), torch.empty(3 * p.w, *size[1:], dtype=dt, device=v.device)
        sums = None if jumps is None else torch.empty(2, 4, *size, dtype=dt, device=v.device)
        planes.run("fields", dt, total, [v, tab.fields[h], tab.kx, tab.ky, terms[0], hh, sums, p.w, p.n, p.r, cols, width(v)])
        matrices = self.matrices[dt][h]
        for j, factor in enumerate(series.factors[int(h)]):
            now, then = terms[j if keep else 0], terms[j + 1 if keep else 0]
            torch.bmm(matrices, now.reshape(-1, *size[1:]), out=product)
            planes.run("term", dt, total, [product, tab.kx, tab.ky, factor, now, then, hh, None if sums is None else sums[(j + 1) % 2],
                                           p.w, p.n, p.r, cols, int(j == series.order - 1 and not (keep or last))])
        if jumps is not None:
            planes.run("jumps", dt, p.w * p.n * p.r * k * c, [sums, tab.waves[h], jumps, p.w, p.n, p.r, k, c, width(jumps)])
        return terms

    def integral(self, forward, adjoint):
        """Gradients [3, W, N, N] with respect to E^-1, E_xx, E_yy from the Taylor terms of both fields."""
        p, s = self.batch, self.division
        dt, order, values = forward.dtype, s.series(forward.dtype).order, []
        x = _scale(order, *((t[0].transpose(0, 1).flatten(2), t[-1].transpose(0, 1).flatten(2)) for t in (forward, adjoint)))
        nodes, powers, both = s.rule(dt, max(s.x, x))
        for terms, weights in zip((forward, adjoint), both):
            q = torch.empty(3 * p.w, p.n, p.r * s.count * p.c * 2 * nodes, dtype=dt, device=terms.device)
            planes.run("nodes", dt, 3 * p.w * p.n * p.r * (s.count + 1) * p.c, [terms, powers[:order + 1], weights, q, p.w, p.n, p.r, s.count, p.c, order, nodes])
            values.append(q)
        return torch.bmm(values[1], values[0].mH).reshape(3, p.w, p.n, p.n)[:, :, :p.n0, :p.n0]


class System:
    """The factored system of a stack, and its solves."""

    def __init__(self, batch, layers):
        self.batch, self.layers = batch, layers
        c, start, first = batch.c, 0, 0
        self.views, self.sources = [], []                                         # the columns of each layer in the waves and in the sources
        planes_, beside = [], []                                                  # of a plane, and of the two planes beside a source
        for layer in layers:
            k = layer.division.count
            self.views.append(slice(start, start + 2 * (k + 1) * c))
            self.sources.append(slice(first, first + 2 * k * c))
            both = start + np.arange(2 * (k + 1) * c).reshape(2, -1)
            planes_.append(both)
            beside.append(np.tile(np.concatenate((both[:, :-c], both[:, c:])), 2))
            start, first = start + 2 * (k + 1) * c, first + 2 * k * c
        self.source_columns = first
        self.pairs, self.beside = (torch.as_tensor(np.concatenate(x, 1), device=batch.omega.device) for x in (planes_, beside))
        self.outer = [(0, (layers[0].division.count + 1) * c), (start - (k + 2) * c, start - c)]             # the columns of a and b on the two ends of the stack
        pieces = [(layer.t, layer.r) for layer in layers for _ in range(layer.division.pieces)]
        self.top = len(pieces) // 2                                              # the pieces above the middle
        ends = batch.tables[C64].ends
        self.sides = self._eliminate((pieces[:self.top], ends[0]), (pieces[self.top:][::-1], ends[1]))
        self.across = inverse(self._one_minus(self.sides[0][1], self.sides[1][1]))

    def _flat(self, x, d, left, alpha, gamma, out=None):
        out = torch.empty_like(x) if out is None else out
        half.flat("diagonal", self.batch.b * self.batch.n * 2 * self.batch.n, [x, d, out, self.batch.n, self.batch.b, int(left), alpha, gamma])
        return out

    def _one_minus(self, x, y, out=None):
        """I - x y; an end of the stack is diagonal in the orders."""
        if x.is_complex():
            return self._flat(y, x, True, -1, 1, out)
        return self._flat(x, y, False, -1, 1, out) if y.is_complex() else gemm(x, y, out, alpha=-1.0, gamma=1.0)

    def _eliminate(self, *sides):
        """For each side (pieces from an end to the middle, reflection rho of the end): [(T, R, X = (I - R rho)^-1, X T, rho)] of its pieces, and the reflection of all
        of them seen from the middle."""
        b, n = self.batch.b, 2 * self.batch.n
        out, rho = [[] for _ in sides], [end for _, end in sides]
        for i in range(max(len(pieces) for pieces, _ in sides)):
            here = [k for k, (pieces, _) in enumerate(sides) if i < len(pieces)]
            both = new(len(here) * b, n, n)
            for k, part in zip(here, both.split(b)):
                self._one_minus(sides[k][0][i][1], rho[k], part)
            for k, x in zip(here, inverse(both).split(b)):
                (t, r), end = sides[k][0][i], rho[k]
                tx = gemm(x, t)
                out[k].append((t, r, x, tx, end))
                rho[k] = gemm(t, self._flat(tx, end, True, 1, 0) if end.is_complex() else gemm(end, tx), plus=r)
        return list(zip(out, rho))

    @staticmethod
    def _add(h, m, x, z=None, sign=1):
        """z + sign op(m) x, None standing for 0."""
        if x is None:
            return z
        return planes.diagonal(m, x, z, sign, h) if m.is_complex() else matvec(m, x, z, sign, h)

    def _approximate(self, h, sources=None, top=None, bottom=None):
        """The waves [W, 2 N, R, columns] that the FP16 factors give for sources in the middle of the steps and for waves that enter at the ends."""
        c, add = self.batch.c, lambda *a: self._add(h, *a)
        inside, leaving = [], []                                                 # (down, up) from every piece
        for layer, part in zip(self.layers, self.sources):
            q = layer.division.pieces
            if sources is None:
                inside.append(None)
                leaving += [(None, None)] * q
            else:
                kept, u = layer.gather(h, sources[..., part])
                inside.append(kept)
                leaving += [(u[..., i * c:(i + 1) * c], u[..., (q + i) * c:(q + i + 1) * c]) for i in range(q)]
        # from the ends to the middle: g, the wave that arrives there without one going out.  (I - rho R)^-1 = I + rho X R, so the adjoint takes the unknowns in the other order
        outward = [[(up, down) for down, up in leaving[:self.top]], leaving[self.top:][::-1]]
        arrived, kept = [], []
        for (side, _), g, waves in zip(self.sides, (top, bottom), outward):
            saved = []
            for (t, r, x, tx, rho), (out, into) in zip(side, waves):
                if h:
                    saved.append((g, out))
                    g = add(tx, add(rho, out, g, -1), into)
                else:
                    w = add(x, add(r, g, out))
                    saved.append((g, w))
                    g = add(t, add(rho, w, g), into)
            arrived.append(g)
            kept.append(saved)
        (upper, above), (lower, below) = self.sides
        g_t, g_b = arrived
        if h:
            b = add(self.across, add(below, g_t, g_b, -1))
            a = add(above, b, g_t, -1)
        else:
            a = add(self.across, add(above, g_b, g_t))
            b = add(below, a, g_b)
            if not upper:
                a = add(above, b, g_t)
        # and back: the waves (outwards, inwards) on the outer face of every piece
        faces = {self.top: (a, b)}
        for side, saved, o, step in ((upper, kept[0], b, -1), (lower, kept[1], a, 1)):
            at = self.top
            for (t, r, x, tx, rho), (g, w) in zip(side[::-1], saved[::-1]):
                if h:
                    y = add(t, o, w)
                    i = add(x, add(rho, y, g, -1))
                    o = add(r, i, y, -1)
                    if rho.is_complex():                                         # the condition at an end holds in FP32
                        i = add(rho, o, g, -1)
                else:
                    o = add(tx, o, w)
                    i = add(rho, o, g)
                at += step
                faces[at] = (i, o) if step < 0 else (o, i)
        columns, at = [], 0
        for layer in self.layers:
            q = layer.division.pieces
            inner = [torch.empty(*a.shape[:3], (layer.division.count // q - 1) * c, dtype=C64, device=a.device)]          # filled by spread
            for direction in (0, 1):
                columns += [faces[at][direction]] + [x for i in range(q) for x in inner + [faces[at + i + 1][direction]]]
            at += q
        v = torch.cat(columns, 3)
        for layer, view, kept_ in zip(self.layers, self.views, inside):
            layer.spread(h, v[..., view], kept_)
        return v

    def _defect(self, h, v, check=True):
        """The jumps in the middle of the steps, as sources; their size for each solve and polarisation, relative to the waves beside them; and for each solve the largest last term of the
        Taylor series that give them, relative to the waves on its plane (``check``)."""
        out = torch.empty(*v.shape[:3], self.source_columns, dtype=v.dtype, device=v.device)
        last = []
        for layer, view, part in zip(self.layers, self.views, self.sources):
            terms = layer.taylor(v[..., view], h, jumps=out[..., part], last=check)
            if check:
                last.append(terms[0, 1:].abs().amax((0, 2)).reshape(v.shape[0], v.shape[2], -1))
        waves = v.abs().amax(1)
        rest = out.abs().amax(1) / waves[..., self.beside].amax(2).clamp_min(1e-30)
        return (out, rest.reshape(*rest.shape[:2], -1, self.batch.c).amax(2),
                (torch.cat(last, 2) / waves[..., self.pairs].amax(2).clamp_min(1e-30)).amax(2) if check else None)

    def _longer(self, dt) -> bool:
        """Lengthens the Taylor series, if they are not at their longest."""
        divisions = {id(layer.division): layer.division for layer in self.layers}.values()
        if max(division.series(dt).order for division in divisions) >= MOST_TERMS:
            return False
        for division in divisions:
            division.series(dt, longer=8)
        return True

    def _size(self, d, v):
        """The largest correction ``d`` of the waves on a plane, relative to the waves ``v`` there, for each solve and polarisation."""
        sizes = []
        for view in self.views:
            part, whole = (torch.linalg.vector_norm(x[..., view].reshape(*x.shape[:3], 2, -1, self.batch.c), dim=(1, 3)) for x in (d, v))
            sizes.append((part / whole.clamp_min(1e-30)).amax(2))
        return torch.stack(sizes).amax(0)

    def _kept(self, x):
        """``x`` [W, 2 N, R, columns] without the solves that are given up."""
        return x if x is None or self.lost is None else x.masked_fill(self.lost[:, None, :, None], 0.0)

    def _give_up(self, solves) -> bool:
        """Leaves the solves of a mask [W, R] to the FP32 route.  False: too many."""
        self.lost = solves if self.lost is None else self.lost | solves
        return int(self.lost.sum()) <= self.spare

    def _solve32(self, h, sources=None, top=None, bottom=None, inner=False):
        """The waves in FP32, 0 for the solves that are given up, or None if these are too many.  A solve is done if the corrections and the defect shrink together, down to rounding:
        factors that miss a direction in which the system is nearly singular leave corrections that are small and a defect and an error that stay.  ``inner``: the defect in FP64 comes next."""
        v = self._approximate(h, sources, top, bottom)
        iterates, corrections, before, left = [v], [v], None, None
        for i in range(MOST_CORRECTIONS):
            enough = i + 1 >= CORRECTIONS
            o, rest, last = self._defect(h, v, enough)
            if sources is not None:
                o += sources
            s = o.abs().amax((1, 3), keepdim=True).clamp_min(1e-30)
            d = self._approximate(h, o.div_(s)).mul_(s)
            iterates.append(v + d)
            corrections.append(d)
            start, v = v, planes.combined(iterates[-planes.HISTORY:], corrections[-planes.HISTORY:], self.batch.c)
            size = self._size(v - start, v)                                  # near a resonance much more than d
            if i == 0:
                level = (SHRUNK * rest).clamp_min(LEVEL)
            if enough:
                rate, slow = (size / before.clamp_min(1e-30)).clamp_min(FASTEST), rest > level
                if inner:
                    done = (size * rate < TOLERANCE) | (rate > 0.5) & (size < FLOOR_INNER)
                    hopeless = ~((rate <= 0.5) | (size <= SLOWEST))              # also what is not finite
                else:
                    rate = torch.where(slow, torch.maximum(rate, rest / left), rate)
                    done = (size * rate < TOLERANCE) & (rest * rate < level) | (rate > 0.5) & (size < FLOOR) & ~slow
                    hopeless = ~((rate <= 0.5) | done)
                done, hopeless = done.all(2), hopeless.any(2)
                tail = last.masked_fill(~done, 0.0).amax()
                if self.lost is not None:
                    done, hopeless = done | self.lost, hopeless & ~self.lost
                unfinished, failed, tail = torch.stack(((~done).sum().float(), hopeless.sum().float(), tail)).tolist()
                if unfinished and i >= CORRECTIONS:
                    if i + 1 == MOST_CORRECTIONS:
                        hopeless, failed = ~done, unfinished
                    if failed and not self._give_up(hopeless):
                        return None
                    unfinished -= failed
                if not unfinished:
                    if tail > TAIL[C64]:
                        return self._solve32(h, self._kept(sources), self._kept(top), self._kept(bottom), inner) if self._longer(C64) else None
                    return self._kept(v)
            before, left = size, rest

    def solve(self, h, lost=None, top=None, bottom=None):
        """The waves in the precision of ``top`` or ``bottom``, or None if too many solves are given up.  Those are in ``self.lost`` then, a mask [W, R] or None, with the ones
        in ``lost`` that are not tried, and their waves are 0."""
        dt = (bottom if top is None else top).dtype
        self.lost, self.spare = lost, self.batch.spare(dt)
        top, bottom = self._kept(top), self._kept(bottom)
        if dt == C64:
            return self._solve32(h, None, top, bottom)
        v = self._solve32(h, None, *(None if x is None else x.to(C64) for x in (top, bottom)), inner=True)
        before = 1.0
        for i in range(MOST_REFINEMENTS):
            if v is None:
                return None
            v = self._ends(h, self._kept(v.to(dt)), self._kept(top), self._kept(bottom))
            o, _, last = self._defect(h, v)
            if float(last.amax()) > TAIL[dt]:
                if not self._longer(dt):
                    return None
                continue
            s = o.abs().amax((1, 3), keepdim=True).clamp_min(1e-300)
            d = self._solve32(h, (o / s).to(C64), inner=True)
            if d is None:
                return None
            d = d * s
            v += d
            size = self._size(d, v).amax(2)
            done = (size * size / before < TOLERANCE_64) | (size > 0.5 * before) & (size < FLOOR_64)
            if self.lost is not None:
                done |= self.lost
            if done.all() or i + 1 == MOST_REFINEMENTS and self._give_up(~done):
                return self._ends(h, self._kept(v), self._kept(top), self._kept(bottom))
            before = size
        return None

    def _ends(self, h, v, top, bottom):
        """The conditions at the two ends, in the precision of ``v``."""
        c, sign = self.batch.c, -1 if h else 1
        rho_i, rho_o = self.batch.tables[v.dtype].ends
        a, b = self.outer[0]
        v[..., a:a + c] = planes.diagonal(rho_i, v[..., b:b + c], top, sign, h)
        a, b = self.outer[1]
        v[..., b:b + c] = planes.diagonal(rho_o, v[..., a:a + c], bottom, sign, h)
        return v

    def field(self, v, at):
        """The electric field on the upper (0) or lower (1) end of the stack."""
        a, b = self.outer[at]
        return self.batch.leave(v[..., a:a + self.batch.c] + v[..., b:b + self.batch.c])


def _batch(g) -> Batch:
    if g.mixed is None:
        g.mixed = Batch(g)
    return g.mixed


def _solve(how, e_all, einv_all, layers, keep, eps_range):
    """(system, rows of the permittivity matrices of each layer, waves, mask of the solves that are given up), or None if these are too many or, with ``how`` = "auto", the layers too thick."""
    g = layers[0][0]
    batch = _batch(g)
    low, high, loss = eps_range
    lost = (batch.failures >= ATTEMPTS).any(0)
    if lost.sum() > batch.spare(e_all.dtype) or not math.isfinite(low + high + loss):
        return None
    along = batch.w_max ** 2 * low - batch.k_min ** 2                          # the largest Im((w^2 eps - (w k)^2)^(1/2)) of the least evanescent order
    decay = math.sqrt((math.hypot(along, batch.w_max ** 2 * loss) - along) / 2)
    low, high = (math.hypot(k2 + batch.w_max ** 2 * max(0.0, e), batch.w_max ** 2 * loss) for k2, e in ((batch.k_max ** 2, -low), (0.0, high)))
    divisions = [batch.division(d, -low, high, decay) for _, d in layers]
    if how == "auto" and (sum(s.count for s in divisions) > len(layers) * STEPS(2 * batch.n) or math.sqrt(high) * sum(d for _, d in layers) > 2 * math.pi * WAVES * len(layers)):
        return None
    rows = [q.lam_index[batch.order][::batch.r] for q, _ in layers]
    system = System(batch, [Layer(batch, s, e_all[i], einv_all[i], keep) for i, s in zip(rows, divisions)])
    lost = torch.as_tensor(lost, device=e_all.device) if lost.any() else None
    v = system.solve(False, lost, top=batch.tables[e_all.dtype].source)
    batch.note(0, v is None or system.lost, lost)
    return None if v is None else (system, rows, v, system.lost)


def _gradient(system, rows, v, lost, g_out, g_top, e_all, einv_all):
    """Gradients with respect to [E_xx, E_yy] and E^-1 of each row, as :func:`spectra_rcwa.adjoint.adjoint_gradient`, without the solves that are given up: ``lost`` and those of the
    adjoint field, in ``system.lost``.  None if these are too many."""
    batch = system.batch
    rho_i, rho_o = batch.tables[v.dtype].ends
    top = bottom = None
    if g_out is not None:
        bottom = batch.enter(g_out)
        bottom = planes.diagonal(rho_o, bottom, bottom, 1, True)
    if g_top is not None:
        top = batch.enter(g_top)
        top = planes.diagonal(rho_i, top, top, 1, True).neg_()
    s = sum(x.abs().amax((1, 3), keepdim=True) for x in (top, bottom) if x is not None).clamp_min(1e-30)
    u = system.solve(True, lost, *(None if x is None else x / s for x in (top, bottom)))
    batch.note(1, u is None or system.lost, lost)
    if u is None:
        return None
    u *= s
    g_e, g_einv = torch.zeros_like(e_all), torch.zeros_like(einv_all)
    for layer, i, view in zip(system.layers, rows, system.views):
        z, xx, yy = layer.integral(layer.taylor(v[..., view], False, keep=True), layer.taylor(u[..., view], True, keep=True))
        g_e.index_add_(0, i, torch.stack((xx, yy), 1))
        g_einv.index_add_(0, i, z)
    return g_e, g_einv


def _rest(batch, lost):
    """The numbers of the solves in the mask ``lost`` [W, R]."""
    return batch.order[lost.reshape(-1)]


class StackSolve(torch.autograd.Function):
    """:class:`spectra_rcwa.adjoint.StackSolve` through FP16 factors, and through the FP32 route for the solves whose corrections do not converge."""

    @staticmethod
    def forward(ctx, e_all, einv_all, fwd, layers, keep, eps_range):
        ctx.set_materialize_grads(False)
        solved, state = _solve(fwd.config.factors, e_all, einv_all, layers, keep, eps_range), None
        if solved is None:
            out, top, state = adjoint.solve_stack(fwd, e_all, einv_all, layers, keep)
        else:
            system, _, v, lost = solved
            out, top = system.field(v, 1), system.field(v, 0)
            if lost is not None:
                rest = _rest(system.batch, lost)
                out[rest], top[rest], state = adjoint.solve_stack(fwd, e_all, einv_all, [(g.select(rest), d) for g, d in layers], keep)
        if keep:
            ctx.solved, ctx.state, ctx.problem = solved, state, (fwd, layers)
            ctx.save_for_backward(e_all, einv_all)
        return out, top

    @staticmethod
    @once_differentiable
    @tf32_products(False)
    def backward(ctx, g_out, g_top):
        e_all, einv_all = ctx.saved_tensors
        fwd, layers = ctx.problem
        solved, state = ctx.solved, ctx.state
        grads = None if solved is None else _gradient(*solved, g_out, g_top, e_all, einv_all)
        if solved is not None:
            lost, before = solved[0].lost, solved[3]
            if grads is not None and lost is None:
                return (*grads, None, None, None, None)
            if grads is not None:
                rest = _rest(solved[0].batch, lost)
                layers, g_out, g_top = [(g.select(rest), d) for g, d in layers], *(None if x is None else x[rest] for x in (g_out, g_top))
            if grads is None or before is None or not torch.equal(before, lost):
                state = adjoint.solve_stack(fwd, e_all, einv_all, layers, True)[2]
        rest = adjoint.adjoint_gradient(state, g_out, g_top, e_all, einv_all, fwd.config)
        return (*(rest if grads is None else [a + b for a, b in zip(grads, rest)]), None, None, None, None)
