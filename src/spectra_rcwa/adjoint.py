"""The route through a stack with factors in the precision of the solve, and its gradient from one adjoint field instead of a graph.  The default where
:mod:`spectra_rcwa.mixed` does not apply.

Forward, from the output medium upwards: the admittance recursion or, for a thick layer, the S-matrix by doubling
(:mod:`spectra_rcwa.blocks`).  The objective needs the field for two incident polarisations only, so everything the backward pass does
is a product with a few columns.  For a variation of P and Q of a layer, with e' = i w P h and h' = i w Q e,

    dJ = Re int i w (a^H dP h + b^H dQ e) dz,      a' = i w Q^H b,   b' = i w P^H a

where (a, b) is the adjoint field, with a = V_i^H b at the top of the stack and a + V_o^H b = dJ/d(field below) at its bottom.  The factors
saved by the forward pass give (e, h) and (a, b) on the planes between the steps of each layer, stable in both directions, in a few products
with two columns.  Between the planes the integrand is smooth: a short Taylor series in P and Q from each plane (order set by the size of the
step and by its last terms) gives the fields on Gauss-Legendre nodes, and the integral is a low-rank sum.  With P = J + K_L E^-1 K_R and
Q = -K_L K_R + [[0, -E_yy], [E_xx, 0]] a product with P costs a quarter of a dense product and one with Q half of it.

There is no eigenvector, no square root and no division by an eigenvalue here either: an order at cutoff is not special.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.autograd.function import once_differentiable

from . import blocks, matfun
from .geometry import BDD
from .kernels import single, structured as S
from .kernels.bdd_mul import bdd_left, bdd_right
from .kernels.lincomb import lincomb
from .kernels.pivlu import lu_factor, lu_solve, lu_solve_h
from .kernels.product import baddbmm, matmul


class LayerOps:
    """P and Q of a layer for a batch of solves: e = [E_xx, E_yy] [b, 2, N, N], [E_xx, E_yy, E_xy = E_yx] or [E_xx, E_yy, E_xy, E_yx] (in-plane
    anisotropy), einv [b, N, N] (E_zz^-1), kx, ky [b, N].  Without a graph by structure; under autograd dense, because the graph of the
    products by structure would hold far more."""

    def __init__(self, e, einv, kx, ky):
        self.e, self.einv = e, einv
        self.exx, self.eyy = e[:, 0], e[:, 1]
        self.exy = e[:, 2] if e.shape[1] >= 3 else None
        self.eyx = e[:, 3] if e.shape[1] >= 4 else self.exy
        self.kx, self.ky = kx, ky                                      # real, or complex at a complex frequency (SolveGeometry.k_transverse)
        self.n = kx.shape[-1]
        self.fused = e.is_cuda and e.dtype == torch.complex64 and not torch.is_grad_enabled() and not kx.is_complex()
        self.p, self.q = None, None
        if torch.is_grad_enabled():
            kxc, kyc = self.kx[:, :, None], self.ky[:, :, None]
            kxr, kyr = self.kx[:, None, :], self.ky[:, None, :]
            eye = torch.eye(self.n, dtype=e.dtype, device=e.device).expand_as(einv)
            self.p = torch.cat((torch.cat((kxc * einv * kyr, eye - kxc * einv * kxr), -1), torch.cat((kyc * einv * kyr - eye, -kyc * einv * kxr), -1)), -2)
            exy = self.exy if self.exy is not None else torch.zeros_like(self.exx)
            eyx = self.eyx if self.eyx is not None else exy
            self.q = torch.cat((torch.cat((torch.diag_embed((-kx * ky).to(e.dtype)) - eyx, torch.diag_embed((kx ** 2).to(e.dtype)) - self.eyy), -1),
                                torch.cat((self.exx - torch.diag_embed((ky ** 2).to(e.dtype)), torch.diag_embed((ky * kx).to(e.dtype)) + exy), -1)), -2)

    def e_left(self, x1, x2):
        """(E_yy x2 + E_yx x1, E_xx x1 + E_xy x2)."""
        u1, u2 = self.eyy @ x2, self.exx @ x1
        if self.exy is not None:
            u1, u2 = torch.baddbmm(u1, self.eyx, x1), torch.baddbmm(u2, self.exy, x2)
        return u1, u2

    def eh_left(self, x1, x2):
        """(E_xx^H x2 - E_yx^H x1, E_yy^H x1 - E_xy^H x2)."""
        u1, u2 = self.exx_h @ x2, self.eyy_h @ x1
        if self.exy is not None:
            u1, u2 = torch.baddbmm(u1, self.eyx_h, x1, alpha=-1.0), torch.baddbmm(u2, self.exy_h, x2, alpha=-1.0)
        return u1, u2

    def q_left(self, x):
        """Q @ x."""
        if self.q is not None:
            return self.q @ x
        n = self.n
        x1, x2 = x[:, :n], x[:, n:]
        if self.fused:
            w = S.proj_rows(x, self.ky, -self.kx)
            one = torch.ones(x.shape[0], dtype=x.dtype, device=x.device)
            return S.lift_rows(w, *self.e_left(x1, x2), -self.kx, -self.ky, one, -1, 1, n * x.shape[2])
        kx, ky = self.kx[:, :, None], self.ky[:, :, None]
        w = ky * x1 - kx * x2
        u1, u2 = self.e_left(x1, x2)
        return torch.cat((-kx * w - u1, -ky * w + u2), 1)

    def p_right(self, x):
        """x @ P."""
        if self.p is not None:
            return x @ self.p
        if self.fused:
            z = S.proj_cols(x, self.kx, self.ky) @ self.einv
            return S.lift_cols(z, x, self.ky, -self.kx, -1, 1)
        n = self.n
        x1, x2 = x[:, :, :n], x[:, :, n:]
        kx, ky = self.kx[:, None, :], self.ky[:, None, :]
        z = (x1 * kx + x2 * ky) @ self.einv
        return torch.cat((z * ky - x2, x1 - z * kx), 2)

    def pq(self):
        """A = P Q = [[E_xx, E_xy], [E_yx, E_yy]] - [[ky^2, -kx ky], [-kx ky, kx^2]] - K_L E^-1 [kx E_xx + ky E_yx, kx E_xy + ky E_yy], since K_R K_L = 0."""
        if self.p is not None:
            return self.p @ self.q
        n, kx, ky = self.n, self.kx, self.ky
        kxc, kyc = kx[:, :, None], ky[:, :, None]
        m1, m2 = kxc * self.exx, kyc * self.eyy
        if self.exy is not None:
            m1, m2 = m1 + kyc * self.eyx, m2 + kxc * self.exy
        m = torch.cat((matmul(self.einv, m1), matmul(self.einv, m2)), 2)               # [b, N, 2N]
        a = torch.cat((-kxc * m, -kyc * m), 1)
        a[:, :n, :n] += self.exx
        a[:, n:, n:] += self.eyy
        if self.exy is not None:
            a[:, :n, n:] += self.exy
            a[:, n:, :n] += self.eyx
        d = a.diagonal(dim1=1, dim2=2)
        d[:, :n] -= ky * ky
        d[:, n:] -= kx * kx
        a[:, :n, n:].diagonal(dim1=1, dim2=2).add_(kx * ky)
        a[:, n:, :n].diagonal(dim1=1, dim2=2).add_(kx * ky)
        return a


def _mul(y, x):
    return y.left(x) if isinstance(y, BDD) else y @ x


def _mulh(y, x):
    return y.mh().left(x) if isinstance(y, BDD) else y.mH @ x


@dataclass
class _Recursion:
    """A layer solved by the admittance recursion, top to bottom: ys[k] above step k, ys[k + 1] below it; e below = ds[k] e above.  On top of the stack
    the first step has no D: the field below it is solved for, with ``f`` the field above it per field below, and ys[0] is None."""

    ops: LayerOps
    rows: torch.Tensor
    omega: torch.Tensor
    h: float
    x: float
    sp: torch.Tensor
    qgp: torch.Tensor
    ys: list = field(default_factory=list)
    ds: list = field(default_factory=list)
    f: torch.Tensor | None = None


@dataclass
class _Block:
    """A layer through its S-matrix.  :func:`spectra_rcwa.blocks.double_block` saves the halves in ``tree``, empty for a stored block.
    At the top of the stack ``x_top`` replaces ``inv_top``.
    ``linked``: the layer above is a block too, so the waves go on in the same basis and neither ``inv_top`` nor an admittance is needed between them."""

    t: object                                                          # dense, or BDD where the layer (and what is below it) is uniform
    r: object
    y0: BDD
    rho: object
    xb: object
    tx: object
    rho_top: object
    inv_top: object = None
    x_top: object = None
    rho_i: BDD | None = None
    a_top: torch.Tensor | None = None
    ops: LayerOps | None = None
    rows: torch.Tensor | None = None
    omega: torch.Tensor | None = None
    h: float = 0.0
    x: float = 0.0
    tree: list = field(default_factory=list)
    linked: bool = False

    def below(self, a_b):
        """Field below the block from the wave going down there."""
        return a_b + _mul(self.rho, a_b)


@dataclass
class _State:
    """What the backward pass needs: the layers top to bottom; for a top of the stack that is not a block, the factors of V_i F + G, V_i,
    and E below the first step and H above it."""

    segs: list
    top_inv: object
    vi: BDD
    top: torch.Tensor
    first: torch.Tensor | None
    top_h: torch.Tensor | None


def _plus(y, s=1.0):
    """I + s y."""
    if isinstance(y, BDD):
        one = torch.ones_like(y.a)
        return BDD(one + s * y.a, s * y.b, s * y.c, one + s * y.d)
    return blocks.add_identity(s * y, inplace=True)


def _prod(x, y):
    if isinstance(x, BDD):
        return x.matmul_bdd(y) if isinstance(y, BDD) else bdd_left(x, y)
    return bdd_right(y, x) if isinstance(y, BDD) else matmul(x, y)


def _one_minus(x, y):
    """I - x y."""
    if isinstance(x, BDD):
        return _plus(x.matmul_bdd(y), -1.0) if isinstance(y, BDD) else bdd_left(x, y, -1, 1)
    return bdd_right(y, x, -1, 1) if isinstance(y, BDD) else blocks.add_identity(-matmul(x, y), inplace=True)


def _inverse(m, how):
    return m.inverse() if isinstance(m, BDD) else matfun.inverse(m, how)


class _Factored:
    """Solves with a matrix that needs pivoting and two right-hand sides: its LU factors on the GPU, in complex64 without a graph; else its inverse."""

    def __init__(self, m, cfg):
        if m.is_cuda and m.dtype == torch.complex64 and not torch.is_grad_enabled():
            self.lib = single.few(m)
            self.lu, self.perm = single.lu_factor(m) if self.lib else lu_factor(m)
            self.inv = None
        else:
            self.inv = matfun.inverse(m, cfg.top_inverse)

    def solve(self, x):
        if self.lu is None:
            return self.inv @ x
        return single.lu_solve(self.lu, self.perm, x) if self.lib else lu_solve(self.lu, self.perm, x)

    def solve_h(self, x):
        if self.lu is None:
            return self.inv.mH @ x
        return single.lu_solve(self.lu, self.perm, x, adjoint=True) if self.lib else lu_solve_h(self.lu, self.perm, x)

    lu = None


def _through_block(block, y, y0, cfg, vi=None, rho=None, linked=False, keep=True):
    """(admittance on top, state of the block) for the admittance ``y`` below it, or the reflection ``rho`` of a block below it.  ``linked``: a block
    lies on top, and the reflection is returned instead of the admittance.  With ``vi`` the block is the top of the stack and only the
    field for the two incident waves is needed: a = rho_i b + tau J above it, one factorisation of I - rho_i rho_top and no admittance."""
    t, r = block
    if rho is None and isinstance(y, BDD):
        rho = (y0 + y).inverse().matmul_bdd(y0 - y)                    # b = rho a below the block
    elif rho is None:
        rho = matmul(matfun.inverse(y0.dense() + y, cfg.top_inverse), y0.dense() - y)
    xb = _inverse(_one_minus(r, rho), cfg.layer_inverse)
    tx = _prod(xb, t)                                                    # a below = tx a above
    if isinstance(r, BDD):                                             # a uniform layer, and dense only if something below is
        rho_top = _prod(t, _prod(rho, tx))
        rho_top = r + rho_top if isinstance(rho_top, BDD) else r.dense() + rho_top
    else:
        rho_top = baddbmm(r, t, _prod(rho, tx))
    seg = _Block(t, r, y0, rho, xb, tx, rho_top, linked=linked)
    if not keep:
        seg.t = seg.r = seg.xb = None                                    # only the gradient needs them
    if vi is not None:
        seg.rho_i = (y0 + vi).inverse().matmul_bdd(y0 - vi)
        seg.x_top = _Factored(blocks.dense(_one_minus(seg.rho_i, rho_top)), cfg)
        return None, seg
    if not keep:
        seg.rho_top = None
    if linked:
        return rho_top, seg
    seg.inv_top = _inverse(_plus(rho_top), cfg.layer_inverse)
    return _prod(y0, _prod(_plus(rho_top, -1.0), seg.inv_top)), seg


def solve_stack(fwd, e_all, einv_all, layers, keep=False):
    """(field below, field on top, state) for [(geometry, thickness or a stored block)], top first; differentiable if run under autograd.  ``keep``: what the backward pass needs."""
    cfg = fwd.config
    g0 = layers[0][0]
    phase = fwd._max_phase(g0)
    turn = max(phase, fwd._index_phase(g0))                            # the fields turn with w sqrt(|eps|) as well: the adjoint integral follows the larger
    source = 2.0 * g0.vi.left(g0.e_in)
    y, rho, segs, top_inv, top, top_h, first = g0.vo, None, [], None, None, None, None
    cuts = [None if isinstance(layer, tuple) else max(phase, turn / 2.0) * layer for _, layer in layers]      # w d max(k), and no step with w h |eps|^(1/2) above twice max_step_phase
    steps_of = [None if cut is None else max(1, int(math.ceil(cut / cfg.max_step_phase))) for cut in cuts]
    block = [s is None or s >= cfg.block_from_steps for s in steps_of]
    for i, (g, layer) in reversed(list(enumerate(layers))):
        through = dict(vi=g0.vi if i == 0 else None, rho=rho, linked=i > 0 and block[i - 1], keep=keep or torch.is_grad_enabled())
        if isinstance(layer, tuple):
            out, seg = _through_block(layer, y, blocks.reference_admittance(g), cfg, **through)
            y, rho = (None, out) if seg.linked else (out, None)
            segs.append(seg)
            continue
        ops = LayerOps(e_all[g.lam_index], einv_all[g.lam_index], *g.k_transverse())
        cut, steps = cuts[i], steps_of[i]
        if block[i]:
            doublings = blocks.doublings_for(cut, cfg)
            y0 = blocks.reference_admittance(g)
            h = layer / 2 ** doublings
            wh = g.omega[:, None, None] * h
            e, sc, gc = matfun.cos_sinc(ops.pq(), wh, cfg)
            t, r = blocks.thin_block(ops, e, sc, gc, wh, y0, cfg)
            del e, sc, gc
            t, r, tree = blocks.double_block(t, r, doublings, cfg, keep)
            out, seg = _through_block((t, r), y, y0, cfg, **through)
            y, rho = (None, out) if seg.linked else (out, None)
            seg.ops, seg.rows, seg.omega, seg.h, seg.x, seg.tree = ops, g.lam_index, g.omega.real, h, turn * h / 2.0, tree
            segs.append(seg)
            continue
        h = layer / steps
        wh = g.omega[:, None, None] * h
        e, sc, gc = matfun.cos_sinc(ops.pq(), wh, cfg)
        s = 1j * wh * sc                                              # i S, with S = w h sc; G = (w h)^2 gc
        c = blocks.add_identity(e, inplace=True)
        sp, qs, qgp = ops.p_right(s), ops.q_left(s), ops.q_left(ops.p_right((wh * wh) * gc))
        del sc, gc, s
        seg = _Recursion(ops, g.lam_index, g.omega.real, h, turn * h / 2.0, sp, qgp, ys=[y])
        for k in range(steps):
            spy, qgpy = (bdd_right(y, sp), bdd_right(y, qgp)) if isinstance(y, BDD) else (matmul(sp, y), matmul(qgp, y))
            f, gm = lincomb([c, spy], [1.0, -1.0]), lincomb([blocks.dense(y), qgpy, qs], [1.0, 1.0, -1.0])      # e above = f e below, h above = gm e below
            if i == 0 and k == steps - 1:                              # top of the stack: V_i e + h = 2 V_i e_in for two columns, no admittance
                top_inv = _Factored(bdd_left(g0.vi, f) + gm, cfg)
                first = top_inv.solve(source)
                top, top_h = f @ first, gm @ first
                if keep:
                    seg.f = f
                    seg.ys.insert(0, None)
                break
            d = matfun.inverse(f, cfg.step_inverse)
            y = matmul(gm, d)
            if keep:
                seg.ys.insert(0, y)
            seg.ds.insert(0, d)
        segs.append(seg)
    segs.reverse()
    if block[0]:
        seg = segs[0]
        seg.a_top = seg.x_top.solve((seg.y0 + g0.vi).inverse().left(source))
        top = seg.a_top + _mul(seg.rho_top, seg.a_top)
    out = first if top_inv is not None else top
    wave = None                                                        # the wave going down below a block
    for j, seg in enumerate(segs):
        if isinstance(seg, _Block):
            above = seg.a_top if seg.x_top is not None else wave if seg.linked else _mul(seg.inv_top, out)
            wave = _mul(seg.tx, above)
            if j + 1 == len(segs) or not (isinstance(segs[j + 1], _Block) and segs[j + 1].linked):
                out = seg.below(wave)
        else:
            for d in seg.ds:
                out = d @ out
    return out, top, _State(segs, top_inv, g0.vi, top.detach(), first, top_h)       # detached: the state must not hold the output of its own Function


_GAUSS: dict = {}
ADJOINT_STEP = 2.25                                                    # half the default max_step_phase: the size of step the node counts are for
MOST_TERMS = 64                                                        # of a Taylor series


def _gauss(nodes):
    """Half of the Gauss-Legendre rule of ``nodes`` (even) on [0, 1]: t in (0, 1), with s = t / 2, and the weights."""
    if nodes not in _GAUSS:
        x, w = np.polynomial.legendre.leggauss(nodes)
        keep = x < 0
        _GAUSS[nodes] = (x[keep] + 1.0, w[keep] / 2.0)
    return _GAUSS[nodes]


def _order(x, tol):
    """Smallest J with x^(J + 1) / (J + 1)! at most ``tol``."""
    j, term = 0, x
    while term > tol and j < MOST_TERMS:
        j += 1
        term *= x / (j + 1)
    return j


def _scale(order, *series) -> float:
    """The x for which the last terms, of number ``order``, are x^order / order! of the first ones; ``series``: (first, last), each [batch, rows, cols]."""
    last = torch.stack([(b.abs().amax((1, 2)) / a.abs().amax((1, 2)).clamp_min(1e-30)).amax() for a, b in series]).amax()
    return (float(last) * math.factorial(order)) ** (1.0 / order)


def _more(seg, cfg, *series) -> bool:
    """Whether the Taylor series of a layer, lists of terms, need another one.  ``seg.x`` comes from the permittivities.  The matrices of a patterned metal can exceed it by far: then
    the last terms are larger than it says, and it becomes the scale that they show."""
    j, tol = len(series[0]) - 1, cfg.adjoint_tol if series[0][0].dtype == torch.complex64 else 1e-16
    if 0 < j == _order(seg.x, tol):
        seg.x = max(seg.x, _scale(j, *((s[0], s[-1]) for s in series)))
    return j < _order(seg.x, tol)


def _quadrature(seg, planes, cfg):
    """Evaluation at Gauss-Legendre nodes, weights and factor -i w h for one layer, after its Taylor series (:func:`_more`).
    ``planes`` holds the field at each step boundary, one [batch, rows, cols] tensor per plane."""
    dt, device, cols = planes[0].dtype, planes[0].device, planes[0].shape[-1]
    span = cols * (len(planes) - 1)                                  # columns across all steps, before sampling at the nodes
    nodes = cfg.adjoint_nodes if dt == torch.complex64 else 16        # for a step of ADJOINT_STEP, and in proportion beyond it
    t_nodes, w_nodes = _gauss(2 * int(math.ceil(nodes * max(1.0, seg.x / ADJOINT_STEP) / 2.0)))
    factor = (-1j * seg.omega.to(dt))[:, None, None] * seg.h
    powers = torch.as_tensor(t_nodes[:, None] ** np.arange(MOST_TERMS + 1), dtype=dt, device=device)
    w = torch.as_tensor(np.tile(w_nodes, 2 * span), dtype=seg.omega.dtype, device=device)[None, None, :]

    def at_nodes(items):
        """Evaluate the Taylor terms below and above each plane, with the node index fastest."""
        st, p = torch.stack(items, -1), powers[:, :len(items)]
        ev, od = st[..., 0::2] @ p[:, 0::2].T, st[..., 1::2] @ p[:, 1::2].T
        below, above = (ev + od)[:, :, :span], (ev - od)[:, :, cols:]     # none below the last plane, none above the first
        return torch.cat((below, above), 2).flatten(2)

    return at_nodes, w, factor


def _layer_gradient(seg, e_pl, h_pl, a_pl, b_pl, g_e, g_einv, cfg):
    """Add the integral over a layer, from its planes (each [b, 2N, 2], top to bottom), to the gradients with respect to [E_xx, E_yy(, E_xy(, E_yx))] and E^-1."""
    ops, n = seg.ops, seg.ops.n
    sigma = 1j * seg.omega.to(e_pl[0].dtype)[:, None, None] * (seg.h / 2.0)
    ee, hh, aa, bb = torch.cat(e_pl, -1), torch.cat(h_pl, -1), torch.cat(a_pl, -1), torch.cat(b_pl, -1)
    es, wh, bs, wa = [ee], [], [bb], []
    einv_h, ops.exx_h, ops.eyy_h = ops.einv.mH, ops.exx.mH, ops.eyy.mH
    ops.exy_h = ops.exy.mH if ops.exy is not None else None
    ops.eyx_h = ops.eyx.mH if ops.eyx is not None else None
    kx, ky = ops.kx, ops.ky
    if ops.fused:
        per = 2 * n * ee.shape[2]
        for j in itertools.count():
            w_h, w_a = S.proj_rows(hh, ky, -kx), S.proj_rows(aa, kx, ky)
            wh.append(w_h)
            wa.append(w_a)
            if not _more(seg, cfg, es, bs):
                break
            s = (sigma / (j + 1)).reshape(-1)
            new_e = S.lift_rows(ops.einv @ w_h, hh[:, n:], hh[:, :n], kx, ky, s, 1, -1, per)
            hh = S.lift_rows(S.proj_rows(ee, ky, -kx), *ops.e_left(ee[:, :n], ee[:, n:]), -kx, -ky, s, -1, 1, per // 2)
            ee = new_e
            es.append(ee)
            new_b = S.lift_rows(einv_h @ w_a, aa[:, n:], aa[:, :n], ky, -kx, s, -1, 1, per)
            aa = S.lift_rows(S.proj_rows(bb, kx, ky), *ops.eh_left(bb[:, :n], bb[:, n:]), -ky, kx, s, 1, -1, per // 2)
            bb = new_b
            bs.append(bb)
    else:
        kxc, kyc = kx[:, :, None], ky[:, :, None]
        for j in itertools.count():
            h1, h2 = hh[:, :n], hh[:, n:]
            w_h = kyc * h1 - kxc * h2
            wh.append(w_h)
            a1, a2 = aa[:, :n], aa[:, n:]
            w_a = kxc * a1 + kyc * a2
            wa.append(w_a)
            if not _more(seg, cfg, es, bs):
                break
            s = sigma / (j + 1)
            z = ops.einv @ w_h
            new_e = s * torch.cat((kxc * z + h2, kyc * z - h1), 1)     # (i w t h / 2)^j / j! e_j
            e1, e2 = ee[:, :n], ee[:, n:]
            w_e = kyc * e1 - kxc * e2
            u1, u2 = ops.e_left(e1, e2)
            hh = s * torch.cat((-kxc * w_e - u1, -kyc * w_e + u2), 1)
            ee = new_e
            es.append(ee)
            z = einv_h @ w_a
            new_b = s * torch.cat((kyc * z - a2, a1 - kxc * z), 1)
            b1, b2 = bb[:, :n], bb[:, n:]
            w_b = kxc * b1 + kyc * b2
            u1, u2 = ops.eh_left(b1, b2)
            aa = s * torch.cat((-kyc * w_b + u1, kxc * w_b - u2), 1)
            bb = new_b
            bs.append(bb)
    at_nodes, w, factor = _quadrature(seg, e_pl, cfg)
    en, wn_h, bn, wn_a = at_nodes(es), at_nodes(wh), at_nodes(bs), at_nodes(wa)
    g_einv.index_add_(0, seg.rows, factor * ((wn_a * w) @ wn_h.mH))
    b1, b2, e1, e2 = bn[:, :n], bn[:, n:], en[:, :n], en[:, n:]
    bw1, bw2 = b1 * w, b2 * w
    parts = [bw2 @ e1.mH, -(bw1 @ e2.mH)]
    if ops.e.shape[1] == 4:                                            # E_xy and E_yx apart
        parts += [bw2 @ e2.mH, -(bw1 @ e1.mH)]
    elif ops.exy is not None:
        parts.append(torch.baddbmm(bw2 @ e2.mH, bw1, e1.mH, alpha=-1.0))
    g_e.index_add_(0, seg.rows, factor[:, None] * torch.stack(parts, 1))


def adjoint_gradient(state, g_out, g_top, e_all, einv_all, cfg):
    """Gradients with respect to [E_xx, E_yy(, E_xy)] and E^-1 of each row, for dJ = Re tr(g_out^H d(field below) + g_top^H d(field on top))."""
    segs = state.segs
    g_e, g_einv = torch.zeros_like(e_all), torch.zeros_like(einv_all)
    # forward field on the ends of the layers, and c = a + Y^H b from the bottom up
    e = state.top
    ends = []
    wave = None
    for seg in segs:
        if isinstance(seg, _Block):
            a_t = seg.a_top if seg.x_top is not None else wave if seg.linked else _mul(seg.inv_top, e)
            ends.append(a_t)
            wave = _mul(seg.tx, a_t)
            e = seg.below(wave)
        else:
            pl = [e]
            if seg.f is not None:
                e = state.first
                pl.append(e)
            for d in seg.ds:
                e = d @ e
                pl.append(e)
            ends.append(pl)
    c = g_out if g_out is not None else torch.zeros_like(e)
    cs, hat = [], None                                                 # hat: (I + rho)^H c below a block, handed over by the linked block below it
    for seg in reversed(segs):
        if isinstance(seg, _Block):
            chat = hat if hat is not None else c + _mulh(seg.rho, c)
            hat = None
            cs.append(chat)
            if seg.x_top is None:
                if seg.linked:
                    hat = _mulh(seg.tx, chat)
                else:
                    c = _mulh(seg.inv_top, _mulh(seg.tx, chat))
        else:
            cl = [c]
            for d in reversed(seg.ds):
                c = d.mH @ c
                cl.append(c)
            if seg.f is not None:
                cl.append(None)
            cs.append(cl[::-1])
    cs.reverse()
    if state.top_inv is not None:                                      # (V_i F + G)^H b = F^H (c + g_top), and F^H c is the c below the first step
        b = state.top_inv.solve_h(c + segs[0].f.mH @ g_top if g_top is not None else c)
        a = state.vi.mh().left(b)
        if g_top is not None:
            a = a - g_top
    p_b = q_b = None
    # the adjoint field from the top down, the integral over each layer
    for seg, end, cb in zip(segs, ends, cs):
        if isinstance(seg, _Block):
            a_t = end
            y0 = seg.y0
            chat = cb                                                   # (I + rho)^H c below
            if seg.linked:
                p_t, q_t = p_b, q_b
            elif seg.x_top is not None:
                ct = _mulh(seg.tx, chat)
                if g_top is not None:
                    gi = g_top + seg.rho_i.mh().left(g_top)
                    p_t = seg.x_top.solve_h(ct + _mulh(seg.rho_top, gi))
                    q_t = -seg.rho_i.mh().left(p_t) - gi
                else:
                    p_t = seg.x_top.solve_h(ct)
                    q_t = -seg.rho_i.mh().left(p_t)
            else:
                y0h = y0.mh()
                p_t, q_t = a + y0h.left(b), a - y0h.left(b)
            b_t = _mul(seg.rho_top, a_t)
            a_b = _mul(seg.tx, a_t)
            b_b = _mul(seg.rho, a_b)
            x = _mulh(seg.t, q_t) - _mulh(seg.r, chat)
            q_b = x + _mulh(seg.r, _mulh(seg.xb, _mulh(seg.rho, x)))        # (I - rho R)^-1 = I + rho (I - R rho)^-1 R
            p_b = chat - _mulh(seg.rho, q_b)
            if seg.ops is not None:
                _layer_gradient(seg, *blocks.planes(seg.tree, y0, a_t, b_t, a_b, b_b, p_t, q_t, p_b, q_b), g_e, g_einv, cfg)
            a = 0.5 * (p_b + q_b)
            b = 0.5 * y0.inverse().mh().left(p_b - q_b)
        else:
            e_pl, h_pl, a_pl, b_pl = end, [], [], []
            for k, (y, c_k) in enumerate(zip(seg.ys, cb)):
                if k > 0:
                    b = b + seg.qgp.mH @ b - seg.sp.mH @ a              # across a step: the row of M^H
                    a = c_k - _mulh(y, b)
                h_pl.append(state.top_h if y is None else _mul(y, e_pl[k]))
                a_pl.append(a)
                b_pl.append(b)
            _layer_gradient(seg, e_pl, h_pl, a_pl, b_pl, g_e, g_einv, cfg)
    return g_e, g_einv


class StackSolve(torch.autograd.Function):
    """Field below and on top of a stack as a function of [E_xx, E_yy(, E_xy)] and E^-1 of each row, with the backward :func:`adjoint_gradient`."""

    @staticmethod
    def forward(ctx, e_all, einv_all, fwd, layers, keep):
        ctx.set_materialize_grads(False)
        out, top, state = solve_stack(fwd, e_all, einv_all, layers, keep)
        if keep:
            ctx.state, ctx.cfg = state, fwd.config
            ctx.save_for_backward(e_all, einv_all)
        return out, top

    @staticmethod
    @once_differentiable
    @matfun.tf32_products(False)
    def backward(ctx, g_out, g_top):
        e_all, einv_all = ctx.saved_tensors
        return (*adjoint_gradient(ctx.state, g_out, g_top, e_all, einv_all, ctx.cfg), None, None, None)
