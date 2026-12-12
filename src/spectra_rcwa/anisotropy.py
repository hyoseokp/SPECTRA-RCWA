"""Anisotropic layers: a 3 x 3 permittivity tensor for each material.

With D = eps E and the fields as in :mod:`spectra_rcwa.forward` (e = (E_x, E_y), h = (H_x, H_y), z downward), eliminating E_z from
D_z = k_y H_x - k_x H_y gives E_z = Z (k_y H_x - k_x H_y - E_zx E_x - E_zy E_y) with Z = E_zz^-1, and

    d/dz [e, h] = i w M [e, h],    M = [[0, J], [Q, 0]] + U Z V,    U = [[k_x], [k_y], [-E_yz], [E_xz]],   V = [-E_zx, -E_zy, k_y, -k_x]

with J = [[0, I], [-I, 0]] and Q the matrix of the isotropic case, whose permittivity part is [[-E_yx, -E_yy], [E_xx, E_xy]].  Each E_ij is a
matrix of Fourier coefficients.

In-plane anisotropy (E_xz = E_yz = E_zx = E_zy = 0: diagonal tensors, a tensor turned about z, any in-plane 2 x 2 block with E_zz) leaves M = [[0, P],
[Q, 0]], and the layer goes through the 2N matrix A = P Q, the doubling and the adjoint field as an isotropic layer does, with E_xy and E_yx kept apart.

A full tensor couples e and h within each half of M, and M^2 is no longer block diagonal.  Such a layer goes through the 4N matrix M itself:
exp(-+ i w h M) = cos(w h M) -+ i w h M sinc(w h M), with cos and sinc power series in (w h M)^2 (:func:`spectra_rcwa.matfun.cos_sinc`, matrix products only,
no square root, no eigenvector).  A step is written in the wave basis of the reference admittance Y0 (e = a + b, h = Y0 (a - b), a going down):

    [a, b] above = Psi [a, b] below,  Psi = W^-1 exp(-i w h M) W;   [a, b] below = Psi' [a, b] above,  Psi' = W^-1 exp(i w h M) W

and the S-matrix of the step is T_down = Psi_11^-1, R_bottom = -T_down Psi_12, T_up = Psi'_22^-1, R_top = -T_up Psi'_21, each from the matrix that grows
least, so no difference of large numbers is formed.  Such a layer is not symmetric (E_xz turns sign under z -> -z), so the doubling keeps four blocks:

    X = (I - R_b R_t)^-1,  T_d' = T_d X T_d,  R_t' = R_t + T_u R_t X T_d,  T_u' = T_u (I + R_t X R_b) T_u,  R_b' = R_b + T_d X R_b T_u.

The stack is solved from the substrate upwards with the reflection rho below each layer (b = rho a).  Its gradient comes from one adjoint
field (:func:`_adjoint`): with lambda' = i w M^H lambda, dJ = Re int i w lambda^H dM psi dz; lambda passes each layer through the adjoint of its
S-matrix, the trees of the doublings give psi and lambda on the planes between the thin steps, a Taylor series in M from each plane gives them on
Gauss-Legendre nodes, and the gradient with respect to M, a sum of a few columns, goes on to the E_ij by autograd through M = M0 + U Z V.

Fourier factorisation.  A crossed grating uses Laurent's rule for every component.  A 1D grating uses Li's rule for anisotropic media (L. Li,
J. Mod. Opt. 45, 1313 (1998)): across the edges, normal to them along n, D_n and the other two components of E are continuous, so with
U = [[1 / eps_nn]]^-1,

    E_nn = U,   E_nj = U [[eps_nj / eps_nn]],   E_in = [[eps_in / eps_nn]] U,
    E_ij = [[eps_ij - eps_in eps_nj / eps_nn]] + [[eps_in / eps_nn]] U [[eps_nj / eps_nn]]        (i, j != n)

which for an isotropic material gives the inverse rule for E_nn and Laurent's for the others.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.autograd.function import once_differentiable

from . import blocks, lapack, matfun
from .geometry import BDD
from .kernels.product import matmul

PAIRS = ((0, 0), (1, 1), (0, 1), (1, 0), (0, 2), (1, 2), (2, 0), (2, 1), (2, 2))     # xx, yy, xy, yx, xz, yz, zx, zy, zz
IN_PLANE = 4                                                                          # the first four of PAIRS
FULL = 8


def material(value):
    """A permittivity as a complex number, or as a complex 3 x 3 array if it is a tensor that is not a multiple of the identity."""
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    a = np.asarray(value, dtype=complex)
    if a.ndim == 0:
        return complex(a)
    if a.shape != (3, 3):
        raise ValueError(f"a permittivity is a number or a 3 x 3 tensor, got shape {a.shape}")
    if np.array_equal(a, a[0, 0] * np.eye(3)):
        return complex(a[0, 0])
    return a


def as_tensor(value) -> np.ndarray:
    return value if isinstance(value, np.ndarray) else value * np.eye(3, dtype=complex)


def kind(values) -> str | None:
    """None if every value is isotropic, "in_plane" if no tensor couples z with x or y, else "full"."""
    tensors = [v for v in values if isinstance(v, np.ndarray)]
    if not tensors:
        return None
    if all(np.all(t[:2, 2] == 0) and np.all(t[2, :2] == 0) for t in tensors):
        return "in_plane"
    return "full"


def gain(value) -> bool:
    """Whether a permittivity has gain: Im eps < 0, or for a tensor an anti-Hermitian part (eps - eps^H) / 2i that is not positive semidefinite."""
    t = as_tensor(value)
    loss = (t - t.conj().T) / 2j
    return bool(np.linalg.eigvalsh(loss).min() < -1e-12 * max(1.0, np.abs(t).max()))


def lossless(value) -> bool:
    t = as_tensor(value)
    return bool(np.array_equal(t, t.conj().T))


def uniaxial(eps_o, eps_e, axis) -> np.ndarray:
    """eps_o I + (eps_e - eps_o) a a^T for the optic axis a (normalised here)."""
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    return eps_o * np.eye(3, dtype=complex) + (eps_e - eps_o) * np.outer(a, a)


def effective(toe, normal):
    """[R, 9, N, N]: the matrices E_ij in the order of PAIRS.  ``toe(f)`` gives the Toeplitz matrices [R, N, N] of f(c), where c(i, j) is the map of
    eps_ij; ``normal`` is the axis (0 or 1) across the edges of a 1D grating for Li's rule, or None for Laurent's rule."""
    if normal is None:
        return torch.stack([toe(lambda c, i=i, j=j: c(i, j)) for i, j in PAIRS], 1)
    n = normal
    u = lapack.inv(toe(lambda c: 1.0 / c(n, n)))
    a = {j: toe(lambda c, j=j: c(n, j) / c(n, n)) for j in range(3) if j != n}           # [[eps_nj / eps_nn]]
    b = {i: toe(lambda c, i=i: c(i, n) / c(n, n)) for i in range(3) if i != n}           # [[eps_in / eps_nn]]
    out = {(n, n): u}
    for j in a:
        out[(n, j)] = u @ a[j]
    for i in b:
        out[(i, n)] = b[i] @ u
        for j in a:
            out[(i, j)] = toe(lambda c, i=i, j=j: c(i, j) - c(i, n) * c(n, j) / c(n, n)) + b[i] @ out[(n, j)]
    return torch.stack([out[p] for p in PAIRS], 1)


def finish(e9, full: bool):
    """(E [R, 4 or 8, N, N], E_zz^-1) from :func:`effective`."""
    return e9[:, :FULL if full else IN_PLANE], lapack.inv(e9[:, 8])


def m_matrix(e, z, kx, ky):
    """The 4N matrix M of a layer: e [B, 8, N, N] in the order of PAIRS, z = E_zz^-1 [B, N, N], kx and ky [B, N] (real)."""
    exx, eyy, exy, eyx, exz, eyz, ezx, ezy = e.unbind(1)
    n = z.shape[-1]
    kx, ky = kx.to(z.dtype), ky.to(z.dtype)
    zv = torch.cat((-(z @ ezx), -(z @ ezy), z * ky[:, None, :], -(z * kx[:, None, :])), -1)                   # Z V [B, N, 4N]
    m = torch.cat((kx[:, :, None] * zv, ky[:, :, None] * zv, -(eyz @ zv), exz @ zv), 1)                       # U Z V
    eye = torch.eye(n, dtype=z.dtype, device=z.device).expand_as(z)
    zero = torch.zeros_like(z)
    kk = torch.diag_embed(kx * ky)
    q = torch.cat((torch.cat((-kk - eyx, torch.diag_embed(kx * kx) - eyy), -1),
                   torch.cat((exx - torch.diag_embed(ky * ky), kk + exy), -1)), -2)
    j = torch.cat((torch.cat((zero, eye), -1), torch.cat((-eye, zero), -1)), -2)
    m0 = torch.cat((torch.cat((torch.zeros_like(q), j), -1), torch.cat((q, torch.zeros_like(q)), -1)), -2)
    return m0 + m


def _shift(x):
    return x + torch.eye(x.shape[-1], dtype=x.dtype, device=x.device)


def step_smatrix(m, wh, y0: BDD, cfg):
    """(T_down, R_top, T_up, R_bottom) of a step w h of a layer with the matrix M, in the basis of ``y0``; wh [B, 1, 1]."""
    n2 = m.shape[-1] // 2
    e, sc, _ = matfun.cos_sinc(matmul(m, m), wh, cfg)
    s = (1j * wh) * matmul(m, sc)                                       # i w h M sinc(w h M)
    c = _shift(e)                                                       # cos(w h M)
    z0 = y0.inverse()

    def quarters(f):
        """F11, F12 Y0, Y0^-1 F21, Y0^-1 F22 Y0."""
        return f[:, :n2, :n2], y0.right(f[:, :n2, n2:]), z0.left(f[:, n2:, :n2]), z0.left(y0.right(f[:, n2:, n2:]))

    a, b, c_, d = quarters(c - s)                                       # exp(-i w h M): from below to above
    p11, p12 = 0.5 * (a + b + c_ + d), 0.5 * (a - b + c_ - d)
    a, b, c_, d = quarters(c + s)                                       # exp(i w h M): from above to below
    q21, q22 = 0.5 * (a + b - c_ - d), 0.5 * (a - b - c_ + d)
    td = matfun.inverse(p11, cfg.layer_inverse)
    tu = matfun.inverse(q22, cfg.layer_inverse)
    return td, -matmul(tu, q21), tu, -matmul(td, p12)


def double(s, doublings: int, cfg, tree=None):
    """``doublings`` Redheffer products of a block (T_down, R_top, T_up, R_bottom) with itself; with a list ``tree``, the halves of each product
    are appended, thinnest first, as (T_down, R_top, T_up, R_bottom, X)."""
    td, rt, tu, rb = s
    for _ in range(doublings):
        x = matfun.inverse(_shift(-matmul(rb, rt)), cfg.layer_inverse)
        if tree is not None:
            tree.append((td, rt, tu, rb, x))
        xtd, xrb = matmul(x, td), matmul(x, rb)
        td, rt, tu, rb = (matmul(td, xtd), rt + matmul(tu, matmul(rt, xtd)), matmul(tu, _shift(matmul(rt, xrb)) @ tu),
                          rb + matmul(td, matmul(xrb, tu)))
    return td, rt, tu, rb


def _dense(x):
    return x.dense() if isinstance(x, BDD) else x


def dense_m(e, z, kx, ky):
    """M of :func:`m_matrix` for e of any number of components: [E_xx, E_yy(, E_xy(, E_yx))] are padded with E_yx = E_xy and zeros."""
    if e.shape[1] < FULL:
        zero = torch.zeros_like(e[:, 0])
        exy = e[:, 2] if e.shape[1] > 2 else zero
        eyx = e[:, 3] if e.shape[1] > 3 else exy
        e = torch.stack((e[:, 0], e[:, 1], exy, eyx, zero, zero, zero, zero), 1)
    return m_matrix(e, z, kx, ky)


class _Seg:
    """A layer in the stack: its S-matrix ``s`` = (T_down, R_top, T_up, R_bottom); for a patterned layer M, the tree of its doubling, the
    step h and w h max(k, |eps|^(1/2)) / 2 over a half step; from the solve, rho below it, K = (I - R_b rho)^-1, x = K T_d (a below = x a above)
    and rho on top of it."""

    def __init__(self, s, y0, m=None, tree=None, omega=None, h=0.0, x=0.0):
        self.s, self.y0, self.m, self.tree, self.omega, self.h, self.x = s, y0, m, tree, omega, h, x
        self.rho = self.k = self.xd = self.rho_top = self.a_t = self.c_b = None


def _segments(fwd, e_all, einv_all, layers, ms, keep):
    from .adjoint import LayerOps
    cfg = fwd.config
    segs, mi = [], iter(ms)
    for g, layer in layers:
        y0 = blocks.reference_admittance(g)
        if isinstance(layer, tuple):
            s = tuple(_dense(x) for x in layer)
            segs.append(_Seg(s if len(s) == 4 else (s[0], s[1], s[0], s[1]), y0))
            continue
        m = next(mi)
        e, z = e_all[g.lam_index], einv_all[g.lam_index]
        rate = max(fwd._max_phase(g), fwd._index_phase(g))
        if e.shape[1] == FULL:                                          # thin steps of at most max_step_phase: the adjoint extrapolates the fields on the planes
            doublings = max(1, int(np.ceil(np.log2(max(rate * layer / min(cfg.block_step_phase, cfg.max_step_phase), 1.0)))))     # over half a step, and in complex64 a larger one costs 1e-3 in the gradient
        else:
            doublings = blocks.doublings_for(rate * layer, cfg)
        h = layer / 2 ** doublings
        wh = g.omega[:, None, None] * h
        tree = [] if keep else None
        if e.shape[1] == FULL:
            s = double(step_smatrix(m, wh, y0, cfg), doublings, cfg, tree)
        else:                                                           # 2N, as a layer of a stack without a full tensor
            ops = LayerOps(e, z, *g.k_transverse())
            c, sc, gc = matfun.cos_sinc(ops.pq(), wh, cfg)
            t, r, halves = blocks.double_block(*blocks.thin_block(ops, c, sc, gc, wh, y0, cfg), doublings, cfg, keep)
            s = (t, r, t, r)
            if keep:
                tree += [(a, b, a, b, x) for a, b, x in halves]
        segs.append(_Seg(s, y0, m if keep else None, tree, g.omega.real, h, rate * h / 2.0))
    return segs


class _State:
    def __init__(self, segs, rho_o, rho_i, x_top):
        self.segs, self.rho_o, self.rho_i, self.x_top = segs, rho_o, rho_i, x_top


def _solve(fwd, e_all, einv_all, layers, ms, keep=False):
    """(field below, field on top, state), each field [b, 2N, 2], through the S-matrix of each layer in the basis of the reference admittance,
    from the substrate upwards with the reflection rho below each layer (b = rho a); differentiable by autograd if run under it."""
    cfg = fwd.config
    g0 = layers[0][0]
    y0 = blocks.reference_admittance(g0)
    segs = _segments(fwd, e_all, einv_all, layers, ms, keep)
    rho_o = _dense((y0 + g0.vo).inverse().matmul_bdd(y0 - g0.vo))      # b = rho a in the substrate's wave basis
    rho = rho_o
    for seg in reversed(segs):
        td, rt, tu, rb = seg.s
        k = matfun.inverse(_shift(-matmul(rb, rho)), cfg.layer_inverse)
        x = matmul(k, td)                                               # a below = x a above
        if keep:
            seg.rho, seg.k, seg.xd = rho, k, x
        else:
            seg.xd = x
        rho = rt + matmul(tu, matmul(rho, x))
        seg.rho_top = rho
    zi = (y0 + g0.vi).inverse()
    tau = zi.left(2.0 * g0.vi.left(g0.e_in))
    rho_i = _dense(zi.matmul_bdd(y0 - g0.vi))
    x_top = _shift(-(rho_i @ rho))
    a = lapack.solve(x_top, tau)
    top = a + rho @ a
    for seg in segs:
        seg.a_t = a
        a = seg.xd @ a
    return a + rho_o @ a, top, _State(segs, rho_o, rho_i, x_top) if keep else None


def _planes(seg, a_t, b_t, a_b, b_b, p_t, q_t, p_b, q_b):
    """(psi, lambda) on the planes of a layer, top to bottom, each [b, 4N, cols], from the wave amplitudes (a, b) of the field and (p, q) of the
    adjoint at its ends, through the tree of its doubling."""
    levels = len(seg.tree)
    count = 2 ** levels
    aa, bb, pp, qq = {0: a_t, count: a_b}, {0: b_t, count: b_b}, {0: p_t, count: p_b}, {0: q_t, count: q_b}
    cols = a_t.shape[-1]
    for td, rt, tu, rb, x in reversed(seg.tree):
        stride = count
        count //= 2
        pos = range(0, 2 ** levels, stride)
        at, bbot = torch.cat([aa[i] for i in pos], -1), torch.cat([bb[i + stride] for i in pos], -1)
        qt, pbot = torch.cat([qq[i] for i in pos], -1), torch.cat([pp[i + stride] for i in pos], -1)
        tb, tq = tu @ bbot, tu.mH @ qt
        am = x @ (td @ at + rb @ tb)                                    # a_m = T_d a_t + R_b b_m,  b_m = R_t a_m + T_u b_b
        bm = rt @ am + tb
        pm = x.mH @ (td.mH @ pbot - rt.mH @ tq)                         # p_m = T_d^H p_b - R_t^H q_m,  q_m = T_u^H q_t - R_b^H p_m
        qm = tq - rb.mH @ pm
        for k, i in enumerate(pos):
            sl = slice(k * cols, (k + 1) * cols)
            aa[i + count], bb[i + count], pp[i + count], qq[i + count] = am[..., sl], bm[..., sl], pm[..., sl], qm[..., sl]
    y0, z0h = seg.y0, seg.y0.inverse().mh()
    idx = sorted(aa)
    psi = [torch.cat((aa[i] + bb[i], y0.left(aa[i] - bb[i])), 1) for i in idx]
    lam = [0.5 * torch.cat((pp[i] + qq[i], z0h.left(pp[i] - qq[i])), 1) for i in idx]
    return psi, lam


def _m_gradient(seg, psi_pl, lam_pl, cfg):
    """-i w int lambda psi^H dz over the layer, [b, 4N, 4N]: the gradient with respect to M.  From each plane a Taylor series in M (and M^H for the
    adjoint) gives the fields on the Gauss-Legendre nodes of the half steps next to it, as for the 2N route in :mod:`spectra_rcwa.adjoint`."""
    from .adjoint import ADJOINT_STEP, _gauss, _order
    m = seg.m
    dt = m.dtype
    nodes = cfg.adjoint_nodes if dt == torch.complex64 else 16
    t_nodes, w_nodes = _gauss(2 * int(np.ceil(nodes * max(1.0, seg.x / ADJOINT_STEP) / 2.0)))
    order = _order(seg.x, cfg.adjoint_tol if dt == torch.complex64 else 1e-16)
    sigma = 1j * seg.omega.to(dt)[:, None, None] * (seg.h / 2.0)
    planes, cols = len(psi_pl), psi_pl[0].shape[-1]
    psi, lam = torch.cat(psi_pl, -1), torch.cat(lam_pl, -1)
    ps, ls, mh = [psi], [lam], m.mH
    for j in range(order):
        s = sigma / (j + 1)
        psi, lam = s * matmul(m, psi), s * matmul(mh, lam)               # (i w t h / 2)^j / j! M^j psi, and with M^H for lambda
        ps.append(psi)
        ls.append(lam)
    powers = torch.as_tensor(np.stack([t_nodes ** j for j in range(order + 1)], 1), dtype=dt, device=m.device)

    def at_nodes(items):
        st = torch.stack(items, -1)
        ev, od = st[..., 0::2] @ powers[:, 0::2].T, st[..., 1::2] @ powers[:, 1::2].T
        below, above = (ev + od)[:, :, :cols * (planes - 1)], (ev - od)[:, :, cols:]
        return torch.cat((below, above), 2).flatten(2)

    pn, ln = at_nodes(ps), at_nodes(ls)
    w = torch.as_tensor(np.tile(w_nodes, 2 * cols * (planes - 1)), dtype=seg.omega.dtype, device=m.device)[None, None, :]
    factor = (-1j * seg.omega.to(dt))[:, None, None] * seg.h
    return factor * matmul(ln * w, pn.mH)


def _adjoint(state, g_out, g_top, cfg):
    """Gradients with respect to M of each patterned layer for dJ = Re tr(g_out^H d(field below) + g_top^H d(field on top)).

    With lambda' = i w M^H lambda, lambda^H psi is constant in a layer, dJ = Re int i w lambda^H dM psi dz, and in the wave basis (p = lambda_e +
    Y0^H lambda_h, q = lambda_e - Y0^H lambda_h, so that lambda^H psi = p^H a + q^H b) a layer passes the adjoint as
    p_top = T_d^H p_bottom - R_t^H q_top,  q_bottom = T_u^H q_top - R_b^H p_bottom.  At the bottom p + rho_o^H q = (I + rho_o)^H g_out, on top
    rho_i^H p + q = -(I + rho_i)^H g_top.  With c = p + rho^H q below each layer, c above = x^H c below, the same recursion as the field."""
    segs = state.segs
    c = g_out + state.rho_o.mH @ g_out if g_out is not None else torch.zeros_like(segs[-1].a_t)
    for seg in reversed(segs):
        seg.c_b = c
        c = seg.xd.mH @ c
    rho_top = segs[0].rho_top
    if g_top is not None:
        gi = g_top + state.rho_i.mH @ g_top
        p_t = lapack.solve(state.x_top.mH.contiguous(), c + rho_top.mH @ gi)
        q_t = -(state.rho_i.mH @ p_t) - gi
    else:
        p_t = lapack.solve(state.x_top.mH.contiguous(), c)
        q_t = -(state.rho_i.mH @ p_t)
    grads = []
    for seg in segs:
        td, rt, tu, rb = seg.s
        y = tu.mH @ q_t - rb.mH @ seg.c_b
        q_b = y + rb.mH @ (seg.k.mH @ (seg.rho.mH @ y))                 # (I - rho R_b)^-1 = I + rho K R_b
        p_b = seg.c_b - seg.rho.mH @ q_b
        if seg.m is not None:
            a_t = seg.a_t
            a_b = seg.xd @ a_t
            p_top = td.mH @ p_b - rt.mH @ q_t
            psi, lam = _planes(seg, a_t, seg.rho_top @ a_t, a_b, seg.rho @ a_b, p_top, q_t, p_b, q_b)
            grads.append(_m_gradient(seg, psi, lam, cfg))
        q_t = q_b
    return grads


class StackSolve(torch.autograd.Function):
    """Field below and on top of a stack with anisotropic layers as a function of M of each patterned layer, with the backward :func:`_adjoint`."""

    @staticmethod
    def forward(ctx, e_all, einv_all, fwd, layers, *ms):
        ctx.set_materialize_grads(False)
        out, top, state = _solve(fwd, e_all, einv_all, layers, ms, keep=True)
        ctx.state, ctx.cfg = state, fwd.config
        return out, top

    @staticmethod
    @once_differentiable
    def backward(ctx, g_out, g_top):
        grads = _adjoint(ctx.state, g_out, g_top, ctx.cfg)
        ctx.state = None
        return (None, None, None, None, *grads)


def layer_block(fwd, e_all, einv_all, g, thickness: float):
    """The stored block of a layer with a full tensor: (T_down, R_top, T_up, R_bottom)."""
    e, z = e_all[g.lam_index], einv_all[g.lam_index]
    seg = _segments(fwd, e_all, einv_all, [(g, thickness)], [m_matrix(e, z, *g.k_transverse())], False)[0]
    return seg.s


def solve_stack(fwd, e_all, einv_all, layers):
    """(field below, field on top), each [b, 2N, 2], of a stack [(geometry, thickness or a stored block)], top first.  Under autograd the gradient
    with respect to the permittivity matrices comes from one adjoint field (:class:`StackSolve`): the gradient with respect to M of each layer,
    which autograd takes on to the E_ij and E_zz^-1 through :func:`m_matrix`; with ``handwritten_backward`` off, or a stored block that needs a
    gradient, autograd goes through the whole solve."""
    full = e_all is not None and e_all.shape[1] == FULL
    stored = [x for _, layer in layers if isinstance(layer, tuple) for x in layer]
    hand = (torch.is_grad_enabled() and fwd._hand_adjoint() and e_all is not None and (e_all.requires_grad or einv_all.requires_grad)
            and not any(torch.is_tensor(x) and x.requires_grad for x in stored))
    ms = [dense_m(e_all[g.lam_index], einv_all[g.lam_index], *g.k_transverse()) if full or hand else None
          for g, layer in layers if not isinstance(layer, tuple)]
    if hand:
        return StackSolve.apply(e_all, einv_all, fwd, layers, *ms)
    out, top, _ = _solve(fwd, e_all, einv_all, layers, ms)
    return out, top
