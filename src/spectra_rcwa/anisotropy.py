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

The stack is solved from the substrate upwards with the reflection rho below each layer (b = rho a), and its gradient comes from autograd.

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


def double(s, doublings: int, cfg):
    """``doublings`` Redheffer products of a block (T_down, R_top, T_up, R_bottom) with itself."""
    td, rt, tu, rb = s
    for _ in range(doublings):
        x = matfun.inverse(_shift(-matmul(rb, rt)), cfg.layer_inverse)
        xtd, xrb = matmul(x, td), matmul(x, rb)
        td, rt, tu, rb = (matmul(td, xtd), rt + matmul(tu, matmul(rt, xtd)), matmul(tu, _shift(matmul(rt, xrb)) @ tu),
                          rb + matmul(td, matmul(xrb, tu)))
    return td, rt, tu, rb


def layer_smatrix(e, z, g, thickness: float, y0: BDD, cfg, doublings: int):
    """(T_down, R_top, T_up, R_bottom) of a layer with a full tensor, in the basis of ``y0``."""
    m = m_matrix(e, z, g.kx.real, g.ky.real)
    wh = g.omega[:, None, None] * (thickness / 2 ** doublings)
    return double(step_smatrix(m, wh, y0, cfg), doublings, cfg)


def _dense(x):
    return x.dense() if isinstance(x, BDD) else x


def _smatrix(fwd, e_all, einv_all, g, layer):
    if isinstance(layer, tuple):
        s = tuple(_dense(x) for x in layer)
        return s if len(s) == 4 else (s[0], s[1], s[0], s[1])
    from .adjoint import LayerOps
    cfg = fwd.config
    e, z = e_all[g.lam_index], einv_all[g.lam_index]
    y0 = blocks.reference_admittance(g)
    doublings = blocks.doublings_for(max(fwd._max_phase(g), fwd._index_phase(g)) * layer, cfg)
    if e.shape[1] == FULL:
        return layer_smatrix(e, z, g, layer, y0, cfg, doublings)
    t, r = blocks.layer_block(LayerOps(e, z, g.kx, g.ky), g.omega, layer, y0, cfg, doublings)
    return t, r, t, r


def layer_block(fwd, e_all, einv_all, g, thickness: float):
    """The stored block of a layer with a full tensor: (T_down, R_top, T_up, R_bottom)."""
    return _smatrix(fwd, e_all, einv_all, g, thickness)


def solve_stack(fwd, e_all, einv_all, layers):
    """(field below, field on top), each [b, 2N, 2], of a stack [(geometry, thickness or a stored block)], top first, through the S-matrix of
    each layer in the basis of the reference admittance; differentiable by autograd."""
    cfg = fwd.config
    g0 = layers[0][0]
    y0 = blocks.reference_admittance(g0)
    smat = [_smatrix(fwd, e_all, einv_all, g, layer) for g, layer in layers]
    rho_o = _dense((y0 + g0.vo).inverse().matmul_bdd(y0 - g0.vo))      # b = rho a in the substrate's wave basis
    rho, xs = rho_o, []
    for td, rt, tu, rb in reversed(smat):
        x = matmul(matfun.inverse(_shift(-matmul(rb, rho)), cfg.layer_inverse), td)      # a below = x a above
        xs.append(x)
        rho = rt + matmul(tu, matmul(rho, x))
    zi = (y0 + g0.vi).inverse()
    tau = zi.left(2.0 * g0.vi.left(g0.e_in))
    rho_i = _dense(zi.matmul_bdd(y0 - g0.vi))
    a = lapack.solve(_shift(-(rho_i @ rho)), tau)
    top = a + rho @ a
    for x in reversed(xs):
        a = x @ a
    return a + rho_o @ a, top
