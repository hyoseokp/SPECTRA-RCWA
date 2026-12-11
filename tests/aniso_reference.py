"""Independent references for anisotropic layers (complex128, numpy and torch.linalg.eig): Berreman's 4 x 4 method for uniform slabs, and modal RCWA
with an eigendecomposition of the 4N matrix of a patterned layer."""
from __future__ import annotations

import math

from spectra_rcwa.geometry import TORCWA_PI

import numpy as np
import torch


def rotation_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rotated(eps, theta=0.0, phi=0.0):
    """The tensor turned by theta about y, then by phi about z."""
    c, s = math.cos(theta), math.sin(theta)
    ry = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    r = rotation_z(phi) @ ry
    return r @ np.asarray(eps, dtype=complex) @ r.T


def berreman_delta(eps, xi):
    """Berreman's matrix for psi = (E_x, H_y, E_y, -H_x), d psi / dz = i k0 Delta psi, plane of incidence xz, k_x = xi."""
    e = np.asarray(eps, dtype=complex)
    e33 = e[2, 2]
    return np.array([
        [-xi * e[2, 0] / e33, 1 - xi * xi / e33, -xi * e[2, 1] / e33, 0],
        [e[0, 0] - e[0, 2] * e[2, 0] / e33, -xi * e[0, 2] / e33, e[0, 1] - e[0, 2] * e[2, 1] / e33, 0],
        [0, 0, 0, 1],
        [e[1, 0] - e[1, 2] * e[2, 0] / e33, -xi * e[1, 2] / e33, e[1, 1] - e[1, 2] * e[2, 1] / e33 - xi * xi, 0]], dtype=complex)


def _flux(psi):
    return 0.5 * np.real(psi[0] * np.conj(psi[1]) + psi[2] * np.conj(psi[3]))


def _modes(eps, xi):
    """(q, vectors) of a layer, the two going down (+z) first."""
    q, v = np.linalg.eig(berreman_delta(eps, xi))
    down = [k for k in range(4) if q[k].imag > 1e-9 * max(1.0, abs(q[k])) or (abs(q[k].imag) <= 1e-9 * max(1.0, abs(q[k])) and _flux(v[:, k]) > 0)]
    up = [k for k in range(4) if k not in down]
    assert len(down) == 2, q
    order = down + up
    return q[order], v[:, order]


def _iso_modes(n, xi, sign):
    kz = sign * np.sqrt(complex(n * n - xi * xi))
    return np.stack((np.array([kz / n, n, 0, 0]), np.array([0, 0, 1, kz])), 1)        # p, s


def berreman(layers, n_in, n_out, wl_um, theta, phi=0.0):
    """(T, R), each [2] for p and s incidence, of uniform layers [(eps 3 x 3, thickness um)], top first, between isotropic media."""
    k0 = 2 * TORCWA_PI / wl_um                                         # the constant of the solver, so that they agree to rounding
    xi = n_in * math.sin(theta)
    rz = rotation_z(-phi)
    mats = [(rz @ np.asarray(e, dtype=complex) @ rz.T, d) for e, d in layers]
    up_in, down_out = _iso_modes(n_in, xi, -1.0), _iso_modes(n_out, xi, 1.0)
    modes = [_modes(e, xi) for e, _ in mats]
    nl = len(mats)
    size = 4 * (nl + 1)
    tt, rr = np.zeros(2), np.zeros(2)
    for pol in range(2):
        inc = _iso_modes(n_in, xi, 1.0)[:, pol]
        a = np.zeros((size, size), dtype=complex)
        b = np.zeros(size, dtype=complex)
        # unknowns: r (2), c of each layer (4), t (2); equations: psi continuous at each interface
        a[0:4, 0:2] = -up_in
        b[0:4] = inc
        for i, ((q, v), (_, d)) in enumerate(zip(modes, mats)):
            col = 2 + 4 * i
            down_at = np.exp(1j * k0 * q[:2] * d)                        # down modes from the top of the layer, up modes from its bottom
            up_at = np.exp(-1j * k0 * q[2:] * d)
            a[4 * i:4 * i + 4, col:col + 2] = v[:, :2]
            a[4 * i:4 * i + 4, col + 2:col + 4] = v[:, 2:] * up_at
            a[4 * i + 4:4 * i + 8, col:col + 2] = -v[:, :2] * down_at
            a[4 * i + 4:4 * i + 8, col + 2:col + 4] = -v[:, 2:]
        a[4 * nl:4 * nl + 4, size - 2:] = down_out
        x = np.linalg.solve(a, b)
        p_in = _flux(inc)
        rr[pol] = -_flux(up_in @ x[:2]) / p_in
        tt[pol] = _flux(down_out @ x[-2:]) / p_in
    return tt, rr


def eig_field(fwd, e, z, g, thickness):
    """Field below and on top of one patterned layer with a full tensor, [b, 2N, 2], by modal RCWA: the eigenvectors of the 4N matrix M
    written out here from E_ij (independently of :func:`spectra_rcwa.anisotropy.m_matrix`), the modes going down from the top interface and those going up
    from the bottom one, and one linear system for both interfaces."""
    exx, eyy, exy, eyx, exz, eyz, ezx, ezy = e.unbind(1)
    kx, ky = torch.diag_embed(g.kx.real.to(e.dtype)), torch.diag_embed(g.ky.real.to(e.dtype))
    n = kx.shape[-1]
    eye = torch.eye(n, dtype=e.dtype, device=e.device).expand_as(kx)
    # E_z = Z (k_y H_x - k_x H_y - E_zx E_x - E_zy E_y): the rows of (E_x, E_y, H_x, H_y)
    ez = torch.cat((-z @ ezx, -z @ ezy, z @ ky, -z @ kx), -1)
    hz = torch.cat((-ky, kx, 0 * kx, 0 * kx), -1)                      # H_z = k_x E_y - k_y E_x
    hx = torch.cat((0 * kx, 0 * kx, eye, 0 * kx), -1)
    hy = torch.cat((0 * kx, 0 * kx, 0 * kx, eye), -1)
    ex = torch.cat((eye, 0 * kx, 0 * kx, 0 * kx), -1)
    ey = torch.cat((0 * kx, eye, 0 * kx, 0 * kx), -1)
    dx = exx @ ex + exy @ ey + exz @ ez                                  # D_x, D_y
    dy = eyx @ ex + eyy @ ey + eyz @ ez
    m = torch.cat((hy + kx @ ez, -hx + ky @ ez, kx @ hz - dy, ky @ hz + dx), 1)
    q, v = torch.linalg.eig(m)
    w = g.omega[:, None]
    flux = (v[:, :n] * v[:, 3 * n:].conj() - v[:, n:2 * n] * v[:, 2 * n:3 * n].conj()).real.sum(1)
    tol = (1e-9 if e.dtype == torch.complex128 else 1e-4) * q.abs().clamp(min=1.0)
    down = (q.imag > tol) | ((q.imag.abs() <= tol) & (flux > 0))
    assert bool((down.sum(1) == 2 * n).all())
    idx = torch.argsort((~down).to(torch.int8), dim=1, stable=True)
    q = torch.gather(q, 1, idx)
    v = torch.gather(v, 2, idx[:, None, :].expand_as(v))
    vd, vu = v[..., :2 * n], v[..., 2 * n:]
    ed = torch.exp(1j * w * q[:, :2 * n] * thickness)
    eu = torch.exp(-1j * w * q[:, 2 * n:] * thickness)
    vi, vo = g.vi.dense(), g.vo.dense()
    b = v.shape[0]
    zero = torch.zeros(b, 2 * n, 2 * n, dtype=e.dtype, device=e.device)
    i2 = torch.eye(2 * n, dtype=e.dtype, device=e.device).expand(b, -1, -1)
    # unknowns: reflected e_r, c_down, c_up, transmitted e_t; top: [e_in + e_r, V_i (e_in - e_r)] = field; bottom: field = [e_t, V_o e_t]
    top = torch.cat((torch.cat((-i2, vd[:, :2 * n], vu[:, :2 * n] * eu[:, None], zero), -1),
                     torch.cat((vi, vd[:, 2 * n:], vu[:, 2 * n:] * eu[:, None], zero), -1)), 1)
    bottom = torch.cat((torch.cat((zero, vd[:, :2 * n] * ed[:, None], vu[:, :2 * n], -i2), -1),
                        torch.cat((zero, vd[:, 2 * n:] * ed[:, None], vu[:, 2 * n:], -vo), -1)), 1)
    a = torch.cat((top, bottom), 1)
    rhs = torch.cat((g.e_in, vi @ g.e_in, torch.zeros(b, 4 * n, 2, dtype=e.dtype, device=e.device)), 1)
    x = torch.linalg.solve(a, rhs)
    return x[:, 6 * n:], g.e_in + x[:, :2 * n]
