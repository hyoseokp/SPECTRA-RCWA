"""One patterned layer of a lens made of rotationally periodic annular bands: RCWA in cylindrical coordinates.

A band repeated ``n_fold`` times about the axis has a permittivity periodic in phi with period 2 pi / n_fold.  A field of angular
Bloch class q (q an integer, defined modulo n_fold) then holds only the angular orders q + n_fold p, and the classes do not couple:
an incident field is split into its classes, each class is solved on one sector, and the classes are summed again.

The sector is mapped onto a Cartesian window (x, y) = (r - r_left, R0 phi), R0 the radius at the middle of the window.  In the
frame (x, y, z) Maxwell's equations keep their Cartesian form with the diagonal tensors (transformation optics; z points down, as in
:mod:`spectra_rcwa.forward`, and (r, phi, z) is right-handed in that frame)

    eps' = eps diag(rm / (R0 s), s R0 / rm, s rm / R0),     mu' = diag(rm / (R0 s), s R0 / rm, s rm / R0)

with s = 1 + i sigma(x) the stretch of a perfectly matched layer at each radial edge of the window and rm the radius of the metric: r
outside the absorbers, and inside them a real radius that goes smoothly to R0 at the window edge.  The window is periodic in x by
construction; rm = R0 and the same s at both edges make it periodic without a seam, and the absorbers stop a field from wrapping round.
(The exact complex radius r~ = r + i int sigma dx of a cylindrical PML has Im r~ < 0 at the inner absorber, where it makes the azimuthal
propagation a gain medium: half-space orders with Im kz^2 < 0, and errors of several per cent at oblique incidence.)  The fields of
the solver are the covariant components E'_x = s E_r, E'_y = (rm / R0) E_phi (and the same for H), so that outside the absorbers
E_r = E'_x and E_phi = (R0 / r) E'_y.

With diagonal tensors, D = eps' E and B = mu' H, the layer goes through d/dz e = i w P h, d/dz h = i w Q e (e = (E'_x, E'_y), h = (H'_x, H'_y)):

    P = [[Kx Ez^-1 Ky, My - Kx Ez^-1 Kx], [Ky Ez^-1 Ky - Mx, -Ky Ez^-1 Kx]]
    Q = [[-Kx Mz^-1 Ky, Kx Mz^-1 Kx - Ey], [Ex - Ky Mz^-1 Ky, Ky Mz^-1 Kx]]

(with mu' = 1 the matrices of :class:`spectra_rcwa.adjoint.LayerOps`); Kx = m lambda / W, Ky = (q + n_fold p) lambda / (2 pi R0).
The patterned layer goes through the same thin step and doublings as a Cartesian layer (:func:`spectra_rcwa.blocks.layer_block`, matrix
products and inverses only).  The superstrate and substrate are not homogeneous in this frame (their tensors depend on r), so their
admittance Y = P^-1 Gamma, Gamma = (P Q)^(1/2) on the branch Im kz >= 0, comes from the matrix square root of
:func:`spectra_rcwa.matfun.gamma`, again without eigenvectors: one per half-space, class and wavelength, independent of the design.

Fourier factorisation: Laurent's rule for every component ("laurent"), or Li's rule ("li"): eps'_x by the inverse rule across x on each
angle, then Laurent across phi, and eps'_y the other way round; the ring edges of a band are normal to x, so the radial field converges
much faster.  The metric factors and mu' are smooth.

A band is solved piece by piece (:func:`band`): each piece keeps a core of radii and sees a margin of its true neighbours on both sides
before the absorbers, so the near field of the cores is right to the extent that light does not travel further than the margin within
the layer (a guided wave can).
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import torch

from . import blocks, matfun
from .config import DEFAULT, REFERENCE_C128, SolverConfig
from .geometry import homogeneous_v

_C = torch.complex128


@dataclass(frozen=True)
class Sector:
    """The window of one solve: radii r_left .. r_left + width (um, absorbers included), one period 2 pi / n_fold in phi, sampled on
    nx x ny cells; Fourier orders |m| <= orders[0] in x and |p| <= orders[1] in phi; absorbers ``pml_um`` thick at both radial edges,
    with a one-way loss exp(-pml_loss) for a wave that crosses one at normal incidence."""

    r_left_um: float
    width_um: float
    n_fold: int
    nx: int
    ny: int
    orders: tuple[int, int]
    pml_um: float
    pml_loss: float = 12.0

    def __post_init__(self):
        if self.r_left_um <= 0 or self.pml_um <= 0 or self.width_um <= 2 * self.pml_um or self.n_fold < 1 or self.pml_loss < 0:
            raise ValueError("need r_left_um > 0, pml_um > 0, width_um > 2 pml_um, n_fold >= 1 and pml_loss >= 0")
        if min(self.orders) < 0:
            raise ValueError("orders are >= 0")
        if self.nx <= 4 * self.orders[0] or self.ny <= 4 * self.orders[1]:
            raise ValueError("need nx > 4 orders[0] and ny > 4 orders[1], so that the Fourier coefficients up to twice the orders are sampled")

    @property
    def r0(self) -> float:
        return self.r_left_um + 0.5 * self.width_um

    @property
    def n_orders(self) -> int:
        return (2 * self.orders[0] + 1) * (2 * self.orders[1] + 1)

    def x(self, device=None) -> torch.Tensor:
        """Cell centres in x, um from the inner edge of the window."""
        return (torch.arange(self.nx, dtype=torch.float64, device=device) + 0.5) * (self.width_um / self.nx)

    def phi(self, device=None) -> torch.Tensor:
        """Cell centres in phi over one period."""
        return (torch.arange(self.ny, dtype=torch.float64, device=device) + 0.5) * (2 * math.pi / (self.n_fold * self.ny))

    def stretch(self, wavelength_um: float, device=None):
        """(s, rm) at the cell centres in x: the stretch s = 1 + i sigma (d / pml)^2 inside an absorber, at depth d, and the radius of the
        metric, r outside the absorbers and going smoothly (3 d^2 - 2 d^3) to R0 at the edges of the window, so that the window is periodic."""
        x = self.x(device)
        d = torch.clamp(torch.maximum(self.pml_um - x, x - (self.width_um - self.pml_um)), min=0.0) / self.pml_um
        k0 = 2 * math.pi / wavelength_um
        sigma = 3 * self.pml_loss / (k0 * self.pml_um) * d ** 2
        s = torch.complex(torch.ones_like(x), sigma)
        r = (self.r_left_um + x).clamp(self.r_left_um + self.pml_um, self.r_left_um + self.width_um - self.pml_um)
        rm = r + (self.r0 - r) * (3 * d ** 2 - 2 * d ** 3)
        return s, rm.to(s.dtype)

    def k(self, wavelength_um: float, classes, device=None):
        """kx, ky [B, N] (in units of k0) of the orders, m slowest, for the angular classes ``classes`` [B]."""
        mx, my = self.orders
        m = torch.arange(-mx, mx + 1, dtype=torch.float64, device=device)
        p = torch.arange(-my, my + 1, dtype=torch.float64, device=device)
        q = torch.as_tensor(classes, dtype=torch.float64, device=device)
        kx = (m * wavelength_um / self.width_um)[:, None].expand(-1, p.numel()).reshape(-1)
        ky = (q[:, None, None] + self.n_fold * p[None, None, :]) * (wavelength_um / (2 * math.pi * self.r0))
        ky = ky.expand(-1, m.numel(), -1).reshape(q.numel(), -1)
        return kx[None].expand(q.numel(), -1), ky


def _coefficients(f: torch.Tensor, sec: Sector) -> torch.Tensor:
    """Fourier coefficients c[dm, dp] of samples f [nx, ny] for |dm| <= 2 orders[0], |dp| <= 2 orders[1]."""
    mx, my = sec.orders
    dm = torch.arange(-2 * mx, 2 * mx + 1, dtype=torch.float64, device=f.device)
    dp = torch.arange(-2 * my, 2 * my + 1, dtype=torch.float64, device=f.device)
    ex = torch.exp(-2j * math.pi * dm[:, None] * sec.x(f.device)[None, :] / sec.width_um).to(_C)
    ey = torch.exp(-1j * sec.n_fold * dp[:, None] * sec.phi(f.device)[None, :]).to(_C)
    return ex @ f.to(_C) @ ey.T / (sec.nx * sec.ny)


def toeplitz(f: torch.Tensor, sec: Sector) -> torch.Tensor:
    """[N, N] matrix of the product with f (samples [nx, ny]) on the orders (m, p), p fastest."""
    mx, my = sec.orders
    c = _coefficients(f, sec)
    m = torch.arange(-mx, mx + 1, device=f.device).repeat_interleave(2 * my + 1)
    p = torch.arange(-my, my + 1, device=f.device).repeat(2 * mx + 1)
    return c[(m[:, None] - m[None, :]) + 2 * mx, (p[:, None] - p[None, :]) + 2 * my]


def _toeplitz_1d(c: torch.Tensor, order: int) -> torch.Tensor:
    """[..., 2 order + 1, 2 order + 1] from coefficients c [..., 4 order + 1] (index 2 order is the mean)."""
    k = torch.arange(-order, order + 1, device=c.device)
    return c[..., (k[:, None] - k[None, :]) + 2 * order]


def toeplitz_inverse_rule(f: torch.Tensor, sec: Sector, axis: int) -> torch.Tensor:
    """Li's rule for the component normal to edges across ``axis`` (0: x, 1: phi): the inverse of the product matrix of 1 / f along that
    axis on each line, then the product matrix along the other axis.  [N, N] on the orders (m, p), p fastest."""
    mx, my = sec.orders
    ex = torch.exp(-2j * math.pi * torch.arange(-2 * mx, 2 * mx + 1, dtype=torch.float64, device=f.device)[:, None]
                   * sec.x(f.device)[None, :] / sec.width_um).to(_C)                                   # [4mx+1, nx]
    ey = torch.exp(-1j * sec.n_fold * torch.arange(-2 * my, 2 * my + 1, dtype=torch.float64, device=f.device)[:, None]
                   * sec.phi(f.device)[None, :]).to(_C)                                               # [4my+1, ny]
    g = 1 / f.to(_C)
    if axis == 0:
        lines = torch.linalg.inv(_toeplitz_1d((ex @ g / sec.nx).T, mx))                          # [ny, 2mx+1, 2mx+1]
        coef = torch.einsum("dj,jab->dab", ey, lines) / sec.ny                                  # [4my+1, 2mx+1, 2mx+1]
        blocks_ = _toeplitz_1d(coef.permute(1, 2, 0), my)                                       # [2mx+1, 2mx+1, 2my+1, 2my+1]
        return blocks_.permute(0, 2, 1, 3).reshape(sec.n_orders, sec.n_orders)
    lines = torch.linalg.inv(_toeplitz_1d(g @ ey.T / sec.ny, my))                               # [nx, 2my+1, 2my+1]
    coef = torch.einsum("di,iab->dab", ex, lines) / sec.nx                                      # [4mx+1, 2my+1, 2my+1]
    blocks_ = _toeplitz_1d(coef.permute(1, 2, 0), mx)                                           # [2my+1, 2my+1, 2mx+1, 2mx+1]
    return blocks_.permute(2, 0, 3, 1).reshape(sec.n_orders, sec.n_orders)


def tensors(eps: torch.Tensor, sec: Sector, wavelength_um: float, device=None):
    """Samples [nx, ny] of (eps'_x, eps'_y, eps'_z, mu'_x, mu'_y, mu'_z) for a permittivity map ``eps`` [nx, ny] (or a scalar)."""
    if device is None:
        device = eps.device if torch.is_tensor(eps) else None
    s, rt = sec.stretch(wavelength_um, device=device)
    eps = torch.as_tensor(eps, dtype=_C, device=s.device).expand(sec.nx, sec.ny)
    gx, gy, gz = (rt / (sec.r0 * s))[:, None], (s * sec.r0 / rt)[:, None], (s * rt / sec.r0)[:, None]
    one = torch.ones(1, sec.ny, dtype=_C, device=s.device)
    return eps * gx, eps * gy, eps * gz, gx * one, gy * one, gz * one


def layer_matrices(eps, sec: Sector, wavelength_um: float, kx: torch.Tensor, ky: torch.Tensor, factorization: str = "laurent"):
    """(P, Q), each [B, 2N, 2N], of a layer with the permittivity map ``eps`` [nx, ny] (or a scalar) for the solves with kx, ky [B, N].
    ``factorization``: "laurent" for every component, or "li": eps'_x by the inverse rule across x and eps'_y across phi."""
    if factorization not in ("laurent", "li"):
        raise ValueError("factorization is 'laurent' or 'li'")
    t = tensors(eps, sec, wavelength_um, device=kx.device)
    ex, ey, ez, ux, uy, uz = (toeplitz(x, sec) for x in t) if factorization == "laurent" else \
        (toeplitz_inverse_rule(t[0], sec, 0), toeplitz_inverse_rule(t[1], sec, 1), *(toeplitz(x, sec) for x in t[2:]))
    ezi, uzi = torch.linalg.inv(ez), torch.linalg.inv(uz)
    kxc, kyc = kx.to(_C)[:, :, None], ky.to(_C)[:, :, None]
    kxr, kyr = kx.to(_C)[:, None, :], ky.to(_C)[:, None, :]
    p = torch.cat((torch.cat((kxc * ezi * kyr, uy - kxc * ezi * kxr), -1),
                   torch.cat((kyc * ezi * kyr - ux, -kyc * ezi * kxr), -1)), -2)
    q = torch.cat((torch.cat((-kxc * uzi * kyr, kxc * uzi * kxr - ey), -1),
                   torch.cat((ex - kyc * uzi * kyr, kyc * uzi * kxr), -1)), -2)
    return p, q


class _Dense:
    """P and Q as dense matrices, in the interface :func:`spectra_rcwa.blocks.layer_block` expects."""

    def __init__(self, p, q):
        self.p, self.q = p, q

    def pq(self):
        return self.p @ self.q

    def p_right(self, x):
        return x @ self.p

    def q_left(self, x):
        return self.q @ x


def admittance(eps, sec: Sector, wavelength_um: float, kx, ky):
    """(Y, Gamma) of a half-space of uniform permittivity ``eps``: h = Y e for a wave going down, e(z) = exp(i w Gamma z) e(0).
    Gamma = (P Q)^(1/2) on the branch Im kz >= 0 by the Denman-Beavers iteration of :func:`spectra_rcwa.matfun.gamma` (the absorbers are
    passive, so P Q has no eigenvalue on the negative imaginary axis; 4e-14 from an eigendecomposition in the tests)."""
    p, q = layer_matrices(eps, sec, wavelength_um, kx, ky)
    gam = matfun.gamma(p @ q, REFERENCE_C128)
    return torch.linalg.solve(p, gam), gam


@dataclass
class Solution:
    """Fields on the two faces of the layer, as Fourier amplitudes [B, 2N, k] of (E'_x, E'_y) for k incident fields."""

    transmitted: torch.Tensor     # at the bottom face, in the substrate
    reflected: torch.Tensor       # at the top face, the upward wave in the superstrate
    gamma_out: torch.Tensor | None  # substrate Gamma [B, 2N, 2N], to carry the transmitted field down: exp(i w Gamma z); not kept by band()
    classes: tuple[int, ...]


def solve(eps, *, sector: Sector, wavelength_nm: float, thickness_um: float, eps_in, eps_out, classes, incident: torch.Tensor,
          factorization: str = "laurent", config: SolverConfig = DEFAULT) -> Solution:
    """Transmitted and reflected fields of one layer (permittivity map ``eps`` [nx, ny], or a scalar for a uniform layer) for the
    angular classes ``classes`` [B] and incident fields ``incident`` [B, 2N, k] (the downward wave in the superstrate at the top face).
    ``factorization``: see :func:`layer_matrices`."""
    wl = wavelength_nm / 1000.0
    dev = incident.device
    classes = [int(q) for q in classes]
    if len(classes) != incident.shape[0]:
        raise ValueError("one incident field [2N, k] per class")
    if len({q % sector.n_fold for q in classes}) != len(classes):
        raise ValueError("classes must differ modulo n_fold")
    kx, ky = sector.k(wl, classes, device=dev)
    omega = torch.full((kx.shape[0],), 2 * math.pi / wl, dtype=_C, device=dev)
    yi, _ = admittance(eps_in, sector, wl, kx, ky)
    yo, gam_out = admittance(eps_out, sector, wl, kx, ky)
    eps_t = torch.as_tensor(eps, dtype=_C, device=dev)
    p, q = layer_matrices(eps_t, sector, wl, kx, ky, factorization)
    cfg = config
    y0 = homogeneous_v(torch.as_tensor(blocks.EPS_REFERENCE, dtype=_C, device=dev), kx.to(_C), ky.to(_C))
    phase = float((kx ** 2 + ky ** 2).amax().sqrt()) * float(omega.real[0]) * thickness_um
    doublings = blocks.doublings_for(max(phase, float(eps_t.abs().max().sqrt()) * float(omega.real[0]) * thickness_um), cfg)
    t, r = blocks.layer_block(_Dense(p, q), omega, thickness_um, y0, cfg, doublings)
    y0d = y0.dense()
    eye = torch.eye(y0d.shape[-1], dtype=_C, device=dev)
    zyo = torch.linalg.solve(y0d, yo)
    rho_b = torch.linalg.solve((eye + zyo).mH, (eye - zyo).mH).mH                # (I - Z0 Yo)(I + Z0 Yo)^-1
    x = torch.linalg.inv(eye - r @ rho_b)
    rho_t = r + t @ rho_b @ x @ t
    a_t = torch.linalg.solve(y0d @ (eye - rho_t) + yi @ (eye + rho_t), 2 * (yi @ incident))
    a_b = x @ (t @ a_t)
    return Solution(transmitted=(eye + rho_b) @ a_b, reflected=(eye + rho_t) @ a_t - incident, gamma_out=gam_out, classes=tuple(classes))


def taper(sec: Sector, device=None) -> torch.Tensor:
    """1 outside the absorbers, falling as cos^2 to 0 at the edges of the window: applied to an incident field so that it is
    continuous across the periodic wrap in x."""
    x = sec.x(device)
    d = torch.clamp(torch.maximum(sec.pml_um - x, x - (sec.width_um - sec.pml_um)), min=0.0) / sec.pml_um
    return torch.cos(0.5 * math.pi * d) ** 2


def harmonics_to_orders(cr: torch.Tensor, cphi: torch.Tensor, sec: Sector, wavelength_um: float) -> torch.Tensor:
    """Fourier amplitudes [2N] of (E'_x, E'_y) for a class field given by its angular harmonics q + n_fold p, p = -orders[1] .. orders[1]:
    cr, cphi [nx, 2 orders[1] + 1], the coefficients of exp(i (q + n_fold p) phi) in E_r and E_phi at the cell centres in x."""
    s, rm = sec.stretch(wavelength_um, device=cr.device)
    mx = sec.orders[0]
    m = torch.arange(-mx, mx + 1, dtype=torch.float64, device=cr.device)
    fx = torch.exp(-2j * math.pi * m[:, None] * sec.x(cr.device)[None, :] / sec.width_um).to(_C) / sec.nx
    return torch.cat(((fx @ (s[:, None] * cr.to(_C))).reshape(-1), (fx @ ((rm / sec.r0)[:, None] * cphi.to(_C))).reshape(-1)))


def to_orders(er: torch.Tensor, ephi: torch.Tensor, sec: Sector, q: int, wavelength_um: float) -> torch.Tensor:
    """Fourier amplitudes [2N] of (E'_x, E'_y) for samples [nx, ny] of a field of class q (E_r, E_phi in the cylindrical basis)."""
    p = torch.arange(-sec.orders[1], sec.orders[1] + 1, dtype=torch.float64, device=er.device)
    fy = torch.exp(-1j * (q + sec.n_fold * p[:, None]) * sec.phi(er.device)[None, :]).to(_C) / sec.ny
    return harmonics_to_orders(er.to(_C) @ fy.T, ephi.to(_C) @ fy.T, sec, wavelength_um)


def to_samples(amps: torch.Tensor, sec: Sector, q: int, x=None, phi=None):
    """(E_r, E_phi) at the points x [Nx] (um from the inner edge of the window), phi [Nphi] of the Fourier amplitudes ``amps`` [2N] of a
    class-q field; by default the cell centres.  Valid outside the absorbers."""
    dev = amps.device
    x = sec.x(dev) if x is None else torch.as_tensor(x, dtype=torch.float64, device=dev)
    phi = sec.phi(dev) if phi is None else torch.as_tensor(phi, dtype=torch.float64, device=dev)
    mx, my = sec.orders
    n = sec.n_orders
    m = torch.arange(-mx, mx + 1, dtype=torch.float64, device=dev)
    p = torch.arange(-my, my + 1, dtype=torch.float64, device=dev)
    fx = torch.exp(2j * math.pi * x[:, None] * m[None, :] / sec.width_um).to(_C)
    fy = torch.exp(1j * phi[:, None] * (q + sec.n_fold * p[None, :])).to(_C)
    field = lambda a: fx @ a.reshape(2 * mx + 1, 2 * my + 1) @ fy.T
    r = sec.r_left_um + x
    return field(amps[:n]), field(amps[n:]) * (sec.r0 / r)[:, None]


def plane_wave_classes(sec: Sector, wavelength_um: float, n_in: float, theta_deg: float, azimuth_deg: float, polarization: str,
                       classes=None, tol: float = 1e-9, device=None):
    """The incident plane wave (unit amplitude at the origin, in the superstrate of index ``n_in``, direction (theta, azimuth), "p" or
    "s" as in :mod:`spectra_rcwa.geometry`) split into angular classes: (classes, amplitudes [B, 2N, 1]), tapered in the absorbers.

    exp(i k r cos(phi - az)) = sum_m A_m(r) exp(i m phi) with A_m = i^m J_m(k r) exp(-i m az), taken by an FFT over phi on as many points
    as k r needs, and (E_r, E_phi) = (ax cos phi + ay sin phi, -ax sin phi + ay cos phi) exp(...) shifts the orders by one:

        E_r,m = ((ax - i ay) A_{m-1} + (ax + i ay) A_{m+1}) / 2,     E_phi,m = ((i ax + ay) A_{m-1} + (ay - i ax) A_{m+1}) / 2

    ``classes``: the classes to solve (by default every class, -((n_fold - 1) // 2) .. n_fold // 2, whose amplitude exceeds ``tol`` times the
    largest; at normal incidence only 1 and -1)."""
    n, my = sec.n_fold, sec.orders[1]
    th, az = math.radians(theta_deg), math.radians(azimuth_deg)
    if polarization == "p":
        ax, ay = math.cos(th) * math.cos(az), math.cos(th) * math.sin(az)
    elif polarization == "s":
        ax, ay = -math.sin(az), math.cos(az)
    else:
        raise ValueError("polarization is 'p' or 's'")
    k = 2 * math.pi / wavelength_um * n_in * math.sin(th)
    r = sec.r_left_um + sec.x(device)
    kr = k * float(r.max())
    big = int(math.ceil(kr + 15 * (kr / 2) ** (1 / 3) + 20))           # J_m(k r) is below 1e-16 beyond (transition width (k r / 2)^(1/3))
    if kr > n * my:
        warnings.warn(f"angular orders up to |m| = {n * my} hold only part of the incident wave (k r up to {kr:.0f}): raise orders[1]")
    size = 1 << max(4, int(math.ceil(math.log2(2 * big + 4))))         # no aliasing; orders beyond size / 2 are zero
    phi = torch.arange(size, dtype=torch.float64, device=device) * (2 * math.pi / size)
    a = torch.fft.fft(torch.exp(1j * k * r[:, None] * torch.cos(phi[None, :] - az)), dim=1) / size     # A_m at index m mod size
    if classes is None:
        classes = list(range(-((n - 1) // 2), n // 2 + 1))
        prune = True
    else:
        prune = False
    p = torch.arange(-my, my + 1, device=device)
    w = taper(sec, device)[:, None]
    out, kept = [], []
    for q in classes:
        m = q + n * p
        am, ap = a[:, (m - 1) % size], a[:, (m + 1) % size]
        far = ((m - 1).abs() > size // 2 - 1) | ((m + 1).abs() > size // 2 - 1)   # beyond the FFT: zero
        am, ap = am.masked_fill(far[None, :], 0), ap.masked_fill(far[None, :], 0)
        cr = 0.5 * ((ax - 1j * ay) * am + (ax + 1j * ay) * ap)
        cp = 0.5 * ((1j * ax + ay) * am + (ay - 1j * ax) * ap)
        out.append(harmonics_to_orders(w * cr, w * cp, sec, wavelength_um))
        kept.append(q)
    amps = torch.stack(out)
    if prune:
        size_q = amps.abs().amax(1)
        keep = size_q > tol * size_q.max()
        amps, kept = amps[keep], [q for q, f in zip(kept, keep.tolist()) if f]
    return kept, amps[:, :, None]


@dataclass
class Chunk:
    """One radial piece of a band: the window, its core (radii r_core[0] .. r_core[1], where the field is kept), the classes solved and
    their transmitted and reflected amplitudes (:class:`Solution`)."""

    sector: Sector
    r_core: tuple[float, float]
    solution: Solution
    incident: torch.Tensor

    def field(self, r, phi, which: str = "transmitted"):
        """(E_r, E_phi) [len(r), len(phi)] at radii ``r`` inside the core and any angles ``phi``, summed over the classes:
        a class q at phi + 2 pi j / n_fold carries the factor exp(2 pi i q j / n_fold), which exp(i (q + n p) phi) already holds."""
        sec, sol = self.sector, self.solution
        if which not in ("transmitted", "reflected", "incident"):
            raise ValueError("which is 'transmitted', 'reflected' or 'incident'")
        amps = sol.transmitted if which == "transmitted" else sol.reflected if which == "reflected" else self.incident
        x = torch.as_tensor(r, dtype=torch.float64, device=amps.device) - sec.r_left_um
        er = ep = 0
        for b, q in enumerate(sol.classes):
            a = to_samples(amps[b, :, 0], sec, q, x=x, phi=phi)
            er, ep = er + a[0], ep + a[1]
        return er, ep


def band(eps_fn, *, n_fold: int, r_in_um: float, r_out_um: float, wavelength_nm: float, thickness_um: float, eps_in, eps_out,
         theta_deg: float = 0.0, azimuth_deg: float = 0.0, polarization: str = "p", core_um: float = 4.0, margin_um: float = 2.0,
         pml_um: float = 2.0, cell_um: float = 0.02, ny: int = 200, orders: tuple[int, int] = (24, 12), factorization: str = "li",
         class_batch: int = 16, device=None, config: SolverConfig = DEFAULT):
    """Solve one band (radii ``r_in_um`` .. ``r_out_um``, ``n_fold`` repeats) piece by piece and yield a :class:`Chunk` for each, from the
    inside out.  ``eps_fn(r, phi)`` gives the permittivity [len(r), len(phi)] of the band at radii r (um) and angles 0 <= phi < 2 pi / n_fold;
    it is called beyond the band as well, for the margins and absorbers of the first and last pieces.

    Each piece keeps ``core_um`` of radius and solves a window with ``margin_um`` of the true structure and ``pml_um`` of absorber on each
    side, so the cores tile the band without gaps and the field at a core edge sees ``margin_um`` of its neighbours.  The incident plane
    wave (index sqrt(eps_in), direction theta, azimuth, polarization "p" or "s") is split into the angular classes that carry it
    (:func:`plane_wave_classes`), solved ``class_batch`` at a time."""
    wl = wavelength_nm / 1000.0
    n_in = float(abs(complex(eps_in)) ** 0.5)
    pad = margin_um + pml_um
    c0 = r_in_um
    while c0 < r_out_um - 1e-9:
        c1 = min(c0 + core_um, r_out_um)
        r_left = max(c0 - pad, 1e-3)
        if c0 - r_left < pml_um:
            raise ValueError(f"r_in_um must be at least pml_um + 1e-3 = {pml_um + 1e-3} um, so that no core lies in the inner absorber")
        width = c1 + pad - r_left
        nx = max(int(round(width / cell_um)), 4 * orders[0] + 1)
        sec = Sector(r_left_um=r_left, width_um=width, n_fold=n_fold, nx=nx, ny=ny, orders=orders, pml_um=pml_um)
        eps = torch.as_tensor(eps_fn(r_left + sec.x(device), sec.phi(device)), dtype=_C, device=device)
        classes, inc = plane_wave_classes(sec, wl, n_in, theta_deg, azimuth_deg, polarization, device=device)
        sols = []
        for i in range(0, len(classes), class_batch):
            sols.append(solve(eps, sector=sec, wavelength_nm=wavelength_nm, thickness_um=thickness_um, eps_in=eps_in, eps_out=eps_out,
                              classes=classes[i:i + class_batch], incident=inc[i:i + class_batch], factorization=factorization, config=config))
        sol = Solution(transmitted=torch.cat([s.transmitted for s in sols]), reflected=torch.cat([s.reflected for s in sols]),
                       gamma_out=None, classes=tuple(classes))
        yield Chunk(sector=sec, r_core=(c0, c1), solution=sol, incident=inc)
        c0 = c1
