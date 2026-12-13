"""Density-independent constants for every (wavelength, ray, nudge) solve.

Everything here depends only on wavelength, incidence direction and the
Rayleigh frequency nudge -- never on the design -- so it is built once and
reused for every optimizer step. The conventions follow torcwa 0.1.4.2
(``rcwa._kvectors``, ``source_fourier``, ``S_parameters`` 'ps' branch,
``field_xy`` output-layer branch), written in structured form:

* A homogeneous-medium matrix V (and so every input/output S-matrix block) is
  2x2 blocks of diagonal N x N matrices.  torcwa stores them dense and pays
  full matmuls and a dense inverse; here they are four length-N vectors
  ("BDD": block-diagonal-diagonal) and their inverse is an analytic 2x2
  inverse per diffraction order.
* The transmitted power is linear in the output field, so the p/s projection,
  evanescent masking and power normalisation collapse into constant
  coefficient vectors applied to S11 @ E_i.
* The detector-plane synthesis exp(i w (kx x + ky y)) factorises because kx
  depends only on the x order and ky only on the y order, so the 24x24 field
  is two small matmuls rather than a 576 x 289 contraction.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
import math

import torch

RAYLEIGH_NUDGE = 1.0e-4  # the frequency step of an automatic nudge (Stack.rayleigh_nudge None) off a Rayleigh point
RAYLEIGH_TOL = 1.0e-9    # |eps - kx^2 - ky^2| below this (in units of k0^2) puts an order of a half-space on its Rayleigh point


def reciprocal(period, lattice_angle_deg: float = 90.0):
    """Reciprocal lattice vectors b1, b2 (without 2 pi) of a1 = (period_x, 0) and a2 = period_y (cos, sin)(lattice_angle_deg)."""
    lx, ly = period
    if lattice_angle_deg == 90:
        return (1 / lx, 0.0), (0.0, 1 / ly)
    c, s = math.cos(math.radians(lattice_angle_deg)), math.sin(math.radians(lattice_angle_deg))
    return (1 / lx, -c / (lx * s)), (0.0, 1 / (ly * s))


def truncated_orders(orders, lattice_angle_deg: float = 90.0, truncation: str = "auto") -> list[tuple[int, int]]:
    """The diffraction orders (m, n) kept, n fastest; the (0, 0) order is in the middle.

    "rectangular": |m| <= M and |n| <= N.  "circular": the ellipse through the orders (M, 0) and (0, N) that has the symmetry of the lattice,
    (m/M)^2 + (n/N)^2 - 2 (m/M) (n/N) cos(lattice angle) <= 1; a circle in the reciprocal plane if M and N are in the ratio of the periods.
    "auto": rectangular at 90 degrees, circular otherwise."""
    ox, oy = orders
    if truncation == "auto":
        truncation = "rectangular" if lattice_angle_deg == 90 else "circular"
    if truncation == "rectangular" or min(ox, oy) == 0:
        return [(m, n) for m in range(-ox, ox + 1) for n in range(-oy, oy + 1)]
    c = 0.0 if lattice_angle_deg == 90 else math.cos(math.radians(lattice_angle_deg))
    s = math.sqrt(1 - c * c)
    ex, ey = int(ox / s + 1e-9), int(oy / s + 1e-9)
    return [(m, n) for m in range(-ex, ex + 1) for n in range(-ey, ey + 1)
            if (m / ox) ** 2 + (n / oy) ** 2 - 2 * (m / ox) * (n / oy) * c <= 1 + 1e-9]


@dataclass
class BDD:
    """2x2 block matrix whose blocks are diagonal: [[a, b], [c, d]], each [..., N]."""

    a: torch.Tensor
    b: torch.Tensor
    c: torch.Tensor
    d: torch.Tensor

    def __add__(self, o: "BDD") -> "BDD":
        return BDD(self.a + o.a, self.b + o.b, self.c + o.c, self.d + o.d)

    def __sub__(self, o: "BDD") -> "BDD":
        return BDD(self.a - o.a, self.b - o.b, self.c - o.c, self.d - o.d)

    def scale(self, s) -> "BDD":
        return BDD(self.a * s, self.b * s, self.c * s, self.d * s)

    def matmul_bdd(self, o: "BDD") -> "BDD":
        return BDD(self.a * o.a + self.b * o.c, self.a * o.b + self.b * o.d,
                   self.c * o.a + self.d * o.c, self.c * o.b + self.d * o.d)

    def dense(self) -> torch.Tensor:
        """The full [..., 2N, 2N] matrix."""
        return torch.cat((torch.cat((torch.diag_embed(self.a), torch.diag_embed(self.b)), -1),
                          torch.cat((torch.diag_embed(self.c), torch.diag_embed(self.d)), -1)), -2)

    def inverse(self) -> "BDD":
        det = self.a * self.d - self.b * self.c
        return BDD(self.d / det, -self.b / det, -self.c / det, self.a / det)

    def mh(self) -> "BDD":
        """The conjugate transpose."""
        return BDD(self.a.conj(), self.c.conj(), self.b.conj(), self.d.conj())

    def left(self, x: torch.Tensor) -> torch.Tensor:
        """self @ x for x [..., 2N, k]: a row operation, no matmul."""
        n = self.a.shape[-1]
        x1, x2 = x[..., :n, :], x[..., n:, :]
        return torch.cat((self.a[..., :, None] * x1 + self.b[..., :, None] * x2,
                          self.c[..., :, None] * x1 + self.d[..., :, None] * x2), dim=-2)

    def right(self, x: torch.Tensor) -> torch.Tensor:
        """x @ self for x [..., k, 2N]: a column operation, no matmul."""
        n = self.a.shape[-1]
        x1, x2 = x[..., :, :n], x[..., :, n:]
        return torch.cat((x1 * self.a[..., None, :] + x2 * self.c[..., None, :],
                          x1 * self.b[..., None, :] + x2 * self.d[..., None, :]), dim=-1)


def _kz(eps, kx, ky, continued: bool = False):
    """kz of the orders in a homogeneous medium, outgoing or decaying.  At a real frequency Im kz >= 0.  ``continued``: the analytic
    continuation of that choice to a complex frequency, Re kz + Im kz > 0, with its branch cut where kz^2 is negative imaginary, away from
    the real axis; a leaky order of a resonance at Im w < 0 then has Im kz < 0, a field that grows away from the stack."""
    kz = torch.sqrt(eps - kx ** 2 - ky ** 2)
    if continued:
        return torch.where(kz.real + kz.imag < 0, -kz, kz)
    return torch.where(torch.imag(kz) < 0, torch.conj(kz), kz)


def homogeneous_v(eps, kx, ky, continued: bool = False) -> BDD:
    """torcwa's E-to-H matrix of a homogeneous medium (mu = 1), in BDD form."""
    kz = _kz(eps, kx, ky, continued)
    return BDD(-ky * kx / kz, -kz - ky ** 2 / kz, kz + kx ** 2 / kz, kx * ky / kz)


@dataclass
class SolveGeometry:
    """Batched constants for B solves.  All tensors carry a leading B axis."""

    omega: torch.Tensor          # [B]      complex64, 2*pi*freq
    kx: torch.Tensor             # [B, N]   complex64
    ky: torch.Tensor             # [B, N]
    eps_out: torch.Tensor        # [B]
    lam_index: torch.Tensor      # [B]      int64, which wavelength (for the shared E^-1)
    ray_index: torch.Tensor      # [B]
    nudge: torch.Tensor          # [B]      float64
    vf_inv: BDD                  # free-space V^-1
    vi: BDD                      # input-medium V (admittance for the direct boundary solve)
    sin11: BDD
    sin12: BDD
    sout11: BDD
    sout21: BDD
    e_in: torch.Tensor           # [B, 2N, 2]  source columns for x and y polarisation
    out_phase: torch.Tensor      # [B, 2N]     exp(i w kz_out z_det) for the output-layer field
    vo: BDD                      # output-medium V (for H in the output layer)
    coef: torch.Tensor           # [B, 4, N]   p/s projection x power norm, evanescent zeroed
    phase_x: torch.Tensor | None  # [B, Sx, Ox] exp(i w kx_order x); None on an oblique lattice, which has no detector plane
    phase_y: torch.Tensor | None  # [B, Sy, Oy]
    thickness: float
    orders: tuple[int, int]
    complex_frequency: bool = False  # kx, ky complex: solved at a complex frequency

    def k_transverse(self):
        """(kx, ky) for the layer matrices: real at a real frequency, complex at a complex one."""
        return (self.kx, self.ky) if self.complex_frequency else (self.kx.real, self.ky.real)

    def to(self, cdt) -> "SolveGeometry":
        """The same constants in another complex dtype."""
        def cast(v):
            if isinstance(v, BDD):
                return BDD(cast(v.a), cast(v.b), cast(v.c), cast(v.d))
            return v.to(cdt) if torch.is_tensor(v) and v.is_complex() else v
        return dataclasses.replace(self, **{f.name: cast(getattr(self, f.name)) for f in dataclasses.fields(self)})


def build_geometry(solves, *, orders, detector_samples, period, thickness, detector_z, device,
                   eps_in_fn, eps_out_fn, cdt=torch.complex64, order_list=None, lattice_angle_deg=90.0) -> SolveGeometry:
    """Constants for a list of solves ``(lam_idx, ray_idx, wl_um, theta, phi, nudge)``.

    A ``nudge`` of None solves at the exact frequency, or at (1 + RAYLEIGH_NUDGE) times it when an order of the superstrate or substrate
    sits on its Rayleigh point there; the nudge used is in ``SolveGeometry.nudge``.

    A complex ``wl_um`` is the complex frequency 1 / wl_um, solved without the nudge.  Its in-plane wavevector is real, that of the real part
    of the frequency in the direction (theta, phi), as in S4, so that a pole is a resonance at a real Bloch wavevector; the superstrate and
    substrate take the continued branch of kz (:func:`_kz`).
    ``theta`` is the polar angle in the input medium, ``thickness`` the layer thickness and ``detector_z``
    the depth of the detector plane below the layer (all lengths in um).  ``order_list``: the orders kept, by default the full rectangle."""
    rdt = torch.float64 if cdt == torch.complex128 else torch.float32
    ox, oy = orders
    order_x = torch.arange(-ox, ox + 1, device=device, dtype=torch.int64)
    order_y = torch.arange(-oy, oy + 1, device=device, dtype=torch.int64)
    full = truncated_orders(orders)
    order_list = full if order_list is None else order_list
    order_m, order_n = torch.tensor(order_list, device=device, dtype=torch.int64).unbind(1)
    n_orders = len(order_list)
    plane = lattice_angle_deg == 90
    lx, ly = period
    (b1x, b1y), (_, b2y) = reciprocal(period, lattice_angle_deg)
    ref = n_orders // 2  # the (0, 0) order: n varies fastest, as in torcwa, and the orders come in pairs +-(m, n)

    rows = {k: [] for k in ("omega", "kx", "ky", "eps_out", "eps_in", "kx0", "ky0", "freq")}
    lam_idx, ray_idx, nudges, phis, thetas, complex_rows = [], [], [], [], [], []
    for (li, ri, wl, theta, phi, nudge) in solves:
        cplx = isinstance(wl, complex) and wl.imag != 0
        eps_in = torch.as_tensor(eps_in_fn(wl), dtype=cdt, device=device)
        eps_out = torch.as_tensor(eps_out_fn(wl), dtype=cdt, device=device)
        inc = torch.as_tensor(theta, dtype=cdt, device=device)
        azi = torch.as_tensor(phi, dtype=cdt, device=device)
        n_in = torch.real(torch.sqrt(eps_in))

        def wavevectors(nudge):
            freq = (1.0 / wl) * (1.0 + nudge)
            freq_t = torch.as_tensor(freq, dtype=cdt, device=device)
            kx0 = n_in * torch.sin(inc) * torch.cos(azi)
            ky0 = n_in * torch.sin(inc) * torch.sin(azi)
            if cplx:                                                   # k / w with the real k of Re(w)
                kx0, ky0 = kx0 * (freq.real / freq), ky0 * (freq.real / freq)
            if lattice_angle_deg == 90:
                gx, gy = 1 / (lx * freq_t), 1 / (ly * freq_t)
                ky = ky0 + order_n * gy
            else:
                gx, gy = b1x / freq_t, b2y / freq_t
                ky = ky0 + (order_m * (b1y / freq_t) + order_n * gy)
            return freq, freq_t, kx0, ky0, gx, gy, kx0 + order_m * gx, ky

        if cplx:
            nudge = 0.0
        elif nudge is None:                                            # exact frequency unless an order grazes a half-space
            *_, kx, ky = wavevectors(0.0)
            k2 = kx * kx + ky * ky
            grazing = min(float((eps_in - k2).abs().min()), float((eps_out - k2).abs().min())) < RAYLEIGH_TOL
            nudge = RAYLEIGH_NUDGE if grazing else 0.0
        freq, freq_t, kx0, ky0, gx, gy, kx, ky = wavevectors(nudge)
        rows["omega"].append(torch.as_tensor(2 * math.pi * freq, dtype=cdt, device=device))
        rows["kx"].append(kx)
        rows["ky"].append(ky)
        rows["eps_out"].append(eps_out)
        rows["eps_in"].append(eps_in)
        rows["kx0"].append(kx0 + order_x * gx)
        rows["ky0"].append(ky0 + order_y * gy)
        rows["freq"].append(freq_t)
        lam_idx.append(li)
        ray_idx.append(ri)
        nudges.append(nudge)
        phis.append(phi)
        thetas.append(theta)
        complex_rows.append(cplx)

    omega = torch.stack(rows["omega"])
    kx = torch.stack(rows["kx"])
    ky = torch.stack(rows["ky"])
    eps_out = torch.stack(rows["eps_out"])
    eps_in = torch.stack(rows["eps_in"])
    kx_axis = torch.stack(rows["kx0"])          # [B, Ox]
    ky_axis = torch.stack(rows["ky0"])          # [B, Oy]

    continued = any(complex_rows)
    one = torch.ones_like(eps_in)
    vf = homogeneous_v(one[:, None], kx, ky, continued)
    vi = homogeneous_v(eps_in[:, None], kx, ky, continued)
    vo = homogeneous_v(eps_out[:, None], kx, ky, continued)

    # input layer S-matrix (torcwa _kvectors, 'Sin')
    t1 = (vf + vi).inverse()
    t2 = vf - vi
    sin11 = t1.matmul_bdd(vi).scale(2)
    sin12 = t1.matmul_bdd(t2)                   # Rb S12 = +Vtmp1 Vtmp2
    # output layer S-matrix (torcwa _kvectors, 'Sout')
    t1o = (vf + vo).inverse()
    t2o = vf - vo
    sout11 = t1o.matmul_bdd(vf).scale(2)
    sout21 = t1o.matmul_bdd(t2o)                # Rf S21 = +Vtmp1 Vtmp2

    # source vectors (torcwa source_fourier, notation 'ps', forward, order (0,0))
    kt = torch.sqrt(kx ** 2 + ky ** 2)
    kz_in_real = torch.abs(torch.real(torch.sqrt(eps_in[:, None] - kx ** 2 - ky ** 2)))
    inc_in = torch.atan2(torch.real(kt), kz_in_real)
    azi_all = torch.atan2(torch.real(ky), torch.real(kx))
    B = kx.shape[0]
    e_in = torch.zeros((B, 2 * n_orders, 2), dtype=cdt, device=device)
    for b in range(B):
        phi = phis[b]
        for p, (ap, as_) in enumerate(((math.cos(phi), -math.sin(phi)), (math.sin(phi), math.cos(phi)))):
            ci = torch.cos(inc_in[b, ref]) if not complex_rows[b] else math.cos(thetas[b])     # at a complex frequency: the direction at Re(w)
            az = azi_all[b, ref] if thetas[b] != 0 and not complex_rows[b] else torch.as_tensor(phi, dtype=azi_all.dtype, device=device)   # atan2(0, 0) loses the azimuth at normal incidence
            e_in[b, ref, p] = ap * ci * torch.cos(az) + as_ * (-torch.sin(az))
            e_in[b, ref + n_orders, p] = ap * ci * torch.sin(az) + as_ * torch.cos(az)

    # output-layer field phase (torcwa field_xy, layer_num == layer_N, forward)
    kz_out_field = _kz(eps_out[:, None], kx, ky, continued)
    zph = torch.exp(1j * omega[:, None] * kz_out_field * float(detector_z))
    out_phase = torch.cat((zph, zph), dim=-1)

    # transmitted-power coefficients (torcwa S_parameters 'ps', forward transmission, power_norm)
    evanescent = 1e-3
    kz_out_c = torch.sqrt(eps_out[:, None] - kx ** 2 - ky ** 2)
    order_evan = torch.abs(torch.real(kz_out_c) / torch.imag(kz_out_c)) < evanescent
    order_kz = torch.abs(torch.real(kz_out_c))
    order_inc = torch.atan2(torch.real(kt), order_kz)
    order_azi = azi_all
    kz_in_c = torch.sqrt(eps_in[:, None] - kx ** 2 - ky ** 2)
    in_evan = torch.abs(torch.real(kz_in_c) / torch.imag(kz_in_c)) < evanescent
    kz_in_norm = torch.where(in_evan, torch.zeros_like(kz_in_c.real), torch.real(kz_in_c))
    kz_out_norm = torch.where(order_evan, torch.abs(torch.real(kz_out_c)), torch.real(kz_out_c))
    norm = torch.sqrt(kz_out_norm / kz_in_norm[:, ref:ref + 1])
    cos_i = torch.cos(order_inc)
    cp_x = torch.cos(order_azi) / cos_i
    cp_y = torch.sin(order_azi) / cos_i
    cs_x = -torch.sin(order_azi)
    cs_y = torch.cos(order_azi)
    coef = torch.stack((cp_x, cp_y, cs_x, cs_y), dim=1) * norm[:, None, :]
    coef = torch.where(order_evan[:, None, :], torch.zeros_like(coef), coef)
    coef = torch.nan_to_num(coef, nan=0.0, posinf=0.0, neginf=0.0).to(cdt)

    # separable detector synthesis
    sx, sy = detector_samples
    ax = (torch.arange(sx, device=device, dtype=rdt) + 0.5) * (lx / sx)
    ay = (torch.arange(sy, device=device, dtype=rdt) + 0.5) * (ly / sy)
    phase_x = torch.exp(1j * omega[:, None, None] * kx_axis[:, None, :] * ax[None, :, None]) if plane else None
    phase_y = torch.exp(1j * omega[:, None, None] * ky_axis[:, None, :] * ay[None, :, None]) if plane else None

    return SolveGeometry(
        omega=omega, kx=kx, ky=ky, eps_out=eps_out,
        lam_index=torch.as_tensor(lam_idx, device=device),
        ray_index=torch.as_tensor(ray_idx, device=device),
        nudge=torch.as_tensor(nudges, dtype=torch.float64),
        vf_inv=vf.inverse(), vi=vi, sin11=sin11, sin12=sin12, sout11=sout11, sout21=sout21,
        e_in=e_in, out_phase=out_phase, vo=vo, coef=coef,
        phase_x=phase_x, phase_y=phase_y,
        thickness=float(thickness), orders=orders, complex_frequency=continued,
    )
