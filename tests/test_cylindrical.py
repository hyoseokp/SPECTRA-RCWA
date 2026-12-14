"""Cylindrical RCWA (spectra_rcwa.cylindrical): the Cartesian limit, passive absorbers, the class split and a uniform slab."""
import cmath
import math

import torch

from spectra_rcwa import cylindrical as cy
from spectra_rcwa.forward import RCWAForward, Ray, Stack

WL_NM, N1, N2, N3, D = 550.0, 1.0, 2.0, 1.46, 0.3


def airy(theta_deg, pol):
    """Transmission of the tangential electric field through the slab N1 / N2 (thickness D) / N3."""
    k0 = 2 * math.pi / (WL_NM / 1000)
    kt = N1 * math.sin(math.radians(theta_deg))
    kz = [cmath.sqrt(n * n - kt * kt) for n in (N1, N2, N3)]
    y = kz if pol == "s" else [n * n / k for n, k in zip((N1, N2, N3), kz)]
    r12, r23 = (y[0] - y[1]) / (y[0] + y[1]), (y[1] - y[2]) / (y[1] + y[2])
    ph = cmath.exp(1j * k0 * kz[1] * D)
    return (2 * y[0] / (y[0] + y[1])) * (2 * y[1] / (y[1] + y[2])) * ph / (1 + r12 * r23 * ph * ph)


def test_cartesian_limit():
    """At R0 = 1e7 um without absorbers the sector is a crossed grating: the order amplitudes of RCWAForward, to the curvature W / R0."""
    torch.manual_seed(0)
    w, lam, nx, ny, mx, my, d = 1.5, 1.2, 24, 20, 4, 3, 0.25
    n_fold = round(2 * math.pi * 1e7 / lam)
    r0 = n_fold * lam / (2 * math.pi)
    q = round(math.sin(math.radians(20)) * 2 * math.pi * r0 / (WL_NM / 1000))
    theta = math.asin(q * (WL_NM / 1000) / (2 * math.pi * r0))
    dens = (torch.rand(nx // 4, ny // 4) > 0.5).double().repeat_interleave(4, 0).repeat_interleave(4, 1)
    sec = cy.Sector(r_left_um=r0 - w / 2, width_um=w, n_fold=n_fold, nx=nx, ny=ny, orders=(mx, my), pml_um=0.01, pml_loss=0.0)
    n = sec.n_orders
    inc = torch.zeros(1, 2 * n, 2, dtype=torch.complex128)
    inc[0, n // 2, 0] = 1.0                                       # E_x: RCWAForward's first column at azimuth 90 degrees
    inc[0, n // 2 + n, 1] = math.cos(theta)                       # p
    sol = cy.solve(2.1 + 1.9 * dens, sector=sec, wavelength_nm=WL_NM, thickness_um=d, eps_in=1.0, eps_out=2.13, classes=[q], incident=inc)
    st = Stack(period_um=(w, lam), thickness_um=d, density_shape=(nx, ny), fourier_orders=(mx, my), eps_design=4.0, eps_fill=2.1,
               eps_out=2.13)
    fw = RCWAForward(stack=st, rays=[Ray(theta, math.pi / 2, 1.0)], wavelengths_nm=[WL_NM], device="cpu", dtype=torch.complex128)
    with torch.no_grad():
        t, r = fw.amplitudes([(dens, d)])
    m = torch.arange(-mx, mx + 1).repeat_interleave(2 * my + 1).double()
    p = torch.arange(-my, my + 1).repeat(2 * mx + 1).double()
    shift = torch.exp(1j * math.pi * (m / nx + p / ny)).repeat(2)[:, None]       # cell centres here, cell corners there
    assert (sol.transmitted[0] * shift - t[0]).abs().max() < 1e-5
    assert (sol.reflected[0] * shift - r[0]).abs().max() < 1e-5


def test_absorbers_are_passive():
    """No order of a half-space in the window grows: Im kz^2 >= 0 (an exact r~ in the metric at the inner absorber made gain modes)."""
    sec = cy.Sector(r_left_um=2.0, width_um=6.0, n_fold=8, nx=72, ny=16, orders=(16, 3), pml_um=1.5)
    kx, ky = sec.k(WL_NM / 1000, [0, 3])
    p, q = cy.layer_matrices(1.0, sec, WL_NM / 1000, kx, ky)
    assert torch.linalg.eigvals(p @ q).imag.min() > -1e-9


def test_class_split_rebuilds_the_plane_wave():
    sec = cy.Sector(r_left_um=3.0, width_um=8.0, n_fold=8, nx=72, ny=32, orders=(16, 6), pml_um=2.0)
    wl, th, az = WL_NM / 1000, 20.0, 30.0
    classes, inc = cy.plane_wave_classes(sec, wl, 1.0, th, az, "s")
    assert len(classes) == 8
    r = torch.linspace(5.5, 8.5, 5, dtype=torch.float64)
    phi = torch.linspace(0, 2 * math.pi, 17, dtype=torch.float64)[:-1]
    er = ep = 0
    for b, q in enumerate(classes):
        a = cy.to_samples(inc[b, :, 0], sec, q, x=r - sec.r_left_um, phi=phi)
        er, ep = er + a[0], ep + a[1]
    k = 2 * math.pi / wl * math.sin(math.radians(th))
    a = math.radians(az)
    e = torch.exp(1j * k * r[:, None] * torch.cos(phi[None, :] - a))
    assert (er - e * (-math.sin(a) * torch.cos(phi) + math.cos(a) * torch.sin(phi))).abs().max() < 2e-3
    assert (ep - e * (math.sin(a) * torch.sin(phi) + math.cos(a) * torch.cos(phi))).abs().max() < 2e-3
    _, normal = cy.plane_wave_classes(sec, wl, 1.0, 0.0, 0.0, "p")
    assert normal.shape[0] == 2                                            # classes 1 and -1 only


def test_uniform_slab_class():
    """One angular class of an oblique plane wave (a sum of conical waves of one kz) through a uniform slab is multiplied by the Airy
    transmission of its polarization, at 7 um from the axis where the curvature terms are large."""
    sec = cy.Sector(r_left_um=3.0, width_um=8.0, n_fold=8, nx=72, ny=32, orders=(16, 6), pml_um=2.0)
    wl = WL_NM / 1000
    for pol in ("s", "p"):
        classes, inc = cy.plane_wave_classes(sec, wl, N1, 20.0, 30.0, pol, classes=[2])
        sol = cy.solve(N2 ** 2, sector=sec, wavelength_nm=WL_NM, thickness_um=D, eps_in=N1 ** 2, eps_out=N3 ** 2, classes=classes,
                       incident=inc, factorization="li")
        x = torch.linspace(3.0, 5.0, 5, dtype=torch.float64)
        got, ref = cy.to_samples(sol.transmitted[0, :, 0], sec, 2, x=x), cy.to_samples(inc[0, :, 0], sec, 2, x=x)
        scale = max(float(ref[0].abs().max()), float(ref[1].abs().max()))
        err = max(float((g - airy(20.0, pol) * f).abs().max()) for g, f in zip(got, ref)) / scale
        assert err < 1e-2, (pol, err)


def test_inverse_rule_of_a_ring_pattern():
    """For a permittivity that depends on r only, Li's rule across x is the inverse of the 1D product matrix of 1 / eps, the same on every
    angular order."""
    sec = cy.Sector(r_left_um=3.0, width_um=4.0, n_fold=8, nx=40, ny=12, orders=(6, 2), pml_um=1.0)
    f = torch.where(torch.remainder(sec.x(), 0.7) < 0.3, 4.0, 1.0).double()[:, None].expand(-1, sec.ny)
    li = cy.toeplitz_inverse_rule(f, sec, 0).reshape(13, 5, 13, 5)
    one_d = torch.linalg.inv(cy.toeplitz((1 / f).to(torch.complex128), sec).reshape(13, 5, 13, 5)[:, 0, :, 0])
    for p in range(5):
        assert (li[:, p, :, p] - one_d).abs().max() < 1e-10
    assert li[:, 0, :, 1].abs().max() < 1e-12


def test_half_space_root_matches_an_eigendecomposition():
    sec = cy.Sector(r_left_um=2.0, width_um=6.0, n_fold=8, nx=72, ny=16, orders=(12, 3), pml_um=1.5)
    kx, ky = sec.k(WL_NM / 1000, [2])
    p, q = cy.layer_matrices(2.13, sec, WL_NM / 1000, kx, ky)
    lam, vec = torch.linalg.eig(p @ q)
    kz = torch.sqrt(lam)
    kz = torch.where(kz.imag < 0, -kz, kz)
    ref = vec @ torch.diag_embed(kz) @ torch.linalg.inv(vec)
    _, gam = cy.admittance(2.13, sec, WL_NM / 1000, kx, ky)
    assert (gam - ref).abs().max() < 1e-10 * ref.abs().max()


def test_one_fold_and_input_checks():
    import pytest
    sec = cy.Sector(r_left_um=3.0, width_um=6.0, n_fold=1, nx=40, ny=8, orders=(6, 1), pml_um=1.5)
    classes, _ = cy.plane_wave_classes(sec, WL_NM / 1000, 1.0, 0.0, 0.0, "p")
    assert classes == [0]
    with pytest.raises(ValueError):
        cy.Sector(r_left_um=3.0, width_um=6.0, n_fold=8, nx=40, ny=8, orders=(6, 1), pml_um=0.0)
    with pytest.raises(ValueError):
        next(cy.band(lambda r, phi: torch.ones(len(r), len(phi)), n_fold=8, r_in_um=1.0, r_out_um=4.0, wavelength_nm=WL_NM,
                     thickness_um=D, eps_in=1.0, eps_out=1.0, pml_um=2.0))
    sec = cy.Sector(r_left_um=3.0, width_um=8.0, n_fold=8, nx=72, ny=32, orders=(16, 6), pml_um=2.0)
    with pytest.raises(ValueError):
        cy.solve(2.0, sector=sec, wavelength_nm=WL_NM, thickness_um=D, eps_in=1.0, eps_out=1.0, classes=[1, 9],
                 incident=torch.zeros(2, 2 * sec.n_orders, 1, dtype=torch.complex128))
