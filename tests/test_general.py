"""Diffraction efficiencies, a rectangular cell with unequal orders, a layer index above the largest
transverse wave vector, the checks on the arguments, chunks and several stacks, and the energy guard."""
import dataclasses
import math
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

import spectra_rcwa.forward as F
from conftest import rel, tiny_density, tiny_stack
from spectra_rcwa import DEFAULT, REFERENCE_C128, RCWAForward, Ray, SolverConfig, Stack, shifted_disk_pupil
from spectra_rcwa import lapack
from spectra_rcwa.multilayer import MultiLayerForward

RAYS = shifted_disk_pupil(numerical_aperture=0.3, chief_ray_angle_deg=2.5, chief_ray_azimuth_deg=22.5, radial_order=1, azimuth_count=2)
WL = (450.0, 540.0, 640.0)


def _make(stack, cfg=DEFAULT, dtype=torch.complex128, cls=RCWAForward, rays=RAYS, wl=WL, **kw):
    return cls(stack=stack, rays=rays, wavelengths_nm=wl, device="cpu", dtype=dtype, config=cfg, **kw)


def _grad(fwd, rho):
    r = rho.to(torch.float64 if fwd.cdt == torch.complex128 else torch.float32).requires_grad_(True)
    tabs = fwd.response(r)
    value = (tabs * torch.linspace(-1.0, 1.0, tabs.numel(), dtype=torch.float64).reshape(tabs.shape)).sum()
    return torch.autograd.grad(value, r)[0].double()


def test_efficiencies_conserve_energy():
    rho = tiny_density()
    fwd = _make(tiny_stack())
    t, r = fwd.efficiencies([(rho, 0.6)])
    assert t.shape == (len(fwd.solve_spec), fwd.n_orders, 2) and r.shape == t.shape
    assert float((t.sum(1) + r.sum(1) - 1).abs().max()) < 1e-11
    g = fwd._solves(0, None)
    assert rel(t.sum(1), fwd._wells(fwd.stack_field([(rho, 0.6)]), g)[1]) < 1e-11       # the transmission the wells are scaled with
    absorbing = _make(dataclasses.replace(tiny_stack(), eps_design=(4.14 + 0.034j) ** 2))
    t, r = absorbing.efficiencies([(rho, 0.6)])
    assert float((t.sum(1) + r.sum(1)).max()) < 1 - 1e-3


def test_efficiencies_of_a_slab_against_airy():
    n1, n2, n3, d, wl = 1.0, 2.0, 1.46, 0.37, 0.54
    stack = Stack(period_um=(1.2, 1.2), thickness_um=d, density_shape=(16, 16), fourier_orders=(2, 2), eps_design=n2 ** 2, eps_fill=1.0, eps_in=n1 ** 2,
                  eps_out=n3 ** 2, detector_samples=(8, 8), rayleigh_nudge=0.0)
    fwd = _make(stack, rays=(Ray(0.0, 0.0, 1.0),), wl=(wl * 1000,))
    t, r = fwd.efficiencies([(torch.ones(16, 16, dtype=torch.float64), d)])
    r12, r23, ph = (n1 - n2) / (n1 + n2), (n2 - n3) / (n2 + n3), np.exp(2j * np.pi * n2 * d / wl)
    r_slab = abs((r12 + r23 * ph ** 2) / (1 + r12 * r23 * ph ** 2)) ** 2
    zeroth = fwd.n_orders // 2
    assert float((r[0, zeroth] - r_slab).abs().max()) < 1e-8 and float((t[0, zeroth] - (1 - r_slab)).abs().max()) < 1e-8
    assert float(t.sum()) - float(t[0, zeroth].sum()) < 1e-12 and float(r.sum()) - float(r[0, zeroth].sum()) < 1e-12


def test_rectangular_cell_and_unequal_orders():
    stack = Stack(period_um=(1.6, 1.0), thickness_um=0.5, density_shape=(20, 12), fourier_orders=(3, 2), eps_design=lambda wl: (2.0 + 0.01 / wl ** 2) ** 2,
                  eps_out=1.46 ** 2, detector_z_um=0.9, detector_samples=(8, 6))
    rho = tiny_density((20, 12))
    fwd = _make(stack)
    assert rel(fwd.response(rho), _make(stack, REFERENCE_C128).response(rho)) < 1e-9
    t, r = fwd.efficiencies([(rho, 0.5)])
    assert float((t.sum(1) + r.sum(1) - 1).abs().max()) < 1e-11
    grad = _grad(fwd, rho)
    assert rel(grad, _grad(_make(stack, DEFAULT.replace(handwritten_backward=False)), rho)) < 1e-9
    assert rel(_grad(_make(stack, dtype=torch.complex64), rho), grad) < 1e-4
    line = Stack(period_um=(1.2, 1.2), thickness_um=0.4, density_shape=(24, 1), fourier_orders=(5, 0), eps_design=4.0, eps_out=1.46 ** 2, detector_samples=(8, 8))
    wide = dataclasses.replace(line, density_shape=(24, 4))
    grating = tiny_density((24, 1))
    assert rel(_make(line).response(grating), _make(wide).response(grating.expand(24, 4).contiguous())) < 1e-11


@pytest.mark.parametrize("orders, eps, thickness", [((1, 1), 17.1 + 0.28j, 0.6), ((0, 0), 12.0, 0.6), ((2, 2), 17.1 + 0.28j, 0.6)])
@pytest.mark.parametrize("route", [DEFAULT.replace(block_from_steps=10 ** 6), DEFAULT.replace(block_from_steps=1)])
def test_adjoint_with_an_index_above_the_largest_wave_vector(orders, eps, thickness, route):
    """The fields of such a layer turn faster than its orders decay, and the steps and the quadrature of the adjoint integral have to follow that."""
    stack = dataclasses.replace(tiny_stack(orders=orders), eps_design=eps, thickness_um=thickness)
    rho = tiny_density()
    ref = _grad(_make(stack, route.replace(handwritten_backward=False)), rho)
    assert rel(_grad(_make(stack, route), rho), ref) < 1e-9
    assert rel(_grad(_make(stack, route, torch.complex64), rho), ref) < 1e-4


def test_arguments_are_checked():
    base = dict(period_um=(1.2, 1.2), thickness_um=0.6, density_shape=(16, 16), fourier_orders=(2, 2), eps_design=4.0)
    for bad in (dict(density_shape=(8, 16)), dict(fourier_orders=2), dict(period_um=2.0), dict(detector_samples=(9, 9)), dict(period_um=(1.2, -1.0))):
        with pytest.raises(ValueError):
            Stack(**{**base, **bad})
    for bad in (dict(adjoint_nodes=5), dict(max_step_phase=0.0), dict(cos_degree=0)):
        with pytest.raises(ValueError):
            SolverConfig(**bad)
    with pytest.raises(ValueError):
        Ray(-0.1, 0.0, 1.0)
    with pytest.raises(ValueError, match="gain"):
        _make(Stack(**{**base, "eps_design": (2.0 - 0.3j) ** 2}))
    with pytest.raises(ValueError, match="lossless"):
        _make(Stack(**{**base, "eps_in": (1.5 + 0.1j) ** 2}))
    with pytest.raises(ValueError):
        _make(Stack(**base), dtype=torch.float32)
    assert _make(Stack(**base), wl=540.0).response(tiny_density()).shape == (4, 1)


def test_chunks_and_several_stacks():
    rho = torch.stack((tiny_density(grey=False).flip(0) * 0.7 + 0.15, tiny_density()))
    whole = _make(tiny_stack(), cls=MultiLayerForward, thicknesses_um=(0.3, 0.4))
    parts = _make(tiny_stack(), cls=MultiLayerForward, thicknesses_um=(0.3, 0.4), chunk=2)
    assert rel(parts.response(rho), whole.response(rho)) < 1e-12
    assert rel(_grad(parts, rho), _grad(whole, rho)) < 1e-11
    both = whole.responses(torch.stack((rho, rho.flip(0))))
    assert rel(both[0], whole.response(rho)) < 1e-13 and rel(both[1], whole.response(rho.flip(0))) < 1e-13
    with pytest.raises(ValueError):
        whole.responses(rho)


def test_stored_block_with_any_number_as_thickness():
    rho = tiny_density()
    fwd = _make(tiny_stack(), cls=MultiLayerForward, thicknesses_um=(0.3, 0.4))
    with torch.no_grad():
        block = fwd.layer_block(rho, 0.4)
        ref = fwd.stack_field([(rho, 0.3), block])
        for d in (np.float64(0.3), torch.tensor(0.3, dtype=torch.float64)):
            assert rel(fwd.stack_field([(rho, d), block]), ref) < 1e-12


def test_normal_incidence_columns_are_x_and_y():
    fwd = _make(tiny_stack(), rays=(Ray(0.0, math.radians(30.0), 1.0),), wl=(540.0,))
    e_in, n = fwd._solves(0, None).e_in[0], fwd.n_orders
    columns = torch.stack((e_in[n // 2], e_in[n // 2 + n]))            # (Ex, Ey) of the zeroth order, one column per polarisation
    assert float((columns - torch.eye(2, dtype=columns.dtype)).abs().max()) < 1e-12


def test_energy_guard_retries_a_failed_solve(monkeypatch):
    """A solve that fails the energy check is solved again at the first retry nudge (at wavelength = period / 2, a Rayleigh point)."""
    rho = tiny_density()
    fwd = _make(tiny_stack(), rays=(Ray(0.0, 0.0, 1.0),), wl=(600.0,))
    ref = fwd.response(rho)
    run, calls = fwd._run, []

    def flagged(pairs, nudges, e_all, einv_all, strict=True):
        wells, trans = run(pairs, nudges, e_all, einv_all, strict)
        calls.append(tuple(nudges))
        if len(calls) == 1:
            trans = trans.clone()
            trans[0, 0] = 1.5                                          # the main solve fails the energy check
        return wells, trans

    monkeypatch.setattr(fwd, "_run", flagged)
    out = fwd.response(rho)
    assert fwd.guard_events and fwd.guard_events[0]["nudge_used"] == F.ENERGY_GUARD_RETRY_NUDGES[0]
    assert rel(out, ref) < 1e-2                                       # another frequency next to a Rayleigh point


def _after_set_num_threads():
    gen = torch.Generator().manual_seed(0)
    a = torch.randn(3, 160, 160, dtype=torch.complex128, generator=gen) + 160 * torch.eye(160)
    b = torch.randn(3, 160, 2, dtype=torch.complex128, generator=gen)
    rho = tiny_density((24, 24))
    fwd = _make(dataclasses.replace(tiny_stack(), density_shape=(24, 24), fourier_orders=(4, 4)))        # matrices of 162
    torch.set_num_threads(1)
    inverse, value, gradient = torch.linalg.inv(a), fwd.response(rho), _grad(fwd, rho)
    torch.set_num_threads(4)
    assert rel(lapack.inv(a), inverse) < 1e-12 and rel(lapack.inv_unchecked(a), inverse) < 1e-12
    assert rel(lapack.solve(a, b), inverse @ b) < 1e-12
    assert rel(fwd.response(rho), value) < 1e-10 and rel(_grad(fwd, rho), gradient) < 1e-8


def test_large_matrices_after_set_num_threads():
    """After set_num_threads, torch with MKL on Windows is wrong in the batched LU of matrices of 150 and more (spectra_rcwa.lapack).
    In a process of its own: set_num_threads cannot be taken back, and the other tests compare with torch.linalg."""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    subprocess.run([sys.executable, "-c", "import test_general; test_general._after_set_num_threads()"], check=True, env=env)


def test_exact_frequency_and_rayleigh_point():
    stack = Stack(period_um=(0.5, 0.5), thickness_um=0.3, density_shape=(16, 16), fourier_orders=(2, 2), eps_design=4.0, eps_out=2.25)
    fwd = _make(stack, rays=(Ray(0.0, 0.0, 1.0),), wl=(620.0, 500.0))         # 500 nm at normal incidence: orders (+-1, 0) graze the superstrate
    g = fwd._solves(0, None)
    assert g.nudge.tolist() == [0.0, 0.0]
    assert float(g.omega[0].real) == 2 * math.pi * (1 / 0.62)                  # the exact 2 pi / wavelength
    rho = tiny_density()
    t, r = fwd.efficiencies([(rho, 0.3)])
    assert bool(torch.isfinite(t).all()) and float((t.sum(1) + r.sum(1) - 1).abs().max()) < 1e-11
    side = [_make(stack, rays=(Ray(0.0, 0.0, 1.0),), wl=(500.0 * (1 + e),)).efficiencies([(rho, 0.3)])[0][0] for e in (-1e-12, 1e-12)]
    assert all(float((t[1] - x).abs().max()) < 1e-5 for x in side)             # the limit from both sides of the Rayleigh point
    on = _make(stack, rays=(Ray(0.0, 0.0, 1.0),), wl=(500.0,))
    weights = torch.linspace(-1.0, 1.0, 4, dtype=torch.float64)[:, None]
    r_ = rho.clone().requires_grad_(True)
    value = (on.response(r_) * weights).sum()
    grad = torch.autograd.grad(value, r_)[0]
    v = torch.randn(rho.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(3))
    v, h = v / v.norm(), 1e-5
    with torch.no_grad():
        fd = float(((on.response(rho + h * v) - on.response(rho - h * v)) * weights).sum() / (2 * h))
    assert abs(float((grad * v).sum()) - fd) < 1e-6 * max(abs(fd), 1e-3)


@pytest.mark.parametrize("built_with, version, selected", [(True, "2.10.0+cu130", ["magma"]), (False, "2.10.0+cu130", []), (True, "2.11.0+cu130", [])])
def test_magma_is_selected_only_where_it_is_right(built_with, version, selected, monkeypatch):
    """Selecting it raises in a torch built without it, as the CUDA wheels for Arm, and breaks torch.linalg.svd on CUDA in torch 2.11 to 2.16."""
    calls, fwd = [], _make(tiny_stack())
    monkeypatch.setattr(torch.cuda, "has_magma", built_with)
    monkeypatch.setattr(torch, "__version__", version)
    monkeypatch.setattr(torch.backends.cuda, "preferred_linalg_library", calls.append)
    fwd.device = torch.device("cuda")
    fwd._prepare()
    assert calls == selected


def test_permittivity_matrices():
    stack = tiny_stack()
    fwd = _make(stack, rays=RAYS[:2])
    rho = tiny_density()
    eps_d, eps_f = (F._eps(stack.eps_design, w / 1000) for w in fwd.wavelengths_nm), (F._eps(stack.eps_fill, w / 1000) for w in fwd.wavelengths_nm)
    maps = torch.stack([f + rho.to(torch.complex128) * (d - f) for d, f in zip(eps_d, eps_f)])
    t0, r0 = fwd.efficiencies([(rho, 0.6)])
    t1, r1 = fwd.efficiencies([(fwd.permittivity_matrices(maps), 0.6)])         # the same layer given by its permittivity map
    assert rel(t1, t0) < 1e-12 and rel(r1, r0) < 1e-12
    three = torch.full(stack.density_shape, 2.25, dtype=torch.complex128)
    three[: three.shape[0] // 2] = 4.0
    three[:, : three.shape[1] // 3] = (2.0 + 0.05j) ** 2                         # three materials, one absorbing, the same at every wavelength
    t, r = fwd.efficiencies([(fwd.permittivity_matrices(three), 0.3), (rho, 0.6)])
    loss = 1 - t.sum(1) - r.sum(1)
    assert float(loss.min()) > 0 and float(loss.max()) < 1
    with pytest.raises(ValueError):
        fwd.permittivity_matrices(three[:-1])
