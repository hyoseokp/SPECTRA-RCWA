"""Anisotropic layers: uniform slabs against Berreman's 4 x 4 method, patterned layers against modal RCWA with the eigenvectors of the 4N matrix,
the isotropic route, convergence in the orders, and gradients against autograd and central differences, also at an order at cutoff in the layer."""
import math

import numpy as np
import pytest
import torch

from aniso_reference import berreman, eig_field, rotated
from conftest import rel, requires_cuda
from spectra_rcwa import DEFAULT, ColorRouterForward, Ray, Stack, anisotropy
from spectra_rcwa import problem as P

BIAXIAL = np.diag([2.0, 2.6, 3.3]).astype(complex)
IN_PLANE = rotated(BIAXIAL, 0.0, 0.5)                                # turned about z: no xz, yz parts, the 2N route
FULL = rotated(BIAXIAL, 0.8, 0.5)                                    # tilted out of the plane: the 4N route
LOSSY = rotated(np.diag([2.2 + 0.1j, 2.5, 3.0 + 0.05j]), 1.1, -0.3)
FILL = np.diag([1.5, 1.2, 1.1]).astype(complex)
CUTOFF = {"in_plane": 614.9906873029662, "full": 530.9840368600095}  # an order of the layer at cutoff: an eigenvalue of M^2 below 1e-13
TENSORS = {"in_plane": IN_PLANE, "full": FULL}


def _slab_forward(eps, d, theta, phi, n_in=1.0, n_out=1.5):
    st = Stack(period_um=(0.4, 0.4), thickness_um=d, density_shape=(1, 1), fourier_orders=(0, 0), eps_design=eps, eps_fill=1.0,
               eps_in=n_in ** 2, eps_out=n_out ** 2, rayleigh_nudge=0.0)
    return ColorRouterForward(stack=st, rays=[Ray(math.radians(theta), math.radians(phi), 1.0)], wavelengths_nm=[633.0],
                              dtype=torch.complex128, device="cpu")


@pytest.mark.parametrize("name, eps", [("diagonal", BIAXIAL), ("in-plane", IN_PLANE), ("full", FULL), ("full, lossy", LOSSY)])
@pytest.mark.parametrize("d", [0.05, 0.4, 6.0])
@pytest.mark.parametrize("theta, phi", [(0.0, 0.0), (35.0, 0.0), (35.0, 40.0)])
def test_uniform_slab_against_berreman(name, eps, d, theta, phi):
    fwd = _slab_forward(eps, d, theta, phi)
    t, r = P._efficiencies_ps(fwd, [(torch.ones(1, 1, dtype=torch.float64), d)])      # p and s incidence
    tb, rb = berreman([(eps, d)], 1.0, 1.5, 0.633, math.radians(theta), math.radians(phi))
    assert np.abs(t[0, 0].numpy() - tb).max() < 1e-12 and np.abs(r[0, 0].numpy() - rb).max() < 1e-12


def test_two_slabs_against_berreman():
    """A full tensor over a lossy one given as a stored block of another forward."""
    fwd = _slab_forward(FULL, 0.7, 30.0, 25.0)
    other = _slab_forward(LOSSY, 0.3, 30.0, 25.0)
    one = torch.ones(1, 1, dtype=torch.float64)
    t, r = P._efficiencies_ps(fwd, [(one, 0.7), other.layer_block(one, 0.3)])
    tb, rb = berreman([(FULL, 0.7), (LOSSY, 0.3)], 1.0, 1.5, 0.633, math.radians(30.0), math.radians(25.0))
    assert np.abs(t[0, 0].numpy() - tb).max() < 1e-12 and np.abs(r[0, 0].numpy() - rb).max() < 1e-12


def _forward(eps, fill=1.0, orders=(3, 3), shape=(32, 30), cfg=DEFAULT, dtype=torch.complex128, device="cpu", wavelengths=(600.0, 450.0), nudge=1e-4):
    st = Stack(period_um=(0.5, 0.45), thickness_um=0.3, density_shape=shape, fourier_orders=orders, eps_design=eps, eps_fill=fill,
               eps_in=1.0, eps_out=1.5 ** 2, rayleigh_nudge=nudge)
    return ColorRouterForward(stack=st, rays=[Ray(math.radians(15.0), math.radians(20.0), 1.0)], wavelengths_nm=list(wavelengths), dtype=dtype,
                              device=device, config=cfg)


def _density(shape):
    x, y = (torch.arange(shape[0]) / shape[0])[:, None], (torch.arange(shape[1]) / shape[1])[None, :]
    return 0.2 + 0.7 * (((x - 0.5) ** 2 + (y - 0.45) ** 2 < 0.09) | (x < 0.2)).double()


def test_isotropic_tensor_is_the_isotropic_route():
    rho = _density((32, 30))
    a, b = _forward(4.0 * np.eye(3)), _forward(4.0)
    assert a.anisotropy is None
    ta, ra = a.efficiencies([(rho, 0.4)])
    tb, rb = b.efficiencies([(rho, 0.4)])
    assert torch.equal(ta, tb) and torch.equal(ra, rb)


@pytest.mark.parametrize("orders, shape", [((3, 3), (32, 30)), ((6, 0), (64, 1))], ids=["crossed, Laurent", "1D, Li"])
@pytest.mark.parametrize("part", [(0, 1), (0, 2)], ids=["in-plane", "full"])
def test_nearly_isotropic_tensor_against_the_isotropic_route(orders, shape, part):
    """Li's rule for anisotropic media reduces to the isotropic rules, and the 2N and 4N routes to the isotropic one."""
    eps = 4.0 * np.eye(3, dtype=complex)
    eps[part] = eps[part[::-1]] = 1e-9
    rho = _density(shape)
    fwd = _forward(eps, orders=orders, shape=shape)
    assert fwd.anisotropy == ("in_plane" if part == (0, 1) else "full")
    ta, ra = fwd.efficiencies([(rho, 0.4)])
    tb, rb = _forward(4.0, orders=orders, shape=shape).efficiencies([(rho, 0.4)])
    assert float((ta - tb).abs().max()) < 1e-8 and float((ra - rb).abs().max()) < 1e-8


@pytest.mark.parametrize("kind", ["in_plane", "full"])
@pytest.mark.parametrize("orders, shape", [((3, 3), (32, 30)), ((6, 0), (64, 1)), ((0, 5), (1, 48))], ids=["crossed", "1D x", "1D y"])
@pytest.mark.parametrize("d", [0.2, 1.5])
def test_patterned_layer_against_modal_rcwa(kind, orders, shape, d):
    fwd = _forward(TENSORS[kind], fill=1.0 if kind == "in_plane" else FILL, orders=orders, shape=shape)
    rho = _density(shape)
    below, top = fwd.stack_field([(rho, d)], return_top=True)
    e, z = fwd._econv(rho[None])
    if e.shape[1] == 4:
        e = torch.cat((e, torch.zeros_like(e)), 1)
    g = fwd._solves(0, None)
    ref_below, ref_top = eig_field(fwd, e[g.lam_index], z[g.lam_index], g, d)
    assert rel(below, ref_below) < 1e-10 and rel(top, ref_top) < 1e-10
    t, r = fwd.efficiencies([(rho, d)])
    assert float((t.sum(1) + r.sum(1) - 1).abs().max()) < 1e-12


@pytest.mark.parametrize("kind", ["in_plane", "full"])
def test_layer_split_and_stored_block(kind):
    """A layer of thickness d is two of d / 2, and a stored block gives the same field."""
    fwd = _forward(TENSORS[kind])
    rho = _density((32, 30))
    one = fwd.stack_field([(rho, 1.1)])
    two = fwd.stack_field([(rho, 0.55), (rho, 0.55)])
    stored = fwd.stack_field([(rho, 0.55), fwd.layer_block(rho, 0.55)])
    assert rel(two, one) < 1e-11 and rel(stored, one) < 1e-11


def _objective(fwd, rhos, ds):
    t, r = fwd.efficiencies([(x.to(fwd.device, fwd.rdt), d) for x, d in zip(rhos, ds)])
    w = torch.linspace(-1.0, 1.0, t.numel(), dtype=torch.float64, device=t.device).reshape(t.shape)
    return (t.double() * w).sum() + 0.5 * (r.double() * w.flip(0)).sum()


def _value_grad(fwd, rhos, ds):
    rs = [x.clone().requires_grad_(True) for x in rhos]
    value = _objective(fwd, rs, ds)
    return value.item(), [g.double().cpu() for g in torch.autograd.grad(value, rs)]


def _central(fwd, rhos, ds, grads, seed=0, h=1e-5):
    gen = torch.Generator().manual_seed(seed)
    vs = [torch.randn(x.shape, dtype=torch.float64, generator=gen) for x in rhos]
    with torch.no_grad():
        plus = _objective(fwd, [x + h * v for x, v in zip(rhos, vs)], ds).item()
        minus = _objective(fwd, [x - h * v for x, v in zip(rhos, vs)], ds).item()
    return sum(float((g * v).sum()) for g, v in zip(grads, vs)), (plus - minus) / (2 * h)


STACKS = [[0.3], [1.6], [0.25, 0.9]]


@pytest.mark.parametrize("kind", ["in_plane", "full", "lossy"])
@pytest.mark.parametrize("ds", STACKS, ids=["thin", "thick", "two layers"])
def test_adjoint_equals_autograd(kind, ds):
    """The gradient from one adjoint field (2N route for in-plane tensors, 4N for full ones) against autograd through the whole solve."""
    eps = {"in_plane": IN_PLANE, "full": FULL, "lossy": LOSSY}[kind]
    rho = _density((32, 30))
    rhos = [rho, rho.flip(0).flip(1)][:len(ds)]
    v0, g0 = _value_grad(_forward(eps, cfg=DEFAULT.replace(handwritten_backward=False)), rhos, ds)
    v1, g1 = _value_grad(_forward(eps), rhos, ds)
    assert abs(v1 - v0) < 1e-12 and max(rel(a, b) for a, b in zip(g1, g0)) < (1e-11 if kind == "in_plane" else 1e-10)


def test_adjoint_with_a_stored_full_block():
    """In-plane layers with a stored block of a full tensor below them go through the 4N route, the adjoint as well."""
    rho = _density((32, 30))
    full = _forward(FULL)
    block = full.layer_block(rho.flip(1), 0.4)
    values = []
    for cfg in (DEFAULT.replace(handwritten_backward=False), DEFAULT):
        fwd = _forward(IN_PLANE, cfg=cfg)
        r = rho.clone().requires_grad_(True)
        t, rr = fwd.efficiencies([(r, 0.3), block])
        w = torch.linspace(-1.0, 1.0, t.numel(), dtype=torch.float64).reshape(t.shape)
        value = (t * w).sum() + 0.5 * (rr * w.flip(0)).sum()
        values.append((value.item(), torch.autograd.grad(value, r)[0]))
    (v0, g0), (v1, g1) = values
    assert abs(v1 - v0) < 1e-12 and rel(g1, g0) < 1e-10


@pytest.mark.parametrize("kind", ["in_plane", "full"])
@pytest.mark.parametrize("ds", STACKS, ids=["thin", "thick", "two layers"])
def test_gradient_against_central_differences(kind, ds):
    rho = _density((32, 30))
    rhos = [rho, rho.flip(0).flip(1)][:len(ds)]
    fwd = _forward(TENSORS[kind])
    _, grads = _value_grad(fwd, rhos, ds)
    analytic, fd = _central(fwd, rhos, ds, grads)
    assert abs(analytic - fd) < 1e-6 * abs(fd)


def _smallest_m2_eigenvalue(fwd, rho):
    e, z = fwd._econv(rho[None])
    if e.shape[1] == 4:
        e = torch.cat((e, torch.zeros_like(e)), 1)
    g = fwd._solves(0, None)
    m = anisotropy.m_matrix(e[g.lam_index], z[g.lam_index], g.kx.real, g.ky.real)
    return float(torch.linalg.eigvals(m @ m).abs().min())


@pytest.mark.parametrize("kind", ["in_plane", "full"])
@pytest.mark.parametrize("d", [0.3, 1.6])
def test_gradient_at_cutoff(kind, d):
    """An order of the layer at cutoff (kz = 0): the series in M^2 are entire, so value and gradient are smooth there, also in complex64."""
    rho = _density((32, 30))
    fwd = _forward(TENSORS[kind], wavelengths=(CUTOFF[kind],), nudge=0.0)
    assert _smallest_m2_eigenvalue(fwd, rho) < 1e-12
    value, grads = _value_grad(fwd, [rho], [d])
    analytic, fd = _central(fwd, [rho], [d], grads)
    assert abs(analytic - fd) < 1e-7 * abs(fd)
    v32, g32 = _value_grad(_forward(TENSORS[kind], wavelengths=(CUTOFF[kind],), nudge=0.0, dtype=torch.complex64), [rho.float()], [d])
    assert abs(v32 - value) < 5e-5 and rel(g32[0], grads[0]) < 1e-4


@pytest.mark.parametrize("kind", ["in_plane", "full"])
def test_li_rule_converges_faster(kind):
    """A 1D lamellar grating of a high-index biaxial crystal: Li's rule for anisotropic media against Laurent's, both towards the same limit."""
    h = 2048
    x = torch.arange(h) / h
    rho = ((x >= 0.25) & (x < 0.65)).double()[:, None]
    eps = rotated(np.diag([4.0, 9.0, 6.25]), 0.0 if kind == "in_plane" else 0.9, 0.6)

    def eff(m, rule):
        st = Stack(period_um=(0.8, 1.0), thickness_um=0.5, density_shape=(h, 1), fourier_orders=(m, 0), eps_design=eps, eps_fill=1.0, eps_in=1.0, eps_out=2.25)
        fwd = ColorRouterForward(stack=st, rays=[Ray(math.radians(25.0), math.radians(30.0), 1.0)], wavelengths_nm=[700.0], dtype=torch.complex128,
                                 device="cpu", config=DEFAULT.replace(factorization=rule))
        with torch.no_grad():
            t, r = fwd.efficiencies([(rho, 0.5)])
        return torch.cat((t[0, m - 2:m + 3], r[0, m - 2:m + 3])).numpy()

    ref = eff(120, "li")
    li, laurent = np.abs(eff(30, "li") - ref).max(), np.abs(eff(30, "laurent") - ref).max()
    assert li < 2e-4 and li < 0.1 * laurent
    assert np.abs(eff(120, "laurent") - ref).max() < 2e-3                # Laurent's rule goes to the same limit, slowly


def test_problem_tensor_forms():
    assert np.allclose(P.permittivity({"diagonal": [2.0, [2.5, 0.1], {"n": 1.5}]}), np.diag([2.0, 2.5 + 0.1j, 2.25]))
    t = P.permittivity({"uniaxial": {"n_o": 1.5, "n_e": {"n": 1.7}, "axis": [0, 0, 2]}})
    assert np.allclose(t, np.diag([2.25, 2.25, 2.89]))
    assert P.permittivity({"tensor": [[2, 0, 0], [0, 2, 0], [0, 0, 2]]}) == 2.0
    assert P.permittivity({"uniaxial": {"eps_o": 2.0, "eps_e": 3.0, "axis": [1, 0, 0]}})[0, 0] == 3.0


def test_problem_solve_gradient_and_checks():
    problem = dict(P.example("anisotropic_grating"), device="cpu", grid=[256, 1])
    report = P.check(problem)
    assert report["ok"] and any("4N" in w for w in report["warnings"])
    sol = P.solve(problem)
    assert sol["checks"]["energy_error"] < 1e-12
    g = P.gradient(problem, order=(1, 0), side="T", polarisation="s", fd_check=True)
    fd = g["fd_check"]
    assert abs(fd["central_difference"] - fd["gradient_norm"]) < 1e-6 * fd["gradient_norm"]
    bad = dict(problem, eps_out={"diagonal": [2.0, 2.0, 2.1]})
    assert not P.check(bad)["ok"]
    crossed = dict(P.example("pillar_array"), device="cpu", eps_design={"uniaxial": {"n_o": 2.0, "n_e": 2.2, "axis": [1, 0, 1]}}, factorization="normal")
    assert not P.check(crossed)["ok"]
    gain = dict(problem, eps_design={"tensor": [[2, 0, 0], [0, [2, -0.1], 0], [0, 0, 2]]})
    assert not P.check(gain)["ok"]


def test_uniform_block_of_a_tensor_is_refused():
    with pytest.raises(ValueError):
        _forward(4.0).uniform_block(FULL, 0.2)


@requires_cuda
@pytest.mark.skipif(not P.cuda_kernels_available(), reason="complex64 on CUDA needs torch >= 2.8")
@pytest.mark.parametrize("kind", ["in_plane", "full"])
@pytest.mark.parametrize("ds", [[0.3], [1.6, 0.4]], ids=["thin", "thick and thin"])
def test_complex64_on_cuda(kind, ds):
    rho = _density((32, 30))
    rhos = [rho, rho.flip(0)][:len(ds)]
    v0, g0 = _value_grad(_forward(TENSORS[kind]), rhos, ds)
    v1, g1 = _value_grad(_forward(TENSORS[kind], dtype=torch.complex64, device="cuda"), [x.float() for x in rhos], ds)
    assert abs(v1 - v0) < 5e-5 and max(rel(a, b) for a, b in zip(g1, g0)) < 2e-4              # efficiencies to about 1e-5 in single precision
