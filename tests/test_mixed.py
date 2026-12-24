"""The route with FP16 factors (spectra_rcwa.mixed): its kernels against torch, fields and gradients against complex128, and the problems that it takes or leaves to the FP32 route.
The tests that solve with it need a GPU with tensor cores (compute capability 8.0) and torch 2.8."""
import dataclasses
import functools

import numpy as np
import pytest
import torch

import test_near_cutoff as cutoff
from conftest import rel, tiny_density, tiny_stack
from spectra_rcwa import DEFAULT, MultiLayerForward, RCWAForward, Ray, SolverConfig, Stack, adjoint, mixed, shifted_disk_pupil
from spectra_rcwa.kernels import half, hopper
from spectra_rcwa.kernels._compile import compile_kernel

C64, C128 = torch.complex64, torch.complex128
RAYS = shifted_disk_pupil(numerical_aperture=0.3, chief_ray_angle_deg=2.5, chief_ray_azimuth_deg=22.5, radial_order=1, azimuth_count=2)
WL = (450.0, 540.0, 640.0)
README = Stack(period_um=(2.0, 2.0), thickness_um=0.8, density_shape=(128, 128), fourier_orders=(8, 8), eps_design=4.0, eps_out=1.46 ** 2)
requires_tensor_cores = pytest.mark.skipif(not half.available(), reason="needs a GPU with tensor cores and torch >= 2.8")


@pytest.fixture
def routes(monkeypatch):
    """The routes of the solves of a test, in order: "fp16" for the one with FP16 factors, "fp32" for the one with factors in the precision of the solve, also where the first falls back on it."""
    taken = []
    forward, solve_stack = mixed.StackSolve.forward, adjoint.solve_stack

    def fp16(*args):
        taken.append("fp16")
        return forward(*args)

    def fp32(*args, **kw):
        taken.append("fp32")
        return solve_stack(*args, **kw)

    monkeypatch.setattr(mixed.StackSolve, "forward", staticmethod(fp16))
    monkeypatch.setattr(adjoint, "solve_stack", fp32)
    return taken


# ---------------------------------------------------------------- kernels
def test_source_starts_on_its_own_line(monkeypatch):
    """torch 2.8 and 2.9 put extern "C" before the source of a kernel: a #define on its first line has to stay a directive."""
    sources = []
    monkeypatch.setattr(torch.cuda, "_compile_kernel", lambda source, name, **kw: sources.append(source), raising=False)
    compile_kernel("#define N 4\n", "f")
    assert sources == ["\n#define N 4\n"]


def _random(*shape, seed, scale=1.0):
    """Complex FP16 matrices, [..., 2]."""
    return (scale * torch.randn(*shape, 2, device="cuda", generator=torch.Generator("cuda").manual_seed(seed))).half()


def _double(x):
    return torch.view_as_complex(x.double().contiguous())


@requires_tensor_cores
@pytest.mark.parametrize("m, k, n", [(4, 4, 4), (48, 16, 80), (96, 48, 160), (52, 20, 36), (100, 60, 84), (288, 32, 288), (204, 100, 292), (292, 292, 260), (584, 60, 232), (460, 584, 584)])
def test_half_product(m, k, n):
    """alpha A B + beta D + gamma I.  A thread block makes 48 x 80 elements, of large products 96 x 96, and takes 16 terms at a time; on a Hopper GPU large products take
    blocks of up to 152 x 128 elements and 32 terms: sizes that are multiples of this and sizes that are not."""
    a, b, d = _random(3, m, k, seed=1), _random(3, k, n, seed=2), _random(3, m, n, seed=3, scale=k ** 0.5)
    ab, eye = _double(a) @ _double(b), torch.eye(m, n, dtype=C128, device="cuda")
    assert rel(_double(half.gemm(a, b)), ab) < 1.5e-3
    assert rel(_double(half.gemm(a, b, alpha=-1.0, gamma=1.0)), eye - ab) < 1.5e-3
    for alpha, beta, gamma in ((1.0, 1.0, 0.0), (-1.0, 0.5, 1.0), (0.5, -2.0, 3.0)):
        assert rel(_double(half.gemm(a, b, alpha=alpha, plus=d, beta=beta, gamma=gamma)), alpha * ab + beta * _double(d) + gamma * eye) < 1.5e-3


@requires_tensor_cores
@pytest.mark.parametrize("m, k, n", [(52, 20, 36), (204, 100, 292)])
def test_half_product_of_views(m, k, n):
    """Parts of larger matrices, for the result too, and products that take their matrices by index."""
    a = _random(5, m + 8, k + 12, seed=1)[1:4, 3:3 + m, 8:8 + k]
    b = _random(5, k + 4, n + 8, seed=2)[2:5, 1:1 + k, 4:4 + n]
    d = _random(5, m + 4, n + 4, seed=3, scale=k ** 0.5)[::2, 2:2 + m, 4:4 + n]
    for plus in (None, d):
        whole = torch.full((4, m + 12, n + 12, 2), torch.nan, dtype=torch.float16, device="cuda")
        out = whole[1:, 7:7 + m, 4:4 + n]
        half.gemm(a, b, out, alpha=-1.0, plus=plus)
        assert rel(_double(out), (0 if plus is None else _double(d)) - _double(a) @ _double(b)) < 1.5e-3
        assert int(whole.isfinite().sum()) == out.numel()                      # nothing is written beside it
    ia, ib = (torch.tensor(i, dtype=torch.int32, device="cuda") for i in ([2, 0, 0], [1, 2, 1]))
    assert rel(_double(half.gemm(a, b, ia=ia)), _double(a)[ia] @ _double(b)) < 1.5e-3
    assert rel(_double(half.gemm(a, b, ib=ib)), _double(a) @ _double(b)[ib]) < 1.5e-3
    ia, ib = (torch.tensor(i, dtype=torch.int32, device="cuda") for i in ([2, 0, 0, 1, 1], [1, 2, 1, 1, 0]))
    assert rel(_double(half.gemm(a, b, ia=ia, ib=ib)), _double(a)[ia] @ _double(b)[ib]) < 1.5e-3


@requires_tensor_cores
@pytest.mark.skipif(torch.cuda.is_available() and torch.cuda.get_device_capability() != (9, 0), reason="needs a Hopper GPU")
def test_half_product_of_hopper(monkeypatch):
    """The product with wgmma runs on a Hopper GPU, and is as accurate as the one with mma.sync, which takes over where the kernel cannot be launched."""
    a, b = _random(2, 292, 292, seed=1), _random(2, 292, 292, seed=2)
    ab = _double(a) @ _double(b)
    if hopper.kernel(half._HEAD, 292, 292) is None and torch.version.cuda in ("12.8", "12.9"):
        pytest.skip("the compilers of CUDA 12.8 and 12.9 refuse the kernel")
    assert hopper.kernel(half._HEAD, 292, 292) is not None
    fast = rel(_double(half.gemm(a, b)), ab)
    monkeypatch.setattr(hopper, "kernel", lambda *_: None)
    assert fast < 1.05 * rel(_double(half.gemm(a, b)), ab) < 1.5e-3


@pytest.mark.parametrize("compiles, threads, taken", [(True, 512, True), (True, 384, False), (False, 512, False)])
def test_hopper_kernel_is_left_where_it_cannot_run(compiles, threads, taken, monkeypatch):
    """The product with wgmma is left to mma.sync where the compiler refuses the kernel, or gives it so many registers that a block may have fewer threads than it needs."""
    class Kernel:
        function = None

    class Driver:
        @staticmethod
        def cuFuncGetAttribute(value, attribute, function):
            value._obj.value = threads

    def compile_kernel(*args, **kw):
        if not compiles:
            raise RuntimeError("Kernel compilation failed")
        return Kernel()

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (9, 0))
    monkeypatch.setattr(hopper, "_CACHE", {})
    monkeypatch.setattr(hopper, "_library", lambda: Driver)
    monkeypatch.setattr(hopper, "compile_kernel", compile_kernel)
    assert (hopper.kernel(half._HEAD, 292, 292) is not None) == taken


@requires_tensor_cores
@pytest.mark.parametrize("n", [4, 12, 40, 76, 80, 116, 152, 156, 200])
def test_half_inverse(n):
    """In shared memory up to n = 76, by blocks beyond.  There is no pivoting: the matrices are I + X, the eigenvalues of X in a disk of radius 1/2."""
    tol = 2e-3 if n <= 76 else 5e-3
    a = _random(3, n + 4, n + 8, seed=n, scale=0.5 / (2 * n) ** 0.5)[:, 4:, 4:4 + n]
    a[..., 0].diagonal(dim1=1, dim2=2).add_(1.0)
    ref = torch.linalg.inv(_double(a))
    assert rel(_double(half.inverse(a)), ref) < tol
    whole = torch.full((3, n + 8, n + 4, 2), torch.nan, dtype=torch.float16, device="cuda")
    out = whole[:, 4:4 + n, 4:]
    half.inverse(a, out)
    assert rel(_double(out), ref) < tol and int(whole.isfinite().sum()) == out.numel()


@requires_tensor_cores
@pytest.mark.parametrize("adjoint_", [False, True], ids=["M", "M^H"])
@pytest.mark.parametrize("w, r, n", [(1, 1, 8), (3, 1, 60), (2, 3, 64), (1, 4, 132), (2, 2, 200)])
def test_half_matrix_times_columns(w, r, n, adjoint_):
    """z + sign op(M) x.  The columns of x are rounded to FP16 and the sums are in FP32: torch with the rounded columns agrees to the accuracy of FP32."""
    m = _random(w * r, n, n, seed=1)
    op = (_double(m).mH if adjoint_ else _double(m)).reshape(w, r, n, n)
    x, z = torch.randn(2, w, n, r, 48, dtype=C64, device="cuda", generator=torch.Generator("cuda").manual_seed(2))[..., 5:45]          # 40 of 48 columns

    def product(columns):
        return torch.einsum("wrij,wjrc->wirc", op, torch.view_as_complex(torch.view_as_real(x[..., columns]).half().double()))

    for columns in (slice(3, 4), slice(3, 11), slice(3, 12), slice(None)):
        assert rel(half.matvec(m, x[..., columns], adjoint=adjoint_), product(columns)) < 5e-6
        assert rel(half.matvec(m, x[..., columns], z[..., columns], -1, adjoint_), z[..., columns] - product(columns)) < 5e-6
    for count in (3, 35):                                                      # the kernel takes up to 16 columns at a time
        cx, cz, cy = (torch.randperm(40, generator=torch.Generator().manual_seed(s)).tolist()[:count] for s in (1, 2, 3))
        whole = torch.full((w, n, r, 48), torch.nan, dtype=C64, device="cuda")
        out = whole[..., 2:42]
        half.matvec(m, x, z, 1, adjoint_, cx=cx, cz=cz, out=out, cy=cy)
        assert rel(out[..., cy], z[..., cz] + product(cx)) < 5e-6
        assert int(whole.isfinite().sum()) == w * n * r * count


# ---------------------------------------------------------------- fields and gradients
def _stack(**changes):
    return dataclasses.replace(tiny_stack(), **changes)


def _densities(shape, count):
    return torch.stack([tiny_density(shape).roll((3 * i, 5 * i), (0, 1)) for i in range(count)])


def _forward(stack, factors, dtype=C64, device="cuda", rays=RAYS, wl=WL, cls=RCWAForward, **kw):
    return cls(stack=stack, rays=rays, wavelengths_nm=wl, device=device, dtype=dtype, config=DEFAULT.replace(factors=factors), **kw)


def _solve(stack, thicknesses, factors, dtype=C64, device="cuda", solves=None, **kw):
    """The fields below and on top of a stack of patterned layers, and the gradients of a function of the one and of a function of the other with respect to the densities."""
    fwd = _forward(stack, factors, dtype, device, **kw)
    rho = _densities(stack.density_shape, len(thicknesses)).to(fwd.device, fwd.rdt).requires_grad_(True)
    below, top = fwd.stack_field(list(zip(rho, thicknesses)), solves, return_top=True)
    grads = [torch.autograd.grad(value, rho, retain_graph=True)[0] for value in ((below.abs() ** 2).sum(), (top.real ** 2).sum())]
    return [x.detach().cpu() for x in (below, top, *grads)]


SILVER, ALUMINIUM = -12.0 + 0.5j, -40.0 + 13.0j
CASES = {                                                                      # stack, thicknesses, and rays, wavelengths or the solves of them
    "one layer": (_stack(), (0.6,), {}),                                       # 25 orders: their number is always odd, and the kernels take multiples of 4
    "thin layer": (_stack(), (0.02,), {}),
    "thick layer": (_stack(), (3.0,), {}),
    "high index": (_stack(eps_design=12.0, fourier_orders=(3, 3)), (0.5,), {}),
    "absorbing layer": (_stack(eps_design=9.0 + 3.0j), (0.6,), {}),
    "metal film": (_stack(eps_design=SILVER, period_um=(0.6, 0.6)), (0.04,), {}),
    "opaque film": (_stack(eps_design=ALUMINIUM, period_um=(0.6, 0.6)), (0.5,), {}),          # 6e-5 of the field passes
    "unequal layers": (_stack(), (0.05, 0.3, 1.0, 0.1), {}),
    "one ray": (_stack(), (0.6,), dict(rays=(Ray(0.3, 0.4, 1.0),))),
    "one solve": (_stack(), (0.6,), dict(rays=(Ray(0.0, 0.0, 1.0),), wl=(540.0,))),
    "wavelengths out of order": (_stack(), (0.6,), dict(solves=[4, 1, 3, 0, 5, 2])),
    "unequal numbers of solves": (_stack(), (0.6,), dict(solves=[5, 0, 1, 2])),
    "1D grating": (_stack(eps_design=6.25, fourier_orders=(10, 0), density_shape=(48, 1)), (0.6,), {}),
    "hexagonal lattice": (_stack(eps_design=6.25, period_um=(0.8, 0.8), lattice_angle_deg=60.0), (0.6,), {}),
    "35 orders": (_stack(fourier_orders=(3, 2)), (0.6,), {}),
    "121 orders": (_stack(fourier_orders=(5, 5), density_shape=(24, 24)), (0.6,), {}),
    "orders at cutoff": (cutoff.STACK, (0.6,), dict(rays=cutoff.RAY, wl=(cutoff.WL_P, cutoff.WL_Q))),
}
TOLERANCES = {"thin layer": (1e-6, 1e-6), "thick layer": (2.5e-5, 1e-4)}         # of the fields and of the gradients, for the others 1.5e-5 and 4e-5


@functools.cache
def _reference(name):
    stack, thicknesses, kw = CASES[name]
    return _solve(stack, thicknesses, "fp32", C128, "cpu", **kw)


@requires_tensor_cores
@pytest.mark.parametrize("name", CASES)
def test_against_complex128(name, routes):
    stack, thicknesses, kw = CASES[name]
    ref = _reference(name)
    routes.clear()
    out = _solve(stack, thicknesses, "fp16", **kw)
    assert routes == ["fp16"]                                                  # the corrections converge, for the gradients too
    tol, tol_grad = TOLERANCES.get(name, (1.5e-5, 4e-5))
    assert rel(out[0], ref[0]) < tol and rel(out[1], ref[1]) < tol
    assert rel(out[2], ref[2]) < tol_grad and rel(out[3], ref[3]) < tol_grad


@requires_tensor_cores
@pytest.mark.parametrize("name", ["one layer", "metal film", "unequal layers", "unequal numbers of solves", "1D grating"])
def test_complex128(name, routes):
    """FP16 factors and a defect in FP64."""
    stack, thicknesses, kw = CASES[name]
    ref = _reference(name)
    routes.clear()
    out = _solve(stack, thicknesses, "fp16", C128, **kw)
    assert routes == ["fp16"]
    assert rel(out[0], ref[0]) < 5e-14 and rel(out[1], ref[1]) < 5e-14 and rel(out[2], ref[2]) < 1e-13 and rel(out[3], ref[3]) < 1e-13


@requires_tensor_cores
@pytest.mark.parametrize("name", ["one layer", "metal film", "unequal layers", "121 orders"])
def test_three_corrections_are_enough(name, routes, monkeypatch):
    """Worse factors would give the same result, after more corrections."""
    monkeypatch.setattr(mixed, "MOST_CORRECTIONS", 3)
    stack, thicknesses, kw = CASES[name]
    _solve(stack, thicknesses, "fp16", **kw)
    assert routes == ["fp16"]


@requires_tensor_cores
@pytest.mark.parametrize("dtype, tols", [(C64, (5e-6, 2.5e-5)), (C128, (2e-14, 6e-14))], ids=["complex64", "complex128"])
def test_density_beyond_one(dtype, tols, routes):
    """The factors and the Taylor series are chosen for the permittivities of the materials, 1 and 4 here.  A density beyond 1 gives others:
    then a thin layer needs a longer series, and a thick one more corrections."""
    for thickness, density, tol in ((0.1, 8.0, tols[0]), (0.6, 2.0, tols[1])):
        fields = []
        for eps, scale, args in ((1.0 + 3.0 * density, 1.0, ("fp32", C128, "cpu")), (4.0, density, ("fp16", dtype))):
            routes.clear()
            fwd = _forward(_stack(eps_design=eps), *args)
            with torch.no_grad():
                fields.append([x.cpu() for x in fwd.stack_field([(scale * tiny_density().to(fwd.device, fwd.rdt), thickness)], return_top=True)])
        assert routes == ["fp16"]
        assert rel(fields[1][0], fields[0][0]) < tol and rel(fields[1][1], fields[0][1]) < tol


@requires_tensor_cores
def test_without_gradient(routes):
    """Nothing is kept for the adjoint field, and the fields are the same."""
    fwd = _forward(tiny_stack(), "fp16")
    rho = _densities((16, 16), 2).float().cuda()
    with torch.no_grad():
        fields = fwd.stack_field([(rho[0], 0.3), (rho[1], 0.6)], return_top=True)
    rho.requires_grad_(True)
    assert all(torch.equal(a, b) for a, b in zip(fields, fwd.stack_field([(rho[0], 0.3), (rho[1], 0.6)], return_top=True)))
    assert routes == ["fp16"] * 2


@requires_tensor_cores
@pytest.mark.parametrize("factors", ["fp16", "fp32"])
@pytest.mark.parametrize("name", ["allow_tf32", "float32_matmul_precision", "fp32_precision"])
def test_with_tf32_products_allowed(name, factors, routes):
    """A setting of torch that costs 1e-2 with matrices of this size, also on the route with FP16 factors, whose defect it falsifies: the solves turn it off, and leave it as it was.
    What autograd does behind them, in the gradient of E^-1, stays in TF32.  Torch raises an error for one name of the setting after another one was used."""
    matmul = torch.backends.cuda.matmul
    if not hasattr(matmul, name) and name == "fp32_precision":
        pytest.skip("a name of torch >= 2.9")
    if name == "float32_matmul_precision":
        read, write, on, off = torch.get_float32_matmul_precision, torch.set_float32_matmul_precision, "high", "highest"
    else:
        read, write, (on, off) = (lambda: getattr(matmul, name)), (lambda x: setattr(matmul, name, x)), (True, False) if name == "allow_tf32" else ("tf32", "none")
    problem = (dataclasses.replace(README, density_shape=(64, 64)), (0.8,))
    kw = dict(rays=(Ray(0.1, 0.4, 1.0),), wl=(540.0,))
    ref = _solve(*problem, "fp16", C128, **kw)
    write(on)
    try:
        routes.clear()
        out = _solve(*problem, factors, **kw)
        assert read() == on
    finally:
        write(off)
    assert routes == [factors]
    assert rel(out[0], ref[0]) < 5e-5 and rel(out[1], ref[1]) < 5e-5
    assert rel(out[2], ref[2]) < 2e-3 and rel(out[3], ref[3]) < 2e-3


@requires_tensor_cores
@pytest.mark.parametrize("cls, kw, batches", [(RCWAForward, {}, 1), (RCWAForward, dict(chunk=5), 3), (MultiLayerForward, dict(thicknesses_um=(0.05, 0.4)), 1)],
                         ids=["two designs", "two designs in batches of 5", "two layers"])
def test_detector_powers(cls, kw, batches, routes):
    """The designs are solved in one batch, or in batches in which the wavelengths have unequal numbers of solves."""
    out = []
    for args in (("fp32", C128, "cpu"), ("fp16",)):
        routes.clear()
        fwd = _forward(tiny_stack(), *args, cls=cls, **kw)
        rho = _densities((16, 16), 2).to(fwd.device, fwd.rdt).requires_grad_(True)
        powers = fwd.responses(rho) if cls is RCWAForward else fwd.response(rho)
        weights = torch.linspace(-1.0, 1.0, powers.numel(), dtype=powers.dtype, device=fwd.device).reshape(powers.shape)
        out.append([x.detach().cpu() for x in (powers, torch.autograd.grad((powers * weights).sum(), rho)[0])])
    assert routes == ["fp16"] * batches
    assert rel(out[1][0], out[0][0]) < 5e-6 and rel(out[1][1], out[0][1]) < 1e-5


@requires_tensor_cores
@pytest.mark.parametrize("thicknesses", [(0.6,), (0.05, 0.3, 1.0, 0.1)], ids=["one layer", "stack"])
def test_gradient_of_transmission_and_reflection(thicknesses, routes):
    """Through the field below, through the field on top, and through both at once."""
    grads = []
    for args in (("fp32", C128, "cpu"), ("fp16",)):
        routes.clear()
        fwd = _forward(tiny_stack(), *args)
        rho = _densities((16, 16), len(thicknesses)).to(fwd.device, fwd.rdt).requires_grad_(True)
        t, r = fwd.efficiencies(list(zip(rho, thicknesses)))
        w = torch.cos(torch.arange(t.numel(), dtype=t.dtype, device=t.device)).reshape(t.shape)
        grads.append([torch.autograd.grad(value, rho, retain_graph=True)[0].cpu() for value in ((w * t).sum(), (w * r).sum(), (w * (t + 2 * r)).sum())])
    assert routes == ["fp16"]
    for out, ref in zip(grads[1], grads[0]):
        assert rel(out, ref) < 2e-5


# ---------------------------------------------------------------- the FP32 route
@requires_tensor_cores
@pytest.mark.parametrize("dtype", [C64, C128], ids=["complex64", "complex128"])
def test_opaque_layer_falls_back(dtype, routes):
    """About 1e-9 of the field passes the metal, which is beyond the range of FP16."""
    stack = _stack(eps_design=ALUMINIUM, period_um=(0.6, 0.6))
    ref = _solve(stack, (1.0,), "fp32", dtype)
    assert routes == ["fp32"] and ref[0].abs().max() < 1e-7
    routes.clear()
    out = _solve(stack, (1.0,), "fp16", dtype)
    assert routes == ["fp16", "fp32"]
    assert torch.equal(out[0], ref[0]) and torch.equal(out[1], ref[1])
    assert rel(out[2], ref[2]) < 1e-5 and rel(out[3], ref[3]) < 1e-5           # sums over the solves, in an order that is not fixed


@requires_tensor_cores
@pytest.mark.parametrize("dtype", [C64, C128], ids=["complex64", "complex128"])
def test_gradient_falls_back(dtype, routes, monkeypatch):
    """The corrections of the field converge and those of its adjoint do not."""
    fwd = _forward(tiny_stack(), "fp16", dtype)
    rho = tiny_density().to(fwd.device, fwd.rdt).requires_grad_(True)
    value = (fwd.stack_field([(rho, 0.6)]).abs() ** 2).sum()
    first = torch.autograd.grad(value, rho, retain_graph=True)[0]
    assert routes == ["fp16"]
    monkeypatch.setattr(mixed, "TOLERANCE", 0.0)
    monkeypatch.setattr(mixed, "FLOOR", 0.0)
    monkeypatch.setattr(mixed, "FLOOR_INNER", 0.0)
    second = torch.autograd.grad(value, rho)[0]
    assert routes == ["fp16", "fp32"]
    assert rel(second, first) < (6e-5 if dtype == C64 else 1e-13)


@requires_tensor_cores
def test_problems_that_keep_falling_back(monkeypatch):
    """After three failures in a row the solves go to the FP32 route at once."""
    tried, system = [], mixed.System
    monkeypatch.setattr(mixed, "System", lambda *args: tried.append(1) or system(*args))
    fwd = _forward(_stack(eps_design=ALUMINIUM, period_um=(0.6, 0.6)), "fp16")
    with torch.no_grad():
        fields = [fwd.stack_field([(tiny_density().float().cuda(), 1.0)]) for _ in range(5)]
    assert len(tried) == 3 and all(torch.equal(x, fields[0]) for x in fields)


@requires_tensor_cores
def test_gradients_that_keep_falling_back(monkeypatch):
    """The same for the adjoint field, although the field itself converges every time."""
    built, system, solve = [], mixed.System, mixed.System.solve
    monkeypatch.setattr(mixed, "System", lambda *args: built.append(1) or system(*args))
    monkeypatch.setattr(system, "solve", lambda self, h, *args, **kw: None if h else solve(self, h, *args, **kw))
    fwd = _forward(tiny_stack(), "fp16")
    grads = []
    for _ in range(5):
        rho = tiny_density().float().cuda().requires_grad_(True)
        grads.append(torch.autograd.grad((fwd.stack_field([(rho, 0.6)]).abs() ** 2).sum(), rho)[0])
    assert len(built) == 3 and all(rel(g, grads[0]) < 1e-4 for g in grads)


SOLVES, RESONANT = [3, 6, 0, 2, 5, 1, 7, 4], 3                             # of the eight solves of _resonant, out of order, and the place of the one on the resonance


def _resonant(factors, dtype, device="cuda"):
    """A slab with a weak cosine grating at four wavelengths and two angles, one of the solves on a guided-mode resonance with a quality factor of 2e6: the fields for a density, and the density."""
    stack = _stack(eps_design=4.0, period_um=(0.6, 0.6), density_shape=(36, 1), fourier_orders=(3, 0))
    fwd = _forward(stack, factors, dtype, device, rays=(Ray(0.03, 0.2, 1.0), Ray(0.3, 0.4, 1.0)), wl=(750.0, 896.3454529, 1100.0, 1300.0))
    rho = 0.5 + 0.003 * torch.cos(2 * torch.pi * (torch.arange(36).double()[:, None] + 0.5) / 36)
    return lambda x: torch.cat(fwd.stack_field([(x, 0.1), (x, 0.2)], SOLVES, return_top=True), 1), rho.to(fwd.device, fwd.rdt).requires_grad_(True)


def _gradients(out, rho):
    """Of the squares of the fields, summed over the other solves and over all."""
    each = (out.abs() ** 2).sum((1, 2))
    return [torch.autograd.grad(x, rho, retain_graph=True)[0].cpu() for x in (each.sum() - each[RESONANT], each.sum())]


@functools.lru_cache
def _resonant_reference():
    fields, rho = _resonant("fp32", C128, "cpu")
    out = fields(rho)
    return out.detach(), *_gradients(out, rho)


@pytest.fixture
def alone(monkeypatch):
    """Lets single solves of a small batch go to the FP32 route, as those of a large one: a list of how many went there."""
    _resonant_reference()
    solves, solve_stack = [], adjoint.solve_stack
    monkeypatch.setattr(mixed, "FEW", 0.0)
    monkeypatch.setattr(adjoint, "solve_stack", lambda *args: solves.append(len(args[3][0][0].kx)) or solve_stack(*args))
    return solves


@requires_tensor_cores
@pytest.mark.parametrize("dtype", [C64, C128], ids=["complex64", "complex128"])
def test_one_solve_falls_back(dtype, alone, monkeypatch):
    """The solve on the resonance goes to the FP32 route, after three failures at once, and the others are as accurate as without it."""
    ref, others, every = _resonant_reference()
    gave_up, give_up = [], mixed.System._give_up
    monkeypatch.setattr(mixed.System, "_give_up", lambda self, solves: gave_up.append(int(solves.sum())) or give_up(self, solves))
    fields, rho = _resonant("fp16", dtype)
    rest = [i for i in range(8) if i != RESONANT]
    for i in range(1, 5):
        out = fields(rho)
        grads = _gradients(out, rho)
        out = out.detach().cpu()
        assert alone == [1] * i and gave_up == [1] * min(i, 3)
        assert rel(out[rest], ref[rest]) < (1.5e-5 if dtype == C64 else 1e-12) and rel(out[RESONANT], ref[RESONANT]) < (0.1 if dtype == C64 else 1e-6)
        assert rel(grads[0], others) < (6e-5 if dtype == C64 else 1e-11) and (dtype == C64 or rel(grads[1], every) < 1e-6)


@requires_tensor_cores
def test_one_solve_of_a_small_batch_falls_back(alone, monkeypatch):
    """The FP32 route takes as long for one solve as for all of them."""
    monkeypatch.setattr(mixed, "FEW", 1e9)
    (first, rho), (second, _) = (_resonant(factors, C64) for factors in ("fp16", "fp32"))
    assert torch.equal(first(rho), second(rho)) and alone == [8, 8]


@requires_tensor_cores
@pytest.mark.parametrize("dtype", [C64, C128], ids=["complex64", "complex128"])
@pytest.mark.parametrize("solves", [2, 8], ids=["one more", "all"])
def test_adjoint_field_of_more_solves_falls_back(solves, dtype, alone, monkeypatch):
    """The field of one solve does not converge, and the adjoint field of another one or of many others."""
    solve = mixed.System.solve

    def fail(self, h, lost=None, *ends, **kw):
        if h:
            if solves == 8:
                return None
            lost = lost.clone()
            lost[0, 0] = True
        return solve(self, h, lost, *ends, **kw)
    monkeypatch.setattr(mixed.System, "solve", fail)
    fields, rho = _resonant("fp16", dtype)
    grad = _gradients(fields(rho), rho)[0]
    assert alone == [1, solves, solves]
    assert rel(grad, _resonant_reference()[1]) < (6e-5 if dtype == C64 else 1e-11)


@requires_tensor_cores
@pytest.mark.parametrize("thicknesses", [(0.1,), (0.6, 0.1)], ids=["ridge", "ridge behind a film"])
@pytest.mark.parametrize("dtype, tol", [(C64, 5e-5), (C128, 1e-11)], ids=["complex64", "complex128"])
def test_metal_ridge(dtype, tol, thicknesses):
    """A nearly singular problem: factors that miss a direction leave small corrections and an error that stays, which the defect shows.  Behind a film the waves are weak, and a large
    error there is a small one in the stack."""
    stack = _stack(eps_design=-2.0, eps_out=1.0, period_um=(0.7, 0.7), density_shape=(24, 1), fourier_orders=(1, 0))
    ray, wavelength = Ray(0.0, 0.0, 1.0), 600.0
    if len(thicknesses) == 2:
        stack, ray, wavelength = dataclasses.replace(stack, eps_out=1.46 ** 2, period_um=(2.0, 2.0), fourier_orders=(3, 0)), Ray(0.1, 0.3, 1.0), 633.0
    kw = dict(rays=(ray,), wavelengths_nm=(wavelength,))
    ridge = torch.zeros(24, 1).index_fill_(0, torch.arange(13), 1.0)
    rho = [torch.ones(24, 1), ridge][-len(thicknesses):]
    out = []
    for device, dt, factors in (("cpu", C128, "fp32"), ("cuda", dtype, "fp16")):
        fwd = RCWAForward(stack=stack, device=device, dtype=dt, config=DEFAULT.replace(factors=factors), **kw)
        with torch.no_grad():
            out.append([x.cpu() for x in fwd.stack_field([(r.to(fwd.device, fwd.rdt), d) for r, d in zip(rho, thicknesses)], return_top=True)])
    assert rel(out[1][0], out[0][0]) < tol and rel(out[1][1], out[0][1]) < tol


@requires_tensor_cores
def test_permittivity_maps_leave_later_solves_as_they_were(routes):
    """The steps and the factors are made for the permittivities of a call."""
    fwd = _forward(tiny_stack(), "fp16")
    rho = tiny_density().float().cuda()
    with torch.no_grad():
        before = fwd.stack_field([(rho, 0.6)])
        fwd.stack_field([(fwd.permittivity_matrices(1.0 + 60.0 * rho), 0.6)])
        assert torch.equal(fwd.stack_field([(rho, 0.6)]), before)
    assert routes[0] == routes[-1] == "fp16"




@requires_tensor_cores
@pytest.mark.parametrize("dtype, ratio, small", [(C64, 2, "fp16"), (C128, 64, "fp16"), (C128, 2, "fp32")], ids=["complex64", "complex128", "complex128 with many FP64 units"])
def test_problems_that_auto_takes(dtype, ratio, small, monkeypatch):
    """The 144 solves with 289 orders of the README, and a small problem if its gradient is asked for too, in complex128 only on a GPU with few FP64 units.  The solves only choose their route here,
    with zeros for the permittivity matrices."""
    taken = []
    assert 2 <= mixed.fp64_ratio(torch.cuda.current_device()) <= 64
    monkeypatch.setattr(mixed, "fp64_ratio", lambda device: ratio)
    for module, name in ((mixed, "fp16"), (adjoint, "fp32")):
        def forward(ctx, e_all, *args, name=name):
            taken.append(name)
            return e_all.new_zeros(1), e_all.new_zeros(1)

        monkeypatch.setattr(module.StackSolve, "forward", staticmethod(forward))
    for stack, gradient, auto, kw in ((README, False, "fp16", dict(rays=shifted_disk_pupil(), wl=np.linspace(420, 660, 9))), (tiny_stack(), False, "fp32", {}), (tiny_stack(), True, small, {})):
        taken.clear()
        for factors in ("auto", "fp16", "fp32"):
            fwd = _forward(stack, factors, dtype, **kw)
            l, n = len(fwd.wavelengths_nm), fwd.n_orders
            fwd.stack_field([(tuple(torch.zeros(shape, dtype=dtype, device="cuda", requires_grad=gradient) for shape in ((l, 2, n, n), (l, n, n))), 0.8)])
        assert taken == [auto, "fp16", "fp32"]


@requires_tensor_cores
def test_thick_layers_take_the_fp32_route(routes):
    """With "auto", and without an attempt that would count as a failure: layers of more than 8 steps (50 orders times polarisations), 18 steps (578) or 68 steps (2178) on the average."""
    middle, large = dataclasses.replace(README, density_shape=(64, 64)), dataclasses.replace(README, period_um=(0.5, 0.5), density_shape=(80, 80), fourier_orders=(16, 16))
    for stack, cases in ((tiny_stack(), (((1.0,), False), ((40.0,), True), ((40.0, 0.05), True), ((1.0, 0.05), False))), (middle, (((2.0,), False), ((6.0,), True))),
                         (large, (((1.5,), False), ((3.0,), True)))):
        fwd, rho = _forward(stack, "auto"), _densities(stack.density_shape, 2).float().cuda().requires_grad_(True)
        for thicknesses, thick in cases:
            routes.clear()
            fwd.stack_field(list(zip(rho, thicknesses)))
            assert routes == ["fp16", "fp32"][:1 + thick]
        batches = [g.mixed for g in fwd._geo_cache.values() if g.mixed is not None]
        assert batches and not any(batch.failures.any() for batch in batches)


OTHERS = {                                                                     # changes of the stack and of the configuration, and the wavelengths
    "diagonal tensor": (dict(eps_design=np.diag([4.0, 3.0, 5.0])), {}, WL),
    "full tensor": (dict(eps_design=np.array([[4.0, 0.0, 0.5], [0.0, 3.0, 0.0], [0.5, 0.0, 5.0]])), {}, WL),
    "normal rule": ({}, dict(factorization="normal"), WL),
    "complex frequency": (dict(eps_design=4.0), {}, (540.0 + 5.0j,)),
    "autograd": ({}, dict(handwritten_backward=False), WL),
}


@requires_tensor_cores
@pytest.mark.parametrize("name", OTHERS)
def test_problems_of_the_fp32_route(name, routes):
    stack, config, wl = OTHERS[name]
    fwd = RCWAForward(stack=_stack(**stack), rays=RAYS, wavelengths_nm=wl, device="cuda", dtype=C64, config=DEFAULT.replace(factors="fp16", **config))
    with torch.no_grad():
        fwd.stack_field([(tiny_density().float().cuda(), 0.6)])
    assert "fp16" not in routes


@requires_tensor_cores
def test_changed_options_of_the_fp32_route(routes):
    """They have no effect on FP16 factors: "auto" takes the route that they are for."""
    rho = tiny_density().float().cuda().requires_grad_(True)
    for option in (dict(max_step_phase=2.25), dict(adjoint_tol=1e-6), dict(step_inverse="pivlu")):
        for factors in ("auto", "fp16"):
            fwd = RCWAForward(stack=tiny_stack(), rays=RAYS, wavelengths_nm=WL, device="cuda", dtype=C64, config=DEFAULT.replace(factors=factors, **option))
            fwd.stack_field([(rho, 0.6)])
    assert routes == ["fp32", "fp16"] * 3


@requires_tensor_cores
def test_stored_blocks_take_the_fp32_route(routes):
    fwd = _forward(tiny_stack(), "fp16")
    rho = tiny_density().float().cuda()
    with torch.no_grad():
        for other in (fwd.layer_block(rho, 0.4), fwd.uniform_block(2.25, 0.4), (rho, 0.0)):
            fwd.stack_field([(rho, 0.3), other])
    assert routes == ["fp32"] * 3


@requires_tensor_cores
def test_fp32_and_gpus_without_tensor_cores(routes, monkeypatch):
    _solve(tiny_stack(), (0.6,), "fp32")
    monkeypatch.setattr(half, "available", lambda: False)
    _solve(tiny_stack(), (0.6,), "auto")
    _solve(tiny_stack(), (0.6,), "fp16")
    assert routes == ["fp32"] * 3


@pytest.mark.parametrize("factors", ["auto", "fp16", "fp32"])
def test_cpu(factors, routes):
    _solve(tiny_stack(), (0.6,), factors, device="cpu")
    assert routes == ["fp32"]


def test_option():
    assert DEFAULT.factors == "auto"
    assert [SolverConfig(factors=x).factors for x in ("auto", "fp16", "fp32")] == ["auto", "fp16", "fp32"]
    for bad in ("fp64", "FP16", None):
        with pytest.raises(ValueError, match="factors"):
            DEFAULT.replace(factors=bad)
