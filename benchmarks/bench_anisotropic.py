"""Time and accuracy of anisotropic layers against the isotropic route and against modal RCWA with an eigendecomposition of the 4N matrix.

One freeform layer (0.5 um, 64 x 64 design, period 0.6 um x 0.6 um) on glass, 3 wavelengths x 3 directions = 9 solves for both polarisations,
square orders (o, o).  Materials: index-2 isotropic (2N route), a biaxial crystal turned about z (in-plane anisotropy, 2N route with the adjoint
gradient) and the same crystal tilted out of the plane (full tensor, 4N route with its adjoint gradient).  The eigendecomposition reference solves
the full tensor by torch.linalg.eig of the 4N matrix and one linear system (value only).  Errors: complex64 against complex128 of the same route,
and the complex128 route against the complex128 eigendecomposition, largest over the efficiencies.

    python bench_anisotropic.py results/anisotropic.json
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

import spectra_rcwa
from spectra_rcwa import RCWAForward, Ray, Stack

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from aniso_reference import eig_field, rotated  # noqa: E402

CRYSTAL = np.diag([4.0, 4.6, 5.2]).astype(complex)
MATERIALS = {"isotropic": 4.0, "in_plane": rotated(CRYSTAL, 0.0, 0.5), "full": rotated(CRYSTAL, 0.8, 0.5)}


def density(n=64, seed=0):
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(n) * n
    kernel = np.exp(-(k[:, None] ** 2 + k[None, :] ** 2) / (2 * (n / 10) ** 2))
    field = np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * kernel).real
    return torch.as_tensor(0.1 + 0.8 * (field > 0))


def forward(eps, orders, dtype, device):
    st = Stack(period_um=(0.6, 0.6), thickness_um=0.5, density_shape=(64, 64), fourier_orders=(orders, orders), eps_design=eps, eps_fill=1.0,
               eps_in=1.0, eps_out=1.46 ** 2)
    rays = [Ray(math.radians(t), math.radians(p), 1.0) for t, p in ((0.0, 0.0), (10.0, 30.0), (20.0, 75.0))]
    return RCWAForward(stack=st, rays=rays, wavelengths_nm=[450.0, 550.0, 650.0], dtype=dtype, device=device)


def objective(t, r):
    w = torch.linspace(-1.0, 1.0, t.shape[1], dtype=t.real.dtype, device=t.device)[None, :, None]
    return (t * w).sum() + 0.5 * (r * w.flip(1)).sum()


def timed(fn, repeat=5):
    fn()
    fn()
    times = []
    for _ in range(repeat):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--orders", type=int, nargs="+", default=[3, 5, 7, 9])
    args = ap.parse_args()
    dev = "cuda"
    rho = density()
    rows = []
    for o in args.orders:
        for name, eps in MATERIALS.items():
            f64, f128 = forward(eps, o, torch.complex64, dev), forward(eps, o, torch.complex128, dev)
            r32, r64 = rho.float().to(dev), rho.to(dev)

            def value():
                with torch.no_grad():
                    return f64.efficiencies([(r32, 0.5)])

            def value_grad():
                x = r32.clone().requires_grad_(True)
                objective(*f64.efficiencies([(x, 0.5)])).backward()
                return x.grad

            with torch.no_grad():
                t32, q32 = f64.efficiencies([(r32, 0.5)])
                t64, q64 = f128.efficiencies([(r64, 0.5)])
            row = dict(orders=o, material=name, size=(4 if name == "full" else 2) * f64.n_orders, value_ms=1e3 * timed(value),
                       value_grad_ms=1e3 * timed(value_grad),
                       error_c64=float(torch.cat(((t32.double() - t64).abs(), (q32.double() - q64).abs())).max()),
                       energy_c128=float((t64.sum(1) + q64.sum(1) - 1).abs().max()))
            if name == "full":
                torch.backends.cuda.preferred_linalg_library("default")         # the solves above may have selected MAGMA
                for dtype, key, rr in ((torch.complex64, "eig_c64_ms", r32), (torch.complex128, "eig_c128_ms", r64)):
                    ff = f64 if dtype == torch.complex64 else f128
                    with torch.no_grad():
                        e, z = ff._econv(rr[None])
                        g = ff._solves(0, None)
                        ee, zz = e[g.lam_index], z[g.lam_index]
                        row[key] = 1e3 * timed(lambda: eig_field(ff, ee, zz, g, 0.5), repeat=3)
                with torch.no_grad():
                    below, _ = f128.stack_field([(r64, 0.5)], return_top=True)
                    e, z = f128._econv(r64[None])
                    g = f128._solves(0, None)
                    ref, _ = eig_field(f128, e[g.lam_index], z[g.lam_index], g, 0.5)
                row["field_error_vs_eig_c128"] = float((below - ref).abs().max() / ref.abs().max())
            print(json.dumps(row), flush=True)
            rows.append(row)
            del f64, f128
            torch.cuda.empty_cache()
    meta = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, spectra_rcwa=spectra_rcwa.__version__, platform=platform.platform(),
                solves=9, layer_um=0.5)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(dict(meta=meta, rows=rows), indent=1))


if __name__ == "__main__":
    main()
