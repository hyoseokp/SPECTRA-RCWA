"""Complex frequencies: field amplitudes analytic in the frequency, resonance poles."""
import numpy as np
import pytest
import torch

from spectra_rcwa import ColorRouterForward, Ray, Stack
from spectra_rcwa import problem as P


def _grating(eps, d, theta, **extra):
    return dict(period_um=[1.0, 1.0], fourier_orders=[20, 0], incidence=[dict(theta_deg=theta, phi_deg=0.0)], eps_in=1.0, eps_out=1.0,
                eps_design=eps, eps_fill=1.0, device="cpu", rayleigh_nudge=0.0,
                layers=[dict(thickness_um=d, pattern=dict(type="lamellar", fill_factor=0.5, axis="x"))], **extra)


def _r00_s(problem, fs):
    out = P.amplitudes(dict(problem, frequencies=[[complex(f).real, complex(f).imag] for f in fs]))["arrays"]
    return out["r"][:, 0, list(map(tuple, out["orders"])).index((0, 0)), 1, 1]


def test_slab_matches_airy_at_complex_frequencies():
    n1, n2, n3, d = 1.0, 2.0, 1.46, 0.37
    fs = [1.85 - 0.05j, 1.85 + 0.05j, 1.2 - 0.3j, 2.4 - 0.15j]
    pb = P.example("slab")
    pb.pop("wavelengths_nm")
    pb.update(device="cpu", frequencies=[[f.real, f.imag] for f in fs])
    out = P.amplitudes(pb)["arrays"]
    k0 = list(map(tuple, out["orders"])).index((0, 0))
    for i, f in enumerate(fs):
        b = 2 * np.pi * f * n2 * d
        r12, r23 = (n1 - n2) / (n1 + n2), (n2 - n3) / (n2 + n3)
        den = 1 + r12 * r23 * np.exp(2j * b)
        t = 2 * n1 / (n1 + n2) * 2 * n2 / (n2 + n3) * np.exp(1j * b) / den
        r = (r12 + r23 * np.exp(2j * b)) / den
        assert abs(out["t"][i, 0, k0, 0, 0] - t) < 1e-8 and abs(out["r"][i, 0, k0, 0, 0] - r) < 1e-8


def test_amplitudes_continue_the_real_axis_analytically():
    """At normal incidence the value at the centre of a circle, here on the real axis and solved there as a real wavelength, is the mean
    over the circle; every order of the substrate and superstrate is continued through the branch of kz."""
    pb = P.example("pillar_array")
    pb.pop("wavelengths_nm")
    pb.update(device="cpu", rayleigh_nudge=0.0)
    f0 = 1 / 0.55
    zs = f0 + 0.02 * np.exp(2j * np.pi * np.arange(48) / 48)
    pb["frequencies"] = [f0] + [[z.real, z.imag] for z in zs]
    out = P.amplitudes(pb)["arrays"]
    for a in (out["t"], out["r"]):
        assert np.abs(a[0] - a[1:].mean(0)).max() < 1e-11


@pytest.mark.parametrize("eps, d, theta, pole", [
    (4.0, 0.25, 10.0, 0.7310323795 - 0.0121207974j),
    (2.25, 0.10, 0.0, 0.9845442319 - 0.0040766383j),
    (2.25, 0.10, 5.0, 0.9072991619 - 0.0015525441j),
])
def test_guided_mode_resonance_poles_agree_with_s4(eps, d, theta, pole):
    """Poles of the s reflection of a lamellar grating, found by Newton on 1/r; the references are the poles S4 1.1 finds with the same
    41 orders (its complex frequency also keeps the in-plane wavevector of Re(f))."""
    pb = _grating(eps, d, theta)
    z = pole + 2e-4
    for _ in range(30):
        g = 1 / _r00_s(pb, [z, z + 1e-7])
        dz = -g[0] / ((g[1] - g[0]) / 1e-7)
        z += dz
        if abs(dz) < 1e-13:
            break
    assert abs(z - pole) < 1e-9


def test_powers_and_gradients_are_refused_at_complex_frequencies():
    pb = _grating(4.0, 0.25, 0.0, frequencies=[[0.9, -0.01]])
    with pytest.raises(ValueError, match="amplitudes"):
        P.solve(pb)
    st = Stack(period_um=(1.0, 1.0), thickness_um=0.25, density_shape=(16, 1), fourier_orders=(2, 0), eps_design=4.0, eps_fill=1.0,
               rayleigh_nudge=0.0)
    fwd = ColorRouterForward(stack=st, rays=[Ray(0.0, 0.0, 1.0)], wavelengths_nm=[1000 / (0.9 - 0.01j)], device="cpu", dtype=torch.complex128)
    rho = torch.zeros(16, 1, dtype=torch.float64)
    rho[:8] = 1
    with pytest.raises(ValueError, match="amplitudes"):
        fwd.efficiencies([(rho, 0.25)])
    with pytest.raises(NotImplementedError):
        fwd.amplitudes([(rho.requires_grad_(True), 0.25)])


def test_real_frequencies_give_the_wavelength_results():
    pb = P.example("two_layer_grating")
    pb["device"] = "cpu"
    a = P.amplitudes(pb)["arrays"]
    pb["frequencies"] = [1000.0 / w for w in pb.pop("wavelengths_nm")]
    b = P.amplitudes(pb)["arrays"]
    assert np.abs(a["t"] - b["t"]).max() < 1e-12 and np.abs(a["r"] - b["r"]).max() < 1e-12
