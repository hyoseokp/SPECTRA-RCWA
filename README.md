# SPECTRA-RCWA: Differentiable GPU RCWA Solver for PyTorch

[![PyPI](https://img.shields.io/pypi/v/spectra-rcwa.svg)](https://pypi.org/project/spectra-rcwa/)
[![PyPI downloads](https://img.shields.io/pypi/dm/spectra-rcwa.svg)](https://pypi.org/project/spectra-rcwa/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24459563.svg)](https://doi.org/10.5281/zenodo.24459563)
[![Python](https://img.shields.io/pypi/pyversions/spectra-rcwa.svg)](https://pypi.org/project/spectra-rcwa/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/hyoseokp/spectra-rcwa/blob/main/LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2611.30305-b31b1b.svg)](https://arxiv.org/abs/2611.30305)

**Eigendecomposition-free, GPU-batched RCWA with adjoint gradients: 144 solves with gradients in 56 ms on one GH200, at least 35 times faster than the other GPU RCWA codes we tested.**

![Figure 1](https://raw.githubusercontent.com/hyoseokp/spectra-rcwa/main/docs/figures/fig1_concept.png)

**Figure 1: SPECTRA-RCWA advances all solves of an objective as one batch of matrix products.** (a) One step across a layer of thickness d carries the tangential fields e (green) and h (red) from z = d to z = 0 by exp(−iωdM). SPECTRA-RCWA builds this step from matrix products alone: the layer matrix A = PQ, its powers, and the power series C, S and G, where the even part cos(ωdM) fills the diagonal blocks and the odd part −i sin(ωdM) the off-diagonal ones. Working on A (2N x 2N) instead of M (4N x 4N) makes each product 8 times cheaper and storage 4 times smaller. Bottom: at a cutoff, where an eigenvalue ν of A is zero, the square root used by modal RCWA has no derivative (dashed line: imaginary part), whereas cos(ωdν^(1/2)) remains smooth. (b) Modal RCWA diagonalises the layer matrices of one solve at a time, which keeps few GPU cores busy, and repeats this for the B solves of an objective (wavelengths and angles). SPECTRA-RCWA sends all B solves as one batch of matrix products, which occupies the whole GPU, and returns their values and, from one adjoint field, the gradient. Bars: time of one objective (schematic). The factors are those of the paper's imaging objective on one GH200 (value and gradient): 122 times faster than a batched modal solver that gives the layer matrices of all solves to one call of torch's eigensolver on the GPU, more than 200 times faster than torcwa, which runs one solve at a time; forward evaluation is more than 1,000 times faster than S4 on the 72 cores of the Grace CPU.

![Speed comparison](https://raw.githubusercontent.com/hyoseokp/spectra-rcwa/main/docs/figures/speed_comparison.png)

**Figure 2: Time for 144 solves (9 wavelengths x 16 incidence directions, both polarisations, (8, 8) orders, 578 x 578 layer matrices) of a 0.25 µm freeform layer, one GH200.** (a) Value only. (b) Value and gradient with respect to all 64 x 64 pattern values. Ratios are against SPECTRA-RCWA on the same problem. S4 was measured on a problem of the same size (0.8 µm layer, 128 x 128 binary values) on the 72 cores of the Grace CPU; its ratio uses SPECTRA-RCWA's value time there (56 ms). Light grey: codes on the CPU. Drawn by `scripts/make_speed_bar.py` from `benchmarks/results/`.

| code | device, precision | value (s) | value + gradient (s) | max error of T00 | peak memory (GiB) |
|---|---|---|---|---|---|
| **SPECTRA-RCWA 1.8.2** | GH200, complex64 | **0.038** | **0.056** | 6.8e-7 | 2.9 |
| SPECTRA-RCWA 1.6.2 (version of [the paper](#citation)) | GH200, complex64 | 0.18 | 0.21 | 2.0e-6 | 6.1 |
| TorchRDIT 0.2.0 | GH200, complex64 | 1.3 | 2.5 | 3.3e-6 † | 75.3 |
| fmmax 1.7.1 (FFT formulation) | GH200, complex64 | 9.7 | 9.8 | 1.1e-3 ‡ | 10.2 |
| torcwa 0.1.4.2 | GH200, complex64 | 16 | 18 | 2.6e-5 | 2.0 |
| Meent 0.13.2 (torch) | GH200, complex128 | 17 * | 19 * | 1.4e-3 § | 4.7 |
| Meent 0.13.2 (JAX) | GH200, complex128 | 97 * | 219 * | 1.4e-3 § | 0.6 |
| grcwa 0.1.2 | Grace CPU, complex128 | 13 | 47 | 2.8e-10 | 38.1 (host) |
| inkstone 0.3.15 | Grace CPU, complex128 | 15 | no gradient | 1.9e-2 § | 33.0 (host) |
| rcwa 1.0.48 | Grace CPU, complex128 | 33 | no gradient | 2.8e-10 | 32.0 (host) |
| S4 | Grace CPU, 72 processes | 59 (other problem, see Figure 2) | no gradient | | |

Error: largest absolute error of the zeroth-order transmission (average of two orthogonal polarisations) over the 144 solves, against the complex128 eigendecomposition solution at the same (8, 8) orders, with the Laurent rule and rectangular truncation. \* timed on 16 of the 144 solves (one wavelength, all directions) and multiplied by 9, with the error over these 16 (5.7e-3 over all 144, from an earlier run of the same version): Meent solves one wavelength and direction per call. † TorchRDIT with the series order of its paper, all 16 directions at once (1.3 / 2.6 s and 37.8 GiB with 8 at a time). ‡ with TF32 matrix products, JAX's default on this GPU; 2.0e-5 with FP32 products (`jax_default_matmul_precision="highest"`), torch's default, in 9.7 / 9.9 s. § includes the difference from the discretisation of the reference: Meent uses Li's inverse rule, inkstone circular truncation and shapes with a Gibbs correction. TorchRDIT and rcwa take one solve per polarisation, SPECTRA-RCWA one for both. SPECTRA-RCWA 1.8.2 was timed on 2026-12-28 and the other rows on 2026-12-23, on nodes with four GH200, the GPU codes with one GPU and 16 cores of its Grace CPU (SPECTRA-RCWA with 8 threads and all 72 cores available), with PyTorch 2.16.0 or JAX 0.12.2 as released (Meent (JAX): JAX 0.9.1, with which it takes less time and has the smaller error; SPECTRA-RCWA 1.6.2: PyTorch of NVIDIA's container 25.11, with 2.16.0 the same times within 4 %), grcwa, inkstone, rcwa and S4 on all 72 cores of a Grace CPU with one process per core (host memory: the sum of the processes); the first call of each GPU code is not counted. torcwa spends 61 % of the time for the value in the eigendecompositions. For a 1 µm layer SPECTRA-RCWA takes 0.070 / 0.11 s (0.26 / 0.31 s in version 1.6.2); the time of fmmax, torcwa and Meent does not depend on the thickness, and TorchRDIT needs slices set by hand, here of 0.25 µm (1.9 / 4.0 s, error 1.7e-5). The other codes and versions as installed from PyPI on 2026-12-22 and 23 (S4 1.1 from source), each with its documented API and default settings, apart from the formulation of fmmax, the rectangular truncation of fmmax, grcwa and S4, and the series order and slices of TorchRDIT; script: `benchmarks/compare_other_rcwa.py` (the calls of every code but TorchRDIT and S4; it needs files that are not distributed here), whose functions for grcwa, inkstone and rcwa ran in 72 processes at once. Records: `benchmarks/results/`.

SPECTRA-RCWA is an open-source (MIT) solver for periodic layered structures by rigorous coupled-wave analysis (RCWA, also called the Fourier modal method, FMM) that needs no eigendecomposition. It is written in PyTorch, runs many solves as one batch on a GPU (or on the CPU), and returns diffraction efficiencies, fields and the gradient of any objective with respect to every pixel of the pattern from one adjoint field. Use it to simulate and optimise diffraction gratings, metagratings, metasurfaces, photonic-crystal slabs, thin-film stacks and colour routers, in particular when an inverse design needs value and gradient over many wavelengths and incidence angles, for thick or multilayer patterns, or near the cutoff of a diffraction order, where eigendecomposition gradients fail.

If you use SPECTRA-RCWA in research, please [cite the paper](#citation). If it is useful to you, a GitHub star helps other researchers find it.

```bash
pip install spectra-rcwa            # or, from source: pip install git+https://github.com/hyoseokp/spectra-rcwa
pip install "spectra-rcwa[mcp]"     # adds the MCP server for AI agents (spectra-rcwa mcp)
```

```python
import math, torch
from spectra_rcwa import RCWAForward, Ray, Stack

# lamellar grating: index-2.0 ridges in air, period 1 um, depth 0.5 um, fill factor 0.5; 633 nm at 10 degrees; 41 orders
stack = Stack(period_um=(1.0, 1.0), thickness_um=0.5, density_shape=(512, 1), fourier_orders=(20, 0), eps_design=4.0)
fwd = RCWAForward(stack=stack, rays=[Ray(math.radians(10.0), 0.0, 1.0)], wavelengths_nm=[633.0], dtype=torch.complex128)
x = torch.arange(512, device=fwd.device) / 512                  # sample positions in periods
rho = ((x >= 0.25) & (x < 0.75)).double()[:, None].requires_grad_()   # density: 1 = ridge, 0 = air
T, R = fwd.efficiencies([(rho, 0.5)])                           # [solves, orders, (p, s)]; order m at index m + 20
print(T[0, 21], T.sum(1) + R.sum(1))                            # +1 order (0.4493, 0.2665), T + R = 1 for a lossless grating
T[0, 21, 0].backward()                                          # rho.grad: d(+1 order, p) / d(density)
```

Measured (version 1.8.2, complex64 on one GH200; records in `benchmarks/results/`):

* 144 solves with 578 x 578 layer matrices (16 incidence directions x 9 wavelengths, both polarisations, (8, 8) orders) give the value and the gradient with respect to all 64 x 64 design values of a 0.25 µm layer in 56 ms (0.39 ms per solve). With a circle of orders instead of a rectangle (`truncation="circular"`), 144 solves of a 0.8 µm layer of 128 x 128 values take 62 ms at 9 orders (506 x 506) and 48 ms at 8, against 85 ms at (8, 8) rectangular.
* Compared with TorchRDIT 0.2.0, another eigendecomposition-free RCWA, on the same problems and GPU: 45 times less time for value and gradient of a 0.25 µm layer and 35 times for 1 µm (34 and 27 times for the value alone), at a peak GPU memory of 2.9 against 75.3 GiB and 5.3 against 52.2 GiB (TorchRDIT with 16 and 8 directions at once; half as many take half the memory and 3 to 7 % more time). TorchRDIT takes one solve per polarisation, SPECTRA-RCWA one for both. The largest error of T00 is below 1e-6 at both thicknesses, against 3.3e-6 and 1.7e-5. SPECTRA-RCWA chooses the number of steps from the layer thickness, so thick layers need no slicing setting.
* On a 144-solve evaluation with 128 x 128 design values (a 0.8 µm layer, 16 directions x 9 wavelengths), value and gradient take 0.090 s, more than 200 times faster than torcwa (19 s) on the same GPU. The gradient agrees with a complex128 reference to 1.0e-6, and to 7.8e-6 on a layer with an order at cutoff, where the relative error of torcwa's gradient lies between 0.1 and 4.6, depending on the rounding.
* In complex128 that evaluation takes 0.19 s, against 0.48 s with FP64 factors (see [FP16 factors](#fp16-factors-on-the-tensor-cores)). The results agree to 5.6e-15.
* One solve at a time (one wavelength and direction, both polarisations): 26 ms for the value and 43 ms with the gradient for the `pillar_array` example at 578 x 578 layer matrices, through the JSON interface. Most of this time does not depend on the matrix size (15 and 35 ms at 162 x 162). The value of a 0.5 µm layer of random pixels takes 58 ms at 2178 and 0.48 s at 7442.

Agents: read [AGENTS.md](https://github.com/hyoseokp/spectra-rcwa/blob/main/AGENTS.md), or run `spectra-rcwa mcp` for tools that set up, check and solve a grating problem ([llms.txt](https://github.com/hyoseokp/spectra-rcwa/blob/main/agents/llms.txt)).

[How it works](#what-it-does) · [Install](#install) · [Efficiencies](#diffraction-efficiencies) · [Scope and conventions](#scope-and-conventions) · [Speed and accuracy](#speed-and-accuracy) · [Agents and MCP](#ai-agents-and-mcp) · [Citation](#citation)

SPECTRA-RCWA stands for a spectral propagation engine for coupled-wave theory with recursive admittance.

## What it does

Classical RCWA diagonalises the layer matrix A = PQ and builds the layer S-matrix from the eigenvectors W and
the eigenvalues kz². The S-matrix never needs the eigenvectors themselves: every expression W f(kz) W⁻¹ is a matrix function
of A. Since the fields obey e′ = iωPh and h′ = iωQe (z downward), a step h of a layer needs only functions that are entire
in A, with no square root:

    C = cos(ωh A^(1/2)),   S = sin(ωh A^(1/2)) / A^(1/2),   G = (C − I) / A
    e(0) = C e(h) − iS P h(h),   h(0) = −iQS e(h) + (I + QGP) h(h)

From the output medium upwards, with h(h) = Y e(h):

    D = (C − iSPY)⁻¹,   e(h) = D e(0),   Y_top = (Y + QGPY − iQS) D

On a recent GPU the matrices of a solve are by default computed in FP16, and the fields are then corrected in the precision of the solve
([FP16 factors](#fp16-factors-on-the-tensor-cores)). With factors in the precision of the solve (`SolverConfig(factors="fp32")`, and always on the CPU) this package computes

* **C, S and G** by scaling, a degree-6 polynomial in A (Paterson–Stockmeyer, four GEMMs; in complex128 degree 8 and six GEMMs) and double-angle steps on C − I, which unlike
  steps on C lose no digits while the argument is small: GEMMs only (`spectra_rcwa.matfun.cos_sinc`). A batch of GEMMs is one cuBLAS call; large complex64 products, and complex128 ones on a GeForce, run as three real products each (`spectra_rcwa.kernels.product`);
* **the recursion** from the output medium upwards with one batched inverse per step, and a pass over two right-hand sides from the input to the output; in complex64 on a GPU the topmost step needs no inverse, only LU factors for two right-hand sides. An evanescent
  order makes C and S large, so a layer is cut in steps with ωh max(k) at most 4.5 (`SolverConfig.max_step_phase`): 3 steps for
  0.25 µm at (8, 8) orders and a period of 2 µm;
* **for a layer of 5 steps or more** (`SolverConfig.block_from_steps`; about 0.5 µm at these orders and this period) its S-matrix instead: one thin step (at most 6.5) in the
  wave basis of a fixed reference admittance, then Redheffer products of the layer with itself, r doublings for 2^r steps with
  r + 1 inverses (`spectra_rcwa.blocks`); neighbouring layers of this kind hand over their reflection matrix, without an admittance in between;
* **a uniform layer of a JSON problem** in closed form per order, since it does not couple the orders (`RCWAForward.uniform_block`);
* **the gradient from one adjoint field** (`spectra_rcwa.adjoint`), with no graph. The objective needs the field for two incident polarisations only, and for a variation of P and Q

      dJ = Re ∫ iω (a^H dP h + b^H dQ e) dz,   a' = iω Q^H b,   b' = iω P^H a

  with a = V_i^H b at the top of the stack and a + V_o^H b = dJ/d(field below) at its bottom. The factors saved by the forward pass give (e, h) and (a, b) on the planes between the steps, stable in both directions, in products with
  two columns; a short Taylor series from each plane gives them on Gauss–Legendre nodes, and the integral is a low-rank sum;
* **P and Q by structure**: P = J + K_L E⁻¹ K_R and Q = −K_L K_R + [[0, −E], [E, 0]] with K_R K_L = 0, so A = PQ needs two GEMMs of a quarter of the size, a product with P costs a quarter of a dense GEMM and one with Q half of it. The elementwise parts run as single NVRTC passes (`spectra_rcwa.kernels`).

The layers need no eigensolver, no square root, no branch choice and no P⁻¹. All solves of an evaluation go into one batch on the GPU,
the gradient has neither 1/(λi − λj) nor 1/√λ terms, and a layer order at cutoff (λ near 0) needs no special handling. In complex128 the adjoint field agrees with autograd through the same forward pass to about 1e-14.
`AUTOGRAD_ROUTE` switches off the adjoint field, for comparison: autograd through dense P and Q (the products by structure run without a graph only), pivoted inverses, degree 8, the route of the commit before them.

### FP16 factors on the tensor cores

The tensor cores of a GPU multiply FP16 matrices several times faster than its other units multiply FP32 ones. The factors of a solve (the series
in A, the S-matrices and their inverses) are therefore computed in FP16, and the fields are then corrected in the precision of the solve, FP32 or FP64
(`spectra_rcwa.mixed`, since 1.8.0). This is the iterative refinement in mixed precision of [Haidar et al.](https://doi.org/10.1098/rspa.2020.0110), with the
S-matrices of the layers in the place of LU factors:

* **factors**: S and G of half a step as polynomials of degree 4 in A with C = I + GA, the S-matrix of the step seen from its middle plane, doublings, and the
  elimination of the stack from both ends to its middle, without the S-matrix of the whole stack. The matrices are inverted without pivoting. In FP16 these factors have errors of
  about 1 %;
* **defect**: the unknowns are the waves going down and up on the planes between the steps. From each plane a Taylor series in P and Q, in the precision of the
  solve, continues the fields to the middle of the steps above and below, where those from both sides must agree. The defect is their difference, and it takes
  products of the permittivity matrices with a few columns only;
* **corrections**: the factors turn the defect into a correction of the waves, which reduces the error 10 to 200 times in most problems, and less in some
  thick layers, in some metals and near a resonance. The iterates are combined so that the remaining correction is smallest (GMRES). The errors of the factors set how
  many corrections it takes, usually two or three in complex64, and do not reach the result, which is about as accurate as with factors in the precision of the solve;
* **gradient**: the adjoint field solves the conjugate transposed system with the same factors, and the Taylor terms of both fields give the integral above.

Value and value + gradient of 144 solves of a 0.8 µm layer on a GH200 with version 1.8.2, the evaluation of [Speed and accuracy](#speed-and-accuracy):

| precision | FP16 factors: value / + gradient (s) | peak memory (GiB) | factors in the precision of the solve: value / + gradient (s) | peak memory (GiB) |
|---|---|---|---|---|
| complex64 | 0.055 / 0.090 | 4.0 | 0.23 / 0.27 | 7.0 |
| complex128 | 0.099 / 0.19 | 6.1 | 0.41 / 0.48 | 15.6 |

On Hopper GPUs (H100, H200, GH200) the products of matrices larger than 200 x 200 use the warpgroup instruction of the tensor cores, `wgmma` (since 1.8.2).

FP16 factors need isotropic layers, a real frequency, torch 2.8 or newer and a GPU of compute capability 8.0 or newer (RTX 30 series, A100 and later). The other
solves have their factors in the precision of the solve: on the CPU and on older GPUs, with anisotropic layers, a stored layer or a `uniform_block` in the stack
(`solve` uses these for uniform layers and for layers of other materials in a JSON problem), and with `factorization="normal"` in a crossed grating. By default this
also holds for what mostly takes less time that way on a GH200: small problems without a gradient (`mixed.SMALL`), small problems in complex128 on a GPU with many FP64
units (`mixed.SMALL_64`), and thick layers, because the defect takes time in proportion to the number of steps: more than 2N/32 steps per layer on average (more than 8 for
2N below 256), or more than 15 wavelengths in the material. On an RTX 5880 Ada most thick layers took less time with `factors="fp16"`. In the problem above the limit is 18 steps; a layer of 2 µm has 16 and one of 4 µm has 32. A solve
whose corrections do not converge, for example close to a resonance or through a thick metal layer, is repeated with factors in the precision of the solve; the
others of its batch keep theirs, unless there are many such solves or the batch is small. The option `SolverConfig.factors` ([below](#minimal-example)) chooses
between the two.

### Thick layers and stored layers

A layer's S-matrix depends on that layer alone, so it can be kept, for instance for a layer stack below a design that does not change:

```python
with torch.no_grad():                                  # a stored layer needs no graph
    pd = fwd.layer_block(rho_pd, 3.0)                  # (T, R), each [solves, 2N, 2N], in a fixed reference basis
below = fwd.stack_field([(rho_a, 0.25), (rho_b, 0.25), pd])                  # field below the stack, [solves, 2N, 2]
below, top = fwd.stack_field([(rho_a, 0.25), pd], return_top=True)           # and at the top of it
```

A stack with a stored layer is solved without FP16 factors. The reference medium is a fictitious lossy one (ε = 4 + 4i), so I − RR has no real pole at a guided mode of the layer and no order has a
Rayleigh point in it, unlike a vacuum basis. Recursion and doubling, both with FP32 factors, against complex128 through Γ with 14 iterations (T, R and A against the recursion in complex128), which they match to 6.8e-13 in complex128
(complex64; GH200; (8, 8) orders, 540 nm; errors and steps for one ray, time and memory for 16 rays in one batch, where the recursion takes 14 steps at 1.5 µm and 27 at 3 µm):

| layer | route | value error | gradient error | T and R error | time per solve (ms) | memory per solve (MiB) |
|---|---|---|---|---|---|---|
| SiN 0.8 µm | recursion, 7 steps | 2.7e-08 | 3.7e-05 | 3.7e-06 | 6.2 | 63 |
| SiN 0.8 µm | doubling, 8 steps | 9.3e-08 | 1.1e-05 | 7.7e-06 | 4.3 | 54 |
| SiN 1.5 µm | recursion, 13 steps | 5.2e-08 | 4.2e-05 | 1.4e-06 | 10.7 | 98 |
| SiN 1.5 µm | doubling, 16 steps | 2.3e-08 | 1.4e-05 | 4.8e-06 | 4.8 | 66 |
| SiN 3 µm | recursion, 25 steps | 6.1e-08 | 3.6e-05 | 2.6e-06 | 19.2 | 171 |
| SiN 3 µm | doubling, 32 steps | 1.1e-08 | 5.5e-05 | 5.1e-06 | 5.5 | 84 |
| Si (ε = 17.1 + 0.28i) with a 0.2 µm oxide trench, 3 µm | recursion, 25 steps | 5.0e-08 | 2.9e-05 | 6.5e-06 | 19.6 | 175 |
| Si (ε = 17.1 + 0.28i) with a 0.2 µm oxide trench, 3 µm | doubling, 32 steps | 3.2e-08 | 3.1e-05 | 2.3e-06 | 5.6 | 88 |

The absorbing layer has A = 0.7146 and 0.7141 (reference 0.7146 and 0.7141) for the two polarisations, with A = 1 − T − R from the fluxes; in the lossless layers
that A is at most 7.7e-06. Central differences of complex128 along the adjoint gradient at 3 µm: 0.0094546 against its norm 0.0094547 (SiN, doubling), 0.0051777 against 0.0051778 (Si, doubling).
Per solve, doubling is faster from about 3 steps on (6.5 against 6.0 ms at 3 steps and 12.2 against 7.8 ms at 7, in a stack of two), but at 4 steps each further layer of a stack needs less memory for the gradient through the recursion (28 against 30 MiB per solve), so with FP32 factors a layer goes through its S-matrix from 5 steps on (from 7 up to version 1.5, with a smaller thin step).

### Option: the route through Γ, before the patch

`SolverConfig(boundary="direct", boundary_inverse="block")` is the earlier route, before the entire functions, kept as an option and as a check, and `boundary="smatrix"` with `REFERENCE_C128` its converged
complex128 reference. Γ = A^(1/2) (branch Im kz ≥ 0) comes from the product form of the Denman–Beavers iteration with norm scaling
μ = (‖M⁻¹‖ / ‖M‖)^(1/4), the exact identity Y₀M₀⁻¹ = I in the first step, and a third-order series for M^(−1/2) at the end (4 batched
inverses plus GEMMs); E = exp(iωdΓ) from scaling and squaring with a degree-18 Taylor polynomial; the boundary conditions from a
2 x 2 block system eliminated with two inverses and an adjoint written by hand with O(n²r) work beyond the saved inverses
(r = 2 polarisations). The CUDA path adds hand-written backward passes for the Denman–Beavers steps and the squarings, NVRTC-compiled
fused kernels for linear combinations and for K_i = P Y_i, K_o = P Y_o, a sync-free pivoted batched LU, and a block-recursive (GEMM-only)
inverse for the well-conditioned matrices (`spectra_rcwa.kernels`). Everything falls back to plain PyTorch on the CPU.

This route is not reliable at an order at cutoff, because Γ is not analytic at λ = 0. Value and gradient are smooth there only through
cancellations: if P has the small singular value (about |λ|), the adjoints of P through A = PQ and through K = PY each grow as 1/|λ| and
sum to O(1). That needs Γ² = PQ far below the rounding error of a complex64 A, so computing Γ and E alone in complex128 does not help,
and an iteration converged for λ, which 4 Denman–Beavers steps are not at any precision; with a small complex pair of eigenvalues 4 steps
give a wrong value with no sign of it (T = 0.76 where the converged value is 0.96). The relative gradient error grows as 1/λ². On an 8-layer
design about one layer solve in 288 has ‖A⁻¹‖_F above 1e6, and such a solve can dominate the gradient of the whole evaluation. That is why the default changed. The default route (this work, with FP16 factors) against the route through Γ on a GH200, with version 1.8.2:

| design | route | value + gradient (s) | peak memory (GiB) | value error | gradient error (rel. L2) |
|---|---|---|---|---|---|
| grey, 144 solves, the objective | default | 0.0895 | 4.0 | 7.1e-07 (Tabs) | 1.0e-06 |
| same | through Γ | 0.419 | 15.9 | 7.5e-06 (Tabs) | 9.8e-04 |
| binary, 144 solves, the objective | default | 0.0890 | 4.0 | 5.6e-07 (Tabs) | 4.3e-06 |
| same | through Γ | 0.419 | 15.9 | 1.2e-05 (Tabs) | 5.3e-03 |
| one layer of an 8-layer SiN/SiO2 design, 0.25 µm, 144 solves, the objective, with a solve at ‖A⁻¹‖_F = 4.5e6 | default | 0.0726 | 2.9 | 2.7e-07 (Tabs) | 7.8e-06 |
| same | through Γ | 0.387 | 14.8 | 9.0e-06 (Tabs) | 2.6e-01 |
| that 8-layer design, `MultiLayerForward`, random weights on Tabs, 16 rays at 420 nm | default | 0.129 | 2.1 | 4.1e-07 | 1.0e-05 |
| same | through Γ | 1.28 | 15.2 | 2.1e-06 | 2.1e-02 |

On the third case, central differences of complex128 along the gradient give 0.000665 against its norm 0.000665 for the default route, and 0.000643 against 0.000663 for the route through Γ.

## Install

```bash
pip install spectra-rcwa              # or pip install git+https://github.com/hyoseokp/spectra-rcwa
pip install "spectra-rcwa[mcp]"       # the MCP server for agents
```

From a checkout:

```bash
pip install -e .            # torch >= 2.6 and numpy; complex64 on CUDA needs torch >= 2.8
pip install -e ".[test]"    # pytest
pip install -e ".[figures]" # matplotlib, for scripts/make_figures.py
```

The NVRTC kernels of the complex64 CUDA path and of the FP16 factors use `torch.cuda._compile_kernel` (torch 2.8 or newer; tested with 2.8.0, 2.9.1, 2.10.0 and 2.16.0). The CPU, and complex128 with FP64 factors, run on plain torch. The torch wheel is enough, no CUDA toolkit or `CUDA_HOME` is needed. The FP16 factors need a GPU of compute capability 8.0 or newer (RTX 30 series, A100 and later); on older ones the factors have the precision of the solve. If the cuBLAS library that
torch loaded is not found automatically, set `SPECTRA_RCWA_CUBLAS` to its path.

## Minimal example

`RCWAForward` is the general forward model for periodic stacks. Here `response` returns the power reaching each quadrant of the
detector plane, averaged over the pupil and both polarisations. The wells R, G2, G1, B are named after a Bayer cell.
Use `responses` to evaluate a batch of patterns.

```python
import torch
from spectra_rcwa import RCWAForward, Stack, shifted_disk_pupil, value_and_grad

stack = Stack(period_um=(2.0, 2.0), thickness_um=0.8, density_shape=(64, 64), fourier_orders=(4, 4),
              eps_design=2.05 ** 2, eps_fill=1.0, eps_in=1.0, eps_out=1.46 ** 2, detector_z_um=1.25)
rays = shifted_disk_pupil(numerical_aperture=0.30, chief_ray_angle_deg=2.5, chief_ray_azimuth_deg=22.5)
fwd = RCWAForward(stack=stack, rays=rays, wavelengths_nm=(450.0, 540.0, 630.0))     # on the GPU if there is one

density = torch.rand(64, 64)
tabs = fwd.response(density.to(fwd.device))   # Tabs[well (R, G2, G1, B), wavelength], float64, differentiable
target = torch.eye(4, 3, dtype=torch.float64)
tabs, value, grad = value_and_grad(fwd, density, lambda t: (t * target).sum())
```

`examples/minimal.py` runs a smaller case of it on CPU or GPU. Permittivities can be numbers or functions of the wavelength
in µm. `SolverConfig` holds the solver options; `DEFAULT` is the configuration used for every number below unless another one is named, and
`REFERENCE_C128` is a converged complex128 configuration used as an accuracy reference.

`SolverConfig.factors` sets the precision of the factors, for example `RCWAForward(..., config=SolverConfig(factors="fp32"))`:

* `"auto"` (default): [FP16 factors](#fp16-factors-on-the-tensor-cores) where they apply, except for small problems without a gradient (in complex128 on a GPU with many FP64 units also with one) and thick layers, which on a GH200 mostly take less time without;
  otherwise as `"fp32"`;
* `"fp16"`: FP16 factors wherever they apply, at any size and thickness, and otherwise as `"fp32"`, without an error;
* `"fp32"`: factors in the precision of the solve, FP32 in complex64 and FP64 in complex128.

With FP16 factors the steps, series and nodes follow from the layer. The options `max_step_phase`, `cos_degree`, `cos_theta`, `block_from_steps`, `block_step_phase`, `adjoint_nodes`, `adjoint_tol`,
`layer_inverse`, `step_inverse`, `top_inverse` and `fused_kernels` belong to factors in the precision of the solve: `"auto"` takes those if one of them is changed, and `"fp16"` ignores them.

The option belongs to the Python interface: JSON problems, the command line and the MCP server run with `"auto"`.

### Diffraction efficiencies

`RCWAForward.efficiencies(layers)` returns (T, R), the power in every diffraction order of the substrate and of the superstrate over
the incident power. Each array has shape `[solves, N, 2]` with one column per incident polarisation. The same layers can be passed to
`stack_field` for the tangential electric field below the stack, or to `amplitudes` for the transmitted and reflected amplitudes.
Use `stack_field(layers, return_top=True)` to get the field at both faces of the stack.

```python
t, r = fwd.efficiencies([(rho_a, 0.25), (rho_b, 0.25)])      # order (m, n) at index (m + M) * (2 N + 1) + (n + N)
```

### Complex frequencies

`problem.amplitudes` returns the complex tangential field (E_x, E_y) of every reflected and transmitted order for unit p and s incidence, at
real wavelengths or at complex frequencies given as `frequencies` in 1/µm (c = 1, as in S4), each a number or `[re, im]`. The poles of these
amplitudes in the frequency are the resonances of the stack, Im f < 0 for a decaying one, so a guided-mode resonance and its Q come from
Newton's method on 1/r instead of a Lorentzian fit to a spectrum:

```python
from spectra_rcwa import problem

grating = dict(period_um=[1.0, 1.0], fourier_orders=[20, 0], incidence=[dict(theta_deg=5.0, phi_deg=0.0)], eps_in=1.0, eps_out=1.0,
               eps_design=2.25, eps_fill=1.0, rayleigh_nudge=0.0, precision="double",
               layers=[dict(thickness_um=0.10, pattern=dict(type="lamellar", fill_factor=0.5, axis="x"))])

def r_s(f):                                                    # reflected E_y of order 0 for s incidence
    out = problem.amplitudes(dict(grating, frequencies=[[f.real, f.imag]]))["arrays"]
    return out["r"][0, 0, list(map(tuple, out["orders"])).index((0, 0)), 1, 1]

f = 0.907 - 1e-4j                                              # near the reflection peak on the real axis
for _ in range(30):
    g0, g1 = 1 / r_s(f), 1 / r_s(f + 1e-7)
    f -= g0 / ((g1 - g0) / 1e-7)
print(f, "Q =", f.real / (-2 * f.imag))                        # 0.9072991619-0.0015525441j, Q = 292
```

The layers need nothing new: the step across a layer is cos and sinc of ωh√A, even in the square root, so it is analytic in the frequency and
has no branch to choose. Only the superstrate and substrate have one; at a complex frequency their kz is the analytic continuation of the
outgoing waves (Re kz + Im kz > 0, the branch cut away from the real axis), so a leaky order of a resonance grows away from the stack. As in S4,
the in-plane wavevector stays real, that of Re(f) in the direction of incidence, and a pole is a resonance at that real Bloch wavevector; at normal
incidence the amplitudes are analytic in f. `RCWAForward` takes complex wavelengths (1/f) the same way, with `amplitudes(layers)`.
Powers (`solve`, `efficiencies`, the wells) and gradients are refused at a complex frequency.

Checks (`tests/test_complex_frequency.py`): the poles of lamellar gratings at 0, 5 and 10 degrees (Q 30 to 292) agree with those S4 1.1 finds with
the same 41 orders to 1e-10; a slab agrees with the Airy formula at complex frequencies to 1e-8; at normal incidence the amplitudes satisfy Cauchy's
formula on a circle across the real axis to 1e-14, with the centre solved as a real wavelength.

### Scope and conventions

* Rectangular lattices with periods along x and y, and oblique ones: `lattice_angle_deg` is the angle between a1 = (Λx, 0) and a2 (60 or 120 with
  equal periods is hexagonal). An oblique lattice keeps a circle of orders (`truncation="circular"`), so a hexagonal pattern keeps its symmetry, has
  no Li rule, needs orders along both vectors and has no wells. The two periods, the two order counts and the two sides of the design grid can differ, and
  `fourier_orders=(M, 0)` is a 1D grating. On a rectangular lattice all (2M + 1)(2N + 1) orders are kept, or a circle of them with
  `truncation="circular"`. E⁻¹ in P is the inverse of the Laurent matrix. For the in-plane
  components a 1D grating uses Li's inverse rule, so TE and TM converge alike; a crossed grating uses the Laurent rule by default, as in torcwa,
  and Li's rules with `SolverConfig(factorization="li")`. `SolverConfig(factorization="normal")` uses a smooth normal tensor of the pattern; for smooth
  shapes of high index it needs far fewer orders: on a silicon pillar (period 0.5 µm, 633 nm) its largest efficiency error is 9.6e-3 at 226 x 226
  and 4.3e-3 at 394 x 394 matrices, against 6.3e-2 at 394 x 394 and 1.6e-2 at 3586 x 3586 with Laurent. It does not help for every
  pattern: on a freeform silicon layer of 0.3 µm its efficiencies still changed more with the orders than those of Laurent, up to 1594 x 1594 matrices. Metals and other high-contrast patterns converge slowly in the orders.
* A pattern mixes two non-magnetic materials linearly through the density, isotropic or with a 3 x 3 permittivity tensor each (see
  [Anisotropic layers](#anisotropic-layers)), and `MultiLayerForward` uses the same two in every layer; a
  uniform layer is density 0 or 1, or `uniform_block(eps, thickness_um)` for any permittivity. A patterned layer of other materials is
  `(fwd.permittivity_matrices(eps), thickness_um)`, with `eps` its permittivity map [H, W] (or [wavelengths, H, W]) of any number of isotropic
  materials.
* The time dependence is exp(−iωt), so absorption is Im ε > 0. Lengths are in µm, wavelengths in nm and `Ray` angles in radians (polar angle from
  z in the reference medium, azimuth from x). Light comes from the superstrate, which is lossless. The two columns of a field are the
  polarisations p cos φ − s sin φ and p sin φ + s cos φ, which are x and y at normal incidence.
* `density[i, j]` is the sample at x = iΛx/H, y = jΛy/W (band-limited samples, first index along x), with H and W at least 4 × orders + 1.
  In a JSON problem, `solve` uses exact Fourier coefficients instead of samples for lamellar layers, for rectangles and disks of a crossed grating,
  and for arrays with `pixels: true`; `convergence_in_orders` with a `tolerance` raises the orders until the efficiencies settle.
  The detector samples sit at (k + 0.5)Λ/S, and a well is its share of |E|² on the detector plane, a midpoint rule on `detector_samples`, times the
  total transmission.
* A real wavelength is solved at the exact frequency 1/λ, also on a Rayleigh point: an order of the superstrate or substrate with kz = 0 is
  taken at kz = 1e-8 k0, which gives the limit of the efficiencies to about 1e-10. `rayleigh_nudge` > 0 solves every wavelength at
  (1 + `rayleigh_nudge`)/λ instead. A complex frequency is solved as given.
* On CUDA the solver selects MAGMA for the process where torch has it and is older than 2.11 (`SolverConfig.linalg_library`; an empty string leaves the setting alone); its own LU factorisations and inverses run in cuSOLVER or in the kernels of the package, and for more than 4 complex128 matrices at once in the library selected. The solves of the default route turn TF32
  products off, which NVIDIA's containers allow by default and torch does not. What `backward()` computes behind them then still costs up to about 1e-3 in the gradient
  (`value_and_grad` turns them off there as well), so leave them off (`torch.backends.cuda.matmul`). It is one setting for the process: while it allows TF32, do not solve in several threads at once. One GPU per process: the kernels belong to the current CUDA device.
* The factors of a solve live as long as its graph. In a loop, drop the outputs of the last evaluation (`del tabs, loss`, or evaluate inside a
  function, as `value_and_grad` does) before the next forward; otherwise two sets of factors are held at once.

### Multi-layer stack

`MultiLayerForward(thicknesses_um=(...), ...)` stacks several patterned layers (density `[layers, H, W]`). With FP16
factors they are joined from both ends of the stack to its middle, otherwise from the substrate upwards, as above. The
tests check that one layer equals the direct boundary solve and that two layers of
thickness d/2 equal one layer of thickness d. With the routes through Γ the layers are combined by Redheffer products in a vacuum gap basis,
which puts real poles at guided modes of the layers. `chunk` bounds the solves per batch, and `responses` takes several stacks `[S, layers, H, W]`.

On a GH200, value + gradient for 2 µm of total thickness, 144 solves in one batch, the objective:

| layers | layer thickness (µm) | value + gradient (s) | peak memory (GiB) |
|---|---|---|---|
| 1 | 2 | 0.211 | 6.7 |
| 2 | 1 | 0.269 | 8.8 |
| 4 | 0.5 | 0.376 | 13.4 |
| 8 | 0.25 | 0.555 | 19.7 |

A real 8-layer design of 128 x 128 per layer takes 0.47 s and 19.4 GiB for 144 solves, and with FP32 factors 1.5 s and 27.6 GiB. Its exact mirrors (i to 128 − i on the design grid, and x and y exchanged), with the rays and wells mirrored, give the same Tabs to 9.3e-07.

### Anisotropic layers

`eps_design` and `eps_fill` can be 3 x 3 permittivity tensors in x, y, z (z is the stacking direction), or callables of the wavelength
that return one; the density mixes them component by component. In a JSON problem: `{"tensor": [[...], [...], [...]]}`, `{"diagonal": [εxx, εyy, εzz]}` or
`{"uniaxial": {"n_o": ..., "n_e": ..., "axis": [x, y, z]}}` (example `anisotropic_grating`). The superstrate and substrate stay isotropic.

```python
import numpy as np
from spectra_rcwa import RCWAForward, Ray, Stack

a = np.array([1.0, 0.0, 1.0]) / 2 ** 0.5                           # optic axis tilted 45 degrees in x-z
eps = 1.55 ** 2 * np.eye(3) + (1.70 ** 2 - 1.55 ** 2) * np.outer(a, a)
stack = Stack(period_um=(1.0, 1.0), thickness_um=0.5, density_shape=(512, 1), fourier_orders=(20, 0), eps_design=eps, eps_out=1.46 ** 2)
fwd = RCWAForward(stack=stack, rays=[Ray(np.deg2rad(20.0), np.pi / 2, 1.0)], wavelengths_nm=[633.0])
```

Eliminating E_z gives d/dz [e, h] = iωM [e, h] with M = [[0, J], [Q, 0]] + U Z V, Z = E_zz⁻¹ (`spectra_rcwa.anisotropy`). There are two routes, both with factors in the precision of the solve:

* **In-plane anisotropy** (no xz, yz, zx, zy parts: a diagonal tensor, or any tensor turned about z) keeps M = [[0, P], [Q, 0]] with E_xy and E_yx in Q,
  so the layer goes through the 2N matrix A = PQ, the doubling and the adjoint field as an isotropic layer with FP32 factors does, at 1.0 to 1.2 times its cost on a GH200.
* **A full tensor** couples e and h within each half of M, and M² is no longer block diagonal: the 2N reduction is lost. The layer goes through the 4N
  matrix itself, exp(∓iωhM) = cos(ωhM) ∓ iωhM sinc(ωhM) with cos and sinc as power series in (ωhM)² by the same scaling, Paterson–Stockmeyer and
  double-angle steps (GEMMs only, no square root, no eigenvectors, no sorting of modes), written in the wave basis of the reference admittance as an
  S-matrix with four blocks (such a layer is not symmetric under z → −z) and doubled for thick layers. Its gradient comes from **one adjoint field**
  as well: with λ' = iωM^Hλ, dJ = Re ∫ iω λ^H dM ψ dz; λ crosses each layer through the adjoint of its S-matrix (p_top = T_d^H p_bottom − R_t^H q_top,
  q_bottom = T_u^H q_top − R_b^H p_bottom in the dual wave amplitudes), the tree of the doubling gives ψ and λ on the planes between the thin steps,
  and a Taylor series in M from each plane gives them on Gauss–Legendre nodes. The gradient with respect to M is a sum over a few columns and goes on
  to the tensor components through M = M₀ + U Z V by autograd (a few N x N products). Thin steps of a full-tensor layer are kept to ωh max(k) ≤ 4.5,
  which in complex64 holds the gradient error to 1e-5 to 7e-5 (6.5 gave up to 2e-3).

A crossed grating uses Laurent's rule for every component. A 1D grating uses Li's rule for anisotropic media (J. Mod. Opt. 45, 1313 (1998)):
D_n and the two other components of E are continuous across the edges, which gives the inverse rule for E_nn and reduces to the isotropic rules.
`factorization="li"` and `"normal"` are not available for anisotropic crossed gratings.

Validation in complex128 (`tests/test_anisotropy.py`, `tests/aniso_reference.py`):

| check | largest error |
|---|---|
| uniform slabs (diagonal, in-plane, full, lossy full; 0.05, 0.4 and 6 µm; 0° and 35° at azimuth 0° and 40°) against Berreman's 4 x 4 method | 2.1e-14 |
| two slabs, the lower one a stored block, against Berreman | 2.8e-15 |
| patterned layer (crossed, 1D along x and y; 0.2 and 1.5 µm) against modal RCWA with `torch.linalg.eig` of the 4N matrix: field below and on top | 2e-13 |
| energy, lossless | 6e-14 |
| a tensor 1e-9 from isotropic against the isotropic route (Laurent crossed, Li 1D) | 1.2e-10 (the effect of the 1e-9 itself) |
| an isotropic tensor | bit-identical to the scalar |
| adjoint field against autograd through the whole solve (in-plane, full, lossy full; thin, thick, two layers) | 7.6e-14 |
| gradient against central differences (thin, thick, two layers) | 1e-7 relative |
| gradient at an order at cutoff in the layer (eigenvalue of M² below 1e-13) against central differences; complex64 against complex128 | 3.5e-9; 1.6e-5 |

Li's rule converges in the orders far faster than Laurent's on a 1D grating of a high-index biaxial crystal (ε = 4, 9, 6.25), towards the same limit:
largest efficiency error against M = 320 of 4.5e-5 (in-plane) and 2.0e-5 (full) at M = 40, against 1.5e-3 and 3.8e-3 with Laurent's rule.

Time on a GH200, complex64, one 0.5 µm freeform layer, 9 solves (3 wavelengths x 3 directions) for both polarisations
(`benchmarks/bench_anisotropic.py`, the FP32 column with `SolverConfig(factors="fp32")`; `benchmarks/results/gh200.json`); the eigendecomposition reference is `torch.linalg.eig` of the 4N matrix
and one linear system, value only:

| orders | isotropic, 2N: value / + gradient (ms) | isotropic with FP32 factors | in-plane, 2N | full tensor, 4N | 4N eigendecomposition, value (ms) | error of complex64 (full) |
|---|---|---|---|---|---|---|
| (3, 3), 2N = 98 | 9.9 / 21 | 12 / 34 | 13 / 41 | 15 / 34 | 233 | 1.0e-5 |
| (5, 5), 2N = 242 | 18 / 29 | 19 / 42 | 21 / 49 | 27 / 47 | 578 | 2.0e-5 |
| (7, 7), 2N = 450 | 19 / 34 | 36 / 60 | 37 / 67 | 47 / 69 | 1,191 | 1.8e-5 |
| (9, 9), 2N = 722 | 29 / 45 | 67 / 91 | 67 / 97 | 120 / 150 | 2,251 | 4.1e-5 |

At (9, 9) a full tensor costs 1.8 times an isotropic layer with FP32 factors for the value and 1.7 times for value and gradient (matrices of twice the
size), and is 19 times faster than the eigendecomposition of the same matrices for the value alone. Autograd through the 4N route takes 314 ms
for value and gradient there.

### Cylindrical bands (experimental)

`spectra_rcwa.cylindrical` solves one patterned layer of a lens made of annular bands, each repeated `n_fold` times about the axis (a sector
of angle 2π/`n_fold` with any pattern in r and φ). A field of angular Bloch class q holds only the orders exp(i(q + `n_fold` p)φ), so an
incident field is split into its classes, each class is solved on one sector, and the classes are summed again. The sector is mapped to a
Cartesian window (r, R₀φ) with ε′ = ε (r/R₀, R₀/r, r/R₀) and μ′ = (r/R₀, R₀/r, r/R₀), with absorbers (PML) at both radial edges, and goes
through the same thin step and doublings as a Cartesian layer; the superstrate and substrate take the matrix square root of `matfun.gamma`.
No step uses an eigendecomposition. Complex128 only, no gradient yet.

```python
import torch
from spectra_rcwa import cylindrical as cy

def eps(r, phi):                                                   # one sector: 0 <= phi < 2 pi / n_fold
    return torch.where(torch.remainder(r[:, None], 0.4) < 0.2, 4.0, 1.0).expand(len(r), len(phi))

for piece in cy.band(eps, n_fold=1024, r_in_um=650.0, r_out_um=660.0, wavelength_nm=550.0, thickness_um=0.6,
                     eps_in=1.0, eps_out=1.46 ** 2, theta_deg=0.0, core_um=4.0, margin_um=2.0, pml_um=2.0,
                     cell_um=0.02, ny=200, orders=(40, 24)):
    er, ephi = piece.field(r=torch.linspace(*piece.r_core, 50), phi=torch.linspace(0, 0.01, 20))   # transmitted, below the layer
```

`band` cuts a band into radial pieces: each keeps `core_um` of radius and solves a window with `margin_um` of the true neighbours and
`pml_um` of absorber on each side. At normal incidence two classes (q = ±1) carry the plane wave; at oblique incidence every class whose
orders the wave reaches (|q + n p| up to k sinθ r), so a band of `n_fold` sectors costs up to `n_fold` solves per piece.
`factorization="li"` (the default in `band`) applies the inverse rule to ε′_r across r and to ε′_φ across φ.

Validation in complex128 (the first three in `tests/test_cylindrical.py`):

* At R₀ = 10⁷ µm without absorbers a sector is a crossed grating: the order amplitudes of `RCWAForward` for a random pattern, 20° incidence,
  to 1e-5; the difference falls as 1/R₀ (5e-4, 5e-5, 5e-6, 5e-7 at R₀ = 10⁴ to 10⁷ µm).
* The half-space orders in the test window with absorbers have Im kz² ≥ 0. (The exact complex radius r̃ of a cylindrical PML in the metric makes the
  inner absorber a gain medium; the metric radius here is real and goes smoothly to R₀ inside the absorbers, which also makes the window periodic.)
* A uniform slab at 7 µm from the axis, 20° incidence: one class is multiplied by the Airy transmission of its polarisation to 1e-2 with
  an 8 µm window; the error is the edge of the truncated incident field and falls with the window and the absorbers, over which that field
  is tapered (normal incidence: 7e-3 and 1.5e-3 at 4 and 8 µm with absorbers of 1 µm, 1.3e-4 at 16 µm with 2 µm).
* `band` at 20° incidence (8 classes, two pieces of 3 µm): the field summed over the classes matches the Airy slab to 4.4e-3.
* Rings of index 1.45 (0.3 µm, pitch 0.4 µm, chirped duty) against the cylindrical FDTD of TorchFDTD at 10 nm with an absorber near the
  axis as in the RCWA window: 0.011 (E_r) and 0.010 (E_φ) RMS at 0.7 µm below the layer, the grid error of that FDTD.

A window does not hold the axis, so light that crosses the axis is lost: a wave that a structure sends along the layer towards the axis
does not come back out. In the ring test above this was 0.03 to 0.06 of the transmitted field at 4 to 7 µm from the axis; a band far from
the axis, or a structure that sends little light along the layer, is affected less.

## Speed and accuracy

One evaluation computes an objective on the quadrant powers `Tabs` and its gradient with respect to all 128 x 128 density values. The objective is not distributed with the package. The batch has 16 rays (NA 0.30,
CRA 2.5°) x 9 wavelengths = 144 solves, each for both polarisations, (8, 8) Fourier orders (578 x 578 layer matrices), 800 nm SiN layer, grey design unless named (S4: binary), complex64, one GH200. Errors are against complex128 with FP64 factors.

| | S4 (CPU) | torcwa (GPU) | this work 1.6.2, version of the paper (GPU) | **this work 1.8.2 (GPU)** |
|---|---|---|---|---|
| hardware | Grace CPU, 72 processes | GH200 | GH200 | GH200 |
| value (s) | 59 | 17 | 0.235 | **0.0552** |
| value, binary, speed-up against S4 on 72 processes | 1x | 3.5x | 234x | **1,051x** |
| value + gradient (s) | no gradient | 19 | 0.270 | **0.0895** |
| value + gradient, against this work 1.8.2 | | 209x | 3.0x | 1x |
| per solve, value + gradient (ms) | | 130 | 1.9 | **0.62** |
| peak GPU memory (GiB) | | 18.1 | 7.1 | **4.0** |
| Tabs error (max rel.), grey | 3.4e-02 from torcwa (binary, three solves) | 7.7e-06 | 3.9e-06 | **7.1e-07** |
| gradient error (rel. L2), grey | | 1.7e-02 | 2.3e-06 | **1.0e-06** |
| gradient error, binary | | 9.6e-02 | 7.7e-06 | **4.3e-06** |
| gradient error, a layer with an order at cutoff | | 4.0 | 2.7e-05 | **7.8e-06** |

All measured. S4 gives the value only, and one of its solves takes 18 s on one core alone and 28 s with all 72 cores busy; in the three solves compared, it agrees with torcwa on the transmission to 1.7e-04. torcwa runs its solves one by one, with one eigendecomposition for both polarisations, torch's default linear algebra library, 8 CPU threads and no checkpoint, because the graph of all solves fits in the memory of this GPU. With each polarisation solved separately it takes 33 s for the value and 41 s with the gradient (one call, which also had to take its memory from the driver), with gradient errors of 1.8e-02 (grey) and 7.4e-02 (binary). At cutoff the error of its gradient depends on the rounding: over ten patterns that differ in the last digits of FP32 it lies between 0.14 and 4.6, with a median of 0.67. Times in complex128 are in the section on [FP16 factors](#fp16-factors-on-the-tensor-cores).

TF32 products are off in both routes. Allowed in one stage of the route with FP32 factors at a time, they give the following worst gradient errors of six cases (against 5.5e-05 without) and times of value + gradient (against 267 ms without): cos sin 8.6e-03 at 243 ms, thin step 8.0e-02 at 256 ms, doubling 1.2e-02 at 205 ms, below block 3.3e-04 at 255 ms, inverses 9.6e-03 at 253 ms, adjoint planes 2.0e-03 at 264 ms, adjoint integral 2.4e-04 at 266 ms, adjoint whole 2.7e-03 at 260 ms. The six cases are grey, binary, the layer at cutoff, the 8-layer design, 3 µm of SiN and 3 µm of Si with a trench.

### Single solve

Value + gradient of one solve for both polarisations, complex64 on a GH200: 130 ms with torcwa (average of 144 solves), 28 ms with this work and 0.62 ms in the batch of this work. The figure gives half of these times, per polarisation.

![single solve](https://raw.githubusercontent.com/hyoseokp/spectra-rcwa/main/docs/figures/single_solve.png)

Large single solves: one wavelength and direction, both polarisations, complex64 on a GH200, through `solve` and `gradient` of a JSON problem (a 0.5 µm layer of random 100 nm pixels, period 10 µm in 1D and 2 µm in 2D):

| orders | layer matrix | value (s) | value + gradient (s) | peak memory of the value (GiB) |
|---|---|---|---|---|
| (16, 16) | 2178 | 0.058 | 0.074 | 0.4 |
| (800, 0) | 3202 | 0.16 | 0.24 | 1.5 |
| (20, 20) | 3362 | 0.11 | 0.14 | 1.2 |
| (24, 24) | 4802 | 0.20 | 0.24 | 2.5 |
| (1200, 0) | 4802 | 0.47 | 0.80 | 3.6 |
| (30, 30) | 7442 | 0.48 | 0.59 | 6.0 |

### Where the time goes

![stage breakdown](https://raw.githubusercontent.com/hyoseokp/spectra-rcwa/main/docs/figures/stage_breakdown.png)

One evaluation of the 800 nm layer on the GH200 with version 1.8.2, timed stage by stage with a wait for the GPU after each: with FP16 factors the forward pass takes 54 ms, the adjoint field and its integral 25 ms, and the objective with the autograd outside the solve 13 ms; with FP32 factors 225, 37 and 13 ms. The figure counts the last of these with the forward pass.

### Hardware

* **GH200** (96 GB), one GPU of a node with four and its Grace CPU (72 cores), driver 580.196.11: every time and memory above. Version 1.8.2 of this work and the eigendecomposition in the table of the anisotropic layers were timed on 2026-12-28, the rest on 2026-12-23. Torch 2.16.0+cu132, JAX 0.12.2 (fmmax) and JAX 0.9.1 (Meent); version 1.6.2 of this work, and version 1.8.0 in the comparison of recursion and doubling, in the times with TF32 products and in the autograd through the 4N route, ran with torch 2.10.0a0+b558c986e8.nv25.11 (NVIDIA's container 25.11).
* **S4** (Python extension built from source with OpenBLAS): 72 processes of one thread on the Grace CPU of the same kind of node.

## Tests

```bash
pytest
```

CPU tests (complex128 and complex64): the entire functions, matrix square root and exponential against eigendecomposition and
`torch.linalg.matrix_exp`; hand-written backward of the Denman–Beavers step and of the squarings against
autograd; block-recursive inverse; direct boundary solve against the reference formula, the S-matrix route and
eigendecomposition RCWA (air and glass superstrate); its adjoint against autograd and `gradcheck`; one layer
equals two half layers; full response against eigendecomposition RCWA; central finite-difference gradient checks
in complex128 (single and multi-layer); solves tuned to an eigenvalue 1e-6 with P or with Q nearly singular (one layer, a stack, a batch with
one such solve), against complex128 on both sides of the cutoff. CUDA tests (fused kernels against torch, pivoted and block inverses,
hand-written backward on the GPU, complex64 GPU response and a solve at cutoff against the complex128 CPU reference) are skipped
without a GPU. `tests/test_adjoint.py`: the adjoint field against autograd in complex128 (recursion, doubling, stacks, both outputs of a solve, stored blocks) and complex64, on the CPU and the GPU, the kernels, and the exact mirrors of the lattice in a batch of 48 solves. `tests/test_general.py`: diffraction efficiencies against energy conservation and the Airy formula of a slab, a rectangular cell with unequal orders and a 1D grating, the adjoint for a layer index above the largest transverse wave vector, the checks on the arguments, chunks, the energy guard, and large matrices after `torch.set_num_threads`. `tests/test_mixed.py`: the FP16 kernels against torch, fields and gradients with FP16 factors against FP64 factors (thin, thick and absorbing layers, metals, stacks, 1D and hexagonal gratings, orders at cutoff, resonances), and the problems and solves that are left to factors in the precision of the solve.

`torch.linalg.solve_triangular` gives wrong results for a complex64 batch of 16 or more with the factors of a matrix that needs pivoting (residual about 7 instead of 1e-3; 578 x 578, torch 2.10.0+cu128, RTX 5090, with the library set to MAGMA or left at its default; a batch of 8 or less is right, and so are diagonally dominant matrices). The routes here do not call it: `spectra_rcwa.kernels.pivlu.lu_solve` has its own triangular solves. `tests/test_cuda.py` measures the residual of every batched solver of the routes with FP32 factors at a batch of 144 and 288, and keeps this case as an expected failure.

## Reproducing the benchmarks

`benchmarks/results/` holds the measurements behind the tables and figures here: `gh200.json` for version 1.8.2 of this work, `gh200_fp32_route.json` for version 1.8.0 with FP32 factors (recursion against doubling, TF32 products, autograd through the 4N route), `gh200_1.6.2.json` for version 1.6.2, with which the paper was computed, `other_rcwa_gh200.json` for the other codes, `gh200_objective.json` for version 1.8.2 of this work, torcwa, the batched modal solver and S4 on the imaging objective, `route_through_gamma_failures.json` for the failure described above and `solve_triangular_residuals.json` for the note on `solve_triangular`. The last two, and the other files there, are records of earlier versions on other GPUs. The imaging objective, its design files, the code of torcwa, the batched modal solver and S4 for it and the comparison with TorchRDIT are not distributed here; the other problems are those of the scripts in `benchmarks/` and of the JSON interface. `python scripts/make_figures.py` and `python scripts/make_speed_bar.py` draw the figures of the times from these records.

`benchmarks/bench_synthetic.py` runs a problem of the same size (144 solves, (8, 8) orders, 128 x 128 design values, 0.8 µm layer) on a synthetic freeform pattern with a fixed linear objective, using nothing outside this package, and reports time, peak memory and the error against complex128 for one ray:

```bash
cd benchmarks
python bench_synthetic.py results/synthetic.json            # on the GPU if there is one
python bench_synthetic.py synthetic_small.json --small      # a small case for a CPU
```

## AI agents and MCP

[AGENTS.md](https://github.com/hyoseokp/spectra-rcwa/blob/main/AGENTS.md) tells an agent when the package fits, how to set up a problem, how to check it and which pitfalls to avoid; [llms.txt](https://github.com/hyoseokp/spectra-rcwa/blob/main/agents/llms.txt) and [llms-full.txt](https://github.com/hyoseokp/spectra-rcwa/blob/main/agents/llms-full.txt) are the same material for language models. The command line takes problems as JSON:

```bash
spectra-rcwa example lamellar_grating > grating.json     # also pillar_array, hexagonal_pillars, slab, two_layer_grating, anisotropic_grating
spectra-rcwa check grating.json                          # errors, warnings, size
spectra-rcwa solve grating.json                          # efficiencies of every propagating order, p and s
```

`spectra-rcwa mcp` serves seven tools over stdio (`pip install "spectra-rcwa[mcp]"`): `environment`, `example_problem`, `problem_schema`, `validate_problem`, `solve_efficiencies`, `efficiency_gradient` and `convergence_in_orders`. Register it in any MCP client as the command `spectra-rcwa` with the argument `mcp`:

```bash
claude mcp add spectra-rcwa -- spectra-rcwa mcp                                   # Claude Code
codex mcp add spectra-rcwa -- spectra-rcwa mcp                                    # OpenAI Codex CLI
gemini extensions install https://github.com/hyoseokp/SPECTRA-RCWA                # Gemini CLI (server + AGENTS.md as context)
```

For Cursor, VS Code (Copilot agent mode), Windsurf and other clients that read an `mcp.json`, add:

```json
{ "mcpServers": { "spectra-rcwa": { "command": "spectra-rcwa", "args": ["mcp"] } } }
```

The same guide is picked up without setup by agents that open the repository: `AGENTS.md` (Codex, Cursor, Jules and other tools that read it), `CLAUDE.md` (Claude Code), `GEMINI.md` (Gemini CLI), `.github/copilot-instructions.md` (GitHub Copilot) and `.cursor/rules/` (Cursor); all of them point to `AGENTS.md`, and these few files stay at the top level only because each tool looks for them there. Everything else for agents is in `agents/`: `llms.txt`, `llms-full.txt` and the Claude Code plugin (`agents/claude-plugin`). In Claude Code the repository is also a plugin marketplace with a skill and the server:

```text
/plugin marketplace add hyoseokp/spectra-rcwa
/plugin install spectra-rcwa@spectra-rcwa
```

## Citation

If you use SPECTRA-RCWA, please cite the paper, [arXiv:2611.30305](https://arxiv.org/abs/2611.30305) ([CITATION.cff](https://github.com/hyoseokp/spectra-rcwa/blob/main/CITATION.cff) gives GitHub's "Cite this repository"):

```bibtex
@misc{park2026spectrarcwa,
  author        = {Park, Hyoseok and Park, Yeonsang},
  title         = {Mode-Free Rigorous Coupled-Wave Analysis with Fast and Accurate Gradients for Inverse Design},
  year          = {2026},
  eprint        = {2611.30305},
  archivePrefix = {arXiv},
  primaryClass  = {physics.optics},
  doi           = {10.48550/arXiv.2611.30305},
  url           = {https://arxiv.org/abs/2611.30305}
}
```

To cite a particular version of the code as well:

```bibtex
@software{spectra_rcwa,
  author  = {Park, Hyoseok},
  title   = {{SPECTRA-RCWA}: eigendecomposition-free batched {RCWA} forward and adjoint in {PyTorch}},
  doi     = {10.5281/zenodo.24459563},
  url     = {https://github.com/hyoseokp/spectra-rcwa},
  version = {1.8.2},
  year    = {2026}
}
```

## AI-assisted development

During the development of SPECTRA-RCWA, Anthropic Claude Opus 5.5 and Claude Fable 5.2 were used as AI-assisted programming tools to support code prototyping, implementation, refactoring, debugging, test generation, benchmarking scripts and documentation. The author defined the numerical formulation, physical assumptions, validation criteria, benchmark protocols and acceptance thresholds, and reviewed the resulting implementation and numerical results. Solver correctness was independently assessed against eigendecomposition RCWA and the Airy formula of a slab, by energy conservation, by central finite-difference and automatic-differentiation gradient checks in complex128, by complex64 against complex128 and CPU against GPU results, and by comparison with torcwa, S4 and TorchRDIT on the same problems. The author takes full responsibility for the software, methodology and results reported here.

## License

MIT, see [LICENSE](https://github.com/hyoseokp/spectra-rcwa/blob/main/LICENSE).
