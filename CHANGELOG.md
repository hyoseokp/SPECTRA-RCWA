# Changelog

## 1.8.2 (2026-12-28)

Changed
* On Hopper GPUs (H100, H200, GH200) the FP16 products of matrices larger than 200 x 200 use the warpgroup instruction of the tensor cores (`wgmma`). On a GH200, value and gradient of
  144 solves at (8, 8) orders take 56 ms instead of 65 for a 0.25 µm layer and 90 ms instead of 103 for 0.8 µm, and the value alone 38 instead of 47 and 55 instead of 69 ms.
  Results have the same errors. Other GPUs keep the kernels of 1.8.1.
* The times of this package in the README are measured again, with this version and PyTorch 2.16.0. The comparisons of recursion and doubling, of TF32 products and of the
  autograd through the 4N route keep the times of 1.8.0.

Fixed
* With PyTorch 2.8 and 2.9 the kernels of the FP16 factors did not compile, and solves with these factors stopped (since 1.8.0).
* With PyTorch 2.8 on Linux no kernel compiled without a CUDA toolkit.
* README: value and gradient of the imaging objective take 19 s with torcwa. The 23 s given with version 1.8.1 were the time of its first call.

## 1.8.1 (2026-12-23)

Fixed
* On a GPU with a torch that is built without MAGMA, as PyTorch's CUDA wheels for Arm are, every solve stopped with "Cannot set preferred backend to MAGMA". MAGMA is now selected only
  where torch has it and is older than 2.11. With torch 2.11 to 2.16, `torch.linalg.svd` on CUDA could return a wrong Vh, or raise, after a solve had selected it.

## 1.8.0 (2026-12-23)

Added
* FP16 factors on the tensor cores of the GPU (`spectra_rcwa.mixed`), the default in complex64 and complex128 for isotropic layers at a real frequency on GPUs
  of compute capability 8.0 or newer (RTX 30 series, A100 and later). The series in A, the S-matrices and their inverses are computed in FP16, with errors of
  about 1 %, and the fields are corrected with a defect in the precision of the solve that takes products of the permittivity matrices with a few columns. The
  gradient takes one adjoint field from the same factors. The results are about as accurate as with factors in the precision of the solve.
* `SolverConfig.factors`: `"auto"` (default) as above, except for small problems without a gradient (in complex128 on a GPU with many FP64 units also with one) and thick layers, which on a GH200 mostly take less time without FP16 factors;
  `"fp16"`: FP16 factors at any size and thickness; `"fp32"`: factors in the precision of the solve, the route of 1.7. That route also solves what FP16 factors do
  not cover: the CPU, older GPUs, anisotropic layers, complex frequencies, stacks with a stored layer or a `uniform_block`, `factorization="normal"` in a crossed
  grating, and solves whose corrections do not converge. `"auto"` takes it as well if one of its own options (`max_step_phase`, `step_inverse` and others) is changed.
* solvers.json lists the five related solvers (TorchFDTD, SPLG-FDTD, SPECTRA-RCWA, TorchTCAD, SPLGTCAD) with scope, install, MCP command and citation; AGENTS.md points to it.

Changed (value and gradient of 144 solves at (8, 8) orders on a GH200, against `factors="fp32"`)
* A 0.25 µm layer in complex64 takes 66 ms instead of 203 ms, with a peak memory of 2.9 GiB instead of 6.1.
* A 0.8 µm layer takes 105 ms instead of 264 ms, with 4.0 GiB instead of 7.1, and the value alone 71 ms instead of 227 ms.
* In complex128 the 0.8 µm layer takes 0.21 s instead of 0.49 s, with 5.7 GiB instead of 15.7.
* The kernels are launched through the driver library, which shortens small solves of every route in complex64.
* TF32 products are turned off inside the solves of the default route, also where `torch.backends.cuda.matmul` allows them, as NVIDIA's containers do. Before, they cost up to
  8e-2 in the gradient there.

Fixed
* The gradient with respect to a patterned metal. The Taylor series that carries the fields through a layer was cut off by the permittivities alone, which is too
  early for a metal: at a ridge of ε = -2 (period 0.7 µm, 600 nm) the relative error of the gradient was 9.5 in complex64 and 5.1e-3 in complex128. The series now
  grows until its last terms are small, and the errors are 1e-3 and 1e-11.
* The cuBLAS library is found where torch uses the CUDA of the system, as in NVIDIA's containers.
* Reading the TF32 setting no longer raises an error after `torch.backends.cuda.matmul.fp32_precision` was set.
* `solves=` with ever new subsets no longer fills the memory: the constants of old subsets are dropped.
* The citation of the paper in the README, CITATION.cff, the website and the MCP server names both authors, Hyoseok Park and Yeonsang Park,
  and has the current title on arXiv.

## 1.7.4 (2026-12-15)

Added
* `spectra_rcwa.cylindrical` (experimental): one patterned layer of a lens of annular bands with n-fold rotational periodicity, by
  angular Bloch classes on one sector mapped to a Cartesian window with diagonal ε′ and μ′ and radial absorbers, without an
  eigendecomposition. `band` solves a band in radial pieces with margins and sums the classes of an oblique plane wave; Laurent's or
  Li's rule. Complex128, no gradient.

## 1.7.3 (2026-12-13)

Fixed
* The frequency is 2π/λ with the exact π. Earlier versions used torcwa's 3.141592652589793, which put every solve 3e-10 off in frequency.
* A real wavelength is now solved at its exact frequency. `Stack.rayleigh_nudge` defaults to 0 instead of 1e-4, which put every solve at
  (1 + 1e-4)/λ. An order of the superstrate or substrate on its Rayleigh point (kz = 0) is taken at kz = 1e-8 k0; on such a point the
  efficiencies agree with the limit from either side to about 1e-10, where the 1e-4 nudge was off by 6e-5. Set `rayleigh_nudge=1e-4` to
  reproduce earlier results. The energy guard now retries at nudges 1e-4 and 5e-4.

Added
* `RCWAForward.permittivity_matrices(eps)` takes a permittivity map [H, W] (or one per wavelength) of any number of isotropic materials and
  returns the layer matrices that `layer_block` and `stack_field` accept in place of a density.

## 1.7.2 (2026-12-13)

Changed
* Renamed the general forward model from `ColorRouterForward` to `RCWAForward`. The former name remains available as an alias until 2.0.

Internal
* The 2N and 4N adjoints now share field reconstruction through the doubling tree and Gauss-Legendre quadrature.
  Moved four-block Redheffer doubling to `spectra_rcwa.blocks` alongside the symmetric routine.

## 1.7.1 (2026-12-13)

Added
* Complex frequencies. `problem.amplitudes` returns the complex tangential field of every reflected and transmitted order for unit p and s
  incidence, at real wavelengths or at `frequencies` in 1/um (c = 1, as in S4), each a number or [re, im]; `ColorRouterForward.amplitudes`
  does the same for a forward built with complex wavelengths (1 / f). At a complex frequency the in-plane wavevector is real, that of Re(f) in
  the direction of incidence (as in S4), and the superstrate and substrate take the analytic continuation of the outgoing waves
  (Re kz + Im kz > 0, the branch cut away from the real axis). The layer step needs no change: cos and sinc are even in the square root of
  the layer matrix. Poles of the amplitudes are the resonances: for lamellar gratings at 0, 5 and 10 degrees (Q 30 to 290) Newton on 1/r
  finds the poles S4 finds to 1e-10; a slab matches the Airy formula to 1e-8, and at normal incidence the amplitudes satisfy Cauchy's
  formula across the real axis to 1e-14. Powers (`solve`, `efficiencies`, the wells) and gradients are refused at a complex frequency.
  Real-frequency results are unchanged bit for bit.

Changed
* Full-tensor (4N) layers get their gradient from one adjoint field instead of autograd: the adjoint of each S-matrix across the stack, the fields on
  the planes of the doubling tree, a Taylor series in M to Gauss-Legendre nodes, and the gradient with respect to M taken on to the tensor components
  by autograd through M. It agrees with autograd through the whole solve to 8e-14 in complex128 and with central differences to 1e-7, also at an order
  at cutoff in the layer (3.5e-9); complex64 within 7e-5. On an RTX 3060, 9 solves at (9, 9) orders, value and gradient take 0.79 s instead of 1.9 s
  (the value alone 0.68 s). Thin steps of these layers are kept to w h max(k) <= `max_step_phase` (4.5): with 6.5 the complex64 gradient was off by up
  to 2e-3. In-plane layers in a stack with a stored full-tensor block take the same adjoint.

## 1.7.0 (2026-12-11)

Added
* Anisotropic layers: `eps_design` and `eps_fill` of `Stack` (and of a JSON problem) can be 3 x 3 permittivity tensors, mixed by the density component by
  component (`spectra_rcwa.anisotropy`). In a problem: `{"tensor": ...}`, `{"diagonal": [...]}` or `{"uniaxial": {"n_o", "n_e", "axis"}}`; the example
  `anisotropic_grating`. The superstrate and substrate stay isotropic.
  * In-plane anisotropy (no xz, yz, zx, zy parts) stays on the 2N route with E_xy and E_yx kept apart, with the doubling and the adjoint gradient.
  * A full tensor goes through the 4N matrix M: cos(whM) and sinc(whM) as power series in (whM)^2 (GEMMs only, no square root, no eigenvectors), an
    S-matrix with four blocks in the reference wave basis, doubling for thick layers. Its gradient comes from autograd.
  * A 1D grating uses Li's rule for anisotropic media; a crossed one Laurent's rule (`factorization` "li" and "normal" are refused there).
  * Validated in complex128 against Berreman's 4 x 4 method (uniform slabs, 2e-14), modal RCWA with an eigendecomposition of the 4N matrix (patterned
    layers, 2e-13), central differences (also at an order at cutoff in the layer) and the isotropic route; complex64 on CUDA within 4e-5.
  * On an RTX 3060, 9 solves at (9, 9) orders: a full tensor (1444 x 1444) takes 0.68 s for the value, 3.2 times an isotropic layer and 19 times faster than the eigendecomposition of the same matrices (`benchmarks/bench_anisotropic.py`).

Isotropic inputs (also a tensor that is a multiple of the identity) take the same route as before and give the same results bit for bit.

## 1.6.2 (2026-11-25)

Changed (times on an RTX 5090 in complex64, against 1.6.1 on the same card; the results agree to rounding)
* Thick layers next to each other hand their reflection matrix over directly, without an admittance and an inverse in between: 4 layers of 0.8 µm take 49 ms
  instead of 63 for value and gradient (9 solves at 338 x 338).
* The topmost step of a thin layer is solved for its two right-hand sides only, and the first step uses that the admittance of the substrate is block diagonal:
  a 0.25 µm layer takes 12.5 ms instead of 15, a 0.05 µm layer 8.8 ms instead of 11.6, at a cutoff 11.8 ms instead of 14.
* `solve` of a JSON problem treats uniform layers in closed form per order (`ColorRouterForward.uniform_block`), and layers below them that are uniform too cost no
  dense matrix: a grating on a 2 µm spacer takes 29 ms instead of 56 at 578 x 578, one between two films 47 ms instead of 74.
* The check before a solve no longer loops over the orders in Python, wavelengths with the same permittivities share their permittivity matrices, and a solve without a
  gradient keeps fewer matrices.

## 1.6.1 (2026-11-25)

Changed
* Large single solves are 1.8 to 2.3 times faster on an RTX 5090 (one wavelength and direction; value: 5.07 to 2.20 s at 7442 x 7442 matrices, 1.59 to 0.71 s
  at 4802, 188 to 105 ms at 2178) and a single solve at 578 takes 24 ms instead of 36: one product of large complex64 matrices runs as three real ones, and the LU
  and the inverse of one matrix, or of a few large ones, in cuSOLVER. They need about a fifth more GPU memory. The batch of 144 solves is as fast as before.
* complex128 products on a GeForce GPU run as three real ones: 7 % less time for the 144 solves in complex128 on an RTX 5090.

## 1.6.0 (2026-11-25)

Added
* `factorization="normal"` (`SolverConfig`, and `factorization` of a problem): the in-plane permittivity of a crossed grating from a smooth normal tensor
  of the pattern, with the adjoint gradient, on any lattice. On a silicon pillar the largest efficiency error is 4.3e-3 at 394 x 394 matrices, against
  6.3e-2 with the Laurent rule, which reaches 1.6e-2 at 3586 x 3586. On a freeform pattern with small features the well responses and the
  gradient were not more accurate at the same orders. The default stays Laurent.
* The wells of the colour router with circular orders (`Stack(truncation="circular")`). At 9 circular orders (506 x 506) value and gradient of the
  benchmark problem take 172 ms on an RTX 5090, against 270 ms at 8 rectangular orders (578 x 578) on the same machine; the errors of the well responses against
  a larger computation are 9.0e-4 and 7.7e-4.

Changed
* A layer goes through its S-matrix from 5 steps on instead of 7 (`block_from_steps`), with a thin step of up to 6.5 (`block_step_phase`). Layers of 5 or 6 steps
  are up to 25 % faster, and the single-precision gradient of two 0.6 um silicon layers is off by 5e-5 instead of 6e-4. Results change within rounding.
* The block inverse ends in a Gauss-Jordan kernel instead of cuBLAS: 6 % faster at 578, 16 % at 226.

## 1.5.0 (2026-11-25)

Added
* Oblique lattices: `lattice_angle_deg` of a problem and of `Stack`, the angle between a1 = (period_x, 0) and a2 (60 or 120 with equal periods is
  hexagonal). Disks, rectangles, lamellar stripes and pixel arrays have exact Fourier coefficients there too; efficiencies, gradients and the
  convergence in the orders work as on a rectangular lattice. A hexagonal lattice needs fewer orders than its rectangular supercell: for an array of
  index 2 pillars, 254 x 254 matrices against 546 x 546 at about the same error, 3 to 5 times faster on a GPU.
  Not on an oblique lattice: 1D gratings, Li's rules, and the wells of the colour router.
* `truncation`: "rectangular" or "circular" orders; "auto" keeps a rectangle at 90 degrees, as before, and a circle otherwise.
* The example `hexagonal_pillars`.

Fixed
* `convergence` with a `tolerance` took the start-up of the GPU kernels in the first solve for its cost, and stopped with "max_seconds reached" too early.

Results at 90 degrees are unchanged.

## 1.4.0 (2026-11-24)

Added
* `convergence_in_orders` / `problem.convergence` take a `tolerance`: the orders grow by 1.5x until the last two changes and an error estimated
  from them are below it. The result has `converged`, `fourier_orders`, `estimated_error` and, if it stops short, the `reason` (`max_matrix_size`,
  `max_seconds`, GPU memory, samples of an array).
* Patterns `array` and `npy` take `pixels: true`: constant over rectangular pixels of any number, with exact Fourier coefficients, also in the gradient.

Changed
* `problem.solve` uses exact Fourier coefficients for lamellar layers (with Li's rule in a 1D grating) and, in a crossed grating, for rectangles and
  disks, so it no longer depends on `grid` there. Sampled edges moved by up to one sample: at 512 samples a lamellar grating of fill factor 0.3 was
  off by up to 6e-3, and these efficiencies change by that. Arrays without `pixels`, the gradient with respect to the density of the shapes, and the
  Python classes are as before.
* The change reported by `convergence` is over all efficiencies, an order left out of a truncation counting as 0, instead of over the orders of the first truncation.
* The default `grid` grows with the orders above 127.
* A rectangle or disk with orders along one axis only gets a warning.

## 1.3.1 (2026-11-24)

Fixed
* `convergence_in_orders` / `problem.convergence`: the default orders repeated or went down when an axis started at 1 or 2 orders (2, 4, 4 and
  1, 3, 2), so the last change could be 0 without convergence. They now increase at every step: the problem's orders, 1.5x and 2x.
* It solves every truncation on one grid, large enough for the largest, and returns that grid. Before, a coarse `grid` grew with the orders and
  its error mixed into the change, and more than 63 orders on the default grid raised an error.
* An `orders_list` that starts below the problem's orders no longer raises a KeyError.
* The change is described as an estimate of the truncation error, not a bound.

## 1.3.0 (2026-11-23)

Changed
* 1D gratings (one of `fourier_orders` 0) build the in-plane permittivity matrices by Li's inverse rule. TM efficiencies of a lamellar grating
  now converge like the TE ones: within 1e-4 at 20 orders, where the Laurent rule still moved by 3e-4 between 80 and 160 orders.
  Crossed gratings keep the Laurent rule by default, so their results do not change. `SolverConfig(factorization=...)` picks
  `"auto"` (default), `"li"` (Li's rules also for crossed gratings) or `"laurent"` (the 1.2.0 behaviour). The adjoint gradient handles
  E_xx != E_yy (checked against autograd and finite differences).

Fixed
* `ColorRouterForward(device=None)` picked CUDA in complex64 with torch older than 2.8, which cannot compile the kernels; it now falls back to
  the CPU there, as the problem interface already did.

## 1.2.0 (2026-11-23)

Added
* `spectra_rcwa.problem`: grating problems as JSON (lattice, orders, wavelengths, incidence, media, layers with patterns), checked before solving,
  with efficiencies of every order for p and s incidence, gradients of one order's efficiency, and convergence in the orders.
* The command `spectra-rcwa` (`info`, `example`, `check`, `solve`, `mcp`) and an MCP server with seven tools (optional dependency `mcp`).
* AGENTS.md, CLAUDE.md, llms.txt, llms-full.txt, CITATION.cff, a Claude Code plugin (`agents/claude-plugin`), package keywords and links.
* `benchmarks/bench_synthetic.py`: a benchmark of the README's size on a synthetic freeform pattern, with nothing outside this package.

Removed
* The `cr_itd_v2` adapter and the benchmark scripts that needed external colour-router code and data. Their measurements stay in `benchmarks/results/`.
  No solver code changed.

## 1.1.1

Fixed
* CPU, torch with MKL on Windows (2.6.0 and 2.10.0): after `torch.set_num_threads` with more than one thread, the LU factorization of a batch of
  matrices of 150 and more returns wrong inverses or raises. A CPU batch of matrices of 128 and more is now inverted and solved one matrix at a time
  when torch has more than one thread (`spectra_rcwa.lapack`), so a solve with (4, 4) orders and more can use several threads.

## 1.1.0

Renamed
* The project is SPECTRA-RCWA: repository and distribution `spectra-rcwa`, package `spectra_rcwa` (was `eigfree-rcwa`, `eigfree_rcwa`). The environment
  variables are `SPECTRA_RCWA_CUBLAS` and `SPECTRA_BENCH_*`. Nothing else changed.

## 1.0.0

Added
* `ColorRouterForward.efficiencies`: power per diffraction order in the substrate and in the superstrate (T, R) for any stack of `stack_field`.
* `MultiLayerForward.responses` for several stacks, and `chunk` on the default route of `MultiLayerForward`.
* `device=None` picks CUDA when there is one; `cos_sinc` is exported.
* `tests/test_general.py`: efficiencies, rectangular cells and unequal orders, 1D gratings, high-index layers, argument checks, chunks, the energy guard.

Fixed
* The gradient of a layer whose index exceeds the largest transverse wave vector (few orders, a large cell, a high index or a metal) was wrong while the
  value was right: the steps and the quadrature of the adjoint integral were sized from ω max(k) alone. A step now also keeps ωh|ε|^(1/2) at most
  twice `max_step_phase`, and the Gauss-Legendre node count follows it. Cases with |ε|^(1/2) below max(k), which include every benchmark of the README
  except the two Si rows of the thick-layer table, run as before.
* The constants of the half-spaces are built in complex128 also for a complex64 solve: next to a Rayleigh point ε − kx² − ky² cancelled in float32.
* The energy guard goes on to the next nudge when a retry is not finite.
* `SolverConfig.fused_kernels` is applied by every entry point (`MultiLayerForward.response`, `stack_field`, `layer_block`), not only by `response`.
* At exactly normal incidence with a nonzero azimuth the two incident columns are x and y polarised.
* A thickness in `stack_field` can be any real number type.
* Custom backward passes are marked once-differentiable, so a second derivative raises instead of returning a wrong value.

Checked on the arguments
* `Stack`: a design grid of at least 4 × orders + 1 samples (a coarser grid wrapped the harmonics without a sign), even `detector_samples`, pairs for
  periods, orders and shapes; `Ray`: the polar angle; Im ε < 0 and an absorbing superstrate; the complex dtype; the options of the default route in
  `SolverConfig` (an odd `adjoint_nodes` gave a wrong complex64 gradient); the CUDA device against the current one; torch older than 2.8 for the
  complex64 CUDA kernels, with a message that names the alternatives; a warning when TF32 products are on.

Packaging
* Version 1.0.0; SPDX licence field; repository URL; benchmark inputs ignored by git.
