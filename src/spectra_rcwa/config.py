"""Solver configuration.

The defaults (DEFAULT) are the configuration of the benchmarks unless they name another one: in
complex64 the value error is below 1e-5.
"""
from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class SolverConfig:
    """Options of the eigendecomposition-free layer solve.

    Permittivity matrices:
        factorization:       "li": the in-plane components by Li's rules (J. Opt. Soc. Am. A 13, 1870 (1996); 14, 2758 (1997)),
                             E_xx = [[ [[1/eps]]_x^-1 ]]_y and E_yy = [[ [[1/eps]]_y^-1 ]]_x; "laurent": the Toeplitz matrix [[eps]] for both.
                             "auto" (default): "li" for a 1D grating (one of the Fourier orders 0), where the TM efficiencies then converge as fast
                             as the TE ones instead of as 1/N; "laurent" for a crossed grating, as before 1.3.0 (there neither rule converges
                             uniformly faster: on a silicon pillar each is ahead for different orders).
                             "normal": [[1/eps]]^-1 for the field across the edges and [[eps]] for the field along them, from a smooth normal
                             tensor of the pattern (:mod:`spectra_rcwa.normals`); as "li" for a 1D grating.  A crossed grating of high index then
                             usually needs far fewer orders: on a silicon pillar 226 x 226 matrices have less error than Laurent's 3586 x 3586.
    Matrix square root (scaled Denman-Beavers, product form):
        db_iters:            number of DB iterations (each costs one batched inverse).
        db_scaled:           how many of them use norm scaling (the first ``db_scaled``).
        db_scale_power:      scaling mu = (||M^-1||_F / ||M||_F) ** db_scale_power.  0.25 balances
                             mu^2 M against mu^-2 M^-1 in the M update; 0.5 is the classical choice.
        db_first_identity:   use Y0 M0^-1 = I exactly in the first step (saves one GEMM and removes
                             a cancelling term from the derivative).
        tail_order:          order of the M^(-1/2) series (M close to I) that finishes the
                             iteration; 0 disables it.
    Matrix exponential (scaling and squaring):
        taylor_degree:       Taylor degree, evaluated by Paterson-Stockmeyer.
        exp_theta:           scale so that ||X / 2^s||_1 <= exp_theta.
    Route through the layer:
        boundary:            "entire" (default): cos(w h A^(1/2)) and sin(w h A^(1/2)) / A^(1/2), entire in A, no square
                             root, no branch, nothing singular at an order at cutoff.  The other two go through
                             Gamma = A^(1/2) and E, whose value and gradient are not reliable at a cutoff with the
                             iterations of DEFAULT: "direct" (two inverses, hand-written adjoint) and "smatrix" (layer
                             S-matrix and Redheffer products with linear solves; reference with REFERENCE_C128).
        max_step_phase:      "entire": a layer is cut in steps with w h max(k) at most this (largest |C|, |S| about
                             cosh of it).
        cos_degree, cos_theta: "entire": polynomial degree in A of C and S, and the scale 4^s with max(||z^2||_1^(1/2), ||z^3||_1^(1/3)) / 4^s <= cos_theta, z = (w h)^2 A.
        block_from_steps:    "entire": a layer that would need this many steps goes through its S-matrix, built by doubling
                             (:mod:`spectra_rcwa.blocks`), instead of the admittance recursion.
        block_step_phase:    the limit on w h max(k) of the thin step of that S-matrix.
        adjoint_nodes, adjoint_tol: "entire", complex64: Gauss-Legendre nodes (even) per step of a layer with w h max(k, |eps|^(1/2)) up to 4.5 (in proportion beyond it), and the size of the first
                             term left out of the Taylor series between the planes, for the gradient (:mod:`spectra_rcwa.adjoint`).
        factors:             "entire", on a GPU with tensor cores (Ampere or newer), isotropic layers at a real frequency: "auto" (default) factorises in FP16 and corrects the
                             field with its defect in FP32, or in FP64 for complex128 (:mod:`spectra_rcwa.mixed`), except for small problems without a gradient (complex128 on a
                             GPU with many FP64 units: also with one) and thick layers, which on a GH200 mostly take less time without; "fp16": at any size and thickness; "fp32": factors in the precision of the
                             solve.  With FP16 factors the steps, series and nodes follow from the layer: max_step_phase to adjoint_tol above, the inverses and fused_kernels below belong
                             to the other route, which "auto" takes if one of them is changed.
    Implementation choices for complex64 on CUDA (handwritten_backward: on any device in any precision; linalg_library: on CUDA in any precision):
        first_inverse:       "pivlu" (in-house sync-free pivoted LU) or "torch" (torch.linalg.inv).
        block_inverse_from:  DB iterations k >= this use the unpivoted block-recursive inverse
                             (all GEMMs).  The early iterates (M close to A) need pivoting.
        boundary_inverse:    "block", "pivlu" or "torch" for the boundary solve of the routes through Gamma.
        layer_inverse:       "entire": inverse of a thin step and in the doubling of a block, and below a block.
        step_inverse:        "entire": inverse of a step of the admittance recursion; "permuted": the rows of partial pivoting, then the block recursion.  An
                             unpivoted inverse here gives a gradient wrong by 2.5e-3 on an 8-layer design at 420 nm.
        top_inverse:         "entire": what needs pivoting, V_i + Y and I - rho_i rho_top at the top of the stack (LU factors, two right-hand sides) and Y_0 + Y below a block.
        fused_kernels:       NVRTC kernels for linear combinations, the K_i / K_o products and the thin step.
        handwritten_backward: "entire": the gradient from one adjoint field (:mod:`spectra_rcwa.adjoint`), no graph, any dtype; False: autograd.  Routes through Gamma, complex64
                             on CUDA: hand-written backward for the DB steps and the exp squarings.
        tf32_squaring_backward: run the backward of the exp squarings on TF32 tensor cores.
        linalg_library:      torch.backends.cuda.preferred_linalg_library for remaining torch.linalg calls; "magma" only where torch has it and is older than 2.11, "": not set.
    """

    factorization: str = "auto"
    db_iters: int = 4
    db_scaled: int = 4
    db_scale_power: float = 0.25
    db_first_identity: bool = True
    tail_order: int = 3
    taylor_degree: int = 18
    exp_theta: float = 4.0
    boundary: str = "entire"
    max_step_phase: float = 4.5
    cos_degree: int = 6
    cos_theta: float = 6.0
    block_from_steps: int = 5
    block_step_phase: float = 6.5
    adjoint_nodes: int = 6
    adjoint_tol: float = 1e-5
    factors: str = "auto"
    first_inverse: str = "pivlu"
    block_inverse_from: int = 1
    boundary_inverse: str = "pivlu"
    layer_inverse: str = "block"
    step_inverse: str = "permuted"
    top_inverse: str = "pivlu"
    fused_kernels: bool = True
    handwritten_backward: bool = True
    tf32_squaring_backward: bool = True
    linalg_library: str = "magma"

    def __post_init__(self):
        if {self.step_inverse, self.layer_inverse, self.top_inverse} - {"block", "pivlu", "torch", "permuted"}:
            raise ValueError("unknown inverse")
        if self.db_iters < 1 or not 0 <= self.db_scaled <= self.db_iters:
            raise ValueError("need db_iters >= 1 and 0 <= db_scaled <= db_iters")
        if not 0 <= self.tail_order <= 4:
            raise ValueError("tail_order must lie in 0..4")
        if self.adjoint_nodes < 2 or self.adjoint_nodes % 2:
            raise ValueError("adjoint_nodes must be even and at least 2")
        if min(self.max_step_phase, self.block_step_phase, self.cos_theta, self.adjoint_tol) <= 0 or self.cos_degree < 1 or self.block_from_steps < 1:
            raise ValueError("max_step_phase, block_step_phase, cos_theta and adjoint_tol must be positive, cos_degree and block_from_steps at least 1")
        if self.factorization not in ("auto", "li", "laurent", "normal"):
            raise ValueError("factorization must be 'auto', 'li', 'laurent' or 'normal'")
        if self.boundary not in ("entire", "direct", "smatrix"):
            raise ValueError("boundary must be 'entire', 'direct' or 'smatrix'")
        if self.factors not in ("auto", "fp16", "fp32"):
            raise ValueError("factors must be 'auto', 'fp16' or 'fp32'")
        if self.first_inverse not in ("pivlu", "torch"):
            raise ValueError("first_inverse must be 'pivlu' or 'torch'")
        if self.boundary_inverse not in ("block", "pivlu", "torch"):
            raise ValueError("boundary_inverse must be 'block', 'pivlu' or 'torch'")

    def replace(self, **kw) -> "SolverConfig":
        return replace(self, **kw)


DEFAULT = SolverConfig()

# The default route as it was before the adjoint field and the kernels (commit 777f630), for comparison: autograd through dense P and Q, pivoted inverses, a higher polynomial degree.
AUTOGRAD_ROUTE = DEFAULT.replace(handwritten_backward=False, cos_degree=8, cos_theta=1.0, layer_inverse="pivlu", step_inverse="pivlu")

# Converged reference for complex128 (used for accuracy checks; matches central finite differences).
REFERENCE_C128 = SolverConfig(db_iters=14, db_scaled=14, db_scale_power=0.5, db_first_identity=False, tail_order=0,
                              exp_theta=2.0, boundary="smatrix", first_inverse="torch", block_inverse_from=99, boundary_inverse="torch",
                              fused_kernels=False, handwritten_backward=False, tf32_squaring_backward=False)
