# Differentiable smudgy: plan (TEMPORARY)

Delete when §D is merged. Branch `dev_diff`, created from `dev-mpi-decomp` @ 9a93354. Written 2026-12-25.
Replaces the approach in TODO §D where the two differ (see "Changes to TODO §D").
Status: decisions taken (section 6); phases 0-3, step 14 and phase 5 done (2026-12-26); steps 9 and 13 are optional; phase 6: JAX and PyTorch done; tutorial and docs done; next: merge.

## 1. Summary

- Build **hand-written adjoint (VJP) kernels** in Quadrants, one per forward kernel. Do not use `kernel.grad`.
- Neighbour **indices** are constants. Everything computed from them (distances, h, Σ, H, ρ) is differentiable.
- Every step returns gradients for all its inputs. "Frozen h" and "full" gradients then differ only in whether the smoothing
  adjoint is chained at the end.
- Two parts of the forward model are not differentiable as they are: the sample-table branch (`eta < eta_crit`) and the
  covariant H when a neighbour enters or leaves. Both need a decision (D3, D4).

## 2. Variables

Pipeline: `x, m → nn_inds → h or Σ → H → ρ → interpolate`, and `x, m, f, h/H → deposit`.

| Variable | Gradient? | Notes |
| --- | --- | --- |
| fields `f` | yes, phase 1 | linear: adjoint = gather of the grid cotangent |
| weights `m` | yes, phase 1 | linear in deposit; nonlinear via Σ (covariant) and `m/ρ` in interpolate |
| positions `x`, h/H fixed | yes, phase 1 | |
| h, H as inputs | yes, phase 1 | same loop as positions, almost free; also allows optimising h or H directly |
| query positions | yes, phase 2 | |
| positions through ρ, h, H (total derivative) | yes, phases 2–3 | chain of the adjoints |
| box size, extent, plane basis | later, if needed | |
| `nn_inds`, K, grid size, kernel name, decomposition | no | discrete |
| `H` eigenvectors | never exposed | undefined for equal eigenvalues; use H instead |

Outputs: `deposit` (incl. `averaged`, projected), `density`, `interpolate` (`field` first; `gradient`, `divergence`, `curl` need W'').

## 3. What other codes do

| Code | Neighbours / discrete choices | Backward pass |
| --- | --- | --- |
| diffSPH (PyTorch) | search has no gradient ("adjacency is not differentiable by nature"); gradients flow through the pairs | autodiff + recomputing pair terms instead of storing them |
| JAX-SPH | JAX-MD cell list, rebuilt in the loop | plain JAX autodiff; checked with finite differences; custom adjoints left to future work |
| pmwd (particle mesh) | none | custom VJPs for scatter and gather, to save memory |
| gsplat (3D Gaussian splatting) | tile binning and depth sort not part of the derivation | hand-derived gradients for mean, covariance, scale, rotation |

- Covariant deposition is closest to gsplat: anisotropic kernels onto a grid, hand-derived gradients.
- Neither SPH paper says how adaptive h is treated in its experiments. SPH theory has the matching terms ("grad-h", Springel & Hernquist 2002).
- DISCO-DJ II could not be read (no HTML version), so nothing here relies on it.

Sources: diffSPH arXiv:2507.21684, JAX-SPH arXiv:2403.04750, pmwd arXiv:2211.09815, gsplat arXiv:2312.02121,
[Quadrants autodiff docs](https://genesis-embodied-ai.github.io/quadrants/user_guide/autodiff.html).

## 4. Findings in our code (measured, Quadrants 1.5.0, CPU + Metal)

**Autodiff**
- `_density_kernel`, `_isotropic` and the fixed-grid TSC kernel were tried: `.grad` fails to compile for all three
  (statements mixed with the particle loop).
- Rewritten to avoid that, density works. Adaptive deposition still fails: autodiff cannot size its stack for a per-particle stencil.
- Open upstream bugs give silently wrong adjoints in runtime loops: quadrants #1106, #1107, #1124. Our kernels are such loops.

**Hand-written adjoints** (isotropic, 3D, Wendland C4, prototypes)

| | vs finite differences | time, N = 200k: forward / autodiff / hand-written |
| --- | --- | --- |
| density | ≤ 5e-4 (equals autodiff to 3e-7) | CPU 6 / 91 / 62 ms; Metal 7 / 382 / 11 ms |
| deposit, 128³ | ≤ 2e-4 (N = 2000, 32³: ≤ 3e-3) | CPU 200 / fails / 98 ms; Metal 18 / fails / 10 ms |

Forward here is a simplified prototype kernel, not the package one. The deposit adjoint only reads the grid, so it needs no atomics.

**Discrete parts**

| Part | Behaviour | Action |
| --- | --- | --- |
| `nn_inds` | isotropic h, density, field interpolation: no visible jump when neighbours swap (uniform cloud) | none |
| covariant Σ, H | H jumps by 6–10 % at a swap | D4 |
| sample table, `eta < eta_crit` | `floor` → zero position gradient; clustered 64³ particles, K = 32: 40–67 % of particles on a 128³ grid, 0 % for a uniform cloud | D3 |
| stencil bounds | harmless if W → 0 at the edge | tophat, NGP: reject for positions |
| `extent` / slab cut on centres | particle appears or disappears at the edge | document |
| `max` clamps (`ratio_max`, `min_axis`, periodic h cap) | kinks, gradient defined on each side | none |
| r = 0 (self-pair) | `1/r` | guard; the term is zero |

## 5. Maths

**Deposit.** `M_c = m I_c / T`, `T = Σ_c I_c`. Combined cotangent `g_c = w̄_c + Σ_f f · f̄_c`, `A = Σ_c g_c I_c / T`:

- `m̄ = A`, `f̄_f = m Σ_c (cotangent of field f)_c I_c / T`
- `θ̄ = (m/T) Σ_c (g_c − A) ∂I_c/∂θ`, for θ = x, h or H. The renormalisation is included exactly; prefactors cancel.

**Covariant tensors.** `H = ζ Σ^½ = V diag(ζ√λ) Vᵀ`. For a cotangent on `R = Σ^½`:

- `Σ̄ = V [(Vᵀ R̄ V)_ij / (√λ_i + √λ_j)] Vᵀ`
- No `1/(λ_i − λ_j)`, so equal eigenvalues are safe. Checked in float64: ≤ 5e-9 down to a relative gap of 6e-6.
- The forward pass keeps its eigendecomposition. With `ratio_max` active, use the divided differences of the clamped function.
- In deposit: `q² = |H⁻¹ dx|²`, and the gradient goes to H as a matrix, not to eigenvalues and eigenvectors.

**Smoothing.** `h_i = |x_i − x_k|` with k the K-th neighbour: h̄_i goes to those two particles.
`ζ_max` works the same way, through the outermost neighbour.

**MPI.** Adjoint of `push_to_ghosts` = reverse `Alltoallv` + add into `export_local_index`. Adjoint of the grid sum = send each rank the
grid cotangent.

## 6. Decisions

| | Question | Recommendation | Alternative |
| --- | --- | --- | --- |
| D1 | Backward pass | hand-written adjoints; autodiff only as a cross-check in tests | wait for upstream; still no adaptive deposit |
| D2 | Default position gradient | full derivative; `freeze_smoothing=True` option | frozen by default: cheaper, but a biased gradient |
| D3 | Kernels below `eta_crit` | differentiable mode widens them smoothly: `h² → h² + h_f²` (covariant: `H² → H² + h_f² 1`) and uses quadrature for all | exact cell integrals (§CK1): accurate, isotropic only, near-zero gradients inside a cell |
| D4 | Jumps of covariant H | opt-in smooth estimator: taper `(1 − d²/d_K²)²` in Σ **and** `volume_preserving` | accept jumps; fine for frozen H |
| D5 | Interface | `value, pullback = smudgy.diff.deposit(pc, ...)`; `pullback(cotangent)` → dict of gradients | `Tape`-style recording: more code, more hidden state |
| D6 | Wrapper | PyTorch and JAX, thin, last phase; which one first? | none |
| D7 | Precision | float32, as now; cotangents too | float64 on CPU: useful for tests, needs typed kernels |
| D8 | Branch base | keep `dev-mpi-decomp` (phase 5 needs its routing) → merge that branch into `dev` first | rebase onto `dev` now |

**Decided 2026-12-25:** D1 yes, D2 yes, D3 **no** (no widening; the forward result stays that of `deposit`), D4 **accept the jumps**
(taper + `volume_preserving` kept as a later optimisation), D5 yes, D6 JAX first, then PyTorch, D7 yes, D8 resolved (`dev-mpi-decomp`
is merged into `origin/dev`). Particles below `eta_crit`: zero position and h gradients, with a warning giving their fraction.

- **D3**: the forward result in differentiable mode then differs from the default one. h_f sets resolution against gradient quality;
  start with a kernel diameter of 4 cells. It affects large kernels slightly too.
- **D4**: tested on one moving point (K = 32, 64). Taper alone or volume-preserving alone still jump (3–8 %); both together
  do not (steps ~1e-4). It changes the ellipsoids: mean c/a 0.66 → 0.72 at K = 32, 0.76 → 0.73 at K = 64.

## 7. Steps

One commit per step. Each step: full test suite, golden snapshot unchanged, finite-difference test.

**Phase 0: base**
1. **Done.** `smudgy/diff/` package and a finite-difference test helper (float32, relative step ~2e-3, 4th order).
2. **Done** (`test_kernel_gradients.py`: all correct; no position gradient for `tophat`). Kernel checks: `gradient` against finite differences of `evaluate` for all kernels, incl. projected. List which kernels are allowed.

**Phase 1: deposit, single rank**
3. **Done.** Fixed grid (CIC and higher): x, m, f, incl. `averaged`. `extent` and planes: step 6. Backward / forward time
   (1e6 particles, 128³): 0.4-0.6 CPU, 0.6-1.0 Metal. Averaged maps jump where a particle touches an empty cell (documented).
4. **Done.** Isotropic: x, m, f, h (h as an independent input). Backward / forward time (2e5 particles, 128³): 0.9 CPU, 0.6 Metal;
   sampled branch 2.0 CPU, 4.5 Metal (forward sums the samples per cell in a local buffer, the adjoint does not: step 14).
5. **Done.** Covariant: x, m, f, H (symmetric matrix gradient, no eigenvector derivatives; includes the half-box cap). Backward / forward
   time (2e5 particles, 128³): 0.85 CPU, 0.8 Metal; sampled branch 1.9 CPU, 4.3 Metal (step 14, as for isotropic).
6. **Done** (`PointCloud.deposit` split into `_prepare_deposit` / run / `_finish_deposit`, shared with `smudgy.diff`; golden snapshot
   bit-identical). Backward / forward time (2e5 particles): separable 1.0 CPU, 0.8 Metal; projected covariant 2.5 CPU, 4.6 Metal (the H₂ → H
   adjoint runs in numpy: step 14). Separable, plane projection (`H₂ = (P H² Pᵀ)^½`, same formula as in section 5), `averaged`, `extent`.

→ **First usable version:** gradients of maps with fixed smoothing.

**Phase 2: density and interpolation**
7. **Done** (`smudgy.diff.compute_density`). Density: x, m, h/H. Backward / forward time (2e5 particles, K = 32): Metal 2.2 isotropic, 1.8
   covariant; CPU 7.6 and 12 (72 and 85 ms), for particles in random order, nearly all of it the scatter to the neighbours (step 14); the h/H gradient alone needs none (7 and 12 ms).
   At fixed h the position gradient is far from the total one (isotropic, K = 32,
   random particles: correlation 0.81), so phase 3 matters for densities.
8. **Done** (`smudgy.diff.interpolate`, `mode="field"`). x, queries, m, f, ρ, h/H; pass the ρ gradient on to the pullback of
   `compute_density` to include the density. Backward / forward time (2e5 particles, K = 32): Metal 2.2 isotropic, 3.2 covariant;
   CPU 7.8 and 8.3 (97 and 146 ms), random order as in step 7; the query gradient alone needs none (17 and 27 ms).
9. Optional: `gradient`, `divergence`, `curl` (needs W'' for every kernel).

**Phase 3: smoothing**
10. **Done** (`smudgy.diff.compute_smoothing`, also for separable). Isotropic h → x, chained automatically since step 12. 18 ms for 2e5 particles (`compute_smoothing`: 420 ms).
    h has a kink where the last neighbour changes, so finite differences only agree if the step causes no change: error 3-6 % with 17-29 %
    changed, 2e-7 with none (float64).
11. **Done** (same function). Covariant H → x, m, incl. `ratio_max`, `min_axis`, `volume_preserving` and equal eigenvalues. Backward /
    forward time without the search (2e5 particles, K = 32): 1.4 Metal, 5.6 CPU (86 ms, random order; the search takes 700 ms).
    Jumps of H measured (recovering 1500 displaced particles from their 2D map): a third of the steps increase the loss (isotropic: 0-3 %),
    final squared residual 2-8 times that of isotropic, but still ~1500 times below the start. So no taper for now (D4).
    In these optimisations (Adam) the frozen gradient did as well as the full one; the full one is needed where its value counts.
12. **Done.** `deposit`, `compute_density` and `interpolate` return total derivatives by default; `freeze_smoothing=True` (and
    `freeze_density=True` for `interpolate`) return the parts at fixed smoothing (density), plus the gradient with respect to it. A
    chained quantity is never returned as well, so nothing can be counted twice. Smoothing assigned by `set_smoothing` is an
    independent input (`SmoothingInfo.origin` remembers what a computed one came from).

**Phase 4: performance**
13. Keep arrays on the device between forward and backward (now: numpy in, numpy out on every call).
14. **CPU speed done, benchmarks below.** Target: backward ≤ 3× forward. The cost in density, interpolation and H is cache misses from
    a random particle order, not the atomics as first assumed: sorting the particles once along the Hilbert curve makes
    it 2.6-4.4 times faster (documented in `smudgy.diff`). A transposed neighbour list, tried instead, gains nothing for sorted
    particles, and building it costs most of its gain for unsorted ones. h → x and the projected H moved from numpy to kernels.

    Backward / forward, 2e5 particles, K = 32, random → sorted order:

    | | CPU | Metal |
    | --- | --- | --- |
    | isotropic smoothing + density | 6.8 → 2.2 | 2.1 → 2.6 |
    | covariant smoothing + density | 7.4 → 3.1 | 1.6 → 1.1 |
    | isotropic interpolation (frozen) | 7.9 → 2.4 | 2.3 → 2.0 |
    | covariant interpolation (frozen) | 8.0 → 3.2 | 3.1 → 2.6 |
    | covariant density alone (H fixed) | 12-13 → 4.4-6.2 | 1.9 → 1.6 |
    | deposit, 3D and projected | 0.9-2.0 | 1.1-2.5 |

    The times leave out the neighbour search. Target met for sorted particles, except on CPU: covariant 3.1-3.2, and the covariant
    density alone, whose forward pass takes only 3-6 ms.

    Open: the sampled branch (`eta < eta_crit`), 4.5 on Metal.

**Phase 5: MPI**
15. **Done.** All functions work on several ranks. `add_from_ghosts` (adjoint of `push_to_ghosts`) returns what a rank accumulated for
    its ghosts to their owners. Gradients are in the local particle order (`gather_particles` gives the original order).
    The grid cotangent is read on `root`, or with `gather_to_root=False` passed identically by every rank. A wrong cotangent on one
    rank raises on all. Gradients on 2 and 4 ranks equal those on 1 to 6e-7 (`test_mpi_diff.py`).
    Limit: in the pullback of `deposit` every rank holds the full grid (broadcast). Bricks, as in the forward pass, would avoid that.
    Not run on a cluster or with several GPUs yet.

**Phase 6: users**
16. **JAX done** (`smudgy.diff.jax`, extra `smudgy[jax]`, tested with JAX 0.8.0 and 0.12.2). Pure functions of the particle arrays for
    `jax.grad`, `jit`, `vmap` (sequential), via `pure_callback` + `custom_vjp`. `_functional.py` holds the part without JAX: it keeps
    the last 2 point clouds and 8 pullbacks, found by comparing the input arrays, so one step needs one neighbour search and
    the backward pass does not repeat the forward one. Overhead over `smudgy.diff`: within the timing noise (≤ 10 %, 1e6 particles).
    Single rank only.
17. **Done** (`smudgy.diff.torch`, extra `smudgy[torch]`). Same functions as in JAX (class `Operations` in `_functional.py`); the autograd
    graph keeps the pullback. No `torch.func`, no second derivatives, single rank. pip torch and conda numpy cannot be imported together
    on macOS (two OpenMP libraries, "OMP: Error #15"): install both from the same source.
18. **Tutorial and docs done** (`tutorials/tutorial_gradients.ipynb`, `wiki/differentiability.md`, `api/diff.rst`). Left: merge into `dev`,
    delete this file.

## 8. Tests

- Finite differences per kernel × structure × dimension, periodic or not.
- Linear inputs: `<ḡ, deposit(f)> = <pullback(ḡ), f>` to ~1e-6.
- Mass conservation: a constant weights-grid cotangent gives zero position and h gradient (periodic grid).
- Density also against autodiff.
- Equal eigenvalues, self-pairs, coincident particles, `ratio_max` active.
- MPI: 1 rank = 2–4 ranks.
- End to end: gradient descent recovers a displaced cloud from its map.

## 9. Risks

- Hand-written adjoints can drift from the forward code → share the `qd.func` helpers; the finite-difference tests cover every combination.
- Midpoint quadrature makes the gradient of small kernels noisy → `simpson` as the option in differentiable mode; compare in step 4.
- Full gradients assume fixed neighbour lists: for an optimiser, redo the search at every step.
- One particle can be the K-th neighbour of many others → uneven, but correct, gradients.

## 10. Changes to TODO §D

- "Uses Quadrants autodiff" → hand-written adjoints.
- §D3: no change to the forward pass and no Newton–Schulz needed; the formula in section 5 replaces both.
- §D5: soft clamps not needed. The real problem is the neighbour swap (D4).
- §D2: moved to phase 4; correctness does not depend on it. The fastcache issue (#882) does not affect hand-written kernels.
