# task.md — Simulation Study: Leech Swimming CPG Phase Model

## Scientific purpose

This simulation tests whether the fixed-coupling / changing-current / changing-functional-
organization pattern demonstrated in the OU cascade survives in a biologically grounded
traveling-wave circuit. The primary result is a categorical comparison: the current-velocity
Jacobian Ω_φ in phase-difference coordinates is large when the CPG operates in the traveling-
wave regime and near zero under a reversible symmetric null with the same coupling matrix.
The secondary result is that Ω_φ scales with the coupling gain g while the phase offsets ψ_k
are held fixed — the current-supported component of conditional dependence tracks the wave
amplitude, not just the coupling amplitude.

All analysis is in phase-difference coordinates. The raw coupling matrix K is not the drift
Jacobian in these coordinates and must never be compared directly to H_φ.

This simulation must not begin before the OU cascade simulation passes its minimum viable
success conditions.

---

## Primary references

Read both papers fully before implementation.

**Cang & Friesen 2002** (primary biological model):
Cang J, Friesen WO. Model for intersegmental coordination of leech swimming: central
and sensory mechanisms. J Neurophysiol 87:2760–2769, 2002. doi:10.1152/jn.00740.2001

**Pearce & Friesen 1988** (predecessor; sinusoidal PRCs):
Pearce RA, Friesen WO. A model for intersegmental coordination in the leech nerve cord.
Biol Cybern 58:301–311, 1988.

No public code deposit has been located for either model. Implement from scratch.

---

## What is verified vs what must be read from the paper

The following parameters are **VERIFIED** from multiple open-access sources and may be
hard-coded directly:

```python
# ---------------------------------------------------------------
# VERIFIED — do not change without new source
# ---------------------------------------------------------------
n_full     = 18          # oscillators M2-M18 [Iwasaki, Chen, Friesen 2014 PNAS]
T_0        = 0.750       # intrinsic cycle period, seconds [Cang & Friesen 2002 abstract]
omega_0    = 2*pi/T_0    # intrinsic angular frequency
tau_delay  = 0.015       # axonal conduction delay, seconds/segment [Cang & Friesen 2002]
span       = 6           # coupling reach in each direction, segments [Cang & Friesen 2002 Fig. 2 caption]
w          = 2*pi/3      # activity window width, 120 degrees, all channels [Cang & Friesen 2002 text: "120° used in the model"]

# Activity phases — VERIFIED [Cang & Friesen 2002 text + BioMedCentral 2011 open-access review]
# "cells 208 and 123 from anterior ganglion to posterior" are in phase-0 group
# "cell 28" is in phase-0.33 (120°) group
# "cells 27 and 33 from posterior to anterior" are in phase-0.67 (240°) group
phi_act = {
    'ch1': 0.0,          # cells 208+123, A→P coupling, activity phase 0°
    'ch2': 2*pi/3,       # cell 28, P→A coupling, activity phase 120°
    'ch3': 4*pi/3,       # cells 27+33, P→A coupling, activity phase 240°
}

# Channel directions — VERIFIED
# ch1: anterior-to-posterior (source in ganglion j couples to targets j+1 ... j+span)
# ch2: posterior-to-anterior (source in ganglion j couples to targets j-1 ... j-span)
# ch3: posterior-to-anterior (source in ganglion j couples to targets j-1 ... j-span)

# Target phase lags — VERIFIED
# isolated cord (central CPG only): 8-10 degrees/segment [Cang & Friesen 2002 abstract]
# intact animal (with VSR feedback): ~20 degrees/segment [Friesen & Pearce 1993]
LAG_TARGET_DEG = (8.0, 10.0)
```

The following parameters were **UNVERIFIED** at spec time; they have been filled from
Table 1 of Cang & Friesen 2002 (CNS coupling channels only) on 2026-05-26.
The assertion guards in every script remain active and confirm these are populated.

```python
# ---------------------------------------------------------------
# FILLED 2026-05-26 — from Cang & Friesen 2002 TABLE 1
# Phases reported in degrees in paper; converted to radians here.
# ---------------------------------------------------------------
# A_k: PRC amplitude for each channel (the scaling of sin(T + x_k))
# x_k: PRC phase parameter for each channel
#
# The Cang & Friesen PRC form is: T_dot_contribution = A_k * sin(T + x_k)
# where T is the target oscillator phase in radians, and x_k is the phase offset.
A = {'ch1': -0.20, 'ch2': 0.10, 'ch3': 0.10}
x = {'ch1': 0.0,   'ch2': 0.0,  'ch3': 2*pi/3}   # 0°, 0°, 120° → radians

# Derived (authoritative form in leech_params.compute_derived()):
# C_k = A_k * sin(pi/3) / pi   (window 120°, sin(60°) = √3/2)
# psi_k = phi_act[k] + x[k]
#
#   ch1: C ≈ -0.05513,  psi = 0            (phi_act=0    + x=0)
#   ch2: C ≈  0.02757,  psi = 2π/3         (phi_act=2π/3 + x=0)
#   ch3: C ≈  0.02757,  psi = 2π ≡ 0       (phi_act=4π/3 + x=2π/3 = 2π)
#
# IMPORTANT: psi['ch3'] = 4π/3 + 2π/3 = 2π ≡ 0 (mod 2π).
# A comment in the original user-provided Table 1 snippet stated
# "psi = 2π/3 + 2π/3 = 4π/3"; that was an arithmetic error (x used twice).
# The implemented formula phi_act['ch3'] + x['ch3'] gives the correct value.
```

---

## Coupling model: averaged (phase-difference) form

### Why the raw Winfree form is not used here

The Cang & Friesen coupling is T̃ = A_k sin(T + x_k) when source S is in its activity
window. This depends on the absolute target phase T, not the phase difference. When
linearized at the traveling-wave fixed point with the activity indicator treated as
constant (the Gaussian approximation), the off-diagonal entries of the θ-space Jacobian
J_θ vanish, leaving a diagonal matrix that carries no inter-oscillator coupling information.
The resulting Lyapunov equation would be equivalent to n uncoupled oscillators and the
decomposition would be meaningless.

### Averaged coupling: derivation

For a square activity window of width w centered at activity phase φ_k, the coupling
contribution averaged over one cycle is:

```
H_k(Δφ) = (1/2π) ∫_{φ_k - w/2}^{φ_k + w/2} A_k sin(θ + Δφ + x_k) dθ
         = (A_k / 2π) · 2 sin(w/2) · sin(Δφ + φ_k + x_k)
         = C_k · sin(Δφ + ψ_k)
```

where:
```
C_k  = A_k · sin(w/2) / π                    [effective amplitude]
ψ_k  = φ_k + x_k                              [effective phase offset]
```

For w = 2π/3 (120°), sin(w/2) = sin(60°) = √3/2, so:
```
C_k = A_k · (√3/2) / π  ≈  0.2757 · A_k
```

This is sinusoidal in the phase difference Δφ = θ_target − θ_source. The J_θ Jacobian
for this averaged coupling has non-trivial off-diagonal entries:

```
∂f_i/∂θ_i = Σ_{k, j connected} C_k cos(θ*_i - θ*_j + ψ_k)   [diagonal]
∂f_i/∂θ_j = -C_k cos(θ*_i - θ*_j + ψ_k)                      [off-diagonal, i≠j]
```

where θ* are the traveling-wave fixed-point phases.

### Conduction delay as phase offset

The delay τ per segment converts the DDE to an ODE by absorbing it into the effective
coupling phase. For coupling over distance d segments at frequency ω:

```
ψ_k^eff(d)  =  ψ_k  +  ω · d · τ
```

For ω = ω_0 = 2π/0.750 rad/s and τ = 0.015 s:
```
ω_0 · τ  =  (2π/0.750) · 0.015  ≈  0.1257 rad  ≈  7.2° per segment
```

This is not negligible (it is comparable to the phase lag itself) and must be included.
The coupling function from source j (distance d = |i-j| segments) to target i via channel k:

```
H_k^(d)(Δφ)  =  C_k · sin(Δφ + ψ_k + d · ω_0 · τ)
```

where Δφ = θ_i - θ_j evaluated at the traveling-wave fixed point.

The coupling matrix K has entries K_{ij}^(k) = C_k for all (i,j) pairs connected by
channel k within span. The phase offsets ψ_k^eff(d) are structural parameters derived
from the biology; they do not change when the drive parameter g is varied.

### Full stochastic model

```
dθ_i  =  [ω_i  +  Σ_{k} Σ_{j: k connects j→i, |i-j|≤span}
                   g · C_k · sin(θ_i - θ_j + ψ_k^eff(|i-j|))] dt
       +  √(2σ²) dW_i
```

Parameters:
```
ω_i = ω_0  for all i  (uniform; Cang & Friesen chose no frequency gradient)
g   = 1.0  (coupling gain; the primary drive parameter; see below)
σ   = 0.01 rad/√s  (development default; verify Gaussian regime holds)
```

The coupling gain g multiplies all C_k uniformly. Varying g with ψ_k fixed scales the
wave amplitude without changing the coupling structure. When g → 0, the wave disappears;
when g is at its nominal value, the model produces 8-10°/segment phase lag.

---

## Drive parameter: coupling gain g, not frequency ω

The previous spec used ω as the drive parameter. This was incorrect for two reasons.
First, the Cang-Friesen model was designed to produce approximately constant phase lags
across its frequency range (T = 0.5–1.5 s); varying ω within this range produces only
small changes in the fixed point φ*(ω) and therefore small changes in J_φ and Ω_φ.
Second, ω does not enter the coupling phase structure, only the period.

The coupling gain g is the correct drive parameter because:
- g = 0: decoupled oscillators, no traveling wave, Ω_φ = 0 (reversible limit)
- g > 0: traveling wave emerges, Ω_φ grows with g
- K = {C_k · g} scales uniformly; ψ_k is independent of g

The nominal operating value is the g that produces 8-10°/segment phase lag. Call it g_nom.
The drive sweep varies g across:
```
g_values = [0.0, 0.25, 0.5, 0.75, 1.0] · g_nom
```
g = 0 is the reversible null (symmetric null achieved more cleanly here than by symmetrizing
channel phases; both controls should be run).

---

## Phase-difference coordinate framework

### Transformation

Let φ = Bθ ∈ ℝⁿ⁻¹ where B is the (n-1)×n finite-difference matrix:
```
B_{k,k}   = -1
B_{k,k+1} = +1     (k = 1, ..., n-1)
```
so φ_k = θ_{k+1} - θ_k.

### Diffusion matrix

For D_θ = σ² Iₙ:
```
D_φ = B D_θ Bᵀ = σ² B Bᵀ
```

B Bᵀ is the tridiagonal (n-1)×(n-1) matrix with diagonal = 2 and
off-diagonal = -1. Therefore D_φ is NOT diagonal. The decomposition

```
J_φ - D_φ H_φ = ∂v_φ
```

is blockwise; do not read it entry-by-entry.

### Drift Jacobian

At the traveling-wave fixed point φ*:
```
J_φ = B J_θ Bᵀ(BBᵀ)⁻¹   (= B J_θ B⁺)
```

For the averaged coupling model, J_θ has the non-diagonal entries given in the coupling
section above. These must be computed at the fixed point, not at an arbitrary phase.

CRITICAL CROSS-CHECK: Print ||J_φ - K||_F / ||K||_F before any decomposition.
This must be nonzero and of order 1. If it is zero, the Jacobian computation is wrong.

### Lyapunov equation

Solve J_φ Σ_φ + Σ_φ J_φᵀ + 2 D_φ = 0 for Σ_φ using scipy.linalg.solve_continuous_lyapunov.

Validity: the Gaussian approximation holds when the phase-difference distribution is
localized within ±30° (0.52 rad) around φ*. Verify with Euler–Maruyama trajectories
before reporting any Ω_φ results.

---

## Metrics

Mirror the OU cascade definitions in phase-difference space.

Let M_nonlocal be the mask for |i-j| > 1 in the phase-difference index.

```
S_cur(g)  = ||M_nonlocal ⊙ Ω_φ(g)||_F
S_stat(g) = ||M_nonlocal ⊙ R_φ(g)||_F
```

where R_φ is the partial-correlation matrix of Q_φ. All metrics are evaluated
at the traveling-wave fixed point.

---

## Phase 0 — Repository scaffold

```
src/
  leech_params.py          # All VERIFIED constants + slots for TABLE 1 values;
                           # assertion at top of every script checks TABLE 1 is populated
  phase_model.py           # stochastic phase-oscillator chain, Euler-Maruyama
  phase_coords.py          # B matrix, D_φ = B D_θ Bᵀ, pseudoinverse B⁺
  coupling.py              # averaged coupling H_k(Δφ, d), effective phase ψ_k^eff(d),
                           # coupling matrix K, full drift f_i(θ)
  linearization.py         # traveling-wave fixed-point solver; J_θ at φ*; J_φ = B J_θ B⁺;
                           # Lyapunov solver; Gaussian validity check
  current_velocity.py      # Ω_φ = J_φ + D_φ Q_φ; partial correlations R_φ
  metrics.py               # S_cur, S_stat, BI_φ, intervention metric ΔΩ_φ
  plotting.py              # heatmaps, phase-difference graphs, drive-sweep plots
scripts/
  stage1_sinusoidal_check.py      # small analytic check, sinusoidal coupling, n=4
  stage2_coord_check.py           # D_φ and J_φ infrastructure verification
  stage3_cf_fixed_point.py        # Cang-Friesen fixed point + Lyapunov, n=10
  stage4_chain_length.py          # phase lag vs n: verify 8-10°/segment and scaling
  stage5_drive_sweep.py           # Ω_φ vs g; main result
  stage6_main_figure.py           # five-panel figure
  stage7_intervention_test.py     # zero each channel; coupling-supported vs current-supported
  stage8_reversible_null.py       # g=0 null + symmetric-phase null
  stage9_sensory_feedback.py      # OPTIONAL Phase 9, requires approval
results/
  data/
  figures/
tests/
PROGRESS.md
CONTEXT.md
```

---

## Phase 1 — Sinusoidal chain analytic check

### Purpose

Verify the phase-difference decomposition machinery in a case where the traveling-wave
fixed point and Lyapunov equation are non-degenerate and fully analytic.

### Model

n = 4 oscillators; sinusoidal averaged coupling; nearest-neighbor only:

```
dθ_i/dt = ω + K_f sin(θ_{i+1} - θ_i + ψ_f)   [A→P: receive from anterior j=i-1]
              + K_b sin(θ_{i-1} - θ_i + ψ_b)   [P→A: receive from posterior j=i+1]
```

with boundary conditions (segment 1 has no anterior, segment 4 has no posterior).

Choose K_f, K_b, ψ_f, ψ_b to satisfy simultaneously:

  (1) TRAVELING WAVE: fixed-point equation has solution with |φ*| ≈ 9° = π/20 rad
  (2) NON-DEGENERATE: diagonal entries of J_φ at φ* are nonzero
      (requires K_f cos(φ* + ψ_f) ≠ 0 and K_b cos(-φ* + ψ_b) ≠ 0)

Find these numerically (solve the fixed-point equation for φ*, verify the Jacobian),
record in leech_params.py under STAGE1_SINUSOIDAL. Use σ = 0.01.

### Analytic pipeline

1. Find φ* numerically from equilibrium condition
2. Compute J_θ at φ* analytically
3. Form J_φ = B J_θ B⁺; verify J_φ ≠ K (print difference norm)
4. Verify D_φ = σ² B Bᵀ is tridiagonal with diagonal=2σ², off-diagonal=-σ²
5. Solve Lyapunov; compute Q_φ, Ω_φ, R_φ
6. Verify identity: ||J_φ - D_φ H_φ - Ω_φ||_F < 1e-10
7. Verify S_cur > 0 (off-local current entries are nonzero)
8. Reversible null: set ψ_f, ψ_b symmetrically so that wave disappears; verify ||Ω_φ||_F < 1e-12

Pass conditions:
```
Fixed-point residual < 1e-8
Lyapunov residual < 1e-10
Identity residual < 1e-10
Σ_φ positive definite
J_φ ≠ K: ||J_φ - K||_F / ||K||_F > 0.1
D_φ tridiagonal structure confirmed
S_cur > 0 in wave regime
||Ω_φ||_F < 1e-12 in symmetric null
```

Do not proceed to Phase 2 if any condition fails.

---

## Phase 2 — Phase-difference infrastructure verification

Recompute D_φ and J_φ using the matrix formulas on the Stage 1 model (not shortcuts)
and confirm they match the Stage 1 analytic results to 1e-12.

Additional checks:
```
B B⁺ = I_{n-1}  within 1e-12
Changing σ alone changes D_φ and not J_φ
Changing ψ alone changes J_φ and not D_φ
```

---

## Phase 3 — Cang-Friesen traveling-wave fixed point

### Prerequisites

Table 1 of Cang & Friesen 2002 must be filled into leech_params.py before this
phase runs. The assertion at the top of stage3_cf_fixed_point.py must pass.

Once A_k and x_k are filled in:

```python
# Compute derived parameters
for k in channels:
    C[k] = A[k] * np.sin(w/2) / np.pi          # effective amplitude
    psi[k] = phi_act[k] + x[k]                  # effective phase offset
    # psi_eff[k](d) = psi[k] + omega_0 * d * tau_delay  (computed during fixed-point solve)
```

### Development configuration

```
n       = 10     # development chain; full model uses n = 18
sigma   = 0.01
g       = 1.0    # nominal coupling gain
```

### Fixed-point finder

Find φ* ∈ ℝⁿ⁻¹ such that g(φ*) = 0 using scipy.optimize.root with multiple initial
conditions (δ swept over [5°, 15°] in steps of 1°; uniform-lag initial guess
φ*_init = -δ · 1_{n-1}).

Conduction delay: absorbed into ψ_k^eff(d) = ψ_k + ω_0 · d · τ. Do NOT implement
as an explicit DDE; implement as a phase offset in the coupling function only.

Target for n = 10: phase lag per segment ∈ [5°, 15°].
If outside this range, the Table 1 extraction likely has a unit error
(check radians vs cycles vs degrees; Cang & Friesen use normalized phase [0,1)).

### Jacobian and Lyapunov

At φ*, compute J_θ from the averaged coupling derivatives (see coupling section).
Form J_φ = B J_θ B⁺.

Pass conditions:
```
Phase lag ∈ [5°, 15°] for n = 10
Real parts of all J_φ eigenvalues are negative (stable fixed point)
||J_φ - K||_F / ||K||_F > 0.1  (Jacobian differs from structural matrix)
Lyapunov residual < 1e-8
Identity ||J_φ - D_φ H_φ - Ω_φ||_F / ||Ω_φ||_F < 1e-6
Σ_φ positive definite
```

### Chain-length scaling

Run for n ∈ {6, 10, 14, 18} at g = g_nom. Phase lag per segment must increase
monotonically as n decreases. This is a necessary validation of the biological parameterization
(Cang & Friesen 2002 explicitly reproduce this scaling).

---

## Phase 4 — Drive sweep (coupling gain g)

### Sweep

```
g_values = np.array([0.0, 0.1, 0.25, 0.5, 0.75, 1.0]) * g_nom
```

At each g:
1. Find traveling-wave fixed point φ*(g)  [at g=0: no wave; φ* = 0]
2. Compute J_φ(g), Σ_φ(g), Q_φ(g), Ω_φ(g), R_φ(g)
3. Compute S_cur(g), S_stat(g)

### Primary prediction

```
S_cur(g) increases monotonically with g
S_stat(g) increases monotonically with g
S_cur(g_nom) / S_cur(0.1 * g_nom) > 3
||Ω_φ(g=0)||_F / ||Ω_φ(g=g_nom)||_F < 0.05
```

K = {C_k} scales with g by construction, so it changes across the sweep. This is expected
and must be stated explicitly in the results. The key claim is not that K is fixed (it is
not, in this sweep) but that the CURRENT-SUPPORTED fraction of off-local conditional
dependence tracks g specifically through the ∂v_φ term, and that the classification
distinguishes current-supported from coupling-supported edges even when both scale.

Report separately:
- ||M_nonlocal ⊙ J_φ||_F as a function of g  (coupling contribution to off-local dependence)
- ||M_nonlocal ⊙ Ω_φ||_F as a function of g  (current contribution)
- Their ratio

---

## Phase 5 — Main figure

Panels:
A. Structural coupling support: which (i,j) pairs are connected by each channel.
   Use separate color per channel. Show for n = 10.
B. Ω_φ heatmaps at g = 0.25, 0.5, 1.0 × g_nom  (shared color scale)
C. R_φ heatmaps at same three g values
D. Conditional-dependence graphs at one documented threshold; show threshold stability
   in a separate inset; mark which edges are classified as current-supported
E. S_cur(g) and S_stat(g) on log-log axes; mark the three sweep points shown in B/C

Deliverables: figure as .pdf and .png; source data under results/data/; caption draft.

Pass conditions:
```
Fixed coupling support visible in A
Color scales documented
Off-local structure visible in Ω_φ at high g but not at g = 0
Continuous metrics support the visual change
Thresholded graph is not the only evidence
```

---

## Phase 6 — Structural intervention test

For each channel k ∈ {ch1, ch2, ch3}:
1. Set C_k = 0 (zero that channel's coupling)
2. Re-find fixed point; re-compute J_φ, Ω_φ, R_φ
3. Compute:
   ΔΩ_φ(k) = Ω_φ(full) − Ω_φ(channel k removed)
   ΔH_φ(k) = H_φ(full) − H_φ(channel k removed)

An off-local edge (i,j) with |i−j| > 1 is classified as current-supported if:
  ||ΔΩ_φ(k)_{ij}|| ≈ 0  for all k simultaneously
  (i.e., no single structural intervention changes the current-supported off-local entries)

A nearest-neighbor edge is classified as coupling-supported if:
  ||ΔH_φ(k)_{ij}|| > τ  for the channel k whose span covers that pair

Use τ = 0.05 as primary threshold; repeat for τ ∈ {0.02, 0.05, 0.10}.

Prediction: off-local current-supported edges are robust to removal of each single
channel, while nearest-neighbor coupling-supported edges change when their primary
channel is removed.

Run at g = g_nom (strong-drive regime where current contribution is largest).

---

## Phase 7 — Reversible null and controls

### Null 1: coupling gain g = 0

Set g = 0; no coupling, no wave. Expected: ||Ω_φ||_F < 1e-12 (normalized).

### Null 2: symmetric phase null

Set ψ_k for all channels equal to π (same phase offset, opposite directions cancel).
Verify ||Ω_φ||_F < 0.05 × ||Ω_φ(g_nom)||_F. If the phase symmetry does not fully
eliminate Ω_φ (due to multi-channel interactions), report the residual and its structure.

### Threshold stability

For the overlap fraction plot (Phase 5, panel D), repeat for
τ ∈ {0.02, 0.04, 0.06, 0.08, 0.10} and show all five curves on the same axes.

### Finite-sample control (optional)

Estimate Q_φ from sample covariance of Euler–Maruyama trajectories. Compare to
analytic Lyapunov solution. Report relative error in Q_φ and Ω_φ vs. trajectory length
(minimum 1×10⁴ steps; target 1×10⁵).

Pass conditions:
```
g=0 null: ||Ω_φ||_F < 1e-12 (normalized)
Symmetric null: ||Ω_φ||_F < 0.05 × ||Ω_φ(g_nom)||_F
Threshold stability: result does not depend on one threshold value
```

---

## Phase 8 — Optional: full n=18 chain and chain-length scaling figure

Run the full n = 18 chain at g = g_nom. Verify:
- Phase lag 8–10°/segment (matches Cang & Friesen 2002 target)
- Chain-length scaling: lag increases for shorter chains (n = 6, 10, 14, 18)
- S_cur(n=18) > S_cur(n=10) if coupling span reaches more non-adjacent pairs

This phase requires no new theory; it scales up Phase 3.

---

## Phase 9 — Optional: VSR sensory feedback

Do not begin without explicit approval.

Add the ventral stretch receptor (VSR) feedback following Cang & Friesen 2002.
VSR PRC and coupling strength read from the paper's sensory model equations.
Primary test: does full model (central CPG + VSR) produce ~20°/segment phase lag?
Secondary test: is Ω_φ larger with VSR than without, and does the increase decompose
into a central and a reafferent component?

---

## Passing criteria — graded

### Worst case (minimum to claim a leech CPG result)

```
1. Phase 1-2 pass conditions met (infrastructure verified)
2. Cang-Friesen fixed point reproduced with lag ∈ [5°, 15°] for n = 10
3. J_φ ≠ K confirmed: ||J_φ - K||_F / ||K||_F > 0.1
4. D_φ confirmed non-diagonal (tridiagonal)
5. Identity residual < 1e-6 normalized
6. S_cur(g_nom) > S_cur(0.0) by factor ≥ 2
7. g = 0 null gives ||Ω_φ||_F < 1e-12 normalized
8. Chain-length scaling qualitatively reproduced
9. All results in continuous metrics
```

### Adequate

All worst-case conditions plus:
```
10. Drive sweep passes prediction: S_cur(g) monotone, ratio > 3
11. Intervention test: off-local current-supported edges robust to single-channel removal
12. Classification stable across threshold grid
13. Full n=18 chain produces 8-10°/segment lag (Phase 8 complete)
```

### Good

All adequate conditions plus:
```
14. Clear visual separation of coupling-supported (nearest-neighbor) and
    current-supported (off-local) edges in R_φ graph
15. Main figure complete with all five panels
16. Ratio S_cur / S_stat across g sweep reported and varies smoothly
```

### Best case

All good conditions plus:
```
17. Named prediction: specific (i,j) pairs in phase-difference space classified
    as current-supported, with magnitudes and the named channel whose removal
    should NOT change them (falsifiable in preparation)
18. VSR feedback complete (Phase 9); decomposition of central vs. reafferent
    contributions to Ω_φ reported quantitatively
19. Full n=18 model with VSR produces ~20°/segment lag
```

---

## Failure modes to diagnose before changing model parameters

**S_cur is zero or near-zero across all g:**
- Check that Ω_φ = J_φ + D_φ Q_φ is computed in PHASE-DIFFERENCE space (n-1 × n-1)
  not in raw phase space (n × n)
- Verify J_φ is non-diagonal (print off-diagonal norm of J_φ)
- Verify D_φ is the correct tridiagonal matrix

**Fixed-point finder does not converge:**
- Most likely cause: unit error in A_k or x_k from Table 1
  (Cang & Friesen use normalized phase [0,1) not radians; multiply by 2π to convert)
- Check conduction delay: ψ_k^eff(d) must include ω_0 · d · τ_delay

**Phase lag outside [5°, 15°]:**
- Either A_k is wrong (too small → no wave; too large → wave collapses to in-phase)
- Or x_k is wrong (phase of coupling in wrong direction)
- Tune A_k to fix the magnitude, x_k to fix the direction; document tuning

**Gaussian approximation fails:**
- Reduce σ until phase-difference distribution is localized within ±30°
- Report the maximum σ for which the approximation holds

**J_φ = K (ratio ≈ 0):**
- The off-diagonal J_θ entries were not computed correctly
- Check that ∂f_i/∂θ_j = -C_k cos(θ*_i - θ*_j + ψ_k^eff(d)) for connected pairs

---

## Minimum viable success

The simulation succeeds if it shows at least:

1. Phase-difference infrastructure verified (Phases 1–2)
2. Cang-Friesen traveling-wave fixed point reproduced
3. J_φ ≠ K confirmed; D_φ non-diagonal confirmed
4. Ω_φ substantially nonzero at g = g_nom
5. g = 0 gives Ω_φ ≈ 0
6. Chain-length scaling qualitatively reproduced
7. All results reported in continuous metrics

This is sufficient to claim that the mechanism demonstrated in the OU cascade
extends to a biologically grounded phase-oscillator CPG with identified leech
coupling anatomy, and to state the biological prediction: in the swimming leech,
flow-supported non-adjacent conditional dependences are present in the traveling-wave
regime and absent when the wave-maintaining drive is removed, without any change in
anatomical connectivity.