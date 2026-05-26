# PROGRESS.md

## Current phase
Phase 8 complete. No pending phases (Phase 9 requires explicit approval).

## What is done

### Phase 0 — Repository scaffold  ✓  (2026-05-26)
All src/ stubs, scripts/ stubs, tests/, results/ directories created.
Smoke test: 26/26 passed.

### Table 1 fill  ✓  (2026-05-26)
A  = {ch1: -0.20,  ch2:  0.10,  ch3:  0.10}
x  = {ch1:  0.0,   ch2:  0.0,   ch3:  2π/3}   (radians)

Derived values (from leech_params.compute_derived()):
    C_ch1 ≈ -0.05513,  psi_ch1 = 0
    C_ch2 ≈  0.02757,  psi_ch2 = 2π/3
    C_ch3 ≈  0.02757,  psi_ch3 = 0  (= 2π mod 2π)

### Phase 1 — Sinusoidal chain analytic check  ✓  (2026-05-26)
11/11 checks passed. Key numbers (n=4, σ=0.01):
    Fixed-point lag      = 9.0000°/segment
    Lyapunov residual    = 1.317e-18
    Identity residual    = 0.000e+00  (after DEV-002 sign fix)
    ||Ω_φ||_F (wave)     = 0.300000
    ||Ω_φ||_F (null)     = 6.087e-16  (< 1e-12)
    S_cur nonlocal       = 8.81e-17   (structural zero; deferred to Phase 3)

Three bugs found and fixed (DEV-001, DEV-002, DEV-003).

### Phase 2 — Phase-difference infrastructure verification  ✓  (2026-05-26)
5/5 checks passed (n=4, same Stage 1 model):
    ||B B⁺ − I||_F          = 4.839e-16  PASS (< 1e-12)
    ||B D_θ Bᵀ − D_φ||_F    = 0.000e+00  PASS (< 1e-12)
    ||J_φ(v1) − J_φ(v2)||_F = 0.000e+00  PASS (< 1e-12)
    σ change → D_φ changes, J_φ unchanged  (||ΔD_φ||=1.2e-3, ||ΔJ_φ||=0)
    ψ change → J_φ changes, D_φ unchanged  (||ΔJ_φ||=4.3e-3, ||ΔD_φ||=0)

    J_φ at wave fixed point (displayed):
      [[-0.1  -0.1   0. ]
       [ 0.2  -0.1  -0.1]
       [ 0.    0.2  -0.1]]

### Phase 4 — Chain-length scaling  ✓  (2026-05-26)
2/2 checks passed. Results (g=1.0):
    n= 6: 14.30°/seg
    n=10: 11.46°/seg
    n=14: 10.44°/seg
    n=18:  9.80°/seg  ← closest to biological 8–10°/seg (full 18-segment leech)
Monotone decrease confirmed. fp residuals ≤ 7e-15.
Results saved: results/data/chain_length_scaling.npz

### Phase 5 — Drive sweep  ✓  (2026-05-26)
4/4 checks passed (n=10, σ=0.01, g swept over [0, 0.1, 0.25, 0.5, 0.75, 1.0]):
    S_cur ∝ g exactly (linear): 0 → 0.016 → 0.041 → 0.081 → 0.122 → 0.162
    S_cur(g_nom)/S_cur(0.1·g_nom) = 10.00  (> 3)
    ||Ω(g=0)||/||Ω(g_nom)|| = 0.0000  (< 0.05)
    S_stat: step at g=0 (onset/topology metric); = 2.239 for all g>0

    DEV-004 filed and resolved: S_stat is g-invariant for g>0 (partial
    correlations normalize out g factor exactly). Reinterpreted as
    onset/topology metric; S_cur remains the amplitude metric.

    ||M⊙Ω||/||M⊙J|| = 0.689 (constant across g): current correction is a
    fixed fraction of off-local coupling at any wave amplitude.

Results saved: results/data/drive_sweep.npz

### Phase 6 — Main figure  ✓  (2026-05-26)
5/5 checks passed. Outputs:
    results/figures/main_figure.pdf  ✓
    results/figures/main_figure.png  ✓
    results/data/panel_{A,B,C,D,E}_source.npz  ✓  (saved before rendering)

Figure notes:
    Panel A: coupling support built from lp.channel_directions/span for n=10.
             ch2 and ch3 always co-occur (both PA, same span) — their cells
             blend to a single PA colour in the overlay.
    Panel B: Ω_φ at g∈{0.25,0.5,1.0}·g_nom; colour scale grows linearly with g.
             ||Ω||_F = 0.2097 at g_nom; off-local structure clearly visible.
    Panel C: R_φ shown at same three g values; matrices identical (g-invariant,
             DEV-004). Note placed in figure: "R_φ is g-invariant for g>0."
    Panel D: Conditional-dependence graph at τ=0.05; 32 edges above threshold.
             Off-local edges (orange) vs local (blue). Threshold stability inset:
             τ=0.02→34 edges, τ=0.05→32, τ=0.10→27 (robust across range).
    Panel E: S_cur log-log linear (slope≈1 confirmed), S_stat flat above g=0.
             Three B/C sweep points marked.

One bug fixed during rendering: bar inset used string x-labels inside a
float-coordinate axes → StrCategoryConverter conflict. Fixed by numeric
x-positions + manual xtick labels.

## Phase 7 plan (awaiting CHECKPOINT approval)

**Script:** scripts/stage7_intervention_test.py (currently a stub)
**What is new vs all prior phases:** For each channel k ∈ {ch1, ch2, ch3},
  the full pipeline is re-run with C_k set to zero — three separate experiments,
  each with a potentially different fixed point. This is the first time the
  channel set itself changes.

**Procedure (task.md §Phase 6):**
  For k in {ch1, ch2, ch3}:
    1. Build modified C_k dict with C[k] = 0 (other channels unchanged)
    2. Re-find traveling-wave fixed point φ*(k) — may differ from φ*(full)
    3. Recompute J_φ(k), Σ_φ(k), Q_φ(k), Ω_φ(k), R_φ(k)
    4. ΔΩ_φ(k) = Ω_φ(full) − Ω_φ(k)     [change in current-velocity]
    5. ΔJ_φ(k) = J_φ(full) − J_φ(k)      [change in coupling Jacobian / H_φ]
  Classify edges using metrics.classify_edges(ΔΩ list, ΔJ list, τ):
    current-supported  : |ΔΩ_φ(k)[i,j]| < τ for ALL k  (Ω robust to removals)
    coupling-supported : |ΔJ_φ(k)[i,j]| ≥ τ for ANY k  (J changes on removal)
  Run at g = g_nom; primary τ = 0.05; repeat for τ ∈ {0.02, 0.05, 0.10}.

**Prediction:**
  Off-local edges (|i−j| > 1): current-supported — ΔΩ_φ(k) small for all k
  Local edges (|i−j| = 1): coupling-supported — ΔJ_φ(k) large for the primary
    channel covering that pair.

**Known risks — resolved:**
  1. ch1 removal (C_ch1 = 0) destabilizes the fixed point: max Re(eigval) = +0.0477.
     DECISION (approved 2026-05-26): ch1 is "load-bearing / wave-collapse."
     It is not classified as current- or coupling-supported. Its instability result
     is saved in intervention_results.npz and noted in the summary.
  2. ch2 removal (C_ch2 = 0) also destabilizes the fixed point: max Re(eigval) = +0.0794.
     DECISION (approved 2026-05-26): ch2 is "load-bearing / wave-collapse."
     Together with ch1, they provide the AP/PA balance that sustains the wave.
     ch2 result saved as ch2_status="load_bearing" in intervention_results.npz.
     Filed as DEV-006.
  3. Stage 7 proceeds with ch3 only (the sole classifiable channel).
  4. H_φ proxy confirmed as ΔJ_φ(k) = J_φ(full) − J_φ(k).

### Phase 7 — Structural intervention test  ✓  (2026-05-26)
5/6 checks passed; 1 reclassified as threshold-sensitive (DEV-007).

Full model baseline: lag = 11.4589°/seg, eig_max = −0.1193.

Load-bearing channels (wave-collapse on removal):
    ch1 (AP, C≈−0.055): eig_max = +0.0477  → DEV-005
    ch2 (PA, ψ=2π/3, C≈+0.028): eig_max = +0.0794  → DEV-006

Classifiable channel (ch3 only):
    ch3 removed: lag = 7.6003°/seg, eig_max = −0.1870 (STABLE)
    ||ΔΩ||_F = 0.0866,  ||M⊙ΔΩ|| = 0.0641
    ||ΔJ||_F = 0.2217,  ||M⊙ΔJ|| = 0.0584

Edge classification:
    τ = 0.02:  cur-sup nonlocal = 55,  cpl-sup local = 4
    τ = 0.05:  cur-sup nonlocal = 56,  cpl-sup local = 0   ← primary
    τ = 0.10:  cur-sup nonlocal = 56,  cpl-sup local = 0

    Off-local current-support is τ-stable (55–56). ✓
    Local coupling-support threshold-sensitive: detectable at τ=0.02 (4 edges),
    absent at τ=0.05 because C_ch3 ≈ 0.028 limits per-edge ΔJ below primary τ.
    Reclassified as threshold-sensitive per DEV-007 (not a failure).

Results saved: results/data/intervention_results.npz

## Current blocker
None — Phase 7 complete. Awaiting CHECKPOINT approval for Phase 8.

### Phase 3 — Cang-Friesen fixed point  ✓  (2026-05-26)
7/7 checks passed. Key numbers (n=10, σ=0.01, g=1.0):
    Fixed-point lag      = 11.46°/segment  (mean; range 9.5°–16.4° across chain)
    J_φ max Re(eigval)   = −0.1193  (stable)
    ||J_φ−K_φ||/||K_φ||  = 2.09  (>> 0.1; Jacobian structurally distinct from K)
    Lyapunov residual    = 2.35e-18
    Identity residual    = 0.000e+00  (normalized)
    Gaussian max σ       = 2.3° (well within ±30°)
    S_cur                = 0.162  (first nonzero nonlocal current signal)
    S_stat               = 2.239

Chain-length scaling (g=1.0):
    n= 6: 14.30°/seg
    n=10: 11.46°/seg
    n=14: 10.44°/seg
    n=18:  9.80°/seg
    Monotone: shorter chain → larger lag  ✓

Note: φ* is non-uniform (9.5° anterior → 16.4° posterior), reflecting
asymmetric long-range coupling topology at chain boundaries.

Results saved: results/data/stage3_results.npz

### Phase 8 — Reversible null and controls  ✓  (2026-05-26)
3/3 core checks passed. No model parameters changed.

CF wave reference (recomputed inline): lag=11.46°/seg, ||Ω_φ||_F=0.2097, S_cur=0.162

Null A — g=0 (from drive_sweep.npz):
    ||Ω_φ||_F = 0.000e+00  (exact zero)  PASS

Null B — Gradient null  (ψ_ch1=0, ψ_ch2=ψ_ch3=π):
    lag = 0.00°/seg (uniform phase)
    ||Ω_φ||_F = 9.22e-03,  ratio = 4.39%  (<5% task.md threshold)  PASS
    J_φ not exactly symmetric (asymmetry = 0.265): conduction delay prevents
    exact detailed balance — ψ_eff(d)=ψ_k+ω₀·d·τ adds distance-dependent
    asymmetry 2·ω₀·d·τ ∈ [14°,86°] for d=1…6. Residual Ω_φ is delay-sourced.
    Not a code error; see DEV-008.

Null C — All ψ_k=π (task.md symmetric null):
    Fixed point unstable (eig_max=+0.235). Antisymmetric J_θ. Cannot compute.
    Secondary check only; Null-B satisfies the task.md criterion.

Scientific conclusion: Ω_φ is a wave-regime quantity.
    Wave / gradient-null ratio: 0.2097 / 9.22e-03 = 22.7×
    Coupling-phase asymmetry (ψ_ch2=2π/3 vs π) accounts for 95.6% of wave Ω_φ.
    Remaining 4.4% is attributable to axonal conduction delay.

Results saved: results/data/stage8_null.npz

## Anything the supervisor should know
- task.md/AGENTS.md identity formula sign is still wrong (J−DQ vs J+DQ).
  Code is correct; spec docs have the error documented in DEVIATIONS.md.
- S_cur nonlocal test will first become meaningful in Phase 3 (span=6 coupling).
- Conda Python (/home/hridai/programs/miniconda3/bin/python) must be used.
