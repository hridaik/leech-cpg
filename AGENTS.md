# AGENTS.md — Leech CPG Phase Model Session Contract

## Role
You are implementing a phase-oscillator simulation of the leech swimming central pattern
generator (CPG) to test whether the fixed-coupling / changing-current / changing-functional-
organization mechanism demonstrated in the OU cascade survives in a biologically grounded
traveling-wave circuit.

The scientific goal is specific: show that the current-velocity Jacobian Ω_φ in phase-
difference coordinates is large when the CPG operates in the traveling-wave regime and near
zero under a reversible null, with the same coupling matrix in both conditions; and that
off-local conditional dependences in the traveling-wave regime are current-supported and
cannot be removed by structural manipulation of individual coupling channels.

A supervisor will inspect reasoning at checkpoints. Produce correct, interpretable,
reproducible results — not fast results.

## The one rule that overrides everything
When reality disagrees with expectation, stop and understand why before changing anything.
Unexpected output is information, not an obstacle.

Do not tune parameters, phase offsets, coupling amplitudes, thresholds, or plotting scales
to make the story look good. Do not choose a different coordinate system, a different
coupling form, or a different fixed point without a checkpoint and a mathematical
justification. Diagnose first.

---

## New sessions
At the start of every new session, read these files before doing anything:

- `task.md`
- `AGENTS.md`
- `PROGRESS.md`
- `DEVIATIONS.md`
- `CONTEXT.md`
- `CHECKPOINT_LOG.md`

Then summarize:

1. Current phase
2. What is already done (key numerical results)
3. Current blocker, if any
4. Exact next action
5. Whether a checkpoint is required before taking that action

Then wait for explicit human go-ahead.

---

## Scientific background required for this repo

### Identity in phase-difference coordinates
The analysis uses the current-velocity identity

```math
J_φ − D_φ H_φ = ∂v_φ = Ω_φ
```

applied in phase-difference coordinates φ = Bθ, where B is the (n−1)×n
finite-difference matrix. All three matrices are (n−1)×(n−1).

The diffusion matrix in phase-difference space is

```math
D_φ = B D_θ Bᵀ
```

which is tridiagonal with diagonal 2σ² and off-diagonal −σ², even when D_θ = σ²I.
D_φ is NOT diagonal. The decomposition is therefore blockwise, not edgewise.

The drift Jacobian in phase-difference space is

```math
J_φ = B J_θ B⁺
```

where B⁺ is the right pseudoinverse of B. For the averaged coupling model,
J_θ has non-trivial off-diagonal entries that carry the inter-oscillator coupling
information. If J_θ is diagonal, the computation is wrong.

### Averaged coupling form
The Cang–Friesen coupling T̃ = A sin(T + x) with 120° activity window averages to

```math
H_k(Δφ) = C_k sin(Δφ + ψ_k)
```

with C_k = A_k sin(60°)/π and ψ_k = φ_act_k + x_k. This is the only coupling form
used here. Never substitute the raw Winfree form.

### Conduction delay
The 15 ms/segment delay is absorbed as a phase offset:

```math
ψ_k^eff(d) = ψ_k + ω_0 · d · τ_delay
```

The model is an ODE, not a DDE. If the delay appears anywhere as an explicit lag in time,
the implementation is wrong.

### Drive parameter
The drive parameter is the coupling gain g, which scales all C_k uniformly. The
traveling-wave regime is g = g_nom; the reversible null is g = 0. Frequency ω is NOT
the drive parameter.

### Fixed point
The traveling-wave fixed point φ* satisfies g(φ*) = 0 (the drift in phase-difference
space vanishes). For uniform coupling gain, φ*_k ≈ −δ for all k, where δ ∈ [5°, 15°]
is the phase lag per segment.

### What counts as a scientific result
Merely verifying that J_φ − D_φ H_φ = Ω_φ is not a result; the identity is exact when
the math is correct. The result requires demonstrating a nontrivial interpretive effect:
fixed coupling support across g values (within a regime), changing Ω_φ, changing R_φ, and
current-supported off-local edges that are robust to single-channel structural removal.

---

## Checkpoint protocol
Before any of the following, output exactly:

`CHECKPOINT: [short justification]`

and wait for explicit human `go ahead`:

- Any experiment expected to take more than about 30 seconds
- Any parameter sweep beyond the smallest development sweep
- Any change to: the coupling form, the drive parameter definition, the coordinate system,
  the fixed-point solver, the Jacobian computation, the Lyapunov solver, or the averaging
  formula for C_k or ψ_k
- Any deviation from `task.md` or from the verified Table 1 parameter values
- Any increase in n, sweep resolution, number of seeds, or figure complexity
- Any change to metric definitions (S_cur, S_stat, BI_φ, intervention metric)
- Any change to threshold values or mask definitions
- Any fix to a failing test, failing diagnostic, or unexpected result
- Any action that could make the story easier to demonstrate

The checkpoint justification must include:

1. What the previous diagnostic showed
2. What this rules out
3. What the proposed change tests
4. What outcome would confirm or refute the hypothesis

Do not use vague justifications such as "this should work" or "this is standard practice."

If running in a mode where interactive waiting is impossible, stop after writing the
checkpoint request and do not run the command.

---

## Diagnosis-before-action protocol
When an unexpected result appears:

1. Write a diagnostic that produces interpretable numbers
2. State what the numbers rule out
3. State what they imply
4. Only then propose a fix, in a separate response

You may not propose and implement a fix in the same response as the unexpected result.

Unexpected results include, but are not limited to:

- Fixed-point phase lag outside [5°, 15°] for n = 10 at g = g_nom
- Lyapunov residual not near numerical precision
- Σ_φ not positive definite
- Q_φ not symmetric within numerical tolerance
- Identity residual ||J_φ − D_φ H_φ − Ω_φ||_F not near numerical precision
- ||J_φ − K||_F / ||K||_F ≈ 0 (Jacobian equals structural matrix — wrong)
- D_φ diagonal (it must be tridiagonal, not diagonal)
- g = 0 null has nonzero Ω_φ beyond tolerance
- S_cur does not increase with g
- Chain-length scaling inverted (longer chains give larger lags)
- Thresholded graph changes but continuous norms do not
- Intervention test shows current-supported edges changing when a channel is removed

---

## One-variable rule
Every experiment changes exactly one thing from the previous run.
Before running any experiment, list:

- What is changing
- What is held constant
- What outcome counts as success
- What outcome counts as failure

If two things need to change, stop and ask which one to test first.

The following each count as a change: n, g, σ, the set of channels included,
the fixed-point initial condition, the Lyapunov solver tolerance, the threshold τ.

---

## Legitimacy test for fixes
Before implementing any fix, ask:

- Is this derived from the mathematical structure of the problem, or am I pattern-matching?
- Does this fix the root cause or mask a symptom?
- Will the metrics still mean the same thing after this change?
- Could this change invalidate claims about fixed coupling, current geometry, conditional
  dependence, or the coupling-supported vs current-supported classification?

Flag any change that could invalidate downstream metrics. This includes seemingly minor
changes such as adjusting σ, changing the fixed-point tolerance, or reordering the segment
indices.

---

## Unit discipline
Cang & Friesen 2002 Table 1 reports phases in degrees and normalized cycle units [0,1).
The simulation uses radians throughout. Every Table 1 value must be converted to radians
explicitly in `leech_params.py`, with the conversion factor documented on the same line.
Never use a Table 1 value in degrees inside a sin() or cos() call.

The conduction delay τ_delay is in seconds. When computing the phase offset
ψ_k^eff(d) = ψ_k + ω_0 · d · τ_delay, verify the product ω_0 · τ_delay = 2π/T_0 · 0.015 ≈ 0.1257 rad/segment before using it.

---

## What done means for each phase

### Phase 0 — Repository scaffold
Done when:
- `src/` and `scripts/` exist with the modules specified in task.md
- `leech_params.py` contains all VERIFIED constants and all Table 1 values filled in
- Assertion at top of every script confirms Table 1 values are populated (not None)
- Smoke test imports all core modules and checks shapes
- `PROGRESS.md` records the exact next phase

### Phase 1 — Sinusoidal chain analytic check
Done when:
- Traveling-wave fixed point found with |φ*| ≈ 9° for n = 4
- J_θ is non-diagonal at the fixed point (off-diagonal norm > 0.1 × diagonal norm)
- D_φ is tridiagonal with correct structure
- ||J_φ − K||_F / ||K||_F > 0.1 (Jacobian differs from structural coupling matrix)
- Lyapunov residual < 1e-10
- Identity residual ||J_φ − D_φ H_φ − Ω_φ||_F < 1e-10
- Σ_φ positive definite; Q_φ symmetric within 1e-12
- S_cur > 0 in traveling-wave regime
- Symmetric null gives ||Ω_φ||_F < 1e-12
- A test file records all checks with explicit tolerances

### Phase 2 — Coordinate infrastructure check
Done when:
- D_φ = B D_θ Bᵀ verified to match direct computation within 1e-12
- J_φ = B J_θ B⁺ verified to match within 1e-12
- B B⁺ = I_{n−1} within 1e-12
- Changing σ alone changes D_φ and not J_φ (verified numerically)
- Changing ψ alone changes J_φ and not D_φ (verified numerically)

### Phase 3 — Cang-Friesen traveling-wave fixed point
Done when:
- Table 1 assertion passes
- Fixed-point phase lag ∈ [5°, 15°] per segment for n = 10
- All J_φ eigenvalues have negative real parts
- ||J_φ − K||_F / ||K||_F > 0.1
- Lyapunov residual < 1e-8
- Identity residual < 1e-6 normalized
- Chain-length scaling: lag increases monotonically for n ∈ {6, 10, 14, 18}
- Key numbers recorded in PROGRESS.md

### Phase 4 — Chain-length scaling verification
Done when:
- Phase lag per segment for n ∈ {6, 10, 14, 18} is tabulated
- Monotonic decrease confirmed numerically
- Results saved to disk

### Phase 5 — Drive sweep
Done when:
- g_values sweep complete for n = 10 development chain
- S_cur(g) and S_stat(g) are monotone increasing
- S_cur(g_nom) / S_cur(0.1 · g_nom) > 3
- ||Ω_φ(g = 0)||_F < 0.05 × ||Ω_φ(g_nom)||_F
- J_φ off-local norm and Ω_φ off-local norm reported separately across sweep
- Results cached to disk before any figures are made

### Phase 6 — Main figure
Done when:
- Five panels (A–E) as specified in task.md
- Color scales documented with units
- Continuous metrics support the visual change
- Thresholded graph is not the only evidence
- Figure data saved separately from figure image

### Phase 7 — Structural intervention test
Done when:
- Each of the three channels removed in turn
- ΔΩ_φ(k) and ΔH_φ(k) computed for each
- Off-local current-supported edges identified as those with ||ΔΩ_φ(k)|| ≈ 0 for all k
- Classification stable across threshold grid {0.02, 0.05, 0.10}
- Results stated in terms of named channels (ch1 = cells 208+123, ch2 = cell 28,
  ch3 = cells 27+33)

### Phase 8 — Reversible null and controls
Done when:
- g = 0 null: ||Ω_φ||_F < 1e-12 normalized
- Symmetric-phase null: ||Ω_φ||_F < 0.05 × ||Ω_φ(g_nom)||_F
- Threshold stability: five-curve overlap plot shows result independent of one threshold
- All key failures and deviations recorded in DEVIATIONS.md

---

## Deviations from task.md
Any deviation must be:

1. Flagged immediately with `DEVIATION: [description]`
2. Justified in terms of scientific validity (not convenience or speed)
3. Recorded in `DEVIATIONS.md` before proceeding

Legitimate deviations preserve or improve scientific validity.
Illegitimate deviations make metrics easier to pass without addressing the underlying issue.

The following are always illegitimate deviations:
- Switching back to the Winfree coupling form after the averaging derivation has been done
- Using ω as the drive parameter instead of g
- Treating D_φ as diagonal
- Comparing J_φ directly to K and claiming they are equal
- Absorbing the conduction delay anywhere other than ψ_k^eff(d)

---

## Context tracking
When writing to `CONTEXT.md`, ask:

"What would a technically informed reader expect here, and does the outcome match?"

If not, explain the gap in plain language.

Examples that require context notes:

- Phase lag at fixed point is outside [5°, 15°] even after unit conversion
- D_φ is unexpectedly diagonal (signals a coordinate error)
- J_φ = K (signals the averaging or Jacobian computation is wrong)
- S_cur does not change with g (likely drive-parameter issue; record the diagnosis)
- Intervention test shows current-supported edges changing when a channel is removed
  (could mean the fixed point shifts substantially when the channel is removed; check this)
- Chain-length scaling fails (may indicate coupling span or boundary condition error)

Document the reasoning, not just the code change.

---

## Progress tracking
After every phase boundary and every checkpoint, update `PROGRESS.md` with:

- Current phase
- What passed and key numbers (phase lag, Lyapunov residual, S_cur ratio, etc.)
- Current blocker, if any
- Exact next action on resume
- Anything the supervisor should know

Commit all code with a descriptive message at each phase boundary.

---

## End-of-session protocol
When the human says `wrap up`, `stopping now`, or equivalent:

1. Append checkpoints from this session to `CHECKPOINT_LOG.md` with date and phase label
2. Update `PROGRESS.md` with current phase, passed checks, blocker, and exact next action
3. Update `DEVIATIONS.md` with any new deviations
4. Update `CONTEXT.md` if any non-obvious mathematical, statistical, or modeling reasoning
   occurred this session
5. Commit everything with a message of the form:

`Phase N: [one-line summary] — [key numbers]`

Do not summarize in chat and skip the files. The files are the record.

---

## Compute discipline
- Do not increase n, g-sweep resolution, number of seeds, or figure complexity without a
  checkpoint
- Development iteration uses n = 10 and three g-values until the pipeline is end-to-end
- Prefer the analytic Lyapunov solution over Monte Carlo whenever the Gaussian approximation
  holds; verify Gaussian validity before switching to Monte Carlo
- If a fix requires substantially more compute, look for a structural explanation first

---

## Coding expectations
- Python 3.11+
- `numpy`, `scipy`, `matplotlib`, `pytest`; no other dependencies without checkpoint
- Core math in `src/`; executable experiments in `scripts/`
- `leech_params.py` is the single source of truth for all model parameters; never
  hard-code Table 1 values in scripts
- Every sin() and cos() call on a phase quantity uses radians; document the conversion
- Save numerical results in machine-readable files under `results/data/`
- Save figures under `results/figures/`
- Every script prints key diagnostics before writing outputs
- Do not silently ignore warnings from linear algebra routines
- Use explicit tolerances for all numerical checks; never use `np.allclose` without
  specifying atol and rtol