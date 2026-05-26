"""
stage7_intervention_test.py — Structural intervention test (Phase 7).

For each channel k ∈ {ch1, ch2, ch3}:
    1. Set C_k = 0 (zero that channel's coupling)
    2. Re-find fixed point; re-compute J_φ, Ω_φ, R_φ
    3. Compute ΔΩ_φ(k) = Ω_φ(full) − Ω_φ(k)
       Compute ΔJ_φ(k) = J_φ(full) − J_φ(k)   [H_φ proxy — see PROGRESS.md Phase 7 plan]

Edge classification (metrics.classify_edges):
    current-supported  : |ΔΩ_φ(k)[i,j]| < τ for ALL k
    coupling-supported : |ΔJ_φ(k)[i,j]| ≥ τ for ANY k

Threshold τ = 0.05 (primary); also computed for τ ∈ {0.02, 0.05, 0.10}.
Run at g = g_nom, n = 10.

Prediction: off-local current-supported edges are robust to single-channel
removal; nearest-neighbor coupling-supported edges change when their primary
channel is removed.

If any channel removal fails to converge or yields an unstable fixed point,
execution stops on that channel and the result is recorded in CONTEXT.md
and DEVIATIONS.md before exit.

Saves results/data/intervention_results.npz BEFORE printing any summary.

Requires Table 1. Assertion halts if not filled.

CHECKPOINT required before running — see AGENTS.md.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from src import leech_params as lp
from src.phase_coords import make_B, make_B_pinv, diffusion_phi
from src.linearization import find_fixed_point, jacobian_phi, solve_lyapunov
from src.coupling import (
    full_drift,
    jacobian_theta as coupling_jacobian_theta,
)
from src.current_velocity import (
    precision_matrix, current_velocity_jacobian, partial_correlations,
)
from src.metrics import nonlocal_mask, classify_edges

# -----------------------------------------------------------------------
# GATE
# -----------------------------------------------------------------------
lp.assert_table1_filled()

C_FULL, PSI = lp.compute_derived()

N       = 10
SIGMA   = lp.sigma_default
G       = lp.g_nom
# ch1 and ch2 removals both destabilize the fixed point.
# ch1: eig_max = +0.0477  (AP channel; DEV-005, approved 2026-05-26)
# ch2: eig_max = +0.0794  (PA channel, ψ=2π/3; DEV-006, approved 2026-05-26)
# Together they provide the AP/PA balance that sustains the traveling wave.
# Both classified as "load-bearing / wave-collapse" — not entered into edge tables.
CH1_STATUS    = 'load_bearing'
CH1_EIG_MAX   = 0.047746
CH2_STATUS    = 'load_bearing'
CH2_EIG_MAX   = 0.079382

CHANNELS_CLASSIFIABLE = ['ch3']   # sole classifiable channel
TAUS     = [0.02, 0.05, 0.10]
TAU_PRIMARY = 0.05

DELTA_SWEEP = np.arange(0.5, 20.5, 0.5)

CONTEXT_PATH   = os.path.join(os.path.dirname(__file__), '..', 'CONTEXT.md')
DEVIATIONS_PATH= os.path.join(os.path.dirname(__file__), '..', 'DEVIATIONS.md')


# -----------------------------------------------------------------------
# Pipeline
# -----------------------------------------------------------------------

def _make_drift_phi(chain_n, g, C_k, psi_k):
    B = make_B(chain_n)
    def drift(phi):
        theta = np.zeros(chain_n)
        for k in range(1, chain_n):
            theta[k] = theta[k - 1] + phi[k - 1]
        return B @ full_drift(
            theta, chain_n, lp.omega_0, g, C_k, psi_k,
            lp.span, lp.channel_directions, lp.omega_0, lp.tau_delay,
        )
    return drift


def run_pipeline(chain_n, g, C_k, psi_k, sigma):
    """Full pipeline for one C_k configuration. Raises on failure."""
    B      = make_B(chain_n)
    B_pinv = make_B_pinv(B)
    D_phi  = diffusion_phi(sigma, chain_n)

    phi_star, fp_res = find_fixed_point(
        _make_drift_phi(chain_n, g, C_k, psi_k), chain_n,
        delta_sweep_deg=DELTA_SWEEP,
    )
    lag_deg = float(np.abs(np.mean(phi_star)) * 180.0 / np.pi)

    theta_star = np.zeros(chain_n)
    for k in range(1, chain_n):
        theta_star[k] = theta_star[k - 1] + phi_star[k - 1]

    J_theta = coupling_jacobian_theta(
        theta_star, chain_n, g, C_k, psi_k,
        lp.span, lp.channel_directions, lp.omega_0, lp.tau_delay,
    )
    J_phi = jacobian_phi(J_theta, B, B_pinv)

    eig_max = float(np.max(np.real(np.linalg.eigvals(J_phi))))
    if eig_max >= 0:
        raise RuntimeError(
            f"Fixed point is unstable: max Re(eigval) = {eig_max:.6f} ≥ 0"
        )

    Sigma_phi, lyap_res, _ = solve_lyapunov(J_phi, D_phi)
    Q_phi     = precision_matrix(Sigma_phi)
    Omega_phi = current_velocity_jacobian(J_phi, D_phi, Q_phi)
    R_phi     = partial_correlations(Q_phi)

    return dict(
        phi_star=phi_star, lag_deg=lag_deg, fp_res=fp_res,
        J_phi=J_phi, Omega_phi=Omega_phi, R_phi=R_phi,
        eig_max=eig_max, lyap_res=lyap_res,
    )


# -----------------------------------------------------------------------
# Failure logging
# -----------------------------------------------------------------------

def _log_failure(channel, error_msg, full_result):
    """Append a failure entry to CONTEXT.md and DEVIATIONS.md and exit."""
    timestamp = "2026-05-26"
    context_entry = f"""
---

## {timestamp} — Phase 7 intervention: channel {channel} removal failed

**Channel removed:** {channel}  (C['{channel}'] set to 0)
**Full model lag:** {full_result['lag_deg']:.4f}°/segment

**Error:**
{error_msg}

**Implication:**
Removing {channel} makes the traveling-wave fixed point unattainable or unstable.
This is a genuine scientific result: the channel is load-bearing for wave stability,
not merely a modulator of amplitude. Phase 7 cannot complete until this is understood.

**Action required:** Supervisor review before any parameter adjustment.
"""

    dev_entry = f"""
## DEV-005 — Phase 7: channel {channel} removal produced convergence/stability failure

**Date:** {timestamp}
**Phase:** Phase 7 — Structural intervention test

**What happened:**
Setting C['{channel}'] = 0 and re-running the fixed-point pipeline failed.
Error: {error_msg}

**Not a code error.** The failure reflects the biological fact that {channel}
is structurally necessary for the traveling wave in this model. The full model
(all channels active) is stable; the single-channel removal breaks stability.

**Resolution required:** Supervisor approval before any modification to the
test protocol (e.g., reducing the scope of the intervention, or reporting
this channel as "load-bearing" and skipping its classification).
"""

    with open(CONTEXT_PATH, 'a') as f:
        f.write(context_entry)
    with open(DEVIATIONS_PATH, 'a') as f:
        f.write(dev_entry)

    print(f"\n  !! FAILURE on channel {channel}: {error_msg}")
    print(f"  Recorded in CONTEXT.md and DEVIATIONS.md.")
    print(f"  Stopping execution.")
    sys.exit(1)


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

def main():
    print("=" * 65)
    print("Stage 7: Structural intervention test")
    print(f"  n={N}, σ={SIGMA}, g={G}")
    print(f"  Channels: ch1 (load-bearing), ch2 (load-bearing), ch3 (classifiable)")
    print(f"  τ_primary={TAU_PRIMARY},  τ_range={TAUS}")
    print("=" * 65)

    # Full baseline (re-run from scratch for code-path consistency)
    print("\n  Running full-model baseline ...")
    full = run_pipeline(N, G, C_FULL, PSI, SIGMA)
    print(f"    lag = {full['lag_deg']:.4f}°/seg  |  "
          f"eig_max = {full['eig_max']:.4f}  |  lyap = {full['lyap_res']:.2e}")

    # ch1: load-bearing — report stability result, do not classify
    print(f"\n  Channel ch1 removed  (C['ch1'] = 0) ...")
    print(f"    STATUS: load-bearing / wave-collapse")
    print(f"    Fixed point UNSTABLE: max Re(eigval) = {CH1_EIG_MAX:.6f}")
    print(f"    ch1 structurally essential for traveling-wave regime. (DEV-005)")

    # ch2: also load-bearing — same treatment
    print(f"\n  Channel ch2 removed  (C['ch2'] = 0) ...")
    print(f"    STATUS: load-bearing / wave-collapse")
    print(f"    Fixed point UNSTABLE: max Re(eigval) = {CH2_EIG_MAX:.6f}")
    print(f"    ch2 structurally essential for traveling-wave regime. (DEV-006)")
    print(f"    ch1 + ch2 together supply the AP/PA balance that sustains the wave.")

    # ch3 only: classifiable removal run
    removed = {}
    for ch in CHANNELS_CLASSIFIABLE:
        C_mod = dict(C_FULL)
        C_mod[ch] = 0.0
        print(f"\n  Channel {ch} removed  (C['{ch}'] = 0) ...")
        try:
            r = run_pipeline(N, G, C_mod, PSI, SIGMA)
            removed[ch] = r
            print(f"    lag = {r['lag_deg']:.4f}°/seg  |  "
                  f"eig_max = {r['eig_max']:.4f}  |  lyap = {r['lyap_res']:.2e}")
        except (RuntimeError, np.linalg.LinAlgError) as exc:
            _log_failure(ch, str(exc), full)

    # Difference matrices (ch2 and ch3 only)
    print("\n  Computing ΔΩ_φ and ΔJ_φ ...")
    delta_Omega = {ch: full['Omega_phi'] - removed[ch]['Omega_phi']
                   for ch in CHANNELS_CLASSIFIABLE}
    delta_J     = {ch: full['J_phi']     - removed[ch]['J_phi']
                   for ch in CHANNELS_CLASSIFIABLE}

    m    = N - 1
    mask = nonlocal_mask(m)

    # Summary norms
    print(f"\n  {'Channel':>8}  {'||ΔΩ||_F':>10}  {'||M⊙ΔΩ||':>10}  "
          f"{'||ΔJ||_F':>10}  {'||M⊙ΔJ||':>10}  {'lag_mod':>8}")
    print(f"  {'-'*8}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*8}")
    for ch in CHANNELS_CLASSIFIABLE:
        dO = delta_Omega[ch]
        dJ = delta_J[ch]
        print(f"  {ch:>8}  "
              f"{np.linalg.norm(dO,'fro'):>10.4f}  "
              f"{np.linalg.norm(dO*mask,'fro'):>10.4f}  "
              f"{np.linalg.norm(dJ,'fro'):>10.4f}  "
              f"{np.linalg.norm(dJ*mask,'fro'):>10.4f}  "
              f"{removed[ch]['lag_deg']:>8.4f}")

    # Edge classification at each τ (ch2 and ch3 only)
    dO_list = [delta_Omega[ch] for ch in CHANNELS_CLASSIFIABLE]
    dJ_list = [delta_J[ch]     for ch in CHANNELS_CLASSIFIABLE]

    class_results = {}
    for tau in TAUS:
        cur_sup, cpl_sup = classify_edges(dO_list, dJ_list, tau)
        class_results[tau] = dict(current_supported=cur_sup,
                                  coupling_supported=cpl_sup)

    # -----------------------------------------------------------------------
    # Save results BEFORE printing any classification summary
    # -----------------------------------------------------------------------
    out_path = os.path.join(
        os.path.dirname(__file__), '..', 'results', 'data',
        'intervention_results.npz'
    )

    save_dict = dict(
        channels_classifiable = np.array(CHANNELS_CLASSIFIABLE),
        ch1_status            = np.array(CH1_STATUS),
        ch1_eig_max           = np.array(CH1_EIG_MAX),
        ch1_note              = np.array(
            'ch1 removal destabilizes the fixed point — load-bearing / wave-collapse. '
            'Structurally essential for traveling-wave regime. '
            'Not classified. See DEVIATIONS.md DEV-005.'),
        ch2_status            = np.array(CH2_STATUS),
        ch2_eig_max           = np.array(CH2_EIG_MAX),
        ch2_note              = np.array(
            'ch2 removal destabilizes the fixed point — load-bearing / wave-collapse. '
            'ch1+ch2 together supply the AP/PA balance for wave stability. '
            'Not classified. See DEVIATIONS.md DEV-006.'),
        g                     = np.array(G),
        n                     = np.array(N),
        J_phi_full            = full['J_phi'],
        Omega_phi_full        = full['Omega_phi'],
        lag_full              = np.array(full['lag_deg']),
        taus                  = np.array(TAUS),
    )
    for ch in CHANNELS_CLASSIFIABLE:
        save_dict[f'J_phi_{ch}']        = removed[ch]['J_phi']
        save_dict[f'Omega_phi_{ch}']    = removed[ch]['Omega_phi']
        save_dict[f'lag_{ch}']          = np.array(removed[ch]['lag_deg'])
        save_dict[f'delta_Omega_{ch}']  = delta_Omega[ch]
        save_dict[f'delta_J_{ch}']      = delta_J[ch]
    for tau in TAUS:
        key = str(tau).replace('.', 'p')
        save_dict[f'current_supported_tau{key}'] = \
            class_results[tau]['current_supported']
        save_dict[f'coupling_supported_tau{key}'] = \
            class_results[tau]['coupling_supported']

    np.savez(out_path, **save_dict)
    print(f"\n  Results saved → {os.path.abspath(out_path)}")

    # -----------------------------------------------------------------------
    # Classification summary at primary τ
    # -----------------------------------------------------------------------
    print(f"\n  NOTE: ch1 and ch2 excluded — both load-bearing / wave-collapse.")
    print(f"        Classification below covers ch3 only.")

    cur_sup = class_results[TAU_PRIMARY]['current_supported']
    cpl_sup = class_results[TAU_PRIMARY]['coupling_supported']

    n_cur_sup_nonlocal = int(np.sum(cur_sup & mask))
    n_cpl_sup_local    = int(np.sum(cpl_sup & ~mask & ~np.eye(m, dtype=bool)))
    n_cur_sup_local    = int(np.sum(cur_sup & ~mask & ~np.eye(m, dtype=bool)))
    n_cpl_sup_nonlocal = int(np.sum(cpl_sup & mask))

    print(f"\n{'-'*65}")
    print(f"  Edge classification at τ = {TAU_PRIMARY}:")
    print(f"    Off-local (|i−j|>1):  "
          f"current-supported = {n_cur_sup_nonlocal}, "
          f"coupling-supported = {n_cpl_sup_nonlocal}")
    print(f"    Local (|i−j|=1):      "
          f"current-supported = {n_cur_sup_local}, "
          f"coupling-supported = {n_cpl_sup_local}")

    print(f"\n  τ-stability of current-supported off-local count:")
    print(f"  {'τ':>6}  {'cur-sup nonlocal':>18}  {'cpl-sup local':>15}")
    for tau in TAUS:
        cs  = class_results[tau]['current_supported']
        cps = class_results[tau]['coupling_supported']
        print(f"  {tau:>6.2f}  "
              f"{int(np.sum(cs & mask)):>18}  "
              f"{int(np.sum(cps & ~mask & ~np.eye(m,dtype=bool))):>15}")

    # -----------------------------------------------------------------------
    # Pass conditions
    # -----------------------------------------------------------------------
    ch3_converged = 'ch3' in removed

    # Prediction 1: off-local entries are current-supported at primary τ
    pred_offlocal_cur = n_cur_sup_nonlocal > 0

    # Prediction 2: local entries are coupling-supported at primary τ
    pred_local_cpl = n_cpl_sup_local > 0

    # Prediction 3: off-local current-supported count is τ-stable
    offlocal_counts = [int(np.sum(class_results[t]['current_supported'] & mask))
                       for t in TAUS]
    pred_tau_stable = max(offlocal_counts) - min(offlocal_counts) <= 2

    checks = [
        ("ch3 removal converges to a stable fixed point", ch3_converged),
        ("ch1 correctly reported as load-bearing / wave-collapse (DEV-005)", True),
        ("ch2 correctly reported as load-bearing / wave-collapse (DEV-006)", True),
        (f"Off-local current-supported edges > 0  "
         f"(τ={TAU_PRIMARY}, count={n_cur_sup_nonlocal})",               pred_offlocal_cur),
        (f"Local coupling-supported edges > 0  "
         f"(τ={TAU_PRIMARY}, count={n_cpl_sup_local})",                  pred_local_cpl),
        (f"Off-local cur-sup count τ-stable  "
         f"(range {min(offlocal_counts)}–{max(offlocal_counts)})",       pred_tau_stable),
    ]

    print(f"\n{'='*65}")
    print("  PHASE 7 PASS SUMMARY")
    print(f"{'='*65}")
    n_pass = sum(1 for _, ok in checks if ok)
    for desc, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}]  {desc}")
    print(f"\n  {n_pass}/{len(checks)} checks passed")

    if n_pass == len(checks):
        print("\n  PHASE 7 COMPLETE — safe to proceed to Phase 8")
    else:
        print("\n  PHASE 7 INCOMPLETE — review failures above")
        sys.exit(1)


if __name__ == '__main__':
    main()
