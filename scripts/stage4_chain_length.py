"""
stage4_chain_length.py — Chain-length scaling verification (Phase 4 / part of Phase 3).

Tabulates phase lag per segment for n ∈ {6, 10, 14, 18} at g = g_nom.
Expected: lag decreases monotonically as n increases (biological validation).

Requires Table 1 of Cang & Friesen 2002. Assertion halts if not filled.

Pass conditions (all printed at end):
    Phase lag per segment for each n tabulated
    Monotonic decrease confirmed numerically
    Results saved to results/data/chain_length_scaling.npz
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from src import leech_params as lp
from src.phase_coords import make_B
from src.coupling import full_drift
from src.linearization import find_fixed_point

# -----------------------------------------------------------------------
# GATE: halt immediately if Table 1 values are not populated.
# -----------------------------------------------------------------------
lp.assert_table1_filled()

C, PSI = lp.compute_derived()

CHAIN_LENGTHS = [6, 10, 14, 18]
G = lp.g_nom


def _make_drift_phi(chain_n, g, C_k, psi_k):
    B = make_B(chain_n)

    def drift(phi):
        theta = np.zeros(chain_n)
        for k in range(1, chain_n):
            theta[k] = theta[k - 1] + phi[k - 1]
        f_theta = full_drift(
            theta, chain_n, lp.omega_0, g, C_k, psi_k,
            lp.span, lp.channel_directions, lp.omega_0, lp.tau_delay,
        )
        return B @ f_theta

    return drift


def main():
    print("=" * 65)
    print("Stage 4: Chain-length scaling verification")
    print(f"  g = {G},  n ∈ {CHAIN_LENGTHS}")
    print(f"  C   = {{{', '.join(f'{k}: {v:.5f}' for k, v in C.items())}}}")
    print(f"  ψ   = {{{', '.join(f'{k}: {v:.4f}' for k, v in PSI.items())}}}")
    print("=" * 65)

    lags      = {}
    phi_stars = {}
    fp_ress   = {}

    for n_cl in CHAIN_LENGTHS:
        drift_phi_fn = _make_drift_phi(n_cl, G, C, PSI)
        try:
            phi_star, fp_res = find_fixed_point(drift_phi_fn, n_cl)
            lag_deg = float(np.abs(np.mean(phi_star)) * 180.0 / np.pi)
            lags[n_cl]      = lag_deg
            phi_stars[n_cl] = phi_star
            fp_ress[n_cl]   = fp_res
            seg_lags = phi_star * 180.0 / np.pi
            print(f"\n  n={n_cl:2d}:  mean lag = {lag_deg:.4f}°/seg  "
                  f"(fp residual {fp_res:.2e})")
            print(f"    φ* (deg) = {seg_lags}")
        except RuntimeError as exc:
            lags[n_cl]      = float('nan')
            phi_stars[n_cl] = np.full(n_cl - 1, np.nan)
            fp_ress[n_cl]   = np.nan
            print(f"\n  n={n_cl:2d}:  FAILED — {exc}")

    # Monotonicity check (ascending CHAIN_LENGTHS → descending lag)
    lag_vals = [lags[n] for n in CHAIN_LENGTHS]
    scale_mono = all(
        lag_vals[i] > lag_vals[i + 1]
        for i in range(len(lag_vals) - 1)
        if not (np.isnan(lag_vals[i]) or np.isnan(lag_vals[i + 1]))
    )

    print(f"\n{'-'*65}")
    print("Summary table:")
    print(f"  {'n':>4}   {'lag (°/seg)':>12}   {'fp residual':>12}")
    print(f"  {'-'*4}   {'-'*12}   {'-'*12}")
    for n_cl in CHAIN_LENGTHS:
        lag = lags[n_cl]
        res = fp_ress[n_cl]
        if np.isnan(lag):
            print(f"  {n_cl:>4}   {'FAILED':>12}   {'—':>12}")
        else:
            print(f"  {n_cl:>4}   {lag:>12.4f}   {res:>12.2e}")

    checks = [
        ("All fixed points found", all(not np.isnan(lags[n]) for n in CHAIN_LENGTHS)),
        ("Monotonic decrease: lag↓ as n↑", scale_mono),
    ]

    print(f"\n{'='*65}")
    print("  PHASE 4 PASS SUMMARY")
    print(f"{'='*65}")
    n_pass = sum(1 for _, ok in checks if ok)
    for desc, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}]  {desc}")
    print(f"\n  {n_pass}/{len(checks)} checks passed")

    # Save results
    out_path = os.path.join(
        os.path.dirname(__file__), '..', 'results', 'data', 'chain_length_scaling.npz'
    )
    max_n = max(CHAIN_LENGTHS)
    phi_arr = np.full((len(CHAIN_LENGTHS), max_n - 1), np.nan)
    for idx, n_cl in enumerate(CHAIN_LENGTHS):
        phi_arr[idx, :n_cl - 1] = phi_stars[n_cl]

    np.savez(
        out_path,
        chain_lengths=np.array(CHAIN_LENGTHS),
        lags=np.array(lag_vals),
        phi_stars=phi_arr,
        fp_residuals=np.array([fp_ress[n] for n in CHAIN_LENGTHS]),
        g=np.array(G),
    )
    print(f"\n  Results saved → {os.path.abspath(out_path)}")

    if n_pass < len(checks):
        print("\n  PHASE 4 INCOMPLETE — review failures above")
        sys.exit(1)
    else:
        print("\n  PHASE 4 COMPLETE — safe to proceed to Phase 5")


if __name__ == '__main__':
    main()
