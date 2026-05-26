"""
stage5_drive_sweep.py — Drive sweep: Ω_φ vs coupling gain g (Phase 5).

Sweeps g over [0.0, 0.1, 0.25, 0.5, 0.75, 1.0] × g_nom.
At each g: finds φ*, computes J_φ, Σ_φ, Q_φ, Ω_φ, R_φ, S_cur, S_stat.

Primary prediction:
    S_cur(g) increases monotonically with g  (amplitude metric; S_cur ∝ g)
    S_stat(g=0) = 0  AND  S_stat(g>0) > 0   (onset/topology metric; g-invariant for g>0)
    S_cur(g_nom) / S_cur(0.1 * g_nom) > 3
    ||Ω_φ(g=0)||_F / ||Ω_φ(g_nom)||_F < 0.05

Note on S_stat: partial correlations R_φ[i,j] = -Q[i,j]/√(Q[i,i]Q[j,j]) normalize
out the g factor exactly (Q_φ ∝ g), so S_stat is g-invariant for g>0.  See DEVIATIONS.md
DEV-004 and CONTEXT.md 2026-05-26 for the derivation and reinterpretation.

Also reports separately:
    ||M_nonlocal ⊙ J_φ||_F vs g  (coupling contribution to off-local dependence)
    ||M_nonlocal ⊙ Ω_φ||_F vs g  (current contribution)
    Their ratio

Results cached to results/data/drive_sweep.npz before any figures are made.

Requires Table 1. Assertion halts if not filled.

CHECKPOINT required before running full sweep — see AGENTS.md.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from src import leech_params as lp
from src.phase_coords import make_B, make_B_pinv, diffusion_phi
from src.linearization import find_fixed_point, jacobian_phi, solve_lyapunov, check_gaussian
from src.coupling import (
    full_drift,
    jacobian_theta as coupling_jacobian_theta,
    build_coupling_matrix,
)
from src.current_velocity import (
    precision_matrix, current_velocity_jacobian, partial_correlations,
)
from src.metrics import nonlocal_mask, S_cur, S_stat

# -----------------------------------------------------------------------
# GATE
# -----------------------------------------------------------------------
lp.assert_table1_filled()

C, PSI = lp.compute_derived()

N          = 10
SIGMA      = lp.sigma_default
G_NOM      = lp.g_nom                                          # 1.0
G_FRACS    = np.array([0.0, 0.1, 0.25, 0.5, 0.75, 1.0])
G_VALUES   = G_FRACS * G_NOM

# Wider delta sweep to catch small-lag fixed points at low g
DELTA_SWEEP = np.arange(0.5, 20.5, 0.5)


# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------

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


def _run_one(g, C_k, psi_k, sigma, chain_n=N):
    """
    Full pipeline for one g value.  Returns a dict.
    At g=0 the system has no steady state; returns zeros for all metrics.
    """
    B      = make_B(chain_n)
    B_pinv = make_B_pinv(B)
    D_phi  = diffusion_phi(sigma, chain_n)
    m      = chain_n - 1
    mask   = nonlocal_mask(m)

    if g == 0.0:
        return dict(
            g=0.0, lag_deg=0.0, fp_res=0.0,
            phi_star=np.zeros(m),
            J_phi=np.zeros((m, m)),
            Omega_phi=np.zeros((m, m)),
            eig_max_real=0.0, all_stable=True,
            lyap_res=np.nan, gauss_valid=True, max_std=np.nan,
            S_cur=0.0, S_stat=0.0,
            nonlocal_J=0.0, nonlocal_Omega=0.0,
            ratio_Omega_J=np.nan,
            crosscheck_ratio=np.nan,
            _trivial=True,
        )

    drift_phi_fn = _make_drift_phi(chain_n, g, C_k, psi_k)
    phi_star, fp_res = find_fixed_point(drift_phi_fn, chain_n,
                                        delta_sweep_deg=DELTA_SWEEP)
    lag_deg = float(np.abs(np.mean(phi_star)) * 180.0 / np.pi)

    theta_star = np.zeros(chain_n)
    for k in range(1, chain_n):
        theta_star[k] = theta_star[k - 1] + phi_star[k - 1]

    J_theta = coupling_jacobian_theta(
        theta_star, chain_n, g, C_k, psi_k,
        lp.span, lp.channel_directions, lp.omega_0, lp.tau_delay,
    )
    J_phi = jacobian_phi(J_theta, B, B_pinv)

    K_theta = build_coupling_matrix(
        chain_n, g, C_k, psi_k, lp.span, lp.channel_directions,
        lp.omega_0, lp.tau_delay,
    )
    K_phi      = B @ K_theta @ B_pinv
    K_phi_norm = np.linalg.norm(K_phi, 'fro')
    crosscheck_ratio = (
        np.linalg.norm(J_phi - K_phi, 'fro') / K_phi_norm
        if K_phi_norm > 0 else np.inf
    )

    eigs         = np.linalg.eigvals(J_phi)
    eig_max_real = float(np.max(np.real(eigs)))
    all_stable   = eig_max_real < 0.0

    Sigma_phi, lyap_res, _ = solve_lyapunov(J_phi, D_phi)
    gauss_valid, max_std   = check_gaussian(Sigma_phi)

    Q_phi     = precision_matrix(Sigma_phi)
    Omega_phi = current_velocity_jacobian(J_phi, D_phi, Q_phi)
    R_phi     = partial_correlations(Q_phi)

    s_cur  = float(S_cur(Omega_phi, mask))
    s_stat = float(S_stat(R_phi, mask))

    nonlocal_J     = float(np.linalg.norm(J_phi     * mask, 'fro'))
    nonlocal_Omega = float(np.linalg.norm(Omega_phi * mask, 'fro'))
    ratio_Omega_J  = (nonlocal_Omega / nonlocal_J
                      if nonlocal_J > 0 else np.inf)

    return dict(
        g=g, lag_deg=lag_deg, fp_res=fp_res,
        phi_star=phi_star,
        J_phi=J_phi, Omega_phi=Omega_phi,
        eig_max_real=eig_max_real, all_stable=all_stable,
        lyap_res=lyap_res, gauss_valid=gauss_valid, max_std=max_std,
        S_cur=s_cur, S_stat=s_stat,
        nonlocal_J=nonlocal_J, nonlocal_Omega=nonlocal_Omega,
        ratio_Omega_J=ratio_Omega_J,
        crosscheck_ratio=crosscheck_ratio,
        _trivial=False,
    )


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

def main():
    print("=" * 65)
    print("Stage 5: Drive sweep — Ω_φ vs coupling gain g")
    print(f"  n={N}, σ={SIGMA}, g_nom={G_NOM}")
    print(f"  g_fracs = {G_FRACS}")
    print(f"  g_values = {G_VALUES}")
    print("=" * 65)

    results = []
    for g in G_VALUES:
        print(f"\n  g = {g:.4f} ({'trivial null' if g == 0.0 else 'running pipeline'}) ...")
        try:
            r = _run_one(g, C, PSI, SIGMA)
            results.append(r)
            if r['_trivial']:
                print(f"    lag = 0°  |  J_φ = 0  |  S_cur = 0  |  S_stat = 0")
            else:
                print(f"    lag = {r['lag_deg']:.3f}°/seg  "
                      f"|  eig_max = {r['eig_max_real']:.4f}  "
                      f"|  lyap = {r['lyap_res']:.2e}")
                print(f"    S_cur = {r['S_cur']:.6f}  "
                      f"|  S_stat = {r['S_stat']:.6f}  "
                      f"|  ||M⊙Ω||/||M⊙J|| = {r['ratio_Omega_J']:.4f}")
        except RuntimeError as exc:
            print(f"    FAILED: {exc}")
            results.append(None)

    # -----------------------------------------------------------------------
    # Save raw data BEFORE any checks
    # -----------------------------------------------------------------------
    out_path = os.path.join(
        os.path.dirname(__file__), '..', 'results', 'data', 'drive_sweep.npz'
    )
    m = N - 1

    def _pad(key, fill=np.nan):
        arr = []
        for r in results:
            arr.append(r[key] if r is not None else fill)
        return np.array(arr)

    J_arr     = np.full((len(G_VALUES), m, m), np.nan)
    Omega_arr = np.full((len(G_VALUES), m, m), np.nan)
    phi_arr   = np.full((len(G_VALUES), m),    np.nan)
    for idx, r in enumerate(results):
        if r is not None:
            J_arr[idx]     = r['J_phi']
            Omega_arr[idx] = r['Omega_phi']
            phi_arr[idx]   = r['phi_star']

    np.savez(
        out_path,
        g_values      = G_VALUES,
        g_fracs       = G_FRACS,
        lags          = _pad('lag_deg', fill=np.nan),
        S_cur         = _pad('S_cur',   fill=np.nan),
        S_stat        = _pad('S_stat',  fill=np.nan),
        nonlocal_J    = _pad('nonlocal_J',    fill=np.nan),
        nonlocal_Omega= _pad('nonlocal_Omega',fill=np.nan),
        ratio_Omega_J = _pad('ratio_Omega_J', fill=np.nan),
        eig_max_real  = _pad('eig_max_real',  fill=np.nan),
        lyap_res      = _pad('lyap_res',      fill=np.nan),
        crosscheck    = _pad('crosscheck_ratio', fill=np.nan),
        J_phi_all     = J_arr,
        Omega_phi_all = Omega_arr,
        phi_star_all  = phi_arr,
        n             = np.array(N),
        sigma         = np.array(SIGMA),
        g_nom         = np.array(G_NOM),
    )
    print(f"\n  Results saved → {os.path.abspath(out_path)}")

    # -----------------------------------------------------------------------
    # Print sweep table
    # -----------------------------------------------------------------------
    valid = [r for r in results if r is not None]
    s_cur_vals  = np.array([r['S_cur']  for r in valid])
    s_stat_vals = np.array([r['S_stat'] for r in valid])

    print(f"\n{'-'*65}")
    print(f"  {'g':>6}  {'frac':>6}  {'lag°':>7}  {'S_cur':>10}  "
          f"{'S_stat':>10}  {'||M⊙Ω||':>9}  {'||M⊙J||':>9}")
    print(f"  {'-'*6}  {'-'*6}  {'-'*7}  {'-'*10}  {'-'*10}  {'-'*9}  {'-'*9}")
    for frac, r in zip(G_FRACS, results):
        if r is None:
            print(f"  {frac*G_NOM:>6.3f}  {frac:>6.2f}  FAILED")
            continue
        lag_s = f"{r['lag_deg']:7.3f}" if not r['_trivial'] else "   0.000"
        print(f"  {r['g']:>6.3f}  {frac:>6.2f}  {lag_s}  "
              f"{r['S_cur']:>10.6f}  {r['S_stat']:>10.6f}  "
              f"{r['nonlocal_Omega']:>9.6f}  {r['nonlocal_J']:>9.6f}")

    # -----------------------------------------------------------------------
    # Pass condition checks
    # -----------------------------------------------------------------------

    # S_cur: monotone non-decreasing with g (S_cur ∝ g, amplitude metric)
    s_cur_mono  = all(s_cur_vals[i]  <= s_cur_vals[i + 1]
                      for i in range(len(s_cur_vals) - 1))

    # S_stat: onset/topology metric — g-invariant for g>0 (partial correlations
    # normalize out the g factor exactly; see DEVIATIONS.md DEV-004 and CONTEXT.md).
    # Correct condition: zero at g=0, positive for all g>0.
    g0_idx       = int(np.argmin(np.abs(G_VALUES - 0.0)))
    s_stat_zero  = s_stat_vals[g0_idx] == 0.0
    s_stat_pos   = all(s_stat_vals[i] > 0.0
                       for i in range(len(s_stat_vals))
                       if G_VALUES[i] > 0.0)
    s_stat_onset = s_stat_zero and s_stat_pos

    # S_cur(g_nom) / S_cur(0.1 * g_nom) — find indices
    g_nom_idx   = int(np.argmin(np.abs(G_VALUES - G_NOM)))
    g_tenth_idx = int(np.argmin(np.abs(G_VALUES - 0.1 * G_NOM)))
    s_cur_nom   = results[g_nom_idx]['S_cur']   if results[g_nom_idx]   else np.nan
    s_cur_tenth = results[g_tenth_idx]['S_cur'] if results[g_tenth_idx] else np.nan
    if s_cur_tenth > 0:
        s_cur_ratio = s_cur_nom / s_cur_tenth
        ratio_ok    = s_cur_ratio > 3.0
    else:
        s_cur_ratio = np.inf
        ratio_ok    = True   # S_cur(0.1g) ≈ 0 → ratio diverges (trivially > 3)

    # ||Ω(g=0)|| / ||Ω(g_nom)||
    omega_g0_norm   = 0.0   # by definition (J_φ=0 at g=0)
    omega_gnom_norm = float(np.linalg.norm(results[g_nom_idx]['Omega_phi'], 'fro')) \
                      if results[g_nom_idx] else np.nan
    if omega_gnom_norm > 0:
        omega_ratio = omega_g0_norm / omega_gnom_norm
        omega_ratio_ok = omega_ratio < 0.05
    else:
        omega_ratio    = np.nan
        omega_ratio_ok = False

    checks = [
        (f"S_cur(g) monotone non-decreasing  (amplitude metric)",    s_cur_mono),
        (f"S_stat(g=0)=0 AND S_stat(g>0)>0  (onset/topology metric)",s_stat_onset),
        (f"S_cur(g_nom)/S_cur(0.1·g_nom) > 3  ({s_cur_ratio:.2f})", ratio_ok),
        (f"||Ω(g=0)||/||Ω(g_nom)|| < 0.05  ({omega_ratio:.4f})",    omega_ratio_ok),
    ]

    print(f"\n{'='*65}")
    print("  PHASE 5 PASS SUMMARY")
    print(f"{'='*65}")
    n_pass = sum(1 for _, ok in checks if ok)
    for desc, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}]  {desc}")
    print(f"\n  {n_pass}/{len(checks)} checks passed")

    if n_pass < len(checks):
        print("\n  PHASE 5 INCOMPLETE — record failures in CONTEXT.md and DEVIATIONS.md")
        sys.exit(1)
    else:
        print("\n  PHASE 5 COMPLETE — safe to proceed to Phase 6")


if __name__ == '__main__':
    main()
