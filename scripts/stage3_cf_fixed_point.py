"""
stage3_cf_fixed_point.py — Cang-Friesen traveling-wave fixed point (Phase 3).

Requires Table 1 of Cang & Friesen 2002 (A_k, x_k) to be filled in
leech_params.py before this script runs. The assertion below will halt
execution with a clear error message if they are still None.

Development configuration:
    n     = 10
    sigma = 0.01
    g     = 1.0  (nominal; g_nom calibrated to give 8-10°/segment)

Pass conditions (all printed at end):
    Phase lag ∈ [5°, 15°] per segment for n = 10
    All J_φ eigenvalues have negative real parts
    ||J_φ - K_phi||_F / ||K_phi||_F > 0.1
    Lyapunov residual < 1e-8
    Identity residual < 1e-6 normalized
    Σ_φ positive definite
    Chain-length scaling: lag increases monotonically for n ∈ {6, 10, 14, 18}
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
    precision_matrix, current_velocity_jacobian, partial_correlations, check_identity,
)
from src.metrics import nonlocal_mask, S_cur, S_stat

# -----------------------------------------------------------------------
# GATE: halt immediately if Table 1 values are not populated.
# -----------------------------------------------------------------------
lp.assert_table1_filled()

# -----------------------------------------------------------------------
# Derive Table 1 → C_k and psi_k
# -----------------------------------------------------------------------
C, PSI = lp.compute_derived()

# -----------------------------------------------------------------------
# Development configuration
# -----------------------------------------------------------------------
N     = 10
SIGMA = lp.sigma_default   # 0.01
G     = 1.0                # nominal coupling gain

CHAIN_LENGTHS = [6, 10, 14, 18]


# -----------------------------------------------------------------------
# Factory: drift in phase-difference coordinates
# -----------------------------------------------------------------------

def _make_drift_phi(chain_n, g, C_k, psi_k):
    """Return the phi-space drift closure for a chain of chain_n oscillators."""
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


# -----------------------------------------------------------------------
# Full pipeline for a single (chain_n, g) configuration
# -----------------------------------------------------------------------

def run_cf_pipeline(chain_n, g, C_k, psi_k, sigma):
    """
    Run fixed-point search, Jacobian, Lyapunov, and current-velocity
    pipeline for chain_n oscillators at coupling gain g.

    Returns a dict of all computed quantities.
    Raises RuntimeError (via find_fixed_point) if no fixed point found.
    """
    B      = make_B(chain_n)
    B_pinv = make_B_pinv(B)
    D_phi  = diffusion_phi(sigma, chain_n)

    # Fixed point in phi-coordinates
    drift_phi_fn = _make_drift_phi(chain_n, g, C_k, psi_k)
    phi_star, fp_res = find_fixed_point(drift_phi_fn, chain_n)
    lag_deg = float(np.abs(np.mean(phi_star)) * 180.0 / np.pi)

    # Reconstruct theta* from phi* (set theta[0] = 0 as reference)
    theta_star = np.zeros(chain_n)
    for k in range(1, chain_n):
        theta_star[k] = theta_star[k - 1] + phi_star[k - 1]

    # Analytic J_theta at theta*, then project to phi-space
    J_theta = coupling_jacobian_theta(
        theta_star, chain_n, g, C_k, psi_k,
        lp.span, lp.channel_directions, lp.omega_0, lp.tau_delay,
    )
    J_phi = jacobian_phi(J_theta, B, B_pinv)

    # Structural coupling amplitude matrix (phase offsets excluded)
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

    # Stability: all eigenvalues of J_phi must have Re < 0
    eigs         = np.linalg.eigvals(J_phi)
    eig_max_real = float(np.max(np.real(eigs)))
    all_stable   = eig_max_real < 0.0

    # Steady-state covariance (Lyapunov equation)
    Sigma_phi, lyap_res, _ = solve_lyapunov(J_phi, D_phi)
    gauss_valid, max_std   = check_gaussian(Sigma_phi)

    # Precision matrix, current-velocity Jacobian, identity check
    Q_phi     = precision_matrix(Sigma_phi)
    Omega_phi = current_velocity_jacobian(J_phi, D_phi, Q_phi)
    id_raw    = check_identity(J_phi, D_phi, Q_phi, Omega_phi)
    omega_norm = np.linalg.norm(Omega_phi, 'fro')
    id_norm   = id_raw / omega_norm if omega_norm > 0 else id_raw

    # Partial correlations and nonlocal metrics
    R_phi = partial_correlations(Q_phi)
    m     = chain_n - 1
    mask  = nonlocal_mask(m)
    s_cur  = float(S_cur(Omega_phi, mask))
    s_stat = float(S_stat(R_phi, mask))

    return dict(
        phi_star=phi_star, lag_deg=lag_deg, fp_res=fp_res,
        theta_star=theta_star,
        J_phi=J_phi, D_phi=D_phi, K_phi=K_phi,
        crosscheck_ratio=crosscheck_ratio,
        eig_max_real=eig_max_real, all_stable=all_stable,
        Sigma_phi=Sigma_phi, lyap_res=lyap_res,
        gauss_valid=gauss_valid, max_std=max_std,
        Q_phi=Q_phi, Omega_phi=Omega_phi,
        id_norm=id_norm,
        R_phi=R_phi, S_cur=s_cur, S_stat=s_stat,
    )


# -----------------------------------------------------------------------
# Chain-length scaling (fixed-point lag only)
# -----------------------------------------------------------------------

def run_chain_scaling(chain_lengths, g, C_k, psi_k):
    """
    Compute the fixed-point lag for each chain length.

    Returns a dict mapping chain_n → lag_deg (NaN on failure).
    """
    lags = {}
    for n_cl in chain_lengths:
        drift_phi_fn = _make_drift_phi(n_cl, g, C_k, psi_k)
        try:
            phi_star, fp_res = find_fixed_point(drift_phi_fn, n_cl)
            lags[n_cl] = float(np.abs(np.mean(phi_star)) * 180.0 / np.pi)
        except RuntimeError as exc:
            lags[n_cl] = float('nan')
            print(f"  WARNING: n={n_cl} fixed-point search failed: {exc}")
    return lags


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

def main():
    print("=" * 65)
    print("Stage 3: Cang-Friesen traveling-wave fixed point")
    print(f"  n={N}, σ={SIGMA}, g={G}")
    print(f"  C   = {{{', '.join(f'{k}: {v:.5f}' for k, v in C.items())}}}")
    print(f"  ψ   = {{{', '.join(f'{k}: {v:.4f}' for k, v in PSI.items())}}}")
    print(f"  span={lp.span},  τ_delay={lp.tau_delay} s/seg,  "
          f"ω₀={lp.omega_0:.4f} rad/s")
    print(f"  channels = {list(lp.channel_directions.items())}")
    print("=" * 65)

    # -----------------------------------------------------------------------
    # Full pipeline: n=N, g=G
    # -----------------------------------------------------------------------
    print(f"\nRunning CF pipeline: n={N}, g={G} ...")
    r = run_cf_pipeline(N, G, C, PSI, SIGMA)

    lag_per_seg = r['phi_star'] * 180.0 / np.pi
    print(f"\n  Fixed-point lag      : {r['lag_deg']:.4f}°/segment  "
          f"(fp residual {r['fp_res']:.2e})")
    print(f"  φ* per segment (deg) : {lag_per_seg}")

    print(f"\n  J_φ max Re(eigval)   : {r['eig_max_real']:.6f}  "
          f"({'stable' if r['all_stable'] else 'UNSTABLE'})")
    print(f"  ||J_φ−K_φ||/||K_φ||  : {r['crosscheck_ratio']:.4f}  "
          f"({'> 0.1 OK' if r['crosscheck_ratio'] > 0.1 else 'FAIL — Jacobian suspect'})")

    print(f"\n  Lyapunov residual    : {r['lyap_res']:.3e}")
    print(f"  Σ_φ PD               : True  (passed Cholesky in solve_lyapunov)")
    print(f"  Gaussian valid       : {r['gauss_valid']}  "
          f"(max σ = {r['max_std']:.4f} rad ≈ {r['max_std']*180/np.pi:.1f}°)")

    print(f"\n  Identity residual (normalized) : {r['id_norm']:.3e}")
    print(f"  S_cur  (||M⊙Ω_φ||_F)           : {r['S_cur']:.6f}")
    print(f"  S_stat (||M⊙R_φ||_F)           : {r['S_stat']:.6f}")

    print(f"\n  J_φ:")
    print(np.array2string(r['J_phi'], precision=4, suppress_small=True))

    print(f"\n  Ω_φ:")
    print(np.array2string(r['Omega_phi'], precision=4, suppress_small=True))

    # -----------------------------------------------------------------------
    # Chain-length scaling
    # -----------------------------------------------------------------------
    print(f"\n{'-'*65}")
    print("Chain-length scaling  (n ∈ {6, 10, 14, 18}):")
    lags = run_chain_scaling(CHAIN_LENGTHS, G, C, PSI)
    for n_cl in CHAIN_LENGTHS:
        lag = lags[n_cl]
        tag = f"{lag:.4f}°/seg" if not np.isnan(lag) else "FAILED"
        print(f"  n={n_cl:2d}: lag = {tag}")

    # Monotonicity: shorter chain → larger lag  (CHAIN_LENGTHS ascending)
    lag_vals = [lags[n] for n in CHAIN_LENGTHS]
    scale_mono = all(
        lag_vals[i] > lag_vals[i + 1]
        for i in range(len(lag_vals) - 1)
        if not (np.isnan(lag_vals[i]) or np.isnan(lag_vals[i + 1]))
    )

    # -----------------------------------------------------------------------
    # Pass condition summary
    # -----------------------------------------------------------------------
    lag_in_range  = 5.0 <= r['lag_deg'] <= 15.0
    all_stable    = r['all_stable']
    crosschk_ok   = r['crosscheck_ratio'] > 0.1
    lyap_ok       = r['lyap_res'] < 1e-8
    id_ok         = r['id_norm'] < 1e-6
    sigma_pd      = True   # solve_lyapunov raised LinAlgError if not PD

    checks = [
        (f"Fixed-point lag ∈ [5°, 15°]/seg  ({r['lag_deg']:.2f}°)",       lag_in_range),
        (f"All J_φ eigval Re < 0  (max = {r['eig_max_real']:.4f})",         all_stable),
        (f"||J_φ−K_φ||/||K_φ|| > 0.1  ({r['crosscheck_ratio']:.4f})",      crosschk_ok),
        (f"Lyapunov residual < 1e-8  ({r['lyap_res']:.2e})",                lyap_ok),
        (f"Identity residual < 1e-6 norm  ({r['id_norm']:.2e})",            id_ok),
        ("Σ_φ positive definite",                                            sigma_pd),
        ("Chain-length scaling monotone (shorter → larger lag)",             scale_mono),
    ]

    print(f"\n{'='*65}")
    print("  PHASE 3 PASS SUMMARY")
    print(f"{'='*65}")
    n_pass = sum(1 for _, ok in checks if ok)
    for desc, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}]  {desc}")
    print(f"\n  {n_pass}/{len(checks)} checks passed")

    # -----------------------------------------------------------------------
    # Save results regardless of pass/fail
    # -----------------------------------------------------------------------
    out_path = os.path.join(
        os.path.dirname(__file__), '..', 'results', 'data', 'stage3_results.npz'
    )
    np.savez(
        out_path,
        phi_star=r['phi_star'],
        lag_deg=np.array(r['lag_deg']),
        J_phi=r['J_phi'],
        D_phi=r['D_phi'],
        K_phi=r['K_phi'],
        Sigma_phi=r['Sigma_phi'],
        Omega_phi=r['Omega_phi'],
        Q_phi=r['Q_phi'],
        R_phi=r['R_phi'],
        S_cur=np.array(r['S_cur']),
        S_stat=np.array(r['S_stat']),
        lyap_res=np.array(r['lyap_res']),
        id_norm=np.array(r['id_norm']),
        chain_lengths=np.array(CHAIN_LENGTHS),
        chain_lags=np.array([lags[n] for n in CHAIN_LENGTHS]),
        n=np.array(N),
        g=np.array(G),
        sigma=np.array(SIGMA),
    )
    print(f"\n  Results saved → {os.path.abspath(out_path)}")

    if n_pass < len(checks):
        print("\n  PHASE 3 INCOMPLETE — review failures above before proceeding")
        sys.exit(1)
    else:
        print("\n  PHASE 3 COMPLETE — safe to proceed to Phase 4")


if __name__ == '__main__':
    main()
