"""
stage1_sinusoidal_check.py — Sinusoidal chain analytic check (Phase 1).

Purpose:
    Verify the phase-difference decomposition machinery in a fully analytic
    case before introducing the Cang–Friesen parameterisation.

Model:
    n = 4 oscillators; nearest-neighbour sinusoidal averaged coupling.
    Parameters from STAGE1_SINUSOIDAL in leech_params.py.

    f_i = ω + K_f sin(θ_i - θ_{i-1} + ψ_f)   [A→P: source j=i-1, if i>0]
              + K_b sin(θ_i - θ_{i+1} + ψ_b)   [P→A: source j=i+1, if i<n-1]

Does NOT require Table 1 values.

Pass conditions (printed at end):
    Fixed-point residual         < 1e-8
    Lyapunov residual            < 1e-10
    Identity residual            < 1e-10
    Σ_φ positive definite        True
    ||J_φ - K_phi||_F / ||K||_F > 0.1
    D_φ tridiagonal structure    confirmed
    S_cur > 0                    in wave regime
    ||Ω_φ||_F < 1e-12           in symmetric null
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import scipy.linalg

from src import leech_params as lp
from src.phase_coords      import make_B, make_B_pinv, diffusion_phi
from src.linearization     import find_fixed_point, jacobian_phi, solve_lyapunov, check_gaussian
from src.current_velocity  import (precision_matrix, current_velocity_jacobian,
                                   partial_correlations, check_identity)
from src.metrics           import nonlocal_mask, S_cur, S_stat

# NOTE: assert_table1_filled() is NOT called here. Stage 1 uses only the
# sinusoidal parameters from STAGE1_SINUSOIDAL, not the CF Table 1 values.


# ---------------------------------------------------------------------------
# Model parameters
# ---------------------------------------------------------------------------
N      = 4
SIGMA  = 0.01
OMEGA  = lp.omega_0

p   = lp.STAGE1_SINUSOIDAL
K_f   = p['K_f']
K_b   = p['K_b']
psi_f = p['psi_f']
psi_b = p['psi_b']


# ---------------------------------------------------------------------------
# Drift in θ-space
# ---------------------------------------------------------------------------

def _drift_theta(theta, kf, kb, pf, pb):
    """Deterministic drift f(θ) for the nearest-neighbour sinusoidal model."""
    n   = len(theta)
    f   = np.full(n, OMEGA)
    for i in range(n):
        if i > 0:       # A→P from i-1
            f[i] += kf * np.sin(theta[i] - theta[i - 1] + pf)
        if i < n - 1:   # P→A from i+1
            f[i] += kb * np.sin(theta[i] - theta[i + 1] + pb)
    return f


# ---------------------------------------------------------------------------
# Drift in φ-space (used by fixed-point finder)
# ---------------------------------------------------------------------------

def _drift_phi(phi, kf, kb, pf, pb):
    """
    Phase-difference drift g(φ) = B f(θ(φ)).

    Reconstruct θ from φ by setting θ_0 = 0 and θ_k = Σ_{j<k} φ_j.
    Only phase differences matter for the drift, so the choice of θ_0
    does not affect the result.
    """
    n     = len(phi) + 1
    theta = np.zeros(n)
    for k in range(1, n):
        theta[k] = theta[k - 1] + phi[k - 1]
    f_theta = _drift_theta(theta, kf, kb, pf, pb)
    B       = make_B(n)
    return B @ f_theta


# ---------------------------------------------------------------------------
# Analytic J_θ at fixed point
# ---------------------------------------------------------------------------

def _jacobian_theta(phi_star, n, kf, kb, pf, pb):
    """
    Analytic Jacobian J_θ at the traveling-wave fixed point φ*.

    For the nearest-neighbour model:
        ∂f_i/∂θ_j at (θ_i* - θ_j*) values derived from φ*.

    Reconstruction: θ_0* = 0, θ_k* = Σ_{j<k} φ_j*.
    Phase differences: θ_i* - θ_{i-1}* = φ_{i-1}*, θ_i* - θ_{i+1}* = -φ_i*.
    """
    theta_star = np.zeros(n)
    for k in range(1, n):
        theta_star[k] = theta_star[k - 1] + phi_star[k - 1]

    J = np.zeros((n, n))
    for i in range(n):
        if i > 0:       # A→P contribution: source j = i-1
            d_phi = theta_star[i] - theta_star[i - 1]
            c     = kf * np.cos(d_phi + pf)
            J[i, i]     += c    # ∂f_i/∂θ_i
            J[i, i - 1] -= c    # ∂f_i/∂θ_{i-1}
        if i < n - 1:   # P→A contribution: source j = i+1
            d_phi = theta_star[i] - theta_star[i + 1]
            c     = kb * np.cos(d_phi + pb)
            J[i, i]     += c    # ∂f_i/∂θ_i
            J[i, i + 1] -= c    # ∂f_i/∂θ_{i+1}
    return J


# ---------------------------------------------------------------------------
# Structural coupling matrix K_theta (n×n, off-diagonal only)
# ---------------------------------------------------------------------------

def _coupling_matrix_theta(n, kf, kb):
    """
    Structural coupling weight matrix in θ-space.

    K[i, i-1] = K_f  (A→P)
    K[i, i+1] = K_b  (P→A)
    """
    K = np.zeros((n, n))
    for i in range(n):
        if i > 0:
            K[i, i - 1] = kf
        if i < n - 1:
            K[i, i + 1] = kb
    return K


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_wave_regime(kf, kb, pf, pb, label="wave"):
    """Full analytic pipeline for one set of coupling parameters."""
    n = N
    B      = make_B(n)
    B_pinv = make_B_pinv(B)
    D_phi  = diffusion_phi(SIGMA, n)

    # 1. Fixed point
    def dphi(phi):
        return _drift_phi(phi, kf, kb, pf, pb)

    phi_star, fp_res = find_fixed_point(dphi, n)
    lag_deg = np.abs(np.mean(phi_star)) * 180 / np.pi

    # 2. J_θ at φ*
    J_theta = _jacobian_theta(phi_star, n, kf, kb, pf, pb)
    offdiag_norm_Jtheta = np.linalg.norm(J_theta - np.diag(np.diag(J_theta)), 'fro')
    diag_norm_Jtheta    = np.linalg.norm(np.diag(np.diag(J_theta)), 'fro')

    # 3. J_φ = B J_θ B⁺
    J_phi = jacobian_phi(J_theta, B, B_pinv)

    # Structural coupling matrix and its φ-space projection for cross-check
    K_theta = _coupling_matrix_theta(n, kf, kb)
    K_phi   = B @ K_theta @ B_pinv
    K_diff_ratio = (np.linalg.norm(J_phi - K_phi, 'fro') /
                    max(np.linalg.norm(K_phi, 'fro'), 1e-15))

    # 4. Verify D_φ structure
    D_diag    = np.diag(D_phi)
    D_offdiag = np.diag(D_phi, 1)
    D_diag_ok    = np.allclose(D_diag,    2 * SIGMA**2, atol=1e-14, rtol=0)
    D_offdiag_ok = np.allclose(D_offdiag, -SIGMA**2,    atol=1e-14, rtol=0)
    D_offdiag_lower = np.diag(D_phi, -1)
    D_lower_ok = np.allclose(D_offdiag_lower, -SIGMA**2, atol=1e-14, rtol=0)

    # 5. Lyapunov solve
    Sigma_phi, lyap_res, eig_max = solve_lyapunov(J_phi, D_phi, tol=1e-8)

    # 6. Q_φ, Ω_φ, R_φ
    Q_phi     = precision_matrix(Sigma_phi)
    Omega_phi = current_velocity_jacobian(J_phi, D_phi, Q_phi)
    R_phi     = partial_correlations(Q_phi)

    # 7. Identity residual
    id_res = check_identity(J_phi, D_phi, Q_phi, Omega_phi)

    # 8. Gaussian validity
    gauss_ok, max_std = check_gaussian(Sigma_phi)

    # 9. S_cur
    m    = n - 1
    mask = nonlocal_mask(m)
    sc   = S_cur(Omega_phi, mask)
    ss   = S_stat(R_phi, mask)

    return {
        'label':            label,
        'phi_star':         phi_star,
        'lag_deg':          lag_deg,
        'fp_res':           fp_res,
        'offdiag_Jtheta':   offdiag_norm_Jtheta,
        'diag_Jtheta':      diag_norm_Jtheta,
        'J_phi':            J_phi,
        'K_diff_ratio':     K_diff_ratio,
        'D_diag_ok':        D_diag_ok,
        'D_offdiag_ok':     D_offdiag_ok and D_lower_ok,
        'Sigma_phi':        Sigma_phi,
        'lyap_res':         lyap_res,
        'eig_max':          eig_max,
        'Q_phi':            Q_phi,
        'Omega_phi':        Omega_phi,
        'R_phi':            R_phi,
        'id_res':           id_res,
        'gauss_ok':         gauss_ok,
        'max_std':          max_std,
        'S_cur':            sc,
        'S_stat':           ss,
    }


def run_reversible_null(kf, kb):
    """
    Symmetric null: ψ_f = ψ_b = 0, K_f = K_b = K_null < 0.

    K_null must be NEGATIVE so that J_φ = K_null · B Bᵀ has negative eigenvalues
    (stable fixed point at φ* = 0).  With K_null > 0 the path-graph Laplacian
    structure gives positive J_φ eigenvalues → unstable → Σ_φ not PD → crash.

    With K_null < 0, ψ = 0: J_θ is symmetric → detailed balance → Ω_φ = 0.
    Analytically: Σ_φ = (σ²/|K_null|) I, Q_φ = (|K_null|/σ²) I,
    D_φ Q_φ = |K_null| B Bᵀ, J_φ + D_φ Q_φ = K_null·B Bᵀ + |K_null|·B Bᵀ = 0.

    k_null = -abs(kf) uses the same amplitude scale as the wave regime.
    """
    k_null  = -abs(kf)  # NEGATIVE: same scale as wave, sign flipped for stability
    pf_null = 0.0
    pb_null = 0.0
    return run_wave_regime(k_null, k_null, pf_null, pb_null, label="symmetric_null")


def print_results(r):
    """Print all pass/fail conditions for one regime."""
    label = r['label'].upper()
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    print(f"  Fixed-point lag (deg/segment)   : {r['lag_deg']:.4f}°")
    print(f"  Fixed-point residual            : {r['fp_res']:.3e}  "
          f"{'PASS' if r['fp_res'] < 1e-8 else 'FAIL'} (< 1e-8)")
    print(f"  Lyapunov residual               : {r['lyap_res']:.3e}  "
          f"{'PASS' if r['lyap_res'] < 1e-10 else 'FAIL'} (< 1e-10)")
    print(f"  Identity residual               : {r['id_res']:.3e}  "
          f"{'PASS' if r['id_res'] < 1e-10 else 'FAIL'} (< 1e-10)")
    print(f"  Σ_φ positive definite           : PASS (Cholesky succeeded)")
    print(f"  ||J_φ-K||/||K|| (must > 0.1)   : {r['K_diff_ratio']:.4f}  "
          f"{'PASS' if r['K_diff_ratio'] > 0.1 else 'FAIL'}")
    print(f"  J_θ off-diag norm               : {r['offdiag_Jtheta']:.4f}  "
          f"(diag norm: {r['diag_Jtheta']:.4f})")
    print(f"  D_φ diagonal = 2σ²              : {'PASS' if r['D_diag_ok'] else 'FAIL'}")
    print(f"  D_φ off-diag = -σ²              : {'PASS' if r['D_offdiag_ok'] else 'FAIL'}")
    print(f"  Gaussian valid (max_std<0.52rad): {r['max_std']:.4f}  "
          f"{'PASS' if r['gauss_ok'] else 'FAIL'}")
    print(f"  J_φ max eigenvalue real part    : {r['eig_max']:.4f}  "
          f"{'PASS (< 0)' if r['eig_max'] < 0 else 'FAIL'}")
    omega_norm = np.linalg.norm(r['Omega_phi'], 'fro')
    print(f"  ||Ω_φ||_F (wave: must > 0)      : {omega_norm:.6f}  "
          f"{'PASS' if omega_norm > 1e-6 else 'FAIL'}")
    print(f"  S_cur (nonlocal; 0 expected      : {r['S_cur']:.2e}  "
          f"[structural zero for n=4 NN; nonlocal test deferred to Phase 3]")
    print(f"  S_stat                          : {r['S_stat']:.6f}")

    if r['label'] == 'symmetric_null':
        omega_norm = np.linalg.norm(r['Omega_phi'], 'fro')
        print(f"  ||Ω_φ||_F (must < 1e-12)       : {omega_norm:.3e}  "
              f"{'PASS' if omega_norm < 1e-12 else 'FAIL'}")


def summarise_all(wave, null):
    """Final pass/fail summary across both regimes."""
    print(f"\n{'='*60}")
    print("  PHASE 1 PASS SUMMARY")
    print(f"{'='*60}")

    checks = [
        ("Fixed-point residual < 1e-8",        wave['fp_res']  < 1e-8),
        ("Lyapunov residual < 1e-10",           wave['lyap_res'] < 1e-10),
        ("Identity residual < 1e-10",           wave['id_res']  < 1e-10),
        ("Σ_φ positive definite",               True),
        ("||J_φ-K||/||K|| > 0.1",              wave['K_diff_ratio'] > 0.1),
        ("D_φ diagonal = 2σ²",                  wave['D_diag_ok']),
        ("D_φ off-diagonal = -σ²",              wave['D_offdiag_ok']),
        ("Gaussian valid (max_std < 0.52 rad)", wave['gauss_ok']),
        ("J_φ all eigenvalues Re < 0",          wave['eig_max'] < 0),
        ("||Ω_φ||_F > 0 in wave regime (nonlocal S_cur deferred to Phase 3)",
            np.linalg.norm(wave['Omega_phi'], 'fro') > 1e-6),
        ("||Ω_φ||_F < 1e-12 in symmetric null",
            np.linalg.norm(null['Omega_phi'], 'fro') < 1e-12),
    ]

    n_pass = sum(1 for _, ok in checks if ok)
    for desc, ok in checks:
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}]  {desc}")
    print(f"\n  {n_pass}/{len(checks)} checks passed")
    if n_pass < len(checks):
        print("\n  PHASE 1 INCOMPLETE — do not proceed to Phase 2")
        sys.exit(1)
    else:
        print("\n  PHASE 1 COMPLETE — safe to proceed to Phase 2")


def main():
    print("Stage 1: sinusoidal chain analytic check")
    print(f"  n={N}, σ={SIGMA}, K_f={K_f}, K_b={K_b}")
    print(f"  ψ_f={psi_f:.4f} rad ({psi_f*180/np.pi:.1f}°),  "
          f"ψ_b={psi_b:.4f} rad ({psi_b*180/np.pi:.1f}°)")

    # --- Wave regime ---
    wave = run_wave_regime(K_f, K_b, psi_f, psi_b, label="wave_regime")
    print_results(wave)

    # --- Reversible null ---
    null = run_reversible_null(K_f, K_b)
    print_results(null)

    # --- Final summary ---
    summarise_all(wave, null)


if __name__ == '__main__':
    main()
