"""
stage2_coord_check.py — Phase-difference infrastructure verification (Phase 2).

Purpose:
    Recompute D_φ and J_φ using the full matrix formulas on the Stage 1 model
    and confirm they match the Stage 1 analytic results to 1e-12.

Does NOT require Table 1 (A_k, x_k). Uses the Stage 1 sinusoidal parameters.

Pass conditions (all printed at end):
    B B⁺ = I_{n-1}                        within 1e-12
    D_φ = B D_θ Bᵀ                        matches diffusion_phi() within 1e-12
    J_φ = B J_θ B⁺                        inline vs linearization.jacobian_phi within 1e-12
    Changing σ alone changes D_φ only      verified numerically
    Changing ψ alone changes J_φ only      verified numerically
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from src import leech_params as lp
from src.phase_coords import make_B, make_B_pinv, diffusion_phi
from src.linearization import find_fixed_point, jacobian_phi

# NOTE: Table 1 assertion is NOT called here — stage2 uses Stage 1 parameters only.

# ---------------------------------------------------------------------------
# Stage 1 parameters (single source of truth)
# ---------------------------------------------------------------------------
N     = 4
SIGMA = lp.sigma_default          # 0.01
OMEGA = lp.omega_0
p     = lp.STAGE1_SINUSOIDAL
K_F   = p['K_f']
K_B   = p['K_b']
PSI_F = p['psi_f']
PSI_B = p['psi_b']


# ---------------------------------------------------------------------------
# Minimal drift helpers (replicated from stage1 to keep stage2 self-contained)
# ---------------------------------------------------------------------------

def _drift_theta(theta, kf, kb, pf, pb):
    n = len(theta)
    f = np.full(n, OMEGA)
    for i in range(n):
        if i > 0:
            f[i] += kf * np.sin(theta[i] - theta[i - 1] + pf)
        if i < n - 1:
            f[i] += kb * np.sin(theta[i] - theta[i + 1] + pb)
    return f


def _drift_phi(phi, kf, kb, pf, pb):
    n = len(phi) + 1
    theta = np.zeros(n)
    for k in range(1, n):
        theta[k] = theta[k - 1] + phi[k - 1]
    return make_B(n) @ _drift_theta(theta, kf, kb, pf, pb)


def _jacobian_theta(phi_star, n, kf, kb, pf, pb):
    theta_star = np.zeros(n)
    for k in range(1, n):
        theta_star[k] = theta_star[k - 1] + phi_star[k - 1]
    J = np.zeros((n, n))
    for i in range(n):
        if i > 0:
            c = kf * np.cos(theta_star[i] - theta_star[i - 1] + pf)
            J[i, i]     += c
            J[i, i - 1] -= c
        if i < n - 1:
            c = kb * np.cos(theta_star[i] - theta_star[i + 1] + pb)
            J[i, i]     += c
            J[i, i + 1] -= c
    return J


def _compute(n, sigma, kf, kb, pf, pb):
    """Return (J_phi, D_phi, phi_star) for given parameters."""
    B      = make_B(n)
    B_pinv = make_B_pinv(B)
    D_phi  = diffusion_phi(sigma, n)

    phi_star, _ = find_fixed_point(
        lambda phi: _drift_phi(phi, kf, kb, pf, pb), n
    )
    J_theta = _jacobian_theta(phi_star, n, kf, kb, pf, pb)
    J_phi   = jacobian_phi(J_theta, B, B_pinv)
    return J_phi, D_phi, phi_star


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    n = N
    B      = make_B(n)
    B_pinv = make_B_pinv(B)

    print("Stage 2: phase-difference infrastructure verification")
    print(f"  n={n}, σ={SIGMA}, K_f={K_F}, K_b={K_B}")
    print(f"  ψ_f={PSI_F:.4f} rad ({PSI_F*180/np.pi:.1f}°), "
          f"ψ_b={PSI_B:.4f} rad ({PSI_B*180/np.pi:.1f}°)")

    # -----------------------------------------------------------------------
    # CHECK 1: B B⁺ = I_{n-1}
    # -----------------------------------------------------------------------
    BBp   = B @ B_pinv
    bb_res = np.linalg.norm(BBp - np.eye(n - 1), 'fro')
    print(f"\n[CHECK 1] B B⁺ = I_{{n-1}}")
    print(f"  ||B B⁺ − I||_F = {bb_res:.3e}  "
          f"{'PASS' if bb_res < 1e-12 else 'FAIL'} (< 1e-12)")

    # -----------------------------------------------------------------------
    # CHECK 2: D_φ = B D_θ Bᵀ (direct product vs diffusion_phi formula)
    # -----------------------------------------------------------------------
    D_theta       = SIGMA**2 * np.eye(n)
    D_phi_direct  = B @ D_theta @ B.T        # full matrix product
    D_phi_formula = diffusion_phi(SIGMA, n)  # from phase_coords
    d_res = np.linalg.norm(D_phi_direct - D_phi_formula, 'fro')

    print(f"\n[CHECK 2] D_φ = B D_θ Bᵀ")
    print(f"  ||B D_θ Bᵀ − diffusion_phi||_F = {d_res:.3e}  "
          f"{'PASS' if d_res < 1e-12 else 'FAIL'} (< 1e-12)")
    print(f"  diagonal values  : {np.diag(D_phi_direct)}")
    print(f"  super-diagonal   : {np.diag(D_phi_direct, 1)}")
    print(f"  sub-diagonal     : {np.diag(D_phi_direct, -1)}")

    # -----------------------------------------------------------------------
    # CHECK 3: J_φ = B J_θ B⁺  (two independent code paths)
    # -----------------------------------------------------------------------
    phi_star, fp_res = find_fixed_point(
        lambda phi: _drift_phi(phi, K_F, K_B, PSI_F, PSI_B), n
    )
    J_theta = _jacobian_theta(phi_star, n, K_F, K_B, PSI_F, PSI_B)

    J_phi_v1 = jacobian_phi(J_theta, B, B_pinv)   # via linearization module
    J_phi_v2 = B @ J_theta @ B_pinv               # inline matrix product

    j_res = np.linalg.norm(J_phi_v1 - J_phi_v2, 'fro')
    lag   = np.abs(np.mean(phi_star)) * 180.0 / np.pi

    print(f"\n[CHECK 3] J_φ = B J_θ B⁺")
    print(f"  Fixed-point lag  : {lag:.4f}°/segment  (fp residual {fp_res:.2e})")
    print(f"  ||J_φ(v1) − J_φ(v2)||_F = {j_res:.3e}  "
          f"{'PASS' if j_res < 1e-12 else 'FAIL'} (< 1e-12)")
    print("  J_φ:")
    print(np.array2string(J_phi_v1, precision=6, suppress_small=True))

    # -----------------------------------------------------------------------
    # CHECK 4: changing σ alone changes D_φ, not J_φ
    # -----------------------------------------------------------------------
    SIGMA2 = 0.02   # doubled; fixed point and J_φ must be unchanged

    J_phi_s1, D_phi_s1, _ = _compute(n, SIGMA,  K_F, K_B, PSI_F, PSI_B)
    J_phi_s2, D_phi_s2, _ = _compute(n, SIGMA2, K_F, K_B, PSI_F, PSI_B)

    dD_sigma = np.linalg.norm(D_phi_s2 - D_phi_s1, 'fro')
    dJ_sigma = np.linalg.norm(J_phi_s2 - J_phi_s1, 'fro')
    D_sigma_changed   = dD_sigma > 1e-12
    J_sigma_unchanged = dJ_sigma < 1e-12

    print(f"\n[CHECK 4] σ change ({SIGMA} → {SIGMA2}): D_φ changes, J_φ does not")
    print(f"  ||ΔD_φ||_F = {dD_sigma:.3e}  "
          f"{'D_φ changed (expected)' if D_sigma_changed else 'FAIL — D_φ unchanged'}")
    print(f"  ||ΔJ_φ||_F = {dJ_sigma:.3e}  "
          f"{'J_φ unchanged (expected)' if J_sigma_unchanged else 'FAIL — J_φ changed'}")
    sigma_ok = D_sigma_changed and J_sigma_unchanged

    # -----------------------------------------------------------------------
    # CHECK 5: changing ψ_f alone changes J_φ, not D_φ
    # -----------------------------------------------------------------------
    PSI_F2 = PSI_F * 2.0   # double ψ_f; same σ

    J_phi_p1, D_phi_p1, _ = _compute(n, SIGMA, K_F, K_B, PSI_F,  PSI_B)
    J_phi_p2, D_phi_p2, _ = _compute(n, SIGMA, K_F, K_B, PSI_F2, PSI_B)

    dJ_psi = np.linalg.norm(J_phi_p2 - J_phi_p1, 'fro')
    dD_psi = np.linalg.norm(D_phi_p2 - D_phi_p1, 'fro')
    J_psi_changed   = dJ_psi > 1e-12
    D_psi_unchanged = dD_psi < 1e-12

    print(f"\n[CHECK 5] ψ_f change ({PSI_F:.4f} → {PSI_F2:.4f} rad): J_φ changes, D_φ does not")
    print(f"  ||ΔJ_φ||_F = {dJ_psi:.3e}  "
          f"{'J_φ changed (expected)' if J_psi_changed else 'FAIL — J_φ unchanged'}")
    print(f"  ||ΔD_φ||_F = {dD_psi:.3e}  "
          f"{'D_φ unchanged (expected)' if D_psi_unchanged else 'FAIL — D_φ changed'}")
    psi_ok = J_psi_changed and D_psi_unchanged

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    checks = [
        ("B B⁺ = I_{n-1} within 1e-12",        bb_res < 1e-12),
        ("D_φ = B D_θ Bᵀ within 1e-12",         d_res  < 1e-12),
        ("J_φ = B J_θ B⁺ within 1e-12",         j_res  < 1e-12),
        ("σ change: D_φ changes, J_φ does not",  sigma_ok),
        ("ψ change: J_φ changes, D_φ does not",  psi_ok),
    ]

    print(f"\n{'='*60}")
    print("  PHASE 2 PASS SUMMARY")
    print(f"{'='*60}")
    n_pass = sum(1 for _, ok in checks if ok)
    for desc, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}]  {desc}")
    print(f"\n  {n_pass}/{len(checks)} checks passed")
    if n_pass < len(checks):
        print("\n  PHASE 2 INCOMPLETE — do not proceed to Phase 3")
        sys.exit(1)
    else:
        print("\n  PHASE 2 COMPLETE — safe to proceed to Phase 3")


if __name__ == '__main__':
    main()
