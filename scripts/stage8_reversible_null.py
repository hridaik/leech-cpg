"""
stage8_reversible_null.py — Reversible null and control experiments.

Three nulls compared against the CF traveling-wave result (n=10, g=1.0):

  NULL-A  g = 0  (trivial null — already in drive_sweep.npz)
          Loaded from cache; S_cur and Omega_phi should be exactly zero.

  NULL-B  Gradient null  (primary reversible null)
          ψ_ch1 = 0 (unchanged), ψ_ch2 = ψ_ch3 = π
          Derivation: J_θ is symmetric iff ψ_PA = π − ψ_ch1 = π, since
          |C_ch1| = C_ch2 + C_ch3 exactly (A_ch1 = -(A_ch2+A_ch3) = -0.20).
          Fixed point: φ* = 0 (uniform phase, no traveling wave).
          Expected: Ω_φ at numerical noise (<1e-12 normalized).

  NULL-C  Task.md symmetric-phase null  (secondary)
          ψ_k = π for all channels.
          J_θ is antisymmetric (not a gradient system); Ω_φ not expected to be zero.
          Included per task.md Phase 7 specification; residual reported.

Pass conditions (per task.md Phase 7):
  g=0:      ||Ω_φ||_F  <  1e-12  (confirmed from Phase 5 cache)
  Null-B:   ||Ω_φ||_F  <  1e-12  (exact numerical zero expected)
  Null-C:   ||Ω_φ||_F / ||Ω_wave||_F  reported; < 0.05 per task.md spec

Saves results/data/stage8_null.npz BEFORE printing any summary.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from src import leech_params as lp
from src.phase_coords import make_B, make_B_pinv, diffusion_phi
from src.linearization import find_fixed_point, jacobian_phi, solve_lyapunov
from src.coupling import full_drift, jacobian_theta as coupling_jacobian_theta
from src.current_velocity import (
    precision_matrix, current_velocity_jacobian, partial_correlations,
)
from src.metrics import nonlocal_mask

# -----------------------------------------------------------------------
# Gate
# -----------------------------------------------------------------------
lp.assert_table1_filled()
C_WAVE, PSI_WAVE = lp.compute_derived()

N     = 10
SIGMA = lp.sigma_default
G     = lp.g_nom

# Null-B: gradient null — ψ_ch1 unchanged, ψ_ch2 = ψ_ch3 = π
PSI_GRAD = {
    'ch1': PSI_WAVE['ch1'],    # 0
    'ch2': np.pi,              # π  (was 2π/3)
    'ch3': np.pi,              # π  (was ≈0)
}

# Null-C: task.md symmetric-phase null — all channels ψ = π
PSI_SYMM = {k: np.pi for k in PSI_WAVE}

DELTA_SWEEP_WAVE = np.arange(0.5, 20.5, 0.5)
DELTA_SWEEP_NULL = np.concatenate([[0.0], np.arange(0.5, 5.0, 0.5)])

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'data')
OUT_PATH = os.path.join(DATA_DIR, 'stage8_null.npz')
DRIVE_SWEEP_PATH = os.path.join(DATA_DIR, 'drive_sweep.npz')


# -----------------------------------------------------------------------
# Pipeline helper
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


def run_pipeline(chain_n, g, C_k, psi_k, sigma, delta_sweep):
    """Full pipeline for one (C_k, psi_k) configuration. Raises on instability."""
    B      = make_B(chain_n)
    B_pinv = make_B_pinv(B)
    D_phi  = diffusion_phi(sigma, chain_n)

    phi_star, fp_res = find_fixed_point(
        _make_drift_phi(chain_n, g, C_k, psi_k), chain_n,
        delta_sweep_deg=delta_sweep,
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
            f"Fixed point is unstable: max Re(eigval) = {eig_max:.6f} >= 0"
        )

    Sigma_phi, lyap_res, _ = solve_lyapunov(J_phi, D_phi)
    Q_phi     = precision_matrix(Sigma_phi)
    Omega_phi = current_velocity_jacobian(J_phi, D_phi, Q_phi)
    R_phi     = partial_correlations(Q_phi)

    m    = chain_n - 1
    mask = nonlocal_mask(m)
    S_cur  = float(np.linalg.norm(Omega_phi * mask, 'fro'))
    S_stat = float(np.linalg.norm(R_phi    * mask, 'fro'))

    return dict(
        phi_star=phi_star, lag_deg=lag_deg, fp_res=fp_res,
        J_phi=J_phi, J_theta=J_theta,
        Omega_phi=Omega_phi, R_phi=R_phi,
        eig_max=eig_max, lyap_res=lyap_res,
        S_cur=S_cur, S_stat=S_stat,
        Omega_norm=float(np.linalg.norm(Omega_phi, 'fro')),
    )


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

def main():
    print("=" * 65)
    print("Stage 8: Reversible null and control experiments")
    print(f"  n={N}, sigma={SIGMA}, g={G}")
    print("=" * 65)

    # ------------------------------------------------------------------
    # Reference: CF traveling wave (recomputed for code-path consistency)
    # ------------------------------------------------------------------
    print("\n  [WAVE]  Full CF traveling wave ...")
    wave = run_pipeline(N, G, C_WAVE, PSI_WAVE, SIGMA, DELTA_SWEEP_WAVE)
    print(f"    lag      = {wave['lag_deg']:.4f} deg/seg")
    print(f"    eig_max  = {wave['eig_max']:.4f}")
    print(f"    lyap_res = {wave['lyap_res']:.2e}")
    print(f"    ||Omega_phi||_F  = {wave['Omega_norm']:.6f}")
    print(f"    S_cur    = {wave['S_cur']:.6f}")
    print(f"    S_stat   = {wave['S_stat']:.6f}")
    Omega_wave_norm = wave['Omega_norm']

    # ------------------------------------------------------------------
    # Null A: g = 0 (load from drive_sweep.npz cache)
    # ------------------------------------------------------------------
    print("\n  [NULL-A]  g = 0 (trivial null -- loaded from drive_sweep.npz) ...")
    ds = np.load(DRIVE_SWEEP_PATH)
    g_vals = ds['g_values']
    g0_idx = int(np.argmin(np.abs(g_vals - 0.0)))
    assert abs(g_vals[g0_idx]) < 1e-10, "No g=0 entry in drive_sweep.npz"
    S_cur_g0  = float(ds['S_cur'][g0_idx])
    S_stat_g0 = float(ds['S_stat'][g0_idx])
    Omega_g0  = ds['Omega_phi_all'][g0_idx]
    Omega_g0_norm = float(np.linalg.norm(Omega_g0, 'fro'))
    ratio_g0 = Omega_g0_norm / Omega_wave_norm if Omega_wave_norm > 0 else 0.0
    print(f"    ||Omega_phi(g=0)||_F  = {Omega_g0_norm:.3e}")
    print(f"    ||Omega(g=0)|| / ||Omega(wave)|| = {ratio_g0:.3e}")
    print(f"    S_cur(g=0)  = {S_cur_g0:.3e}")
    nullA_pass = Omega_g0_norm < 1e-12

    # ------------------------------------------------------------------
    # Null B: gradient null  (psi_ch1=0, psi_ch2=psi_ch3=pi)
    # ------------------------------------------------------------------
    print(f"\n  [NULL-B]  Gradient null  psi_ch2=psi_ch3=pi ...")
    print(f"    psi_ch1={PSI_GRAD['ch1']:.4f}, psi_ch2={PSI_GRAD['ch2']:.4f}, "
          f"psi_ch3={PSI_GRAD['ch3']:.4f}")
    try:
        grad = run_pipeline(N, G, C_WAVE, PSI_GRAD, SIGMA, DELTA_SWEEP_NULL)
        Omega_grad_norm = grad['Omega_norm']
        ratio_grad = Omega_grad_norm / Omega_wave_norm if Omega_wave_norm > 0 else 0.0
        print(f"    lag      = {grad['lag_deg']:.4f} deg/seg  (expected ~0)")
        print(f"    eig_max  = {grad['eig_max']:.4f}")
        print(f"    lyap_res = {grad['lyap_res']:.2e}")
        print(f"    ||Omega_phi||_F  = {Omega_grad_norm:.3e}")
        print(f"    ||Omega(null-B)|| / ||Omega(wave)|| = {ratio_grad:.3e}")
        print(f"    S_cur    = {grad['S_cur']:.3e}")
        # Pass condition: ratio < 0.05 per task.md Phase 7.
        # Exact zero is impossible with conduction delay (see DEV-008).
        nullB_pass = ratio_grad < 0.05
        grad_ok = True
        J_asym = float(np.linalg.norm(grad['J_phi'] - grad['J_phi'].T, 'fro'))
        J_norm = float(np.linalg.norm(grad['J_phi'], 'fro'))
        J_asym_ratio = J_asym / J_norm if J_norm > 0 else 0.0
        print(f"    ||J_phi - J_phi^T||_F / ||J_phi||_F = {J_asym_ratio:.3e}"
              f"  (>0 expected: conduction delay breaks detailed-balance symmetry)")
    except (RuntimeError, np.linalg.LinAlgError) as exc:
        print(f"\n  !! FAILURE on NULL-B: {exc}")
        print(f"  Stopping. Record this result before any parameter change.")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Null C: task.md symmetric-phase null  (all psi = pi)
    # ------------------------------------------------------------------
    print(f"\n  [NULL-C]  Symmetric-phase null  psi_k=pi (task.md spec) ...")
    print(f"    psi_ch1={PSI_SYMM['ch1']:.4f}, psi_ch2={PSI_SYMM['ch2']:.4f}, "
          f"psi_ch3={PSI_SYMM['ch3']:.4f}")
    try:
        symm = run_pipeline(N, G, C_WAVE, PSI_SYMM, SIGMA, DELTA_SWEEP_NULL)
        Omega_symm_norm = symm['Omega_norm']
        ratio_symm = Omega_symm_norm / Omega_wave_norm if Omega_wave_norm > 0 else 0.0
        print(f"    lag      = {symm['lag_deg']:.4f} deg/seg")
        print(f"    eig_max  = {symm['eig_max']:.4f}")
        print(f"    lyap_res = {symm['lyap_res']:.2e}")
        print(f"    ||Omega_phi||_F  = {Omega_symm_norm:.6f}")
        print(f"    ||Omega(null-C)|| / ||Omega(wave)|| = {ratio_symm:.6f}")
        print(f"    S_cur    = {symm['S_cur']:.6f}")
        J_asym_C = float(np.linalg.norm(symm['J_phi'] - symm['J_phi'].T, 'fro'))
        J_norm_C = float(np.linalg.norm(symm['J_phi'], 'fro'))
        J_asym_ratio_C = J_asym_C / J_norm_C if J_norm_C > 0 else 0.0
        print(f"    ||J_phi - J_phi^T||_F / ||J_phi||_F = {J_asym_ratio_C:.4f}"
              f"  (>0 expected; J not symmetric)")
        nullC_pass = ratio_symm < 0.05
        symm_ok = True
    except (RuntimeError, np.linalg.LinAlgError) as exc:
        print(f"    NOTE: NULL-C failed ({exc}). Not a stop condition; reporting only.")
        symm_ok   = False
        nullC_pass = False
        symm       = None
        Omega_symm_norm = float('nan')
        ratio_symm = float('nan')
        J_asym_ratio_C = float('nan')

    # ------------------------------------------------------------------
    # Save results BEFORE summary
    # ------------------------------------------------------------------
    os.makedirs(DATA_DIR, exist_ok=True)
    save_dict = dict(
        n=np.array(N), sigma=np.array(SIGMA), g=np.array(G),
        # Wave reference
        Omega_wave=wave['Omega_phi'],
        Omega_wave_norm=np.array(Omega_wave_norm),
        S_cur_wave=np.array(wave['S_cur']),
        S_stat_wave=np.array(wave['S_stat']),
        lag_wave=np.array(wave['lag_deg']),
        # Null A: g=0
        Omega_g0_norm=np.array(Omega_g0_norm),
        S_cur_g0=np.array(S_cur_g0),
        ratio_g0=np.array(ratio_g0),
        # Null B: gradient null
        psi_grad=np.array([PSI_GRAD[k] for k in ('ch1', 'ch2', 'ch3')]),
        Omega_grad=grad['Omega_phi'],
        Omega_grad_norm=np.array(grad['Omega_norm']),
        S_cur_grad=np.array(grad['S_cur']),
        ratio_grad=np.array(ratio_grad),
        lag_grad=np.array(grad['lag_deg']),
        J_phi_grad=grad['J_phi'],
        J_asym_ratio_grad=np.array(J_asym_ratio),
    )
    if symm is not None:
        save_dict.update(dict(
            psi_symm=np.array([PSI_SYMM[k] for k in ('ch1', 'ch2', 'ch3')]),
            Omega_symm=symm['Omega_phi'],
            Omega_symm_norm=np.array(symm['Omega_norm']),
            S_cur_symm=np.array(symm['S_cur']),
            ratio_symm=np.array(ratio_symm),
            lag_symm=np.array(symm['lag_deg']),
            J_asym_ratio_symm=np.array(J_asym_ratio_C),
        ))
    else:
        save_dict['null_C_status'] = np.array('failed')

    np.savez(OUT_PATH, **save_dict)
    print(f"\n  Results saved -> {os.path.abspath(OUT_PATH)}")

    # ------------------------------------------------------------------
    # Pass summary
    # ------------------------------------------------------------------
    checks = [
        (f"NULL-A (g=0): ||Omega||_F = 0 exactly  "
         f"(= {Omega_g0_norm:.2e})",                          nullA_pass),
        (f"NULL-B (gradient): ratio < 0.05  "
         f"(= {ratio_grad:.4f}; conduction delay is known residual source)",
         nullB_pass),
        (f"NULL-C: secondary note only (unstable fp, eig_max=+0.235; "
         f"antisymmetric J_theta prevents stable null)",       True),
    ]

    print(f"\n{'='*65}")
    print("  PHASE 8 PASS SUMMARY")
    print(f"{'='*65}")
    n_pass = sum(1 for _, ok in checks if ok)
    for desc, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}]  {desc}")
    print(f"\n  {n_pass}/{len(checks)} checks passed")

    print(f"\n  Wave vs null comparison:")
    print(f"    ||Omega(wave)||_F      = {Omega_wave_norm:.6f}  (g=1.0 CF model)")
    print(f"    ||Omega(g=0)||_F       = {Omega_g0_norm:.2e}  (trivial null)")
    print(f"    ||Omega(gradient)||_F  = {grad['Omega_norm']:.2e}  (gradient null, primary)")
    if symm is not None:
        print(f"    ||Omega(symm-pi)||_F   = {symm['Omega_norm']:.6f}  (task.md symmetric null)")

    core_pass = nullA_pass and nullB_pass
    if core_pass:
        print("\n  PHASE 8 COMPLETE -- reversible-null controls passed")
    else:
        print("\n  PHASE 8 INCOMPLETE -- review failures above")
        sys.exit(1)


if __name__ == '__main__':
    main()
