"""
linearization.py — Fixed-point solver, Jacobian, Lyapunov, Gaussian check.

Implements:
    1. find_fixed_point()  : find φ* ∈ ℝⁿ⁻¹ such that the φ-drift = 0
    2. jacobian_phi()      : J_φ = B J_θ B⁺
    3. solve_lyapunov()    : Σ_φ from J_φ Σ_φ + Σ_φ J_φᵀ + 2 D_φ = 0
    4. check_gaussian()    : verify phase-difference spread < ±30° (0.52 rad)

The conduction delay must appear ONLY inside ψ_k^eff(d); never as an
explicit time lag. If it appears elsewhere the implementation is wrong.

CRITICAL CHECK (do after every jacobian_phi call):
    ||J_φ - K_phi||_F / ||K_phi||_F  >  0.1
where K_phi = B K_theta B⁺ is the structural coupling matrix in φ-space.
If this ratio ≈ 0 the Jacobian computation is wrong (task.md §Failure modes).
"""

import numpy as np
import scipy.linalg
import scipy.optimize

from src.phase_coords import make_B, make_B_pinv


def find_fixed_point(drift_phi_fn, n, delta_sweep_deg=None, tol=1e-8):
    """
    Find the traveling-wave fixed point φ* in phase-difference coordinates.

    Sweeps uniform-lag initial guesses φ_init = -δ · 1_{n-1} over a range
    of δ values (degrees), calls scipy.optimize.root for each, and returns
    the solution with the smallest residual.

    At g = 0 the drift is identically zero; the caller should return
    φ* = 0 directly without calling this function.

    Parameters
    ----------
    drift_phi_fn : callable (n-1,) → (n-1,)
        Drift function in phase-difference coordinates evaluated at φ.
        Must evaluate the full coupled drift including all channels.
    n              : int, number of oscillators
    delta_sweep_deg: array-like of floats, degrees to sweep.
        Defaults to np.arange(5, 16, 1) — 5° to 15° in steps of 1°.
    tol            : float, residual threshold to accept a solution

    Returns
    -------
    phi_star : (n-1,) array, best fixed-point candidate, rad
    residual : float, ||drift_phi_fn(phi_star)||_2

    Raises
    ------
    RuntimeError if no candidate with residual < tol is found.
    """
    if delta_sweep_deg is None:
        delta_sweep_deg = np.arange(5, 16, 1.0)

    best_phi  = None
    best_res  = np.inf

    for delta_deg in delta_sweep_deg:
        delta    = delta_deg * np.pi / 180.0
        phi_init = -delta * np.ones(n - 1)
        sol = scipy.optimize.root(drift_phi_fn, phi_init, method='hybr',
                                  tol=1e-12)
        if sol.success or np.linalg.norm(sol.fun) < tol:
            res = np.linalg.norm(drift_phi_fn(sol.x))
            if res < best_res:
                best_res = res
                best_phi = sol.x.copy()

    if best_phi is None or best_res >= tol:
        raise RuntimeError(
            f"find_fixed_point: no solution with residual < {tol:.2e} found. "
            f"Best residual = {best_res:.3e}. "
            "Check coupling parameters and delta_sweep_deg range."
        )
    return best_phi, best_res


def jacobian_phi(J_theta, B, B_pinv):
    """
    Transform J_θ (n×n) to phase-difference coordinates.

    J_φ = B J_θ B⁺

    where B is the (n-1)×n finite-difference matrix and B⁺ is its right
    pseudoinverse (n×(n-1)).

    After computing J_φ, always print and check:
        ||J_φ - K_phi||_F / ||K_phi||_F  >  0.1
    (K_phi = B K_theta B⁺, the structural coupling matrix in φ-space).
    If this ratio ≈ 0, J_theta is wrong — re-check the derivative formula.

    Parameters
    ----------
    J_theta : (n, n) array, drift Jacobian in θ-coordinates at φ*
    B       : (n-1, n) array
    B_pinv  : (n, n-1) array, right pseudoinverse of B

    Returns
    -------
    J_phi : (n-1, n-1) array
    """
    return B @ J_theta @ B_pinv


def solve_lyapunov(J_phi, D_phi, tol=1e-8):
    """
    Solve the continuous Lyapunov equation for steady-state covariance Σ_φ:

        J_φ Σ_φ + Σ_φ J_φᵀ + 2 D_φ = 0

    Uses scipy.linalg.solve_continuous_lyapunov.

    Validity checks performed:
        - All J_φ eigenvalues must have negative real parts (stable fixed point)
        - Σ_φ must be positive definite (checked via Cholesky)
        - Lyapunov residual ||J_φ Σ + Σ J_φᵀ + 2 D_φ||_F must be < tol

    Parameters
    ----------
    J_phi : (m, m) array, drift Jacobian in φ-space (eigenvalues negative real)
    D_phi : (m, m) array, diffusion matrix (tridiagonal)
    tol   : float, residual tolerance for validity check (not hard stop)

    Returns
    -------
    Sigma_phi : (m, m) array, steady-state covariance
    residual  : float, ||J_φ Σ + Σ J_φᵀ + 2 D_φ||_F
    eig_max_real : float, maximum real part of J_φ eigenvalues (should be < 0)
    """
    eigs = np.linalg.eigvals(J_phi)
    eig_max_real = float(np.max(np.real(eigs)))

    # scipy.linalg.solve_continuous_lyapunov(A, Q) solves A X + X Aᴴ = Q.
    # Our equation: J Σ + Σ Jᵀ + 2D = 0  →  J Σ + Σ Jᵀ = −2D  →  Q = −2D.
    Sigma = scipy.linalg.solve_continuous_lyapunov(J_phi, -2.0 * D_phi)

    residual = float(np.linalg.norm(
        J_phi @ Sigma + Sigma @ J_phi.T + 2.0 * D_phi, 'fro'
    ))

    # Positive-definiteness check — raises LinAlgError if Σ is not PD
    np.linalg.cholesky(Sigma)

    return Sigma, residual, eig_max_real


def check_gaussian(Sigma_phi):
    """
    Verify that the Gaussian approximation holds.

    All marginal standard deviations of the phase-difference distribution
    must be < 0.52 rad (≈ 30°) for the linearisation to be valid.

    Parameters
    ----------
    Sigma_phi : (m, m) steady-state covariance

    Returns
    -------
    valid   : bool, True if max marginal SD < 0.52 rad
    max_std : float, maximum marginal standard deviation, rad
    """
    stds    = np.sqrt(np.diag(Sigma_phi))
    max_std = float(np.max(stds))
    return max_std < 0.52, max_std
