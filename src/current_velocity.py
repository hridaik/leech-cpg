"""
current_velocity.py — Current-velocity Jacobian and partial correlations.

Implements the current-velocity identity in phase-difference coordinates:

    J_φ + D_φ Q_φ = Ω_φ

where:
    Q_φ = Σ_φ⁻¹  (precision matrix)
    Ω_φ = J_φ + D_φ Q_φ   (current-velocity Jacobian, antisymmetric at fixed point)

Sign convention note: the probability current J(x) = (J_φ + D_φ Q_φ) x · p_st,
so the current-velocity Jacobian carries a PLUS sign. A minus-sign formula would
give a non-antisymmetric matrix and would not vanish for a gradient (detailed-balance)
system. See DEVIATIONS.md and CONTEXT.md for the derivation.

The identity is exact when the math is correct; verifying it is a
sanity check, not a scientific result.

Partial correlations R_φ are derived from Q_φ:
    R_φ[i,j] = -Q_φ[i,j] / sqrt(Q_φ[i,i] · Q_φ[j,j])   for i≠j
    R_φ[i,i] = 1

Provides:
    - precision_matrix(Sigma_phi)
    - current_velocity_jacobian(J_phi, D_phi, Q_phi)
    - partial_correlations(Q_phi)
    - check_identity(J_phi, D_phi, Q_phi, Omega_phi)
"""

import numpy as np


def precision_matrix(Sigma_phi):
    """
    Compute Q_φ = Σ_φ⁻¹.

    First verifies positive definiteness via Cholesky decomposition —
    raises numpy.linalg.LinAlgError if Σ_φ is not positive definite.

    Parameters
    ----------
    Sigma_phi : (m, m) steady-state covariance

    Returns
    -------
    Q_phi : (m, m) array
    """
    np.linalg.cholesky(Sigma_phi)   # raises if not PD
    return np.linalg.inv(Sigma_phi)


def current_velocity_jacobian(J_phi, D_phi, Q_phi):
    """
    Compute Ω_φ = J_φ + D_φ Q_φ.

    All matrices are (m×m) where m = n-1. D_φ is the tridiagonal
    diffusion matrix (not a scalar multiple of identity).

    Parameters
    ----------
    J_phi : (m, m) array
    D_phi : (m, m) array
    Q_phi : (m, m) array

    Returns
    -------
    Omega_phi : (m, m) array
    """
    return J_phi + D_phi @ Q_phi


def partial_correlations(Q_phi):
    """
    Compute partial correlation matrix R_φ from the precision matrix Q_φ.

    R_φ[i,j] = -Q_φ[i,j] / sqrt(Q_φ[i,i] · Q_φ[j,j])   for i≠j
    R_φ[i,i] = 1

    Parameters
    ----------
    Q_phi : (m, m) array

    Returns
    -------
    R_phi : (m, m) array
    """
    m = Q_phi.shape[0]
    diag_sqrt = np.sqrt(np.diag(Q_phi))          # (m,) vector
    R = -Q_phi / np.outer(diag_sqrt, diag_sqrt)  # off-diagonal formula
    np.fill_diagonal(R, 1.0)
    return R


def check_identity(J_phi, D_phi, Q_phi, Omega_phi):
    """
    Verify the current-velocity identity:

        ||J_φ + D_φ Q_φ - Ω_φ||_F

    Should be at numerical precision (< 1e-10 for Phase 1; < 1e-6
    normalized for Phase 3).

    Parameters
    ----------
    J_phi, D_phi, Q_phi, Omega_phi : (m, m) arrays

    Returns
    -------
    residual : float, ||J_φ + D_φ Q_φ - Ω_φ||_F
    """
    return np.linalg.norm(J_phi + D_phi @ Q_phi - Omega_phi, 'fro')
