"""
phase_coords.py — Phase-difference coordinate machinery.

Implements the transformation φ = Bθ where B is the (n-1)×n finite-difference
matrix:
    B_{k,k}   = -1
    B_{k,k+1} = +1    (k = 0, ..., n-2, 0-indexed)

so φ_k = θ_{k+1} - θ_k.

Provides:
    - make_B(n)               : finite-difference matrix
    - make_B_pinv(B)          : right pseudoinverse B⁺  (B B⁺ = I_{n-1})
    - diffusion_phi(sigma, n) : D_φ = σ² B Bᵀ  (tridiagonal, NOT diagonal)
"""

import numpy as np


def make_B(n):
    """
    Construct the (n-1)×n finite-difference matrix B.

    B_{k,k} = -1, B_{k,k+1} = +1  (0-indexed; k = 0 … n-2).
    φ = Bθ gives φ_k = θ_{k+1} - θ_k.

    Returns
    -------
    B : (n-1, n) array
    """
    B = np.zeros((n - 1, n))
    for k in range(n - 1):
        B[k, k]     = -1.0
        B[k, k + 1] =  1.0
    return B


def make_B_pinv(B):
    """
    Compute the right pseudoinverse B⁺ of B via numpy.linalg.pinv.

    Satisfies B B⁺ = I_{n-1} to within numerical precision (~1e-14).
    Explicitly verified in stage2_coord_check.py.

    Returns
    -------
    B_pinv : (n, n-1) array
    """
    return np.linalg.pinv(B)


def diffusion_phi(sigma, n):
    """
    Compute D_φ = σ² B Bᵀ in phase-difference coordinates.

    D_φ is the (n-1)×(n-1) tridiagonal matrix:
        diagonal     = 2σ²
        off-diagonal = -σ²

    D_φ is NOT diagonal. This must be verified before any Lyapunov solve
    (a diagonal D_φ signals a coordinate error; see AGENTS.md failure modes).

    Parameters
    ----------
    sigma : float, noise amplitude, rad/√s
    n     : int, number of oscillators (D_φ is (n-1)×(n-1))

    Returns
    -------
    D_phi : (n-1, n-1) array
    """
    B = make_B(n)
    return sigma ** 2 * (B @ B.T)
