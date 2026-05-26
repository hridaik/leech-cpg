"""
metrics.py — Scientific metrics for the phase-difference decomposition.

Mirrors the OU cascade metric definitions in phase-difference space.

Mask:
    M_nonlocal[i,j] = 1  if |i-j| > 1  (off-local in phase-difference index)
    M_nonlocal[i,j] = 0  otherwise      (diagonal + nearest-neighbour excluded)

Metrics:
    S_cur(g)  = ||M_nonlocal ⊙ Ω_φ(g)||_F
    S_stat(g) = ||M_nonlocal ⊙ R_φ(g)||_F

Intervention metrics (Phase 6):
    ΔΩ_φ(k) = Ω_φ(full) - Ω_φ(channel k removed)
    ΔH_φ(k) = H_φ(full) - H_φ(channel k removed)

Provides:
    - nonlocal_mask(m)
    - S_cur(Omega_phi, mask)
    - S_stat(R_phi, mask)
    - intervention_delta(full_matrix, modified_matrix)
    - classify_edges(delta_Omega_list, delta_H_list, tau)
"""

import numpy as np


def nonlocal_mask(m):
    """
    Build the (m×m) off-local mask.

    mask[i,j] = True  if |i-j| > 1
    mask[i,j] = False if |i-j| <= 1  (diagonal and nearest-neighbour)

    For an (n-1)×(n-1) phase-difference matrix, pass m = n-1.

    Returns
    -------
    mask : (m, m) bool array
    """
    i_idx, j_idx = np.indices((m, m))
    return np.abs(i_idx - j_idx) > 1


def S_cur(Omega_phi, mask):
    """
    Current-supported off-local norm: ||mask ⊙ Ω_φ||_F.

    Parameters
    ----------
    Omega_phi : (m, m) array
    mask      : (m, m) bool array from nonlocal_mask()

    Returns
    -------
    float
    """
    return np.linalg.norm(Omega_phi * mask, 'fro')


def S_stat(R_phi, mask):
    """
    Statistical off-local norm: ||mask ⊙ R_φ||_F.

    Parameters
    ----------
    R_phi : (m, m) array
    mask  : (m, m) bool array

    Returns
    -------
    float
    """
    return np.linalg.norm(R_phi * mask, 'fro')


def intervention_delta(full_matrix, modified_matrix):
    """
    Element-wise difference: full - modified.

    Used for both ΔΩ_φ(k) and ΔH_φ(k).

    Parameters
    ----------
    full_matrix     : (m, m) array, result with all channels
    modified_matrix : (m, m) array, result with one channel removed

    Returns
    -------
    delta : (m, m) array
    """
    return full_matrix - modified_matrix


def classify_edges(delta_Omega_list, delta_H_list, tau=0.05):
    """
    Classify each (i,j) edge as current-supported or coupling-supported.

    current-supported  : |ΔΩ_φ(k)[i,j]| < tau for ALL k in delta_Omega_list
    coupling-supported : |ΔH_φ(k)[i,j]| >= tau for ANY k in delta_H_list

    Parameters
    ----------
    delta_Omega_list : list of (m, m) arrays, one per channel
    delta_H_list     : list of (m, m) arrays, one per channel
    tau              : float, classification threshold

    Returns
    -------
    current_supported  : (m, m) bool array
    coupling_supported : (m, m) bool array
    """
    m = delta_Omega_list[0].shape[0]
    current_supported = np.ones((m, m), dtype=bool)
    for dO in delta_Omega_list:
        current_supported &= (np.abs(dO) < tau)

    coupling_supported = np.zeros((m, m), dtype=bool)
    for dH in delta_H_list:
        coupling_supported |= (np.abs(dH) >= tau)

    return current_supported, coupling_supported
