"""
coupling.py — Averaged coupling functions for the Cang–Friesen phase model.

Implements:
    H_k(Δφ, d) = C_k · sin(Δφ + ψ_k^eff(d))

where:
    C_k         = A_k · sin(w/2) / π        (effective amplitude)
    ψ_k^eff(d)  = ψ_k + ω_0 · d · τ_delay  (phase offset with conduction delay)
    Δφ          = θ_i - θ_j                  (phase difference at fixed point)

The coupling matrix K has entries K_{ij}^(k) = g · C_k for all (i,j) connected
by channel k within span. K is a structural amplitude matrix; it is NOT the
drift Jacobian J_φ in phase-difference coordinates.

Channel directions (from leech_params.channel_directions):
    'AP' — anterior-to-posterior: source j couples to targets i = j+1, …, j+span
    'PA' — posterior-to-anterior: source j couples to targets i = j-1, …, j-span

In all cases distance d = |i - j| and Δφ = θ_i − θ_j.

Provides:
    - coupling_amplitude(A_k, w)
    - psi_eff(psi_k, d, omega_0, tau)
    - H(delta_phi, C_k, psi_eff_d)
    - build_coupling_matrix(n, g, C, psi, span, channel_directions, omega_0, tau)
    - full_drift(theta, n, omega, g, C, psi, span, channel_directions, omega_0, tau)
    - jacobian_theta(theta_star, n, g, C, psi, span, channel_directions, omega_0, tau)
"""

import numpy as np


def coupling_amplitude(A_k, w):
    """
    Compute effective coupling amplitude C_k = A_k · sin(w/2) / π.

    For w = 2π/3 (120°): sin(w/2) = sin(π/3) = √3/2 ≈ 0.8660.

    Parameters
    ----------
    A_k : float, raw PRC amplitude (Table 1)
    w   : float, activity window width, rad

    Returns
    -------
    float
    """
    return A_k * np.sin(w / 2.0) / np.pi


def psi_eff(psi_k, d, omega_0, tau):
    """
    Effective coupling phase offset for coupling over d segments.

    ψ_k^eff(d) = ψ_k + ω_0 · d · τ

    Conduction delay absorbed as phase offset (ODE, not DDE).

    Parameters
    ----------
    psi_k   : float, base phase offset ψ_k = φ_act_k + x_k, rad
    d       : int, coupling distance in segments
    omega_0 : float, intrinsic angular frequency, rad/s
    tau     : float, conduction delay per segment, s

    Returns
    -------
    float
    """
    return psi_k + omega_0 * d * tau


def H(delta_phi, C_k, psi_eff_d):
    """
    Averaged coupling contribution from one source–target pair via channel k.

    H = C_k · sin(Δφ + ψ_k^eff(d))

    Parameters
    ----------
    delta_phi : float or array, θ_i − θ_j, rad
    C_k       : float, effective amplitude
    psi_eff_d : float, ψ_k^eff(d) including conduction delay, rad

    Returns
    -------
    float or array
    """
    return C_k * np.sin(delta_phi + psi_eff_d)


def build_coupling_matrix(n, g, C, psi, span, channel_directions, omega_0, tau):
    """
    Build the structural coupling amplitude matrix K of shape (n, n).

    K[i, j] = sum over channels k that connect j → i: g · C_k

    Phase offsets (ψ_k^eff) are NOT included; K carries only amplitudes.
    K is used for the critical cross-check ||J_φ − K_φ||_F / ||K_φ||_F > 0.1.

    Parameters
    ----------
    n                 : int, number of oscillators
    g                 : float, coupling gain
    C                 : dict {'ch1': float, ...}, effective amplitudes
    psi               : dict {'ch1': float, ...}, base phase offsets (unused here)
    span              : int, coupling reach in segments
    channel_directions: dict {'ch1': 'AP'|'PA', ...}
    omega_0, tau      : floats (unused here; present for uniform interface)

    Returns
    -------
    K : (n, n) array
    """
    K = np.zeros((n, n))
    for ch, direction in channel_directions.items():
        for j in range(n):
            if direction == 'AP':                  # source j → targets i > j
                for d in range(1, span + 1):
                    i = j + d
                    if i < n:
                        K[i, j] += g * C[ch]
            else:                                  # 'PA': source j → targets i < j
                for d in range(1, span + 1):
                    i = j - d
                    if i >= 0:
                        K[i, j] += g * C[ch]
    return K


def full_drift(theta, n, omega, g, C, psi, span, channel_directions, omega_0, tau):
    """
    Compute deterministic drift f(θ) for all n oscillators.

    f_i(θ) = ω_i + Σ_{k,j} g · C_k · sin(θ_i − θ_j + ψ_k^eff(|i−j|))

    Parameters
    ----------
    theta             : (n,) array, oscillator phases, rad
    n                 : int, number of oscillators
    omega             : float or (n,) array, intrinsic frequencies, rad/s
    g                 : float, coupling gain
    C, psi            : dicts keyed by channel name
    span              : int
    channel_directions: dict
    omega_0, tau      : floats, for ψ_k^eff computation

    Returns
    -------
    f : (n,) array, rad/s
    """
    if np.isscalar(omega):
        f = np.full(n, float(omega))
    else:
        f = np.array(omega, dtype=float)

    for ch, direction in channel_directions.items():
        for j in range(n):
            if direction == 'AP':
                for d in range(1, span + 1):
                    i = j + d
                    if i < n:
                        pe    = psi_eff(psi[ch], d, omega_0, tau)
                        dphi  = theta[i] - theta[j]
                        f[i] += g * C[ch] * np.sin(dphi + pe)
            else:                          # 'PA'
                for d in range(1, span + 1):
                    i = j - d
                    if i >= 0:
                        pe    = psi_eff(psi[ch], d, omega_0, tau)
                        dphi  = theta[i] - theta[j]
                        f[i] += g * C[ch] * np.sin(dphi + pe)
    return f


def jacobian_theta(theta_star, n, g, C, psi, span, channel_directions, omega_0, tau):
    """
    Analytic Jacobian J_θ of the coupling drift at the fixed point θ*.

    For each connected pair (source j, target i) via channel k at distance d:

        ∂f_i/∂θ_i  +=  g · C_k · cos(θ*_i − θ*_j + ψ_k^eff(d))
        ∂f_i/∂θ_j  -=  g · C_k · cos(θ*_i − θ*_j + ψ_k^eff(d))

    The intrinsic frequency ω does not contribute off-diagonal entries.

    This is the θ-space Jacobian.  Transform to φ-space via
    J_φ = B J_θ B⁺  (linearization.jacobian_phi).

    Parameters
    ----------
    theta_star        : (n,) array, fixed-point phases (from φ* reconstruction)
    n                 : int
    g                 : float, coupling gain
    C, psi            : dicts
    span              : int
    channel_directions: dict
    omega_0, tau      : floats

    Returns
    -------
    J : (n, n) array
    """
    J = np.zeros((n, n))
    for ch, direction in channel_directions.items():
        for j in range(n):
            if direction == 'AP':
                for d in range(1, span + 1):
                    i = j + d
                    if i < n:
                        pe   = psi_eff(psi[ch], d, omega_0, tau)
                        dphi = theta_star[i] - theta_star[j]
                        c    = g * C[ch] * np.cos(dphi + pe)
                        J[i, i] += c
                        J[i, j] -= c
            else:                          # 'PA'
                for d in range(1, span + 1):
                    i = j - d
                    if i >= 0:
                        pe   = psi_eff(psi[ch], d, omega_0, tau)
                        dphi = theta_star[i] - theta_star[j]
                        c    = g * C[ch] * np.cos(dphi + pe)
                        J[i, i] += c
                        J[i, j] -= c
    return J
