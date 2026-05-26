"""
phase_model.py — Stochastic phase-oscillator chain, Euler–Maruyama integrator.

Model:
    dθ_i = [ω_i + Σ_{k,j} g · C_k · sin(θ_i - θ_j + ψ_k^eff(|i-j|))] dt
           + √(2σ²) dW_i

The coupling sum runs over all (channel k, source j) pairs that connect to
oscillator i within the coupling span.

This module provides:
    - drift()         : deterministic drift vector f(θ)
    - euler_maruyama(): integrate the SDE for T seconds with step dt
    - phase_differences(): convert θ trajectory to φ = Bθ trajectory
"""

import numpy as np
from src import leech_params as lp   # noqa: F401  (imported for constants)


# ---------------------------------------------------------------------------
# Drift
# ---------------------------------------------------------------------------

def drift(theta, omega, g, C, psi, span, channel_directions, n):
    """
    Compute the deterministic drift f(θ) for all n oscillators.

    Parameters
    ----------
    theta : (n,) array of oscillator phases, rad
    omega : float or (n,) array, intrinsic angular frequencies, rad/s
    g     : float, coupling gain
    C     : dict {'ch1': float, 'ch2': float, 'ch3': float}, effective amplitudes
    psi   : dict {'ch1': float, 'ch2': float, 'ch3': float}, effective phase offsets, rad
    span  : int, coupling reach in segments
    channel_directions : dict {'ch1': 'AP'|'PA', ...}
    n     : int, number of oscillators

    Returns
    -------
    f : (n,) array, drift values rad/s
    """
    raise NotImplementedError("drift() not yet implemented — Phase 0 stub")


# ---------------------------------------------------------------------------
# Integrator
# ---------------------------------------------------------------------------

def euler_maruyama(theta0, omega, g, C, psi, span, channel_directions,
                   T_total, dt, sigma, rng=None):
    """
    Euler–Maruyama integration of the stochastic phase-oscillator chain.

    Parameters
    ----------
    theta0 : (n,) array, initial phases, rad
    omega  : float or (n,) array, intrinsic frequencies, rad/s
    g      : float, coupling gain
    C, psi : dicts as in drift()
    span   : int, coupling reach
    channel_directions : dict as in drift()
    T_total : float, total integration time, seconds
    dt      : float, time step, seconds
    sigma   : float, noise amplitude, rad/√s
    rng     : np.random.Generator or None

    Returns
    -------
    t      : (steps+1,) time array
    theta  : (steps+1, n) phase trajectory, rad
    """
    raise NotImplementedError("euler_maruyama() not yet implemented — Phase 0 stub")


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def phase_differences(theta, B):
    """
    Convert an (steps, n) phase trajectory to (steps, n-1) phase-difference
    trajectory using the finite-difference matrix B.
    """
    raise NotImplementedError("phase_differences() not yet implemented — Phase 0 stub")
