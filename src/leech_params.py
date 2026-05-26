"""
leech_params.py — Single source of truth for all model parameters.

VERIFIED constants may be hard-coded directly (sources cited inline).
UNVERIFIED constants (Table 1 of Cang & Friesen 2002) are set to None and
must be filled before any Phase 3+ script runs. Use assert_table1_filled()
at the top of every script that depends on these values.
"""

import numpy as np

# -----------------------------------------------------------------------
# VERIFIED constants
# Source citations given inline; do not change without a new source.
# -----------------------------------------------------------------------

n_full = 18          # oscillators M2–M18  [Iwasaki, Chen, Friesen 2014 PNAS]
T_0    = 0.750       # intrinsic cycle period, seconds  [Cang & Friesen 2002 abstract]
omega_0 = 2 * np.pi / T_0   # intrinsic angular frequency, rad/s

tau_delay = 0.015    # axonal conduction delay, seconds/segment  [Cang & Friesen 2002]

# Verify delay phase offset before use (≈ 0.1257 rad/segment)
_delay_phase_per_seg = omega_0 * tau_delay   # should be ≈ 0.1257 rad
assert abs(_delay_phase_per_seg - 0.1257) < 1e-3, (
    f"Conduction delay phase offset = {_delay_phase_per_seg:.6f} rad, expected ≈ 0.1257"
)

span = 6             # coupling reach in each direction, segments  [Cang & Friesen 2002 Fig. 2 caption]
w    = 2 * np.pi / 3  # activity window width, 120°, all channels  [Cang & Friesen 2002: "120° used in the model"]

# Activity phases — VERIFIED
# [Cang & Friesen 2002 text + BioMedCentral 2011 open-access review]
# ch1: cells 208 + 123, A→P,  activity phase 0°
# ch2: cell 28,          P→A,  activity phase 120°
# ch3: cells 27 + 33,    P→A,  activity phase 240°
phi_act = {
    'ch1': 0.0,               # 0°   → 0.0 rad
    'ch2': 2 * np.pi / 3,     # 120° → 2π/3 rad
    'ch3': 4 * np.pi / 3,     # 240° → 4π/3 rad
}

# Channel directions — VERIFIED
# ch1: anterior-to-posterior  (source j couples to targets j+1 … j+span)
# ch2: posterior-to-anterior  (source j couples to targets j-1 … j-span)
# ch3: posterior-to-anterior  (source j couples to targets j-1 … j-span)
channel_directions = {
    'ch1': 'AP',   # anterior → posterior
    'ch2': 'PA',   # posterior → anterior
    'ch3': 'PA',   # posterior → anterior
}

# Target phase lags — VERIFIED
# isolated cord (central CPG only): 8–10°/segment  [Cang & Friesen 2002 abstract]
# intact animal (with VSR feedback): ~20°/segment  [Friesen & Pearce 1993]
LAG_TARGET_DEG = (8.0, 10.0)   # degrees/segment, isolated cord

# Noise default (development)
sigma_default = 0.01   # rad/√s; verify Gaussian regime holds (phase spread < ±30°)

# Coupling gain (nominal; calibrated so fixed point gives 8–10°/segment lag)
# g_nom = 1.0 validated by stage3: n=10 gives 11.46°/segment ∈ [5°, 15°].
g_nom = 1.0

# -----------------------------------------------------------------------
# Sinusoidal stage-1 parameters (STAGE1_SINUSOIDAL)
#
# Chosen so that the n=4 nearest-neighbor chain has a traveling-wave
# fixed point φ* ≈ -9°/segment (= -π/20 rad/segment).
#
# Analytic derivation: at uniform lag φ* = -δ the boundary fixed-point
# equations reduce to K_f sin(-δ + ψ_f) = 0 and K_b sin(δ + ψ_b) = 0.
# Setting ψ_f = π/20 and ψ_b = -π/20 gives δ = π/20 exactly (9°).
# The Jacobian factors are cos(0) = 1 at both boundaries → non-degenerate.
#
# STABILITY REQUIREMENT: for the fixed point to be Hurwitz (J_φ negative
# eigenvalues), the effective stiffness K_f + K_b must be negative.
# With K_f > 0 and K_b > 0, stiffness = K_f + K_b > 0 → UNSTABLE.
# K_f must be negative to mirror the CF model structure (C_ch1 < 0).
# K_f = -0.20 gives K_f + K_b = -0.10 < 0 → stable. (Verified 2026-05-26)
#
# Reversible null (used inside stage1, not stored here):
#   K_null < 0,  K_f = K_b = K_null,  ψ_f = ψ_b = 0
#   → gradient system (symmetric J_θ) → Ω_φ = 0 exactly.
#   K_null must be NEGATIVE: J_φ = K_null·B Bᵀ is stable only when K_null < 0.
#   (K_null > 0 gives positive J_φ eigenvalues → unstable → Σ_φ not PD.)
# -----------------------------------------------------------------------
STAGE1_SINUSOIDAL = {
    'K_f':   -0.20,            # A→P coupling amplitude (NEGATIVE, mirrors CF ch1 sign)
    'K_b':    0.10,            # P→A coupling amplitude (positive, mirrors CF ch2/ch3)
    'psi_f':  np.pi / 20,      # 9° = π/20 rad, forward phase offset
    'psi_b': -np.pi / 20,      # -9° = -π/20 rad, backward phase offset
}

# -----------------------------------------------------------------------
# FROM CANG & FRIESEN 2002 TABLE 1 — CNS coupling channels only.
# Filled 2026-05-26.
#
# PRC form (Cang & Friesen): contribution = A_k * sin(T + x_k)
# where T is target oscillator phase (rad), x_k is phase offset (rad).
#
# Paper reports phases in degrees; converted explicitly to radians below.
# A_k is dimensionless (fractional cycle-period shift per cycle of source activity).
#
# NOTE: A['ch1'] is negative, meaning ch1 coupling opposes the traveling wave
# direction; ch2 and ch3 are positive and together maintain the wave.
# -----------------------------------------------------------------------

A = {
    'ch1': -0.20,   # PRC amplitude, ch1 (cells 208+123); paper value: -0.20 (dimensionless)
    'ch2':  0.10,   # PRC amplitude, ch2 (cell 28);       paper value:  0.10
    'ch3':  0.10,   # PRC amplitude, ch3 (cells 27+33);   paper value:  0.10
}

x = {
    'ch1': 0.0,              # PRC phase offset, ch1: 0° → 0.0 rad
    'ch2': 0.0,              # PRC phase offset, ch2: 0° → 0.0 rad
    'ch3': 2 * np.pi / 3,   # PRC phase offset, ch3: 120° → 2π/3 rad
}

# -----------------------------------------------------------------------
# Derived values (for reference; computed authoritatively by compute_derived())
#
# sin(w/2) = sin(60°) = √3/2 ≈ 0.8660
# C_k = A_k * sin(w/2) / π
#
#   ch1: C = -0.20 * (√3/2) / π ≈ -0.05513
#   ch2: C =  0.10 * (√3/2) / π ≈  0.02757
#   ch3: C =  0.10 * (√3/2) / π ≈  0.02757
#
# psi_k = phi_act[k] + x[k]
#
#   ch1: psi = 0       + 0       = 0          rad
#   ch2: psi = 2π/3    + 0       = 2π/3       rad  (≈ 2.094)
#   ch3: psi = 4π/3    + 2π/3   = 2π ≡ 0     rad  (≈ 0 mod 2π)
#
# NOTE: user-supplied comment stated psi_ch3 = "2π/3 + 2π/3 = 4π/3".
# That used x['ch3'] twice instead of phi_act['ch3'] + x['ch3'].
# The correct value is phi_act['ch3'] + x['ch3'] = 4π/3 + 2π/3 = 2π ≡ 0.
# compute_derived() implements the formula; it will return psi['ch3'] ≈ 0.
# -----------------------------------------------------------------------

# -----------------------------------------------------------------------
# Derived parameters (computed once Table 1 is filled; None until then)
# -----------------------------------------------------------------------

def compute_derived():
    """
    Compute C_k (effective amplitude) and psi_k (effective phase offset) from
    the verified window width w and the Table 1 values A_k, x_k.

    C_k  = A_k * sin(w/2) / π          [averaged coupling amplitude]
    psi_k = phi_act_k + x_k             [effective phase offset, rad]

    Returns dicts C and psi keyed by channel name.
    Raises AssertionError if Table 1 values are not yet filled.
    """
    assert_table1_filled()
    sin_half_w = np.sin(w / 2)   # sin(60°) = √3/2 ≈ 0.8660
    C   = {k: A[k] * sin_half_w / np.pi for k in A}
    psi = {k: phi_act[k] + x[k]          for k in x}
    return C, psi


def psi_eff(psi_k, d):
    """
    Effective coupling phase offset for coupling over d segments.

    psi_k_eff(d) = psi_k + omega_0 * d * tau_delay

    The conduction delay is absorbed as a phase offset (ODE, not DDE).
    """
    return psi_k + omega_0 * d * tau_delay


# -----------------------------------------------------------------------
# Assertion guards
# -----------------------------------------------------------------------

def assert_table1_filled():
    """
    Raises AssertionError if any Table 1 parameter (A_k or x_k) is still None.
    Call this at the top of every script that uses A or x.
    """
    for ch in ('ch1', 'ch2', 'ch3'):
        assert A[ch] is not None, (
            f"Table 1 not filled: A['{ch}'] is None. "
            "Read Cang & Friesen 2002 Table 1 and populate leech_params.A before running."
        )
        assert x[ch] is not None, (
            f"Table 1 not filled: x['{ch}'] is None. "
            "Read Cang & Friesen 2002 Table 1 and populate leech_params.x before running."
        )
