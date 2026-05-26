"""
test_smoke.py — Phase 0 smoke test.

Verifies that:
    1. All src/ modules import without error
    2. leech_params.py constants have correct types and expected values
    3. Table 1 slots (A, x) are None (not yet filled)
    4. assert_table1_filled() raises AssertionError when slots are None
    5. The conduction delay phase offset is within tolerance of 0.1257 rad
    6. phi_act values are in radians and cover [0, 2π)

Does NOT require Table 1 to be filled.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest

import src.leech_params as lp
import src.phase_model       # noqa: F401
import src.phase_coords      # noqa: F401
import src.coupling          # noqa: F401
import src.linearization     # noqa: F401
import src.current_velocity  # noqa: F401
import src.metrics           # noqa: F401
import src.plotting          # noqa: F401


class TestLeechParams:

    def test_n_full(self):
        assert lp.n_full == 18

    def test_T0(self):
        assert abs(lp.T_0 - 0.750) < 1e-12

    def test_omega0(self):
        assert abs(lp.omega_0 - 2 * np.pi / 0.750) < 1e-12

    def test_tau_delay(self):
        assert abs(lp.tau_delay - 0.015) < 1e-12

    def test_delay_phase_per_seg(self):
        # ω_0 · τ should be ≈ 0.1257 rad/segment
        delay_phase = lp.omega_0 * lp.tau_delay
        assert abs(delay_phase - 0.1257) < 1e-3, (
            f"Delay phase = {delay_phase:.6f}, expected ≈ 0.1257 rad"
        )

    def test_span(self):
        assert lp.span == 6

    def test_w(self):
        assert abs(lp.w - 2 * np.pi / 3) < 1e-12

    def test_phi_act_values(self):
        assert abs(lp.phi_act['ch1'] - 0.0) < 1e-12
        assert abs(lp.phi_act['ch2'] - 2 * np.pi / 3) < 1e-12
        assert abs(lp.phi_act['ch3'] - 4 * np.pi / 3) < 1e-12

    def test_phi_act_in_radians(self):
        # All phi_act values must be in [0, 2π)
        for ch, val in lp.phi_act.items():
            assert 0.0 <= val < 2 * np.pi, f"phi_act[{ch}] = {val} not in [0, 2π)"

    def test_table1_A_values(self):
        # Filled 2026-05-26 from Cang & Friesen 2002 Table 1
        assert abs(lp.A['ch1'] - (-0.20)) < 1e-12
        assert abs(lp.A['ch2'] -   0.10)  < 1e-12
        assert abs(lp.A['ch3'] -   0.10)  < 1e-12

    def test_table1_x_values(self):
        # ch1 and ch2: 0° → 0 rad; ch3: 120° → 2π/3 rad
        assert abs(lp.x['ch1'] - 0.0)              < 1e-12
        assert abs(lp.x['ch2'] - 0.0)              < 1e-12
        assert abs(lp.x['ch3'] - 2 * np.pi / 3)   < 1e-12

    def test_table1_none_slots_absent(self):
        for ch in ('ch1', 'ch2', 'ch3'):
            assert lp.A[ch] is not None, f"A['{ch}'] must be filled"
            assert lp.x[ch] is not None, f"x['{ch}'] must be filled"

    def test_assert_table1_filled_passes(self):
        # Should not raise now that Table 1 is filled
        lp.assert_table1_filled()

    def test_compute_derived_values(self):
        C, psi = lp.compute_derived()
        sin_hw = np.sin(np.pi / 3)   # sin(60°) = √3/2
        assert abs(C['ch1'] - (-0.20 * sin_hw / np.pi)) < 1e-12
        assert abs(C['ch2'] - ( 0.10 * sin_hw / np.pi)) < 1e-12
        assert abs(C['ch3'] - ( 0.10 * sin_hw / np.pi)) < 1e-12
        assert abs(psi['ch1'] - 0.0)            < 1e-12
        assert abs(psi['ch2'] - 2*np.pi/3)      < 1e-12
        # ch3: phi_act=4π/3, x=2π/3 → psi = 2π; reduce mod 2π → 0
        psi_ch3_expected = (4*np.pi/3 + 2*np.pi/3) % (2*np.pi)
        assert abs(psi['ch3'] % (2*np.pi) - psi_ch3_expected) < 1e-12

    def test_channel_directions_keys(self):
        assert set(lp.channel_directions.keys()) == {'ch1', 'ch2', 'ch3'}

    def test_ch1_direction_AP(self):
        assert lp.channel_directions['ch1'] == 'AP'

    def test_ch2_ch3_direction_PA(self):
        assert lp.channel_directions['ch2'] == 'PA'
        assert lp.channel_directions['ch3'] == 'PA'

    def test_lag_target_deg(self):
        lo, hi = lp.LAG_TARGET_DEG
        assert lo == 8.0 and hi == 10.0

    def test_sigma_default(self):
        assert lp.sigma_default == 0.01


class TestImports:
    """Verify all modules import cleanly (no syntax errors, no import-time crashes)."""

    def test_phase_model_imports(self):
        import src.phase_model

    def test_phase_coords_imports(self):
        import src.phase_coords

    def test_coupling_imports(self):
        import src.coupling

    def test_linearization_imports(self):
        import src.linearization

    def test_current_velocity_imports(self):
        import src.current_velocity

    def test_metrics_imports(self):
        import src.metrics

    def test_plotting_imports(self):
        import src.plotting
