"""
stage9_sensory_feedback.py — VSR sensory feedback (Phase 9 — OPTIONAL).

DO NOT BEGIN WITHOUT EXPLICIT SUPERVISOR APPROVAL.

Add ventral stretch receptor (VSR) feedback following Cang & Friesen 2002.
VSR PRC and coupling strength read from the paper's sensory model equations.

Primary test:   full model (central CPG + VSR) produces ~20°/segment phase lag
Secondary test: Ω_φ larger with VSR than without; increase decomposes into
                central and reafferent components

Requires Table 1 AND explicit approval. Both guards are active.

CHECKPOINT required before any execution — see AGENTS.md.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from src import leech_params as lp

# -----------------------------------------------------------------------
# GATE 1: halt immediately if Table 1 values are not populated.
# -----------------------------------------------------------------------
lp.assert_table1_filled()

# -----------------------------------------------------------------------
# GATE 2: explicit approval required for Phase 9.
# -----------------------------------------------------------------------
_PHASE9_APPROVED = False   # set to True only after supervisor go-ahead
assert _PHASE9_APPROVED, (
    "Phase 9 (VSR sensory feedback) requires explicit supervisor approval. "
    "Set _PHASE9_APPROVED = True in this file only after receiving go-ahead."
)


def main():
    raise NotImplementedError("stage9_sensory_feedback.py not yet implemented — Phase 9")


if __name__ == '__main__':
    main()
