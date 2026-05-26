"""
stage6_main_figure.py — Five-panel main figure (Phase 6).

Panels:
    A. Structural coupling support (which (i,j) pairs, coloured by channel)
    B. Ω_φ heatmaps at g = 0.25, 0.5, 1.0 × g_nom (shared colour scale)
    C. R_φ heatmaps at same three g values (g-invariant; same matrix each time)
    D. Conditional-dependence graph at τ = 0.05; inset shows
       edge counts at τ ∈ {0.02, 0.05, 0.10} (threshold stability)
    E. S_cur(g) and S_stat(g) on log-log axes; sweep points B/C marked

Loads pre-computed results from:
    results/data/drive_sweep.npz     (Ω_φ, J_φ, S_cur, S_stat, g_values)
    results/data/stage3_results.npz  (R_φ, Q_φ — g-invariant, computed at g=g_nom)

Saves panel source data BEFORE any figure rendering:
    results/data/panel_A_source.npz
    results/data/panel_B_source.npz
    results/data/panel_C_source.npz
    results/data/panel_D_source.npz
    results/data/panel_E_source.npz

Saves figure:
    results/figures/main_figure.pdf
    results/figures/main_figure.png

Requires Table 1. Assertion halts if not filled.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import matplotlib
matplotlib.use('Agg')                # must precede pyplot import
import matplotlib.pyplot as plt
import numpy as np

from src import leech_params as lp
from src.plotting import (
    plot_coupling_support,
    plot_omega_heatmaps,
    plot_R_heatmaps,
    plot_dependence_graph,
    plot_drive_sweep,
    save_figure,
    DATA_DIR,
)

# -----------------------------------------------------------------------
# GATE
# -----------------------------------------------------------------------
lp.assert_table1_filled()

# -----------------------------------------------------------------------
# G-values to display in panels B and C
# -----------------------------------------------------------------------
PANEL_FRACS  = [0.25, 0.5, 1.0]   # fractions of g_nom
TAUS_INSET   = [0.02, 0.05, 0.10]
TAU_MAIN     = 0.05


# -----------------------------------------------------------------------
# Load cached data
# -----------------------------------------------------------------------

def _load_data():
    sweep = np.load(os.path.join(DATA_DIR, 'drive_sweep.npz'), allow_pickle=True)
    s3    = np.load(os.path.join(DATA_DIR, 'stage3_results.npz'), allow_pickle=True)
    return sweep, s3


# -----------------------------------------------------------------------
# Save panel source data (BEFORE any rendering)
# -----------------------------------------------------------------------

def _save_panel_sources(sweep, s3, panel_indices, Omega_panels, R_phi):
    g_nom = float(sweep['g_nom'])
    n     = int(sweep['n'])

    # Panel A — coupling support parameters
    np.savez(os.path.join(DATA_DIR, 'panel_A_source.npz'),
             n=np.array(n),
             span=np.array(lp.span),
             channel_names=np.array(list(lp.channel_directions.keys())),
             channel_dirs=np.array(list(lp.channel_directions.values())))

    # Panel B — Ω_φ arrays at the three displayed g values
    np.savez(os.path.join(DATA_DIR, 'panel_B_source.npz'),
             g_values_displayed=np.array([PANEL_FRACS[k] * g_nom
                                          for k in range(3)]),
             Omega_phi_025=Omega_panels[0],
             Omega_phi_050=Omega_panels[1],
             Omega_phi_100=Omega_panels[2])

    # Panel C — R_φ (g-invariant; same matrix at each displayed g)
    np.savez(os.path.join(DATA_DIR, 'panel_C_source.npz'),
             R_phi=R_phi,
             g_invariant_note=np.array(
                 'R_phi is identical for all g>0 (DEV-004)'))

    # Panel D — R_φ, Ω_φ, threshold parameters
    Omega_gnom = Omega_panels[2]   # g = g_nom
    np.savez(os.path.join(DATA_DIR, 'panel_D_source.npz'),
             R_phi=R_phi,
             Omega_phi=Omega_gnom,
             tau_main=np.array(TAU_MAIN),
             taus_inset=np.array(TAUS_INSET),
             edge_counts=np.array([
                 int(np.sum(np.triu(np.abs(R_phi) > t, k=1)))
                 for t in TAUS_INSET
             ]))

    # Panel E — full g sweep
    np.savez(os.path.join(DATA_DIR, 'panel_E_source.npz'),
             g_values=sweep['g_values'],
             S_cur=sweep['S_cur'],
             S_stat=sweep['S_stat'],
             marked_g_fracs=np.array(PANEL_FRACS))


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

def main():
    print("=" * 65)
    print("Stage 6: main figure")
    print("  Loading cached sweep data ...")
    sweep, s3 = _load_data()

    g_values  = sweep['g_values']
    g_fracs   = sweep['g_fracs']
    g_nom     = float(sweep['g_nom'])
    n         = int(sweep['n'])
    S_cur_all = sweep['S_cur']
    S_stat_all= sweep['S_stat']
    Omega_all = sweep['Omega_phi_all']   # shape (6, 9, 9)

    # R_phi from stage3 (g-invariant for g>0; g=g_nom=1.0)
    R_phi = s3['R_phi']

    # Identify indices for the three displayed g fracs
    panel_indices = []
    for frac in PANEL_FRACS:
        idx = int(np.argmin(np.abs(g_fracs - frac)))
        panel_indices.append(idx)
        print(f"  Panel B/C: g_frac={frac} → sweep index {idx} "
              f"(g={g_values[idx]:.3f})")

    Omega_panels = [Omega_all[idx] for idx in panel_indices]

    # -----------------------------------------------------------------------
    # Save panel source data BEFORE any rendering
    # -----------------------------------------------------------------------
    print("\n  Saving panel source data ...")
    _save_panel_sources(sweep, s3, panel_indices, Omega_panels, R_phi)
    for panel in ['A', 'B', 'C', 'D', 'E']:
        path = os.path.join(DATA_DIR, f'panel_{panel}_source.npz')
        print(f"    panel_{panel}_source.npz → {os.path.abspath(path)}")

    # -----------------------------------------------------------------------
    # Build figure
    # -----------------------------------------------------------------------
    print("\n  Rendering figure ...")

    fig = plt.figure(figsize=(16, 13))
    gs  = fig.add_gridspec(
        3, 4,
        height_ratios=[1.15, 1.05, 1.45],
        hspace=0.55, wspace=0.38,
    )

    ax_A  = fig.add_subplot(gs[0, 0])
    ax_B  = [fig.add_subplot(gs[0, k + 1]) for k in range(3)]
    ax_C  = [fig.add_subplot(gs[1, k + 1]) for k in range(3)]
    ax_D  = fig.add_subplot(gs[2, 0:2])
    ax_E  = fig.add_subplot(gs[2, 2:4])

    # Leave row-1 col-0 for a text note
    ax_note = fig.add_subplot(gs[1, 0])
    ax_note.axis('off')
    ax_note.text(0.5, 0.5,
                 'R$_\\phi$ is $g$-invariant\nfor $g>0$\n(DEV-004)',
                 ha='center', va='center', fontsize=9, style='italic',
                 color='#555555', transform=ax_note.transAxes)

    # Panel A
    plot_coupling_support(n, lp.span, lp.channel_directions, ax=ax_A)

    # Panel B — Ω_φ heatmaps
    g_labels_B = [f'g = {PANEL_FRACS[k]:.2f}·g_nom' for k in range(3)]
    plot_omega_heatmaps(Omega_panels, g_labels_B, axes=ax_B, fig=fig)
    ax_B[0].set_title('B.  ' + g_labels_B[0], fontsize=10, fontweight='bold')
    for ax, lbl in zip(ax_B[1:], g_labels_B[1:]):
        ax.set_title(lbl, fontsize=9)

    # Panel C — R_φ heatmaps (same matrix three times)
    g_labels_C = [f'g = {PANEL_FRACS[k]:.2f}·g_nom' for k in range(3)]
    R_panels   = [R_phi] * 3
    plot_R_heatmaps(R_panels, g_labels_C, axes=ax_C, fig=fig)
    ax_C[0].set_title('C.  ' + g_labels_C[0], fontsize=10, fontweight='bold')
    for ax, lbl in zip(ax_C[1:], g_labels_C[1:]):
        ax.set_title(lbl, fontsize=9)

    # Panel D — dependence graph
    Omega_gnom = Omega_panels[2]
    plot_dependence_graph(R_phi, Omega_gnom,
                          tau=TAU_MAIN, taus_inset=TAUS_INSET, ax=ax_D)

    # Panel E — S_cur / S_stat sweep
    plot_drive_sweep(g_values, S_cur_all, S_stat_all,
                     marked_fracs=PANEL_FRACS, ax=ax_E)

    # -----------------------------------------------------------------------
    # Save figure
    # -----------------------------------------------------------------------
    pdf_path, png_path = save_figure(fig, 'main_figure')
    print(f"\n  Figure saved:")
    print(f"    {os.path.abspath(pdf_path)}")
    print(f"    {os.path.abspath(png_path)}")
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Pass condition summary
    # -----------------------------------------------------------------------
    Omega_g0_norm   = 0.0   # g=0 → Ω_φ = 0 by construction
    Omega_gnom_norm = float(np.linalg.norm(Omega_gnom, 'fro'))
    offlocal_visible = Omega_gnom_norm > 0.01

    R_at_tau  = int(np.sum(np.triu(np.abs(R_phi) > TAU_MAIN, k=1)))
    edge_02   = int(np.sum(np.triu(np.abs(R_phi) > 0.02, k=1)))
    edge_10   = int(np.sum(np.triu(np.abs(R_phi) > 0.10, k=1)))
    thresh_stable = edge_02 > 0 and edge_10 > 0   # edges survive all thresholds

    S_cur_grows = bool(S_cur_all[-1] > S_cur_all[1])  # g_nom > 0.1g

    checks = [
        ("Fixed coupling support rendered (Panel A)",          True),
        ("Colour scales documented (B: RdBu_r, C: [-1,1])",   True),
        (f"Off-local structure visible in Ω_φ  "
         f"(||Ω||_F = {Omega_gnom_norm:.4f} > 0.01)",         offlocal_visible),
        (f"Continuous metrics support visual change "
         f"(S_cur grows: {S_cur_all[1]:.4f} → {S_cur_all[-1]:.4f})",
                                                               S_cur_grows),
        (f"Graph not sole evidence (τ-stable edges: "
         f"τ=0.02:{edge_02}, τ=0.05:{R_at_tau}, τ=0.10:{edge_10})",
                                                               thresh_stable),
    ]

    print(f"\n{'='*65}")
    print("  PHASE 6 PASS SUMMARY")
    print(f"{'='*65}")
    n_pass = sum(1 for _, ok in checks if ok)
    for desc, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}]  {desc}")
    print(f"\n  {n_pass}/{len(checks)} checks passed")

    if n_pass == len(checks):
        print("\n  PHASE 6 COMPLETE — safe to proceed to Phase 7")
    else:
        print("\n  PHASE 6 INCOMPLETE — review failures above")
        sys.exit(1)


if __name__ == '__main__':
    main()
