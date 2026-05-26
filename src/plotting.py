"""
plotting.py — Figure generation for the leech CPG phase model.

All figures are saved under results/figures/.
All source data for figures are saved under results/data/ before plotting.

Provides:
    - plot_coupling_support(n, span, channel_directions, ax)  : Panel A
    - plot_omega_heatmaps(Omega_list, g_labels, axes)         : Panel B
    - plot_R_heatmaps(R_list, g_labels, axes)                 : Panel C
    - plot_dependence_graph(R_phi, Omega_phi, tau, taus_inset, ax): Panel D
    - plot_drive_sweep(g_values, S_cur, S_stat, marked_fracs, ax) : Panel E
    - save_figure(fig, name)                                  : .pdf + .png
"""

import numpy as np
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec

FIGURES_DIR = os.path.join(os.path.dirname(__file__), '..', 'results', 'figures')
DATA_DIR    = os.path.join(os.path.dirname(__file__), '..', 'results', 'data')

# Consistent colors across panels
CH_COLORS = {'ch1': '#1f77b4', 'ch2': '#ff7f0e', 'ch3': '#2ca02c'}
_CMAP_DIV  = 'RdBu_r'


# -----------------------------------------------------------------------
# Panel A — Structural coupling support
# -----------------------------------------------------------------------

def plot_coupling_support(n, span, channel_directions, ax=None):
    """
    Panel A: shows which (i,j) oscillator pairs each channel connects.

    AP (ch1): source j → targets i = j+1…j+span  (i > j, lower triangle)
    PA (ch2,ch3): source j → targets i = j-1…j-span (i < j, upper triangle)

    Each channel in a distinct color; overlap between ch2 and ch3 (same
    direction/span) shown as a blended yellow-green.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(4, 4))
    else:
        fig = ax.figure

    # Build per-channel binary matrices (n × n)
    mats = {}
    for ch, direction in channel_directions.items():
        m = np.zeros((n, n), dtype=bool)
        for j in range(n):
            if direction == 'AP':
                for d in range(1, span + 1):
                    i = j + d
                    if i < n:
                        m[i, j] = True
            else:
                for d in range(1, span + 1):
                    i = j - d
                    if i >= 0:
                        m[i, j] = True
        mats[ch] = m

    # Combine into a single RGBA image: background = light grey
    img = np.full((n, n, 4), [0.93, 0.93, 0.93, 1.0])  # grey background

    # Channels drawn in order; where ch2 and ch3 overlap, blend their colors
    base_colors = {ch: mcolors.to_rgba(CH_COLORS[ch])
                   for ch in channel_directions}
    blend_count = np.zeros((n, n), dtype=int)
    color_sum   = np.zeros((n, n, 3))

    for ch, m in mats.items():
        c = np.array(base_colors[ch][:3])
        color_sum[m] += c
        blend_count[m] += 1

    connected = blend_count > 0
    img[connected, :3] = (color_sum[connected] /
                          blend_count[connected, np.newaxis])
    img[connected, 3]  = 0.85

    ax.imshow(img, origin='upper', aspect='equal')
    ax.set_xlabel('Source  j', fontsize=9)
    ax.set_ylabel('Target  i', fontsize=9)
    ax.set_title('A.  Structural coupling support', fontsize=10, fontweight='bold')

    tick_step = max(1, n // 5)
    ticks = np.arange(0, n, tick_step)
    ax.set_xticks(ticks); ax.set_xticklabels(ticks + 1, fontsize=7)
    ax.set_yticks(ticks); ax.set_yticklabels(ticks + 1, fontsize=7)

    legend_patches = [mpatches.Patch(color=CH_COLORS[ch], label=ch,
                                     alpha=0.85)
                      for ch in channel_directions]
    ax.legend(handles=legend_patches, fontsize=7, loc='upper left',
              framealpha=0.7)
    return fig, ax


# -----------------------------------------------------------------------
# Panel B — Ω_φ heatmaps (shared colour scale)
# -----------------------------------------------------------------------

def plot_omega_heatmaps(Omega_list, g_labels, axes=None, fig=None):
    """
    Panel B: three side-by-side Ω_φ heatmaps with shared diverging colour scale.

    Parameters
    ----------
    Omega_list : list of (m, m) arrays — one per sweep point
    g_labels   : list of str — label for each panel (e.g. 'g = 0.25')
    axes       : list of 3 Axes, or None
    """
    if axes is None:
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))

    vmax = max(np.abs(O).max() for O in Omega_list)
    vmax = vmax if vmax > 0 else 1.0

    ims = []
    for ax, O, label in zip(axes, Omega_list, g_labels):
        im = ax.imshow(O, cmap=_CMAP_DIV, vmin=-vmax, vmax=vmax,
                       origin='upper', aspect='equal')
        ax.set_title(label, fontsize=9)
        ax.set_xlabel('φ index', fontsize=8)
        if ax is axes[0]:
            ax.set_ylabel('φ index', fontsize=8)
        _small_ticks(ax, O.shape[0])
        ims.append(im)

    axes[0].set_title('B.  ' + g_labels[0], fontsize=10, fontweight='bold')

    if fig is not None:
        cbar = fig.colorbar(ims[-1], ax=axes.tolist() if hasattr(axes, 'tolist')
                            else list(axes),
                            shrink=0.8, pad=0.03, label='Ω_φ')
        cbar.ax.tick_params(labelsize=7)

    return fig, axes


# -----------------------------------------------------------------------
# Panel C — R_φ heatmaps (shared colour scale [-1, 1])
# -----------------------------------------------------------------------

def plot_R_heatmaps(R_list, g_labels, axes=None, fig=None):
    """
    Panel C: partial-correlation heatmaps.  R_φ is g-invariant for g > 0
    (see DEV-004), so the three panels show the same matrix — confirming
    that the topology is set by coupling structure, not wave amplitude.
    """
    if axes is None:
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))

    ims = []
    for ax, R, label in zip(axes, R_list, g_labels):
        im = ax.imshow(R, cmap=_CMAP_DIV, vmin=-1.0, vmax=1.0,
                       origin='upper', aspect='equal')
        ax.set_title(label, fontsize=9)
        ax.set_xlabel('φ index', fontsize=8)
        if ax is axes[0]:
            ax.set_ylabel('φ index', fontsize=8)
        _small_ticks(ax, R.shape[0])
        ims.append(im)

    axes[0].set_title('C.  ' + g_labels[0], fontsize=10, fontweight='bold')

    if fig is not None:
        cbar = fig.colorbar(ims[-1], ax=axes.tolist() if hasattr(axes, 'tolist')
                            else list(axes),
                            shrink=0.8, pad=0.03, label='Partial corr. R_φ')
        cbar.ax.tick_params(labelsize=7)

    return fig, axes


# -----------------------------------------------------------------------
# Panel D — Conditional-dependence graph + threshold-stability inset
# -----------------------------------------------------------------------

def plot_dependence_graph(R_phi, Omega_phi, tau=0.05, taus_inset=None, ax=None):
    """
    Panel D: network graph where edges appear where |R_φ[i,j]| > tau.

    Edge colour:
      - Local (|i−j| = 1): blue — coupling-supported nearest-neighbour
      - Nonlocal (|i−j| > 1): orange — off-local (current-supported per S_cur)

    Edge line width proportional to |R_φ[i,j]|.

    Inset: bar chart of edge count vs τ for taus_inset (onset/topology check).

    Parameters
    ----------
    R_phi      : (m, m) array
    Omega_phi  : (m, m) array — used only to annotate Ω magnitude on nonlocal edges
    tau        : float, primary display threshold
    taus_inset : list of float, thresholds for edge-count bar chart; default [0.02, 0.05, 0.10]
    """
    if taus_inset is None:
        taus_inset = [0.02, 0.05, 0.10]
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4))
    else:
        fig = ax.figure

    m = R_phi.shape[0]
    # Node positions: horizontal chain
    xs = np.arange(m, dtype=float)
    ys = np.zeros(m)

    ax.set_xlim(-0.8, m - 0.2)
    ax.set_ylim(-0.8, 0.95)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('D.  Conditional-dependence graph  (τ = {:.2f})'.format(tau),
                 fontsize=10, fontweight='bold')

    # Draw edges (arcs above the node line)
    r_max = np.abs(R_phi).max()
    lw_scale = 3.0 / r_max if r_max > 0 else 1.0

    for i in range(m):
        for j in range(i + 1, m):
            if np.abs(R_phi[i, j]) < tau:
                continue
            dist = j - i
            is_nonlocal = dist > 1
            color = '#ff7f0e' if is_nonlocal else '#1f77b4'
            lw    = float(np.abs(R_phi[i, j])) * lw_scale
            alpha = 0.55 + 0.35 * float(np.abs(R_phi[i, j])) / r_max
            rad   = 0.28 * dist if is_nonlocal else -0.25

            ax.annotate("",
                        xy=(xs[j], ys[j]), xytext=(xs[i], ys[i]),
                        arrowprops=dict(
                            arrowstyle="-",
                            color=color,
                            lw=lw,
                            alpha=alpha,
                            connectionstyle=f"arc3,rad={rad:.3f}",
                        ))

    # Draw nodes
    ax.scatter(xs, ys, s=120, zorder=5, color='#333333', edgecolors='white',
               linewidths=1.5)
    for k in range(m):
        ax.text(xs[k], ys[k] - 0.18, f'φ{k+1}', ha='center', va='top',
                fontsize=7, color='#333333')

    # Legend
    local_patch    = mpatches.Patch(color='#1f77b4',
                                     label='Local |i−j|=1\n(coupling-supported)')
    nonlocal_patch = mpatches.Patch(color='#ff7f0e',
                                     label='Non-local |i−j|>1\n(current-supported)')
    ax.legend(handles=[local_patch, nonlocal_patch], fontsize=7,
              loc='upper right', framealpha=0.7)

    # ---- Inset: edge count vs τ ----
    ax_ins = ax.inset_axes([0.00, 0.62, 0.30, 0.36])
    counts = []
    for t in taus_inset:
        upper = np.abs(R_phi)
        count = int(np.sum(np.triu(upper > t, k=1)))
        counts.append(count)
    bar_colors = ['#aec7e8', '#1f77b4', '#08306b']
    xs_bar = np.arange(len(taus_inset), dtype=float)
    ax_ins.bar(xs_bar, counts,
               color=bar_colors[:len(taus_inset)], edgecolor='white', width=0.6)
    ax_ins.set_xticks(xs_bar)
    ax_ins.set_xticklabels([f'{t:.2f}' for t in taus_inset], fontsize=6)
    ax_ins.set_xlabel('τ', fontsize=7)
    ax_ins.set_ylabel('# edges', fontsize=7)
    ax_ins.set_title('Threshold\nstability', fontsize=7)
    ax_ins.tick_params(axis='y', labelsize=6)

    return fig, ax


# -----------------------------------------------------------------------
# Panel E — S_cur(g) and S_stat(g) on log-log axes
# -----------------------------------------------------------------------

def plot_drive_sweep(g_values, S_cur_vals, S_stat_vals,
                     marked_fracs=None, ax=None):
    """
    Panel E: log-log sweep.  g=0 excluded from log axes (S_cur=0, S_stat=0).
    Marked g values correspond to the three B/C heatmap panels.

    Parameters
    ----------
    g_values     : (k,) array — all sweep g values including g=0
    S_cur_vals   : (k,) array
    S_stat_vals  : (k,) array
    marked_fracs : list of float, fractions of g_nom to mark (e.g. [0.25, 0.5, 1.0])
    """
    if marked_fracs is None:
        marked_fracs = [0.25, 0.5, 1.0]
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 4))
    else:
        fig = ax.figure

    # Exclude g=0 from log-log (undefined on log scale)
    mask = g_values > 0
    gv   = g_values[mask]
    sc   = S_cur_vals[mask]
    ss   = S_stat_vals[mask]

    ax.loglog(gv, sc,  'o-', color='#d62728', lw=1.8, ms=5, label='$S_{\\rm cur}(g)$')
    ax.loglog(gv, ss,  's--', color='#9467bd', lw=1.8, ms=5, label='$S_{\\rm stat}(g)$')

    # Mark the B/C panel g values
    g_nom = g_values.max()
    for frac in marked_fracs:
        gm = frac * g_nom
        idx = int(np.argmin(np.abs(g_values - gm)))
        if g_values[idx] > 0:
            ax.axvline(g_values[idx], color='grey', lw=0.8, ls=':', alpha=0.7)
            ax.text(g_values[idx], ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 3,
                    f'  {frac}g', fontsize=7, va='top', color='grey',
                    rotation=90)

    # Annotate S_stat flatness
    ax.text(0.97, 0.30, '$S_{\\rm stat}$ constant\n(topology onset metric)',
            transform=ax.transAxes, ha='right', fontsize=7.5,
            color='#9467bd', style='italic')

    ax.set_xlabel('Coupling gain  g', fontsize=9)
    ax.set_ylabel('Metric value', fontsize=9)
    ax.set_title('E.  Drive sweep: $S_{\\rm cur}$ and $S_{\\rm stat}$ vs g',
                 fontsize=10, fontweight='bold')
    ax.legend(fontsize=8, loc='upper left')
    ax.tick_params(labelsize=8)
    ax.grid(True, which='both', alpha=0.2)

    return fig, ax


# -----------------------------------------------------------------------
# Save helper
# -----------------------------------------------------------------------

def save_figure(fig, name):
    """
    Save fig as results/figures/<name>.pdf and results/figures/<name>.png.
    Creates the directory if it does not exist.
    """
    os.makedirs(FIGURES_DIR, exist_ok=True)
    pdf_path = os.path.join(FIGURES_DIR, name + '.pdf')
    png_path = os.path.join(FIGURES_DIR, name + '.png')
    fig.savefig(pdf_path, bbox_inches='tight', dpi=150)
    fig.savefig(png_path, bbox_inches='tight', dpi=150)
    return pdf_path, png_path


# -----------------------------------------------------------------------
# Private helpers
# -----------------------------------------------------------------------

def _small_ticks(ax, m, step=None):
    if step is None:
        step = max(1, m // 5)
    ticks = np.arange(0, m, step)
    ax.set_xticks(ticks); ax.set_xticklabels(ticks + 1, fontsize=6)
    ax.set_yticks(ticks); ax.set_yticklabels(ticks + 1, fontsize=6)
