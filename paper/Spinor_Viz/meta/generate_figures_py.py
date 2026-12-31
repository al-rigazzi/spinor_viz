"""Generate figures for the spinor visualization paper.

All outputs are written to ``paper/Spinor_Viz/viz_figures/`` with a ``_py`` suffix.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from spinor_viz.core import Spinor
from spinor_viz.geometry import dihedral_geometry
from spinor_viz.visualization import (
    COLOR_BLOCH,
    COLOR_DOWN,
    COLOR_UP,
    plot_planar_chord_panel,
    plot_spinor_2d,
    plot_spinor_3d,
)

FIG_DIR = Path(__file__).resolve().parents[1] / "viz_figures"
VIEW_ANGLES_3D = (25, 15)


def _save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _clean_2d_axes(ax: plt.Axes) -> None:
    ax.set_title("")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _set_paper_fonts() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{newtxtext,newtxmath}\usepackage{bm}",
        "font.size": 11,
        "axes.titlesize": 11,
        "axes.labelsize": 11,
    })


def generate_planar_chords() -> None:
    """Generate the planar chord construction panels (Fig. 1)."""
    _set_paper_fonts()
    theta = np.deg2rad(50.0)

    fig, ax = plt.subplots(figsize=(5, 4))
    plot_planar_chord_panel(theta, ax=ax, label_angle=r"$\vartheta$")
    _save_figure(fig, FIG_DIR / "planar_chords_theta_py.png")

    # Half a turn later, cos(theta/2) becomes -sin(theta/2) and sin(theta/2) becomes cos(theta/2)
    fig, ax = plt.subplots(figsize=(5, 4))
    plot_planar_chord_panel(
        theta + np.pi,
        ax=ax,
        label_angle=r"$\vartheta+\pi$",
        chord_labels=(r"$-2\sin\frac{\vartheta}{2}$", r"$2\cos\frac{\vartheta}{2}$"),
    )
    _save_figure(fig, FIG_DIR / "planar_chords_theta_pi_py.png")


def generate_hyperchords_3d() -> None:
    """Generate the annotated 3D dihedral schematic (Fig. 2)."""
    _set_paper_fonts()
    spinor = Spinor.from_angles(theta=np.pi / 3, phi=np.pi / 4)
    geom = dihedral_geometry(spinor)
    ax = plot_spinor_3d(spinor, view_angles=VIEW_ANGLES_3D, show_legend=False, figsize=(7.5, 6.8))

    # Geometric callout labels matching Section III notation
    q = geom.shared_point
    ax.text(q[0], q[1] - 0.10, q[2] + 0.06, r"$Q$", fontsize=13, color="black", ha="center", va="bottom")

    p_up = geom.up.contact
    ax.text(p_up[0] * 1.13, p_up[1] * 1.13, -0.05, r"$P_\uparrow$", fontsize=13, color=COLOR_UP, ha="left", va="top")

    p_dn = geom.down.contact
    ax.text(p_dn[0] - 0.04, p_dn[1] + 0.06, -0.10, r"$P_\downarrow$", fontsize=13, color=COLOR_DOWN, ha="left", va="top")

    bloch = spinor.bloch_vector()
    ax.text(bloch[0] * 0.72, bloch[1] * 0.72 - 0.14, bloch[2] * 0.72 - 0.04, r"$\bm{v}$", fontsize=13, color=COLOR_BLOCH)

    up_rim = geom.up.center + geom.up.radius * (np.cos(0.95) * geom.up.hinge + np.sin(0.95) * geom.up.transverse)
    ax.text(up_rim[0], up_rim[1] + 0.09, up_rim[2] + 0.05, r"$c_\uparrow$", fontsize=13, color=COLOR_UP)

    dn_rim = geom.down.center + geom.down.radius * (np.cos(-2.65) * geom.down.hinge + np.sin(-2.65) * geom.down.transverse)
    ax.text(dn_rim[0] + 0.06, dn_rim[1] - 0.10, dn_rim[2] + 0.06, r"$c_\downarrow$", fontsize=13, color=COLOR_DOWN, ha="right", va="bottom")

    eq_pt = np.array([np.cos(-0.12 * np.pi), np.sin(-0.12 * np.pi), 0.0])
    ax.text(eq_pt[0] * 1.08, eq_pt[1] * 1.08 - 0.08, -0.05, r"$e$", fontsize=13, color="black", ha="center")

    _save_figure(ax.figure, FIG_DIR / "hyperchords_3d_py.png")


def generate_spinor_2d() -> None:
    """Generate the 2D circle and ellipse projections (Fig. 3)."""
    _set_paper_fonts()
    spinor = Spinor.from_angles(theta=np.pi / 3, phi=np.pi / 4)

    ax = plot_spinor_2d(spinor, show_ellipses=False, show_circles=True, figsize=(5.5, 5.5))
    _clean_2d_axes(ax)
    _save_figure(ax.figure, FIG_DIR / "spinor2d_circles_py.png")

    ax = plot_spinor_2d(spinor, show_ellipses=True, show_circles=False, figsize=(5.5, 5.5))
    _clean_2d_axes(ax)
    _save_figure(ax.figure, FIG_DIR / "spinor2d_ellipses_py.png")


def _render_rotation_grid(
    initial: Spinor,
    axis: np.ndarray,
    omegas: list[float],
    titles: list[str],
    out_path: Path,
    draw_ref_equator_2d: bool = False,
) -> None:
    """Render a 2x4 composite grid: 3D view (top row) and 2D circle mode (bottom row)."""
    _set_paper_fonts()
    fig = plt.figure(figsize=(13.2, 6.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0], hspace=0.06, wspace=0.04)
    eq_angles = np.linspace(0, 2 * np.pi, 120)

    for col, (omega, title) in enumerate(zip(omegas, titles)):
        rotated = initial.rotate_axis_angle(axis, omega) if omega != 0 else initial

        ax3d = fig.add_subplot(gs[0, col], projection="3d")
        plot_spinor_3d(
            rotated,
            ax=ax3d,
            view_angles=VIEW_ANGLES_3D,
            show_legend=False,
            show_axis_arrows=False,
        )
        ax3d.set_axis_off()
        ax3d.set_title(title, fontsize=13, pad=2)

        ax2d = fig.add_subplot(gs[1, col])
        if draw_ref_equator_2d:
            ax2d.plot(np.cos(eq_angles), np.sin(eq_angles), color="#B0B0B0", linestyle=":", linewidth=1.0, zorder=0)
        plot_spinor_2d(rotated, ax=ax2d, show_ellipses=False, show_circles=True)
        ax2d.set_xlim([-1.52, 1.52])
        ax2d.set_ylim([-1.52, 1.52])
        _clean_2d_axes(ax2d)

        if col == 0:
            ax2d.text(-1.66, 0.0, "2D circle\nmode", fontsize=11, rotation=90, va="center", ha="center")
            ax3d.text2D(-0.06, 0.5, "3D view", transform=ax3d.transAxes, fontsize=11, rotation=90, va="center", ha="center")

    _save_figure(fig, out_path)


def generate_anim_summaries() -> None:
    """Generate compact z-rotation (Fig. 4) and y-rotation (Fig. 5) sequences."""
    s_z = Spinor.from_angles(theta=np.pi / 3, phi=np.pi / 4)
    _render_rotation_grid(
        initial=s_z,
        axis=np.array([0.0, 0.0, 1.0]),
        omegas=[0.0, np.pi, 2 * np.pi, 3 * np.pi],
        titles=[r"(a) $\omega = 0$", r"(b) $\omega = \pi$", r"(c) $\omega = 2\pi$", r"(d) $\omega = 3\pi$"],
        out_path=FIG_DIR / "anim_z_summary_py.png",
        draw_ref_equator_2d=True,
    )

    s_y = Spinor.spin_up()
    _render_rotation_grid(
        initial=s_y,
        axis=np.array([0.0, 1.0, 0.0]),
        omegas=[0.0, np.pi / 2, np.pi, 2 * np.pi],
        titles=[
            r"(a) $\omega = 0$ ($|{\uparrow}\rangle$)",
            r"(b) $\omega = \pi/2$ ($|{+}\rangle$)",
            r"(c) $\omega = \pi$ ($|{\downarrow}\rangle$)",
            r"(d) $\omega = 2\pi$ ($-|{\uparrow}\rangle$)",
        ],
        out_path=FIG_DIR / "anim_y_summary_py.png",
        draw_ref_equator_2d=True,
    )


def main() -> None:
    generate_planar_chords()
    generate_hyperchords_3d()
    generate_spinor_2d()
    generate_anim_summaries()


if __name__ == "__main__":
    main()
