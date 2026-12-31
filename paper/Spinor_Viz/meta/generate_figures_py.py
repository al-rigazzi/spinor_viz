"""Generate figures for the spinor visualization paper.

All outputs are written to ``paper/Spinor_Viz/viz_figures/`` with a ``_py`` suffix.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np

from spinor_viz.core import Spinor
from spinor_viz.geometry import dihedral_geometry
from spinor_viz.visualization import (
    COLOR_BLOCH,
    COLOR_DOWN,
    COLOR_UP,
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


def _draw_planar_chord_arrow(
    ax: plt.Axes,
    start: np.ndarray,
    end: np.ndarray,
    color: str,
    negative: bool = False,
) -> None:
    linestyle = "--" if negative else "-"
    ax.plot([start[0], end[0]], [start[1], end[1]], color=color, linestyle=linestyle, linewidth=2.0)
    if negative:
        radius = float(np.linalg.norm(end - start)) * 0.03
        ax.add_patch(Circle(end, radius, facecolor=color, edgecolor=color, zorder=4))
    else:
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops=dict(arrowstyle="->", color=color, linewidth=2.0),
        )


def _render_planar_chord_panel(
    angle: float,
    ax: plt.Axes,
    label_angle: str,
    blue_label: str,
    red_label: str,
    blue_negative: bool = False,
    red_negative: bool = False,
    blue_offset: tuple[float, float] = (-0.28, 0.14),
    red_offset: tuple[float, float] = (0.14, 0.12),
) -> None:
    """Draw a planar half-angle chord panel with verified signed chord lengths.

    Note: Kept local to the paper figure script so PR #17 stays scoped to
    ``paper/Spinor_Viz/`` while ``spinor_viz.visualization.plot_planar_chord_panel``
    is fixed separately.
    """
    R = 1.0
    corner_size = 0.08
    arc_r = 0.25
    angles = np.linspace(0.0, 2.0 * np.pi, 200)

    p_minus = np.array([-R, 0.0])
    p_plus = np.array([R, 0.0])
    q_pt = R * np.array([np.cos(angle), np.sin(angle)])

    # Verify geometric chord lengths against 2|cos(angle/2)| and 2|sin(angle/2)|
    blue_signed = 2.0 * np.cos(angle / 2.0)
    red_signed = 2.0 * np.sin(angle / 2.0)
    assert np.isclose(np.linalg.norm(q_pt - p_minus), abs(blue_signed), atol=1e-12)
    assert np.isclose(np.linalg.norm(q_pt - p_plus), abs(red_signed), atol=1e-12)
    assert (blue_signed < 0.0) == blue_negative
    assert (red_signed < 0.0) == red_negative

    color_cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
    blue = color_cycle[0] if color_cycle else "tab:blue"
    red = color_cycle[1] if len(color_cycle) > 1 else "tab:red"

    ax.plot(R * np.cos(angles), R * np.sin(angles), "k", linewidth=1.5)
    ax.plot([p_minus[0], p_plus[0]], [p_minus[1], p_plus[1]], "k-", linewidth=1.0)
    ax.plot([-q_pt[0], q_pt[0]], [-q_pt[1], q_pt[1]], "k:", linewidth=1.2)

    _draw_planar_chord_arrow(ax, q_pt, p_minus, blue, negative=blue_negative)
    _draw_planar_chord_arrow(ax, q_pt, p_plus, red, negative=red_negative)
    ax.plot(0.0, 0.0, "ko", markersize=4, markerfacecolor="w", zorder=5)

    ax.text(p_minus[0] - 0.12, p_minus[1] + 0.06, r"$P_-$", fontsize=11, ha="right", va="bottom")
    ax.text(p_plus[0] + 0.08, p_plus[1] + 0.06, r"$P_+$", fontsize=11, ha="left", va="bottom")
    q_label_pos = q_pt * 1.15
    ax.text(q_label_pos[0], q_label_pos[1], r"$Q$", fontsize=11, ha="center", va="center")

    mid_blue = 0.5 * (p_minus + q_pt)
    ax.text(
        mid_blue[0] + blue_offset[0],
        mid_blue[1] + blue_offset[1],
        blue_label,
        fontsize=10.5,
        color=blue,
        ha="center",
        va="center",
    )
    mid_red = 0.5 * (p_plus + q_pt)
    ax.text(
        mid_red[0] + red_offset[0],
        mid_red[1] + red_offset[1],
        red_label,
        fontsize=10.5,
        color=red,
        ha="center",
        va="center",
    )

    v1 = (p_minus - q_pt) / np.linalg.norm(p_minus - q_pt)
    v2 = (p_plus - q_pt) / np.linalg.norm(p_plus - q_pt)
    c1 = q_pt + corner_size * v1
    c2 = q_pt + corner_size * v2
    cm = q_pt + corner_size * (v1 + v2)
    ax.plot([c1[0], cm[0]], [c1[1], cm[1]], "k", linewidth=1.0)
    ax.plot([c2[0], cm[0]], [c2[1], cm[1]], "k", linewidth=1.0)

    arc_angles = np.linspace(0.0, angle, 80)
    ax.plot(arc_r * np.cos(arc_angles), arc_r * np.sin(arc_angles), "k", linewidth=1.0)
    ax.text(
        arc_r * 1.65 * np.cos(angle / 2.0),
        arc_r * 1.65 * np.sin(angle / 2.0),
        label_angle,
        fontsize=11.5,
        ha="center",
        va="center",
    )

    ax.axis([-1.5 * R, 1.5 * R, -1.45 * R, 1.45 * R])
    ax.axis("off")
    ax.set_aspect("equal")


def generate_planar_chords() -> None:
    """Generate the planar chord construction panels (Fig. 1)."""
    _set_paper_fonts()
    theta = np.deg2rad(50.0)

    fig, ax = plt.subplots(figsize=(5, 4))
    _render_planar_chord_panel(
        theta,
        ax=ax,
        label_angle=r"$\vartheta$",
        blue_label=r"$2\cos\frac{\vartheta}{2}$",
        red_label=r"$2\sin\frac{\vartheta}{2}$",
        blue_negative=False,
        red_negative=False,
        blue_offset=(-0.22, 0.16),
        red_offset=(0.36, 0.12),
    )
    _save_figure(fig, FIG_DIR / "planar_chords_theta_py.png")

    fig, ax = plt.subplots(figsize=(5, 4))
    _render_planar_chord_panel(
        theta + np.pi,
        ax=ax,
        label_angle=r"$\vartheta+\pi$",
        blue_label=r"$-2\sin\frac{\vartheta}{2}$",
        red_label=r"$2\cos\frac{\vartheta}{2}$",
        blue_negative=True,
        red_negative=False,
        blue_offset=(-0.34, -0.14),
        red_offset=(0.14, -0.22),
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
