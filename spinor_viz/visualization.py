"""
Visualization utilities for spinors.

This module provides 2D and 3D plotting functions for visualizing spinors
using the dihedral representation, with both static matplotlib plots and
interactive Plotly visualizations.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle, Polygon, Wedge
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Line3D, Poly3DCollection
import plotly.graph_objects as go
from typing import Callable, Optional, Sequence, Tuple, Union

from spinor_viz.core import (
    Spinor,
    spinor_rotation,
    spinor_to_bloch_vector,
    normalize,
    rotate_vector_around_axis,
)
from spinor_viz.geometry import DihedralFace, dihedral_geometry
from spinor_viz.compton import compton_momenta
from spinor_viz.dirac import dirac_bilinears, rest_motion, spinor_triad
from spinor_viz.lorentz import lorentz_screw, screw_matrix, spin_frame
from spinor_viz.networks import breaking_points, link_strength, linked_sets, simplex_outcomes
from spinor_viz.momentum import (
    null_momentum,
    pole_weights,
    split_momentum,
    splitting_surface,
)
from spinor_viz.pairs import axis_spinors, light_pair, pair_components, spin_direction, triplet_points

# Colorblind-friendly palette (Wong palette)
# https://www.nature.com/articles/nmeth.1618
COLOR_UP = '#009E73'      # Teal/bluish-green for c_up
COLOR_DOWN = '#E69F00'    # Orange for c_down
COLOR_REAL = '#0072B2'    # Blue for the real part
COLOR_IMAG = '#D55E00'    # Vermillion for the imaginary part
COLOR_BLOCH = '#CC79A7'   # Reddish-purple for Bloch vector

# The two null momenta, and the two terms of the propagator
COLOR_NULL = ('#0072B2', '#D55E00')
COLOR_POLES = ('#009E73', '#CC79A7')
COLOR_SURFACE = '#8C8C8C'
COLOR_RINGS = ('#0072B2', '#D55E00', '#009E73')
COLOR_FLOW = '#0072B2'    # Lines along which light rays move
COLOR_FIXED = '#D55E00'   # Light rays that stay in place

# Line widths
LINEWIDTH_UP = 3.0        # Thicker for c_up
LINEWIDTH_DOWN = 1.5      # Thinner for c_down

# Opacity of whatever lies below the xy-plane. Dashing is not used for this:
# it already marks negative real and imaginary parts.
ALPHA_BELOW = 0.25


def _add_static_legend_3d(
    ax: 'Axes3D',
    show_rotation_axis: bool = False,
    show_contacts: bool = True,
    show_components: bool = True
) -> None:
    """
    Add static legend entries for the plottable entities in 3D spinor plots.

    This creates invisible dummy plot elements with labels, so the legend does
    not change when a face disappears during an animation.

    Parameters
    ----------
    ax : Axes3D
        The 3D axes to add legend entries to.
    show_rotation_axis : bool
        Whether to include the rotation axis entry.
    show_contacts : bool
        Whether to include the shared point and the equator points.
    show_components : bool
        Whether to include the real and imaginary parts of the markers.
    """
    ax.plot([], [], [], 'k', linewidth=1.5, label='Equator')

    if show_rotation_axis:
        ax.plot([], [], [], 'g:', linewidth=2, label='Rotation axis')

    if show_contacts:
        ax.scatter([], [], [], color='black', s=50, label='Shared point')
        ax.scatter([], [], [], color=COLOR_UP, s=50, label='Upper equator point', marker="^")
        ax.scatter([], [], [], color=COLOR_DOWN, s=50, label='Lower equator point', marker="v")

    ax.plot([], [], [], color=COLOR_UP, linewidth=LINEWIDTH_UP, label='Upper dihedral face (↑) and marker')
    ax.plot([], [], [], color=COLOR_DOWN, linewidth=LINEWIDTH_DOWN, label='Lower dihedral face (↓) and marker')
    ax.plot([], [], [], 'k', linewidth=1, marker='o', markerfacecolor='white',
            markersize=5, label='Hinge (phase zero at the dot)')

    if show_components:
        ax.plot([], [], [], color=COLOR_REAL, linewidth=2, label='Real part (dashed if negative)')
        ax.plot([], [], [], color=COLOR_IMAG, linewidth=2, label='Imaginary part (dashed if negative)')

    ax.plot([], [], [], color=COLOR_BLOCH, linewidth=2, label='Bloch vector')

    ax.plot([], [], [], color='gray', linewidth=2, alpha=ALPHA_BELOW,
            label='Faded: below the xy-plane')


def _split_at_plane(points: np.ndarray, tol: float = 1e-9) -> list:
    """
    Split a 3D polyline into its parts above and below the xy-plane.

    Returns ``(points, alpha)`` pairs, with the part below first so that it is
    drawn underneath. Points of the other part are replaced by NaN, which
    leaves a gap when plotted.
    """
    z = points[:, 2]
    parts = []
    if np.any(z < -tol):
        parts.append((np.where((z <= tol)[:, None], points, np.nan), ALPHA_BELOW))
    if np.any(z > tol) or not parts:
        parts.append((np.where((z >= -tol)[:, None], points, np.nan), 1.0))
    return parts


def _segment_alpha(start: np.ndarray, end: np.ndarray, tol: float = 1e-9) -> float:
    """Opacity of a segment inside a face, faded when it dips below the plane."""
    return ALPHA_BELOW if min(start[2], end[2]) < -tol else 1.0


def _marker_segments(face: DihedralFace) -> list:
    """
    Split a face into the line segments drawn inside its circle.

    Returns ``(start, end, kind, value)`` tuples in 3D. ``value`` is the signed
    length relative to the radius; ``kind`` is ``"hinge"``, ``"real"``,
    ``"imag"`` or ``"marker"``. The real and imaginary parts are the legs of a
    right triangle whose hypotenuse is the marker.
    """
    span = face.radius * face.hinge
    segments = [(face.center - span, face.center + span, 'hinge', 1.0)]
    if face.visible:
        segments += [
            (face.center, face.marker_corner, 'real', np.cos(face.marker_angle)),
            (face.marker_corner, face.marker_tip, 'imag', np.sin(face.marker_angle)),
            (face.center, face.marker_tip, 'marker', 1.0),
        ]
    return segments


def _meridian_points(up_and_eq: np.ndarray, n_points: int = 50) -> np.ndarray:
    """Generate points along a meridian passing through a point on the equator."""
    radius = np.linalg.norm(up_and_eq)
    if radius < 1e-10:
        return np.zeros((n_points, 3))

    vec = up_and_eq / radius
    ortho_vec = np.array([-vec[1], vec[0], 0])

    rot_degrees = np.linspace(0, 360, n_points)
    meridian_pts = rotate_vector_around_axis(
        np.tile(vec, (n_points, 1)),
        ortho_vec,
        rot_degrees
    ) * radius

    return meridian_pts


def plot_spinor_3d(
    spinor: Union[Spinor, np.ndarray],
    ax: Optional[Axes3D] = None,
    view_angles: Tuple[float, float] = (30, 45),
    show_rotation_axis: Optional[np.ndarray] = None,
    figsize: Tuple[int, int] = (10, 10),
    show_legend: bool = True,
    show_axis_arrows: bool = True,
    placement: str = 'offset',
    show_components: bool = True,
    **kwargs
) -> Axes3D:
    """
    Create a 3D visualization of a spinor using the dihedral representation.

    The visualization shows:
    - Equator circle (black)
    - Upper dihedral face (circle, bluish-green)
    - Lower dihedral face (circle, orange)
    - Hinge diameter of each face (black, open dot at the zero of the phase)
    - Phase marker of each face (arrow in the face color)
    - Real and imaginary parts of the marker (blue and vermillion)
    - Bloch vector (reddish-purple arrow from the origin)

    The marker makes the angle ``arg(component)`` with the hinge, so ψ and -ψ
    share both circles and differ by a half-turn of both markers.

    Anything below the xy-plane is faded. Offset faces never go below it;
    each central face lies half above and half below.

    Parameters
    ----------
    spinor : Spinor or np.ndarray
        The spinor to visualize.
    ax : Axes3D, optional
        Existing 3D axes to plot on. If None, creates new figure.
    view_angles : Tuple[float, float]
        (elevation, azimuth) viewing angles in degrees.
    show_rotation_axis : np.ndarray, optional
        If provided, shows this rotation axis as a green dotted line.
    figsize : Tuple[int, int]
        Figure size if creating new figure.
    show_legend : bool
        If True (default), shows the legend in the lower right corner.
    show_axis_arrows : bool
        If True, draws coordinate axes as arrows with arrowheads at +1.
    placement : {'offset', 'central'}
        ``'offset'`` (default) draws faces whose areas encode the Born weights;
        ``'central'`` draws great circles through the center. See
        :func:`~spinor_viz.geometry.dihedral_geometry`.
    show_components : bool
        If True (default), draws the real and imaginary parts of each marker,
        solid when positive and dashed when negative.
    **kwargs
        Additional keyword arguments for customization.

    Returns
    -------
    Axes3D
        The matplotlib 3D axes with the plot.

    Examples
    --------
    >>> from spinor_viz import Spinor, plot_spinor_3d
    >>> s = Spinor.from_angles(np.pi/3, np.pi/4)
    >>> plot_spinor_3d(s)
    """
    if isinstance(spinor, Spinor):
        s = spinor.components
    else:
        s = np.asarray(spinor).flatten()

    if ax is None:
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection='3d')

    geometry = dihedral_geometry(s, placement)
    sphere_radius = geometry.sphere_radius
    up, down = geometry.up, geometry.down

    # Equator circle
    angles = np.linspace(0, 2 * np.pi, 100)
    ax.plot(sphere_radius * np.cos(angles), sphere_radius * np.sin(angles),
            np.zeros_like(angles), 'k', linewidth=1.5)

    # Show rotation axis if provided
    if show_rotation_axis is not None:
        rot_axis = normalize(show_rotation_axis)
        factor = np.linalg.norm(s) * 1.1 / 2
        ax.plot(*np.array([np.zeros(3), factor * rot_axis]).T, 'g:', linewidth=2)

    if up.visible and down.visible and placement == 'offset':
        # Key points
        ax.scatter(*geometry.shared_point, color='black', s=50, zorder=5)
        ax.scatter(*up.contact, color=COLOR_UP, s=100, zorder=5, marker="^")
        ax.scatter(*down.contact, color=COLOR_DOWN, s=100, zorder=5, marker="v")

        # Meridian
        for part, alpha in _split_at_plane(_meridian_points(up.contact)):
            meridian_plot, = ax.plot(*part.T, 'c', linewidth=1, alpha=alpha)
            meridian_plot.set_dashes([1, 5])

    if up.visible:
        _draw_face_3d(ax, up, COLOR_UP, LINEWIDTH_UP, show_components)
    if down.visible:
        _draw_face_3d(ax, down, COLOR_DOWN, LINEWIDTH_DOWN, show_components)

    # Bloch vector
    vec = np.real(spinor_to_bloch_vector(s))
    ax.quiver(0, 0, 0, vec[1], vec[2], vec[3], color=COLOR_BLOCH, arrow_length_ratio=0.1,
              linewidth=2, alpha=_segment_alpha(np.zeros(3), vec[1:]))

    # Formatting - axes from -1 to 1, no ticks
    ax.set_xlim([-1, 1])
    ax.set_ylim([-1, 1])
    # Offset faces lie in Z >= 0; great circles need the whole sphere
    z_min = 0 if placement == 'offset' else -1
    ax.set_zlim([z_min, 1])
    ax.set_xlabel('X', labelpad=-12)
    ax.set_ylabel('Y', labelpad=-12)
    ax.set_zlabel('Z', labelpad=-17)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    # Ensure axis labels remain visible
    ax.xaxis.label.set_visible(True)
    ax.yaxis.label.set_visible(True)
    ax.zaxis.label.set_visible(True)
    ax.view_init(elev=view_angles[0], azim=view_angles[1])
    ax.set_box_aspect([1, 1, (1 - z_min) / 2])

    # Remove grids on planes but keep axis lines
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor('none')
    ax.yaxis.pane.set_edgecolor('none')
    ax.zaxis.pane.set_edgecolor('none')
    ax.grid(False)

    # Draw axis arrows if requested
    if show_axis_arrows:
        # Hide default axes completely
        ax.set_axis_off()

        arrow_color = 'gray'
        arrow_alpha = 0.7
        # Axes start at the corner (-1, -1, z_min)
        ax.quiver(-1, -1, z_min, 2, 0, 0, color=arrow_color, alpha=arrow_alpha,
                  arrow_length_ratio=0.05, linewidth=1.5)
        ax.text(1, -1, z_min + 0.15, 'X', color=arrow_color, fontsize=10, ha='center', va='top')
        ax.quiver(-1, -1, z_min, 0, 2, 0, color=arrow_color, alpha=arrow_alpha,
                  arrow_length_ratio=0.05, linewidth=1.5)
        ax.text(-1, 1, z_min + 0.15, 'Y', color=arrow_color, fontsize=10, ha='center', va='top')
        ax.quiver(-1, -1, z_min, 0, 0, 1 - z_min, color=arrow_color, alpha=arrow_alpha,
                  arrow_length_ratio=0.1, linewidth=1.5)
        ax.text(-1, -1, 1.15, 'Z', color=arrow_color, fontsize=10, ha='center', va='top')

    # Add static legend entries and show legend outside plot (to the right)
    if show_legend:
        _add_static_legend_3d(
            ax,
            show_rotation_axis=show_rotation_axis is not None,
            show_contacts=placement == 'offset',
            show_components=show_components,
        )
        ax.legend(loc='center left', bbox_to_anchor=(1.05, 0.5), framealpha=0.9)

    return ax


def _draw_face_3d(
    ax: Axes3D,
    face: DihedralFace,
    color: str,
    linewidth: float,
    show_components: bool
) -> None:
    """Draw one dihedral face: circle, hinge diameter, components and marker."""
    for part, alpha in _split_at_plane(face.circle()):
        ax.plot(*part.T, color=color, linewidth=linewidth, alpha=alpha)
    for start, end, kind, value in _marker_segments(face):
        if abs(value) < 1e-8:
            continue
        alpha = _segment_alpha(start, end)
        line = np.array([start, end]).T
        if kind == 'hinge':
            ax.plot(*line, 'k', linewidth=1)
            ax.scatter(*end, facecolor='white', edgecolor='black', s=20)
        elif kind == 'marker':
            ax.quiver(*start, *(end - start), color=color, linewidth=2.5,
                      arrow_length_ratio=0.2, alpha=alpha)
        elif show_components:
            ax.plot(*line, color=COLOR_REAL if kind == 'real' else COLOR_IMAG,
                    linestyle='-' if value > 0 else '--', linewidth=2, alpha=alpha)


def plot_spinor_2d(
    spinor: Union[Spinor, np.ndarray],
    ax: Optional[plt.Axes] = None,
    show_ellipses: bool = True,
    show_circles: bool = False,
    figsize: Tuple[int, int] = (8, 8),
    placement: str = 'offset',
    show_components: bool = True,
    **kwargs
) -> plt.Axes:
    """
    Create a 2D projection visualization of a spinor.

    Projects the 3D dihedral faces onto the xy-plane. Markers follow the same
    rule as in :func:`plot_spinor_3d`.

    Parameters
    ----------
    spinor : Spinor or np.ndarray
        The spinor to visualize.
    ax : plt.Axes, optional
        Existing axes to plot on. If None, creates new figure.
    show_ellipses : bool
        If True (default), draws the faces as they project onto the plane.
    show_circles : bool
        If True, draws the faces laid flat, as tangent circles with their true
        radii. The two flags are independent: for the circles alone, also pass
        ``show_ellipses=False``.
    figsize : Tuple[int, int]
        Figure size if creating new figure.
    placement : {'offset', 'central'}
        Face placement, as in :func:`plot_spinor_3d`. ``'central'`` cannot be
        combined with ``show_circles``.
    show_components : bool
        If True (default), draws the real and imaginary parts of each marker.
    **kwargs
        Additional customization options.

    Returns
    -------
    plt.Axes
        The matplotlib axes with the plot.
    """
    if isinstance(spinor, Spinor):
        s = spinor.components
    else:
        s = np.asarray(spinor).flatten()

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    if show_circles and placement != 'offset':
        raise ValueError(
            "show_circles needs placement='offset': central faces are both "
            "great circles, so undistorted they coincide"
        )

    geometry = dihedral_geometry(s, placement)
    sphere_radius = geometry.sphere_radius
    up, down = geometry.up, geometry.down
    faces = [(up, COLOR_UP, LINEWIDTH_UP, '^', 1), (down, COLOR_DOWN, LINEWIDTH_DOWN, 'v', -1)]

    if show_ellipses:
        angles = np.linspace(0, 2 * np.pi, 100)
        ax.plot(sphere_radius * np.cos(angles), sphere_radius * np.sin(angles),
                'k', linewidth=1.5)

        if up.visible and down.visible and placement == 'offset':
            ax.scatter(*geometry.shared_point[:2], color='black', s=25, zorder=5)
            ax.scatter(*up.contact[:2], color=COLOR_UP, s=50, zorder=5, marker='^')
            ax.scatter(*down.contact[:2], color=COLOR_DOWN, s=50, zorder=5, marker='v')

            # Meridian projection
            meridian_pts = _meridian_points(up.contact)
            ax.plot(meridian_pts[:, 0], meridian_pts[:, 1], 'c:', linewidth=0.1)

        for face, color, linewidth, _, _ in faces:
            if face.visible:
                _draw_face_2d(ax, face, lambda p: p[..., :2], color, linewidth,
                              show_components)

    if show_circles:
        # Lay each face flat, keeping it tangent to the other at the projection
        # of the shared point. The hinge is horizontal, so it keeps its direction.
        radial = np.array([np.cos(geometry.phi), np.sin(geometry.phi)])
        for face, color, linewidth, symbol, side in faces:
            if not face.visible:
                continue
            center = geometry.shared_point[:2] + side * face.radius * radial

            def lay_flat(points, face=face, center=center):
                offset = points - face.center
                return (center + np.outer(offset @ face.hinge, face.hinge[:2])
                        - np.outer(offset @ face.transverse, radial))

            _draw_face_2d(ax, face, lay_flat, color, linewidth, show_components)
            ax.scatter(*(center + side * face.radius * radial), color=color,
                       s=50, zorder=5, marker=symbol)

    # Formatting
    ax.set_aspect('equal')
    ax.set_xlim([-sphere_radius * 1.3, sphere_radius * 1.3])
    ax.set_ylim([-sphere_radius * 1.3, sphere_radius * 1.3])
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title('Dihedral representation, projected onto the xy-plane')

    return ax


def _draw_face_2d(
    ax: plt.Axes,
    face: DihedralFace,
    project: Callable[[np.ndarray], np.ndarray],
    color: str,
    linewidth: float,
    show_components: bool
) -> None:
    """Draw one dihedral face in the plane, mapping 3D points by ``project``."""
    for part, alpha in _split_at_plane(face.circle()):
        ax.plot(*project(part).T, color=color, linewidth=linewidth, alpha=alpha)
    for start, end, kind, value in _marker_segments(face):
        if abs(value) < 1e-8:
            continue
        alpha = _segment_alpha(start, end)
        start, end = project(np.array([start, end]))
        line = np.array([start, end]).T
        if kind == 'hinge':
            ax.plot(*line, 'k', linewidth=1)
            ax.scatter(*end, facecolor='white', edgecolor='black', s=20, zorder=5)
        elif kind == 'marker':
            ax.annotate('', xy=end, xytext=start, zorder=6,
                        arrowprops=dict(arrowstyle='-|>', color=color, lw=2.5, alpha=alpha,
                                        shrinkA=0, shrinkB=0))
        elif show_components:
            ax.plot(*line, color=COLOR_REAL if kind == 'real' else COLOR_IMAG,
                    linestyle='-' if value > 0 else '--', linewidth=2, alpha=alpha)


def plot_complex(
    c: complex,
    ax: Optional[plt.Axes] = None,
    active: bool = True,
    figsize: Tuple[int, int] = (6, 6)
) -> plt.Axes:
    """
    Visualize a complex number as a point on a circle with arrows.

    Shows the complex number's decomposition into parallel and
    perpendicular components.

    Parameters
    ----------
    c : complex
        The complex number to visualize.
    ax : plt.Axes, optional
        Existing axes to plot on. If None, creates new figure.
    active : bool
        Controls arrow direction convention.
    figsize : Tuple[int, int]
        Figure size if creating new figure.

    Returns
    -------
    plt.Axes
        The matplotlib axes with the plot.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    r = abs(c) / 2
    alpha = np.angle(c)

    # Circle
    pts = 100
    angles = np.linspace(0, 2 * np.pi, pts)
    circle = r * np.column_stack([np.cos(angles), np.sin(angles)])
    ax.plot(circle[:, 0], circle[:, 1], 'k:', linewidth=1)

    # Diameter
    diameter = r * np.array([[-1, 1], [0, 0]])
    ax.plot(diameter[0], diameter[1], 'k:', linewidth=1)

    # Rotated diameter
    rot_matrix = np.array([
        [np.cos(2 * alpha), -np.sin(2 * alpha)],
        [np.sin(2 * alpha), np.cos(2 * alpha)]
    ])
    rot_diameter = rot_matrix @ diameter

    # Arrow styles based on angle
    blue_solid = -np.pi/2 < alpha < np.pi/2
    red_solid = not (-np.pi < alpha < 0)

    # Blue arrow (parallel component)
    if active:
        blue_start = np.array([rot_diameter[0, 0], rot_diameter[1, 0]])
        blue_end = np.array([diameter[0, 1], diameter[1, 1]])
    else:
        blue_start = np.array([diameter[0, 0], diameter[1, 0]])
        blue_end = np.array([rot_diameter[0, 1], rot_diameter[1, 1]])

    _draw_labeled_arrow(ax, blue_start, blue_end, COLOR_REAL,
                       '$2u_\\parallel$', solid=blue_solid, is_real=True)

    # Imaginary arrow (perpendicular component)
    if active:
        imag_start = np.array([rot_diameter[0, 0], rot_diameter[1, 0]])
        imag_end = np.array([diameter[0, 0], diameter[1, 0]])
    else:
        imag_start = np.array([diameter[0, 0], diameter[1, 0]])
        imag_end = np.array([rot_diameter[0, 0], rot_diameter[1, 0]])

    _draw_labeled_arrow(ax, imag_start, imag_end, COLOR_IMAG,
                       '$2u_\\perp$', solid=red_solid, is_real=False)

    # u vector
    ax.annotate('', xy=(rot_diameter[0, 0], rot_diameter[1, 0]),
                xytext=(0, 0),
                arrowprops=dict(arrowstyle='->', color='black', lw=2))
    ax.text(rot_diameter[0, 0] * 0.6, rot_diameter[1, 0] * 0.6 + r * 0.15,
            '$\\mathbf{u}$', fontsize=12)

    # Formatting
    ax.set_aspect('equal')
    ax.set_xlim([-1.1 * r, 1.1 * r])
    ax.set_ylim([-1.1 * r, 1.1 * r])
    ax.axhline(0, color='gray', linewidth=0.5)
    ax.axvline(0, color='gray', linewidth=0.5)
    ax.set_xticks([-r, r])
    ax.set_yticks([-r, r])
    ax.set_xticklabels(['$-u$', '$u$'])
    ax.set_yticklabels(['$-u$', '$u$'])
    ax.set_xlabel('$x$')
    ax.set_ylabel('$y$')

    return ax


def _planar_arrow(
    ax: plt.Axes,
    start: np.ndarray,
    end: np.ndarray,
    color: Union[Tuple[float, float, float], str],
    linestyle: str,
    head_style: str
) -> None:
    ax.plot([start[0], end[0]], [start[1], end[1]], color=color, linestyle=linestyle, linewidth=2)
    if head_style == "ellipse":
        radius = np.linalg.norm(end - start) * 0.02
        ax.add_patch(Circle(end, radius, facecolor=color, edgecolor=color))
    else:
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops=dict(arrowstyle="->", color=color, linewidth=2)
        )


def plot_planar_chord_panel(
    angle: float,
    ax: Optional[plt.Axes] = None,
    label_angle: str = r"$\vartheta$",
    chord_labels: Tuple[str, str] = (r"$2\cos\frac{\vartheta}{2}$", r"$2\sin\frac{\vartheta}{2}$"),
    label_offsets: Tuple[float, float] = (0.08, 0.12),
    font_sizes: Tuple[int, int, int] = (12, 11, 12)
) -> plt.Axes:
    """Plot the two chords from Q at the given angle to the ends of the diameter.

    The chord to P₋ (first color) stands for 2 cos(angle/2) and the chord to P₊
    (second color) for 2 sin(angle/2). A chord is dashed and ends in a dot where
    its value is negative. ``chord_labels`` are the texts of the two chords.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))

    title_size, label_size, angle_size = font_sizes
    R = 1.0
    corner_size = 0.08
    arc_r = 0.25
    pts = 100
    angles = np.linspace(0, 2 * np.pi, pts)

    A = np.array([-R, 0.0])
    B = np.array([R, 0.0])
    Q = R * np.array([np.cos(angle), np.sin(angle)])

    color_cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
    blue = color_cycle[0] if color_cycle else "tab:blue"
    red = color_cycle[1] if len(color_cycle) > 1 else "tab:red"

    ax.plot(R * np.cos(angles), R * np.sin(angles), "k", linewidth=1.5)
    ax.plot([A[0], B[0]], [A[1], B[1]], "k-", linewidth=1)

    d1 = R * np.array([np.cos(angle), np.sin(angle)])
    d2 = -d1
    ax.plot([d2[0], d1[0]], [d2[1], d1[1]], "k:", linewidth=1.2)

    for end, value, color, label in (
        (A, np.cos(angle / 2), blue, chord_labels[0]),
        (B, np.sin(angle / 2), red, chord_labels[1]),
    ):
        negative = value < -1e-12
        _planar_arrow(ax, Q, end, color, "--" if negative else "-", "ellipse" if negative else "plain")
        # The label goes on the outer side of the chord, and outside the circle if there is no room
        middle = (Q + end) / 2
        distance = np.linalg.norm(middle)
        outward = middle / distance if distance > 1e-9 else np.array([0.0, 1.0])
        position = outward * (distance + 0.2 if distance < 0.6 else 1.3)
        ax.text(position[0], position[1], label, fontsize=label_size - 1, color=color, ha="center", va="center")

    ax.plot(0, 0, "ko", markersize=4, markerfacecolor="w")

    ax.text(A[0] - 0.12, A[1] + label_offsets[0], r"$P_-$", fontsize=label_size, ha="right")
    ax.text(B[0] + 0.08, B[1] + label_offsets[0], r"$P_+$", fontsize=label_size)
    ax.text(*(Q * (1 + label_offsets[1])), r"$Q$", fontsize=label_size, ha="center", va="center")

    v1 = (A - Q) / np.linalg.norm(A - Q)
    v2 = (B - Q) / np.linalg.norm(B - Q)
    corner1 = Q + corner_size * v1
    corner2 = Q + corner_size * v2
    corner_mid = Q + corner_size * (v1 + v2)
    ax.plot([corner1[0], corner_mid[0]], [corner1[1], corner_mid[1]], "k", linewidth=1)
    ax.plot([corner2[0], corner_mid[0]], [corner2[1], corner_mid[1]], "k", linewidth=1)

    arc_angles = np.linspace(0, angle, 50)
    ax.plot(arc_r * np.cos(arc_angles), arc_r * np.sin(arc_angles), "k", linewidth=1)
    ax.text(arc_r * 1.6 * np.cos(angle / 2), arc_r * 1.6 * np.sin(angle / 2),
            label_angle, fontsize=angle_size)

    ax.axis([-1.5 * R, 1.5 * R, -1.5 * R, 1.5 * R])
    ax.axis("off")
    ax.set_aspect("equal")
    if title_size > 0:
        ax.set_title("", fontsize=title_size)

    return ax


def plot_planar_chords_combined(
    theta: float = np.deg2rad(50.0),
    figsize: Tuple[int, int] = (10, 4)
) -> Tuple[plt.Figure, np.ndarray]:
    """Generate the two-panel planar chord construction figure."""
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    plot_planar_chord_panel(theta, ax=axes[0], label_angle=r"$\vartheta$")
    # Half a turn later, cos(ϑ/2) becomes -sin(ϑ/2) and sin(ϑ/2) becomes cos(ϑ/2)
    plot_planar_chord_panel(theta + np.pi, ax=axes[1], label_angle=r"$\vartheta+\pi$",
                            chord_labels=(r"$-2\sin\frac{\vartheta}{2}$", r"$2\cos\frac{\vartheta}{2}$"))
    fig.tight_layout()
    return fig, axes


def _draw_labeled_arrow(
    ax: plt.Axes,
    start: np.ndarray,
    end: np.ndarray,
    color: str,
    label: str,
    solid: bool = True,
    is_real: bool = True
) -> None:
    """Draw an arrow with a label.

    Real part arrows get arrowheads, imaginary part arrows do not.
    Solid=True for positive, solid=False for negative.
    """
    direction = end - start
    if np.linalg.norm(direction) < 1e-10:
        return

    linestyle = '-' if solid else '--'
    # Arrowhead only for real part
    head_style = '->' if is_real else '-'

    ax.annotate('', xy=end, xytext=start,
                arrowprops=dict(arrowstyle=head_style, color=color,
                               linestyle=linestyle, lw=2))

    mid = (start + end) / 2 + 0.05 * np.array([1, 0])
    ax.text(mid[0], mid[1], label, fontsize=10, color=color)


def create_interactive_3d(
    spinor: Union[Spinor, np.ndarray],
    show_rotation_axis: Optional[np.ndarray] = None,
    width: int = 700,
    height: int = 700,
    show_legend: bool = True,
    placement: str = 'offset',
    show_components: bool = True
) -> go.Figure:
    """
    Create an interactive 3D Plotly visualization of a spinor.

    Parameters
    ----------
    spinor : Spinor or np.ndarray
        The spinor to visualize.
    show_rotation_axis : np.ndarray, optional
        If provided, shows this rotation axis.
    width, height : int
        Figure dimensions in pixels.
    show_legend : bool
        If True (default), shows the legend on the right side.
    placement : {'offset', 'central'}
        Face placement, as in :func:`plot_spinor_3d`.
    show_components : bool
        If True (default), draws the real and imaginary parts of each marker.

    Returns
    -------
    go.Figure
        Interactive Plotly figure.
    """
    if isinstance(spinor, Spinor):
        s = spinor.components
    else:
        s = np.asarray(spinor).flatten()

    geometry = dihedral_geometry(s, placement)
    sphere_radius = geometry.sphere_radius
    up, down = geometry.up, geometry.down

    fig = go.Figure()

    def add_line(points: np.ndarray, name: str, showlegend: bool = True,
                 opacity: float = 1.0, **line) -> None:
        points = np.asarray(points)
        fig.add_trace(go.Scatter3d(
            x=points[:, 0], y=points[:, 1], z=points[:, 2],
            mode='lines', line=line, name=name, showlegend=showlegend, opacity=opacity
        ))

    def add_point(point: np.ndarray, name: str, color: str, symbol: str = 'circle',
                  size: int = 8, showlegend: bool = True, opacity: float = 1.0) -> None:
        fig.add_trace(go.Scatter3d(
            x=[point[0]], y=[point[1]], z=[point[2]],
            mode='markers', marker=dict(size=size, color=color, symbol=symbol),
            name=name, showlegend=showlegend, opacity=opacity
        ))

    # Equator circle
    angles = np.linspace(0, 2 * np.pi, 100)
    add_line(sphere_radius * np.column_stack([np.cos(angles), np.sin(angles), np.zeros(100)]),
             'Equator', color='black', width=3)

    # Faces with their hinge, phase marker and components
    for face, label, color, line_width in (
        (up, 'Upper dihedral face (↑)', COLOR_UP, 6),
        (down, 'Lower dihedral face (↓)', COLOR_DOWN, 3),
    ):
        if not face.visible:
            continue
        for part, alpha in _split_at_plane(face.circle()):
            add_line(part, label, showlegend=alpha == 1.0, opacity=alpha,
                     color=color, width=line_width)
        for start, end, kind, value in _marker_segments(face):
            if abs(value) < 1e-8:
                continue
            alpha = _segment_alpha(start, end)
            if kind == 'hinge':
                add_line([start, end], 'Hinge', showlegend=False, color='black', width=2)
                add_point(end, 'Phase zero', 'black', 'circle-open', 4, showlegend=False)
            elif kind == 'marker':
                add_line([start, end], f'{label} marker', opacity=alpha, color=color, width=8)
                add_point(end, f'{label} marker tip', color, 'diamond', 5, showlegend=False, opacity=alpha)
            elif show_components:
                add_line([start, end], 'Real part' if kind == 'real' else 'Imaginary part',
                         showlegend=False, opacity=alpha, width=4,
                         color=COLOR_REAL if kind == 'real' else COLOR_IMAG,
                         dash='solid' if value > 0 else 'dash')

    # Key points
    if up.visible and down.visible and placement == 'offset':
        add_point(geometry.shared_point, 'Shared point', 'black')
        add_point(up.contact, 'Upper equator point', COLOR_UP, 'diamond')
        add_point(down.contact, 'Lower equator point', COLOR_DOWN, 'square')

    # Bloch vector
    vec = np.real(spinor_to_bloch_vector(s))
    fig.add_trace(go.Cone(
        x=[0], y=[0], z=[0],
        u=[vec[1]], v=[vec[2]], w=[vec[3]],
        colorscale=[[0, COLOR_BLOCH], [1, COLOR_BLOCH]],
        showscale=False,
        opacity=_segment_alpha(np.zeros(3), vec[1:]),
        name='Bloch vector'
    ))

    # Rotation axis if provided
    if show_rotation_axis is not None:
        rot_axis = normalize(show_rotation_axis)
        factor = sphere_radius * 1.2
        fig.add_trace(go.Scatter3d(
            x=[0, factor * rot_axis[0]],
            y=[0, factor * rot_axis[1]],
            z=[0, factor * rot_axis[2]],
            mode='lines',
            line=dict(color='green', width=4, dash='dot'),
            name='Rotation axis'
        ))

    # Layout - axes from -1 to 1, no ticks
    fig.update_layout(
        scene=dict(
            xaxis=dict(
                range=[-1, 1],
                showgrid=False,
                showbackground=False,
                zeroline=False,
                showticklabels=False,
                ticks='',
                title='X'
            ),
            yaxis=dict(
                range=[-1, 1],
                showgrid=False,
                showbackground=False,
                zeroline=False,
                showticklabels=False,
                ticks='',
                title='Y'
            ),
            zaxis=dict(
                range=[0 if placement == 'offset' else -1, 1],
                showgrid=False,
                showbackground=False,
                zeroline=False,
                showticklabels=False,
                ticks='',
                title='Z'
            ),
            aspectmode='manual',
            aspectratio=dict(x=1, y=1, z=0.5 if placement == 'offset' else 1)
        ),
        width=width,
        height=height,
        title='Dihedral Representation of a Spinor',
        showlegend=show_legend,
        legend=dict(
            yanchor='middle',
            y=0.5,
            xanchor='left',
            x=1.02,
            bgcolor='rgba(255, 255, 255, 0.9)'
        )
    )

    return fig


def plot_splitting_section(
    energy: float,
    momentum: float = 1.0,
    parameter: float = 1.0,
    sign: Optional[int] = None,
    ax: Optional[plt.Axes] = None,
    limit: float = 1.6,
) -> plt.Axes:
    """
    Draw one splitting of a momentum into null momenta, in a plane through it.

    The momentum points along the horizontal axis. The gray curve is the section
    of the surface on which the tip of the first null momentum can lie, with
    foci at 0 and at the tip of the momentum.

    Parameters
    ----------
    energy : float
        Energy, non-negative.
    momentum : float
        Length of the three-momentum, positive.
    parameter : float
        Angle (timelike) or rapidity (spacelike) selecting the splitting.
    sign : int, optional
        For a lightlike momentum: +1 for the segment, -1 for the ray.
    ax : plt.Axes, optional
        Axes to draw on.
    limit : float
        Half-width of the view, in units of ``momentum``.

    Returns
    -------
    plt.Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    p = np.array([momentum, 0.0, 0.0])
    Q, s = split_momentum(energy, p, parameter, 0.0, sign)
    k1 = null_momentum(Q[:, 0])
    # The plane of the section contains the momentum and the first tip; _frame
    # turns z into -z for a momentum along x, so flip to draw the tip above.
    sweep = np.linspace(-np.pi, np.pi, 400) if s == 1 else np.linspace(-6, 6, 800)
    curve = splitting_surface(energy, p, sweep, 0.0, s)
    ax.plot(curve[:, 0], -curve[:, 2], color=COLOR_SURFACE, linewidth=1.5, zorder=1)

    tip, end = np.array([k1[0], -k1[2]]), np.array([momentum, 0.0])
    arrow = dict(arrowstyle='-|>', shrinkA=0, shrinkB=0, mutation_scale=14)
    ax.annotate('', end, (0, 0), zorder=2, arrowprops=dict(arrow, color='black', lw=2))
    ax.annotate(
        '', tip, (0, 0), zorder=3, arrowprops=dict(arrow, color=COLOR_NULL[0], lw=2)
    )
    # A sum runs 0 -> k1 -> p; a difference runs 0 -> k1 and p -> k1
    start, stop = (tip, end) if s == 1 else (end, tip)
    ax.annotate(
        '', stop, start, zorder=3, arrowprops=dict(arrow, color=COLOR_NULL[1], lw=2)
    )
    ax.plot([0, momentum], [0, 0], 'o', color='black', markersize=5, zorder=4)
    ax.set_xlim(momentum / 2 - limit * momentum, momentum / 2 + limit * momentum)
    ax.set_ylim(-limit * momentum, limit * momentum)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    return ax


def plot_splitting_3d(
    energy: float,
    momentum: float = 1.0,
    parameter: float = 1.0,
    azimuth: float = 0.0,
    ax: Optional['Axes3D'] = None,
    limit: float = 1.6,
    view_angles: Tuple[float, float] = (18, -65),
) -> 'Axes3D':
    """
    Draw a splitting into null momenta and the surface of all splittings.

    The momentum points along x. Arguments are those of
    :func:`plot_splitting_section`, plus ``azimuth`` about the momentum.

    Returns
    -------
    Axes3D
    """
    if ax is None:
        ax = plt.figure(figsize=(7, 7)).add_subplot(projection='3d')
    p = np.array([momentum, 0.0, 0.0])
    Q, s = split_momentum(energy, p, parameter, azimuth)
    k1 = null_momentum(Q[:, 0])
    if s == 1:
        sweep = np.linspace(0, np.pi, 41)
    else:
        # Stop where the sheet leaves the view
        width = np.sqrt(momentum**2 - energy**2)
        sweep = np.linspace(0, np.arcsinh(1.6 * limit * momentum / width), 41)
        if energy > 0:
            reach = np.arccosh(max(1.0, 1.6 * limit * momentum / energy))
            sweep = np.linspace(0, min(sweep[-1], reach), 41)
    surface = splitting_surface(energy, p, sweep[:, None], np.linspace(0, 2 * np.pi, 61))
    ax.plot_surface(
        *np.moveaxis(surface, -1, 0), color=COLOR_SURFACE, alpha=0.18, linewidth=0
    )
    ax.plot_wireframe(
        *np.moveaxis(surface, -1, 0), color=COLOR_SURFACE, alpha=0.45,
        linewidth=0.5, rstride=8, cstride=10,
    )

    def vector(start, stop, color, label):
        ax.quiver(
            *start, *(stop - start), color=color, linewidth=2.2,
            arrow_length_ratio=0.1, label=label,
        )

    origin = np.zeros(3)
    vector(origin, p, 'black', 'P')
    vector(origin, k1, COLOR_NULL[0], 'k₁')
    vector(*((k1, p) if s == 1 else (p, k1)), COLOR_NULL[1], 'k₂')
    ax.scatter(*np.array([origin, p]).T, color='black', s=25)
    ax.set_xlim(momentum / 2 - limit * momentum, momentum / 2 + limit * momentum)
    ax.set_ylim(-limit * momentum, limit * momentum)
    ax.set_zlim(-limit * momentum, limit * momentum)
    ax.set_box_aspect((1, 1, 1), zoom=1.3)
    ax.set_axis_off()
    ax.view_init(*view_angles)
    ax.legend(loc='upper left')
    return ax


def plot_pole_weights(
    mass: float,
    p_squared: Optional[float] = None,
    span: Tuple[float, float] = (-1.0, 3.0),
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """
    Plot the size of the two terms of the Dirac propagator against ``p²``.

    Parameters
    ----------
    mass : float
        Mass in the propagator, positive.
    p_squared : float, optional
        Value of ``p²`` to mark on both curves.
    span : tuple of float
        Range of ``p²``.
    ax : plt.Axes, optional
        Axes to draw on.

    Returns
    -------
    plt.Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))
    # Sample densely around the pole, which is left out as a gap
    near = np.geomspace(1e-4, 1, 300)
    x = np.concatenate([np.linspace(*span, 600), mass**2 - near, mass**2 + near])
    x = np.append(np.unique(x[(x >= span[0]) & (x <= span[1])]), mass**2)
    x.sort()
    weights = [np.abs(w) for w in pole_weights(x, mass)]
    weights = [np.where(np.isfinite(w), w, np.nan) for w in weights]
    labels = ('1 / |w − m|', '1 / |w + m|')
    # The curves coincide for p² < 0: the wider one stays visible underneath
    for w, color, label, width in zip(weights, COLOR_POLES, labels, (5, 2)):
        ax.plot(x, w, color=color, linewidth=width, label=label)
    if p_squared is not None:
        for w, color, size in zip(
            pole_weights(p_squared, mass), COLOR_POLES, (13, 8)
        ):
            if np.isfinite(w):
                ax.plot(
                    p_squared, abs(w), 'o', color=color, markersize=size,
                    markeredgecolor='white', markeredgewidth=1.5, zorder=5,
                )
        ax.axvline(p_squared, color='black', linewidth=0.8, alpha=0.5, zorder=0)
    ax.axvline(mass**2, color=COLOR_SURFACE, linestyle=':', linewidth=1.2, zorder=0)
    ax.axvline(0, color=COLOR_SURFACE, linewidth=0.8, zorder=0)
    top = 30 / mass
    ax.set_yscale('log')
    ax.set_ylim(0.2 / mass, top)
    ax.set_xlim(*span)
    ax.text(mass**2, 0.22 / mass, ' p² = m²', va='bottom', fontsize=9)
    ax.text(0, 0.22 / mass, 'lightlike ', va='bottom', ha='right', fontsize=9)
    ax.set_xlabel('p² = E² − |P|²')
    ax.set_ylabel('Size of the coefficient')
    ax.legend(loc='upper left', frameon=False)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    return ax


def plot_compton_triangle(
    theta: float, omega: float = 1.0, mass: float = 1.0, ax: Optional[plt.Axes] = None
) -> plt.Axes:
    """
    Draw the triangle of Compton scattering in the Poincaré disk.

    The initial electron is at rest, at the center. The circle is at infinity
    and holds the two photon directions, ``theta`` apart.

    Parameters
    ----------
    theta : float
        Scattering angle in the rest frame of the electron, in (0, π].
    omega, mass : float
        Photon energy and electron mass; they place the outgoing electron.
    ax : plt.Axes, optional
        Axes to draw on.

    Returns
    -------
    plt.Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    _, k, p_out, k_out = compton_momenta(omega, theta, mass)
    ends = [k[1:3] / k[0], k_out[1:3] / k_out[0]]
    # Geodesic between the points at infinity: a circle meeting the disk at
    # right angles, centered where the two tangents cross
    if np.pi - theta > 1e-6:
        center = np.array([np.cos(theta / 2), np.sin(theta / 2)]) / np.cos(theta / 2)
        sweep = theta / 2 + np.pi + np.linspace(1, -1, 100) * (np.pi - theta) / 2
        far = center + np.tan(theta / 2) * np.column_stack([np.cos(sweep), np.sin(sweep)])
        if np.linalg.norm(far[0] - ends[0]) > np.linalg.norm(far[-1] - ends[0]):
            far = far[::-1]
    else:
        far = np.array(ends)
    outline = np.vstack([[0, 0], far, [0, 0]])
    ax.fill(*outline.T, color=COLOR_SURFACE, alpha=0.25, linewidth=0)
    ax.plot(*far.T, color=COLOR_SURFACE, linewidth=1.5)
    ax.add_patch(Circle((0, 0), 1, fill=False, color='black', linewidth=1.2))
    for end, color in zip(ends, COLOR_NULL):
        ax.plot([0, end[0]], [0, end[1]], color=color, linewidth=2)
        ax.plot(*end, 'o', color=color, markersize=8, zorder=4)
    ax.plot(0, 0, 'o', color='black', markersize=7, zorder=5)
    recoil = p_out[1:3] / (mass + p_out[0])
    ax.plot(*recoil, 'o', color='white', markeredgecolor='black', markersize=7, zorder=5)
    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-1.12, 1.12)
    ax.set_aspect('equal')
    ax.set_axis_off()
    return ax


def plot_directions(
    vectors: np.ndarray,
    colors: Sequence[str],
    labels: Optional[Sequence[str]] = None,
    ax: Optional['Axes3D'] = None,
    view_angles: Tuple[float, float] = (18, -60),
) -> 'Axes3D':
    """
    Draw unit vectors in a unit sphere.

    Parameters
    ----------
    vectors : array_like
        Shape (n, 3).
    colors, labels : sequence of str
        One per vector. Labels are written beyond the tips.
    ax : Axes3D, optional
        Axes to draw on.
    view_angles : Tuple[float, float]
        Elevation and azimuth in degrees.

    Returns
    -------
    Axes3D
    """
    if ax is None:
        ax = plt.figure(figsize=(5, 5)).add_subplot(projection='3d')
    _draw_sphere(ax)
    for i, (vector, color) in enumerate(zip(np.asarray(vectors, dtype=float), colors)):
        ax.quiver(0, 0, 0, *vector, color=color, linewidth=2.4, arrow_length_ratio=0.14)
        if labels is not None:
            ax.text(*(1.2 * vector), labels[i], color='black', fontsize=12,
                    ha='center', va='center')
    _frame_sphere(ax, view_angles)
    return ax


def plot_measurement_faces(
    direction: np.ndarray,
    axis: np.ndarray,
    ax: Optional['Axes3D'] = None,
    labels: Tuple[str, str] = ('spin', 'axis'),
    view_angles: Tuple[float, float] = (12, -48),
) -> 'Axes3D':
    """
    Draw the two dihedral faces between a spin and a measurement axis.

    The view is turned so that ``axis`` is upright and ``direction`` leans to
    the right, because only the angle between them matters. The gray disk is
    the plane normal to the axis, the purple one the plane normal to the spin.
    The green face has the area of the outcome +, the orange one that of -.

    Parameters
    ----------
    direction, axis : np.ndarray
        Where the spin points, and the axis of the measurement.
    ax : Axes3D, optional
        Axes to draw on.
    labels : Tuple[str, str]
        Names written at the tips of ``direction`` and ``axis``.
    view_angles : Tuple[float, float]
        Elevation and azimuth in degrees.

    Returns
    -------
    Axes3D
    """
    if ax is None:
        ax = plt.figure(figsize=(6, 6)).add_subplot(projection='3d')
    angle = _angle_between(direction, axis)
    geometry = dihedral_geometry(np.array([np.cos(angle / 2), np.sin(angle / 2)]))
    spin = np.array([np.sin(angle), 0.0, np.cos(angle)])
    across = np.array([np.cos(angle), 0.0, -np.sin(angle)])

    _draw_sphere(ax)
    t = np.linspace(0, 2 * np.pi, 121)
    for lean, color in ((np.array([1.0, 0, 0]), COLOR_SURFACE), (across, COLOR_BLOCH)):
        rim = np.outer(np.cos(t), lean) + np.outer(np.sin(t), [0, 1, 0])
        ax.add_collection3d(Poly3DCollection([rim], facecolor=color, alpha=0.13, linewidth=0))
        ax.plot(*rim.T, color=color, linewidth=1)
    for face, color, width in (
        (geometry.up, COLOR_UP, LINEWIDTH_UP), (geometry.down, COLOR_DOWN, LINEWIDTH_DOWN)
    ):
        if face.radius > 1e-6:
            rim = face.circle()
            ax.add_collection3d(Poly3DCollection([rim], facecolor=color, alpha=0.3, linewidth=0))
            ax.plot(*rim.T, color=color, linewidth=width)
    for vector, color, label, reach in (
        (spin, COLOR_BLOCH, labels[0], 1.5), ([0, 0, 1], 'black', labels[1], 1.2)
    ):
        vector = np.asarray(vector, dtype=float)
        ax.quiver(0, 0, 0, *vector, color=color, linewidth=2.2, arrow_length_ratio=0.12)
        ax.text(*(reach * vector), label, color='black', fontsize=12, ha='center', va='center')
    _frame_sphere(ax, view_angles)
    return ax


def plot_face_areas(
    direction: np.ndarray,
    axis: np.ndarray,
    ax: Optional[plt.Axes] = None,
    labels: Tuple[str, str] = ('+', '−'),
) -> plt.Axes:
    """
    Lay the two faces of :func:`plot_measurement_faces` flat, side by side.

    Both are drawn at their true size and labelled with their share of the
    total area, which is that of a great circle whatever the angle.

    Returns
    -------
    plt.Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 3))
    half = _angle_between(direction, axis) / 2
    radii = np.cos(half), np.sin(half)
    for radius, side, color, width, label in zip(
        radii, (-1, 1), (COLOR_UP, COLOR_DOWN), (LINEWIDTH_UP, LINEWIDTH_DOWN), labels
    ):
        center = side * radius
        if radius > 1e-6:
            ax.add_patch(Circle((center, 0), radius, facecolor=color, alpha=0.3, linewidth=0))
            ax.add_patch(Circle((center, 0), radius, fill=False, edgecolor=color, linewidth=width))
        ax.text(center if radius > 1e-6 else side * 0.45, -1.12, f'{label}\n{radius**2:.0%}',
                ha='center', va='top', fontsize=12)
    ax.set_xlim(-2.1, 2.1)
    ax.set_ylim(-1.75, 1.1)
    ax.set_aspect('equal')
    ax.set_axis_off()
    return ax


def plot_ray_side(
    pole: np.ndarray,
    source: np.ndarray,
    points: Optional[np.ndarray] = None,
    ax: Optional[plt.Axes] = None,
    labels: Tuple[str, str] = ('spin', 'axis'),
    up: Optional[np.ndarray] = None,
    color: str = COLOR_BLOCH,
) -> plt.Axes:
    """
    Draw parallel rays that hit a sphere cut in two hemispheres, from the side.

    The green hemisphere is centered on ``pole``, the orange one on the
    opposite point. Each ray has the color of the hemisphere it hits.

    Parameters
    ----------
    pole : np.ndarray
        Center of the green hemisphere.
    source : np.ndarray
        Direction from which the rays come.
    points : np.ndarray, optional
        Landing points to draw as dots, shape (n, 3).
    ax : plt.Axes, optional
        Axes to draw on.
    labels : Tuple[str, str]
        Names written next to ``pole`` and ``source``.
    up : np.ndarray, optional
        Upward direction of the picture, by default ``source``. The picture
        shows the plane of ``up`` and ``pole``, where ``source`` should lie.
    color : str
        Color of the arrow along ``pole``.

    Returns
    -------
    plt.Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 4.5))
    frame = _leaning_frame(pole, source if up is None else up)[[0, 2]]
    pole, source = frame @ normalize(np.asarray(pole, float)), frame @ normalize(np.asarray(source, float))
    angle = np.degrees(np.arctan2(pole[1], pole[0]))
    for start, shade in ((angle - 90, COLOR_UP), (angle + 90, COLOR_DOWN)):
        ax.add_patch(Wedge((0, 0), 1, start, start + 180, facecolor=shade, alpha=0.3, linewidth=0))
    ax.add_patch(Circle((0, 0), 1, fill=False, edgecolor=COLOR_SURFACE))
    if points is not None:
        flat = np.asarray(points, dtype=float) @ frame.T
        ax.scatter(*flat.T, s=5, c=np.where(flat @ pole > 0, COLOR_UP, COLOR_DOWN), linewidths=0)
    for offset in np.linspace(-0.88, 0.88, 7):
        hit = offset * np.array([source[1], -source[0]]) + np.sqrt(1 - offset**2) * source
        far = hit + (1.5 - np.sqrt(1 - offset**2)) * source
        ax.annotate('', hit, far, arrowprops=dict(
            arrowstyle='-|>', color=COLOR_UP if hit @ pole > 0 else COLOR_DOWN,
            linewidth=1.4, shrinkA=0, shrinkB=0))
    ax.annotate('', 1.12 * pole, (0, 0), arrowprops=dict(
        arrowstyle='-|>', color=color, linewidth=2.2, shrinkA=0, shrinkB=0))
    ax.text(*(1.3 * pole), labels[0], fontsize=12, ha='center', va='center')
    ax.text(*(1.68 * source), labels[1], fontsize=12, ha='center', va='center')
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.8, 1.8)
    ax.set_aspect('equal')
    ax.set_axis_off()
    return ax


def plot_ray_disc(
    pole: np.ndarray,
    source: np.ndarray,
    points: Optional[np.ndarray] = None,
    ax: Optional[plt.Axes] = None,
    labels: Tuple[str, str] = ('+', '−'),
) -> plt.Axes:
    """
    Draw the sphere of :func:`plot_ray_side` as seen along the rays.

    The edge between the hemispheres appears as half an ellipse of width
    ``|cos θ|``. The two parts are labelled with their share of the disc,
    ``(1 ± cos θ)/2``: the same shares as in :func:`plot_face_areas`.

    Returns
    -------
    plt.Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 4.5))
    cosine = np.cos(_angle_between(pole, source))
    y = np.linspace(-1, 1, 201)
    rim = np.sqrt(1 - y**2)
    ax.fill_betweenx(y, -cosine * rim, rim, color=COLOR_UP, alpha=0.3, linewidth=0)
    ax.fill_betweenx(y, -rim, -cosine * rim, color=COLOR_DOWN, alpha=0.3, linewidth=0)
    ax.plot(-cosine * rim, y, color=COLOR_SURFACE, linewidth=1)
    ax.add_patch(Circle((0, 0), 1, fill=False, edgecolor=COLOR_SURFACE))
    if points is not None:
        points = np.asarray(points, dtype=float)
        colors = np.where(points @ np.asarray(pole, dtype=float) > 0, COLOR_UP, COLOR_DOWN)
        ax.scatter(*(points @ _leaning_frame(pole, source)[:2].T).T, s=5, c=colors, linewidths=0)
    for side, label, share in ((1, labels[0], (1 + cosine) / 2), (-1, labels[1], (1 - cosine) / 2)):
        ax.text(0.7 * side, -1.12, f'{label}\n{share:.0%}', ha='center', va='top', fontsize=12)
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.8, 1.8)
    ax.set_aspect('equal')
    ax.set_axis_off()
    return ax


def plot_polarization(
    s: Union[Spinor, np.ndarray],
    ax: Optional['Axes3D'] = None,
    view_angles: Tuple[float, float] = (22, -60),
) -> 'Axes3D':
    """
    Draw polarized light as two arrows on the sphere of directions in space.

    The light travels up, along the gray arrow. The purple arrows are the two
    spins whose symmetric sum is the polarization. The blue line is the path of
    the tip of the electric field, with its longer half-axis set to 1. Its foci
    lie below (or above) the tips of the arrows, at the ends of the thin lines.
    An arrowhead shows which way the field turns; linear light has none.

    Parameters
    ----------
    s : Spinor or np.ndarray
        Amplitudes of the two handednesses, see
        :func:`spinor_viz.pairs.light_pair`.
    ax : Axes3D, optional
        Axes to draw on.
    view_angles : Tuple[float, float]
        Elevation and azimuth in degrees.

    Returns
    -------
    Axes3D
    """
    state = light_pair(s)
    points = triplet_points(state)
    field = pair_components(state)[1]
    field = field * np.exp(-0.5j * np.angle(field @ field))
    field = field / np.linalg.norm(field.real)

    if ax is None:
        ax = plt.figure(figsize=(5, 5)).add_subplot(projection='3d')
    _draw_sphere(ax)
    ax.quiver(0, 0, 0, 0, 0, 1.25, color=COLOR_SURFACE, linewidth=1.6, arrow_length_ratio=0.1)
    path = (np.exp(-1j * np.linspace(0, 2 * np.pi, 181))[:, None] * field).real
    ax.plot(*path.T, color=COLOR_REAL, linewidth=2)
    if np.linalg.norm(field.imag) > 0.05:
        ax.quiver(*path[45], *(0.16 * normalize(path[46] - path[44])), color=COLOR_REAL,
                  linewidth=2, arrow_length_ratio=0.9)
    for point in points:
        ax.plot(*np.array([point, point * [1, 1, 0]]).T, color='black', linewidth=0.8)
        ax.quiver(0, 0, 0, *point, color=COLOR_BLOCH, linewidth=2.4, arrow_length_ratio=0.14)
    _frame_sphere(ax, view_angles)
    return ax


def plot_exchange(
    same_chirality: bool,
    ax: Optional[plt.Axes] = None,
    names: Tuple[str, str] = ('electron', 'muon'),
) -> plt.Axes:
    """
    Draw the two spinor threads of an exchanged photon.

    Time runs up. The gray lines are the two particles, and the gray wave is
    the photon between them. Each colored thread joins two of the four
    spinors, those that :func:`spinor_viz.pairs.exchange_amplitude` compares.

    Parameters
    ----------
    same_chirality : bool
        Whether the two particles have the same chirality.
    ax : plt.Axes, optional
        Axes to draw on.
    names : Tuple[str, str]
        Names of the two particles.

    Returns
    -------
    plt.Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 4))
    for side in (-1, 1):
        ax.plot([1.7 * side, side, 1.7 * side], [-1.5, 0, 1.5], color=COLOR_SURFACE,
                linewidth=9, alpha=0.25, solid_joinstyle='round')
    t = np.linspace(-1, 1, 200)
    ax.plot(t, 0.13 * np.sin(6 * np.pi * t), color=COLOR_SURFACE, linewidth=9, alpha=0.25)

    down, up = np.array([[1.7, -1.5], [1, -0.1]]), np.array([[1, 0.1], [1.7, 1.5]])
    mirror = np.array([-1, 1])
    if same_chirality:
        threads = np.vstack([down * mirror, down[::-1]]), np.vstack([up[::-1] * mirror, up])
        arrows = ((0, 1), (3, 2)), ((1, 0), (2, 3))
    else:
        threads = np.vstack([down * mirror, up]), np.vstack([down, up * mirror])
        arrows = (((0, 1), (2, 3)),) * 2
    for thread, heads, color in zip(threads, arrows, COLOR_NULL):
        ax.plot(*thread.T, color=color, linewidth=2.4, solid_joinstyle='round')
        for start, end in heads:
            a, b = thread[start], thread[end]
            ax.annotate('', a + 0.6 * (b - a), a + 0.4 * (b - a),
                        arrowprops=dict(arrowstyle='-|>', color=color, linewidth=2.4,
                                        mutation_scale=18))
    for side, name in zip((-1, 1), names):
        for height, when in ((-1.72, 'in'), (1.72, 'out')):
            ax.text(1.6 * side, height, f'{name} {when}', ha='center', va='center', fontsize=12)
    ax.set_xlim(-2.3, 2.3)
    ax.set_ylim(-1.95, 1.95)
    ax.set_aspect('equal')
    ax.set_axis_off()
    return ax


def plot_rings(
    links: Sequence[Sequence[int]],
    ax: Optional[plt.Axes] = None,
    cut: Optional[int] = None,
    labels: Optional[Sequence[str]] = None,
    colors: Sequence[str] = COLOR_RINGS,
) -> plt.Axes:
    """
    Draw two or three linked rings.

    Two rings that are linked pass once over and once under each other. In the
    Borromean rings, each one lies wholly over the next, and no two are linked.

    Parameters
    ----------
    links : sequence of sequences of int
        One of the patterns ``[(0, 1)]``, a chain of two pairs, all three
        pairs, or ``[(0, 1, 2)]``.
    ax : plt.Axes, optional
        Axes to draw on.
    cut : int, optional
        A ring to draw as cut: thin, gray and dashed.
    labels, colors : sequence of str
        One per ring.

    Returns
    -------
    plt.Axes
    """
    pairs = {tuple(sorted(link)) for link in links}
    rings = sorted({ring for link in pairs for ring in link})
    borromean = len(pairs) == 1 and len(rings) == 3
    if not borromean and (any(len(link) != 2 for link in pairs) or tuple(rings) not in linked_sets(pairs)
                          or len(rings) > 3):
        raise ValueError("Only connected patterns of two or three rings can be drawn")
    if ax is None:
        _, ax = plt.subplots(figsize=(3, 3))
    if len(rings) == 2:
        centers = {rings[0]: (-0.6, 0.0), rings[1]: (0.6, 0.0)}
    elif len(pairs) == 2:
        middle = next(r for r in rings if all(r in link for link in pairs))
        ends = [r for r in rings if r != middle]
        centers = {ends[0]: (-1.35, 0.0), middle: (0.0, 0.0), ends[1]: (1.35, 0.0)}
    else:
        turns = np.radians([210, 330, 90])
        centers = {ring: (0.6 * np.cos(t), 0.6 * np.sin(t)) for ring, t in zip(rings, turns)}

    hidden = {ring: [] for ring in rings}
    for i, first in enumerate(rings):
        for second in rings[i + 1:]:
            if cut in (first, second):
                continue
            step = np.subtract(centers[second], centers[first])
            if np.hypot(*step) >= 2:
                continue
            along, half = np.arctan2(step[1], step[0]), np.arccos(np.hypot(*step) / 2)
            on_first = along + half, along - half
            on_second = along + np.pi - half, along + np.pi + half
            if borromean:
                below = (first, on_first) if (first, second) == (rings[0], rings[2]) else (second, on_second)
                hidden[below[0]].extend(below[1])
            else:
                hidden[first].append(on_first[0])
                hidden[second].append(on_second[1])
    for k, ring in enumerate(rings):
        center = np.array(centers[ring])
        if ring == cut:
            ax.add_patch(Circle(center, 1, fill=False, edgecolor=COLOR_SURFACE, linewidth=1.2, linestyle=(0, (4, 4))))
        else:
            gaps = np.sort(np.mod(hidden[ring], 2 * np.pi)) if hidden[ring] else np.array([0.0])
            width = 0.13 if hidden[ring] else 0.0
            for start, end in zip(gaps, np.append(gaps[1:], gaps[0] + 2 * np.pi)):
                t = np.linspace(start + width, end - width, 160)
                ax.plot(center[0] + np.cos(t), center[1] + np.sin(t), color=colors[k], linewidth=4,
                        solid_capstyle='butt')
        if labels is not None:
            outward = center / np.hypot(*center) if np.hypot(*center) > 1e-9 else np.array([0.0, 1.0])
            ax.text(*(center + 1.25 * outward), labels[k], fontsize=12, ha='center', va='center')
    reach = 2.7 if len(pairs) == 2 and len(rings) == 3 else 2.0
    ax.set_xlim(-reach, reach)
    ax.set_ylim(-0.875 * reach, 1.025 * reach)
    ax.set_aspect('equal')
    ax.set_axis_off()
    return ax


def plot_link_map(state: np.ndarray, ax: Optional[plt.Axes] = None) -> plt.Axes:
    """
    Map the link between two spins over the sphere of a third one.

    The color at each point is the concurrence of the first two spins when the
    third is found in that direction, with ↑ at the top. Red dots mark the
    directions that break the link.

    Parameters
    ----------
    state : np.ndarray
        A state of three spins.
    ax : plt.Axes, optional
        Axes to draw on, best with ``projection='hammer'``.

    Returns
    -------
    plt.Axes
    """
    if ax is None:
        ax = plt.figure(figsize=(5, 3)).add_subplot(projection='hammer')
    longitude, latitude = np.meshgrid(np.linspace(-np.pi, np.pi, 181), np.linspace(-np.pi / 2, np.pi / 2, 91))
    directions = np.stack([np.cos(latitude) * np.cos(longitude), np.cos(latitude) * np.sin(longitude),
                           np.sin(latitude)], axis=-1)
    ax.pcolormesh(longitude, latitude, link_strength(state, directions)[1], cmap='Blues', vmin=0, vmax=1,
                  shading='gouraud', rasterized=True)
    x, y, z = breaking_points(state).T
    ax.scatter(np.arctan2(y, x), np.arctan2(z, np.hypot(x, y)), s=90, color='#D55E00', edgecolor='white',
               linewidth=1.5, zorder=3, clip_on=False)
    ax.set_xticks([])
    ax.set_yticks([])
    return ax


def plot_simplex(
    probabilities: np.ndarray,
    points: Optional[np.ndarray] = None,
    ax: Optional[plt.Axes] = None,
    labels: Sequence[str] = ('1', '2', '3'),
    colors: Sequence[str] = COLOR_RINGS,
) -> plt.Axes:
    """
    Draw the triangle of a three-level system, split by its state.

    Each corner is a certain result. The state is the black dot, and the part
    opposite to a corner has the color of that corner and the area of its
    probability.

    Parameters
    ----------
    probabilities : np.ndarray
        The three probabilities.
    points : np.ndarray, optional
        Random points to draw, as given by ``simplex_points``.
    ax : plt.Axes, optional
        Axes to draw on.
    labels, colors : sequence of str
        One per result.

    Returns
    -------
    plt.Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 4))
    p = np.asarray(probabilities, dtype=float)
    turns = np.radians([90, 210, 330])
    corners = np.column_stack([np.cos(turns), np.sin(turns)])
    state = p @ corners
    results = None if points is None else simplex_outcomes(p, points)
    for k, color in enumerate(colors):
        part = np.vstack([state, np.delete(corners, k, axis=0)])
        ax.add_patch(Polygon(part, facecolor=color, alpha=0.25, linewidth=0))
        ax.plot(*np.array([state, corners[k]]).T, color=COLOR_SURFACE, linewidth=1)
        if points is not None:
            ax.scatter(*(np.asarray(points)[results == k] @ corners).T, s=5, color=color, linewidths=0)
        ax.plot(*corners[k], 'o', color=color, markersize=9)
        ax.text(*(1.22 * corners[k]), f'{labels[k]}\n{p[k]:.0%}', fontsize=12, ha='center', va='center')
    ax.add_patch(Polygon(corners, fill=False, edgecolor=COLOR_SURFACE))
    ax.plot(*state, 'o', color='black', markersize=8)
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-0.95, 1.45)
    ax.set_aspect('equal')
    ax.set_axis_off()
    return ax


def _sky_paths(g: np.ndarray) -> Tuple[np.ndarray, np.ndarray, bool]:
    """
    Return how ``g``, applied little by little, moves light rays.

    The first value has shape (lines, 801, 3), the second holds the rays that
    stay in place, and the third tells whether the lines are closed.
    """
    rapidity, angle, rays = lorentz_screw(g)
    if not rays.any():
        return np.zeros((0, 801, 3)), rays[:0], False
    closed = False
    if np.array_equal(*rays):
        # A null rotation is ±(1 + N) with N² = 0, and 1 + tN if applied t times
        g = spin_frame(g)
        step = g / (np.trace(g) / 2) - np.eye(2)
        times = np.tan(np.linspace(-1.54, 1.54, 801)) / np.linalg.norm(step)
        moves = np.eye(2) + times[:, None, None] * step
        opposite = axis_spinors(rays[0])[:, 1]
        across = normalize(spin_direction(opposite + 1e-3 * step @ opposite) + rays[0])
        count = 10
    else:
        across = normalize(rays[1] - rays[0])
        closed = rapidity == 0
        ratio = np.inf if closed else abs(angle) / rapidity
        end = np.pi / abs(angle) if closed else min(6, 8 * np.pi / max(ratio, 1e-9)) / rapidity
        frame = np.column_stack([axis_spinors(ray)[:, 0] for ray in rays])
        moves = np.array([screw_matrix(frame, t * (rapidity - 1j * angle))
                          for t in np.linspace(-end, end, 801)])
        count = max(2, round(10 / max(1, ratio)))
    if closed:
        # Circles around the two rays, spread evenly over the longer way between them
        far = _leaning_frame(-(rays[0] + rays[1]), across)[0]
        half = np.pi - _angle_between(*rays) / 2
        t = half * np.linspace(-1, 1, 11)[1:-1, None]
        starts = np.cos(t) * far + np.sin(t) * across
    else:
        # Lines from ray to ray, spread evenly over the circle halfway
        up = _leaning_frame(np.array([0.0, 0, 1]), across)[0]
        t = 2 * np.pi * (np.arange(count)[:, None] + 0.5) / count
        starts = np.cos(t) * up + np.sin(t) * np.cross(across, up)
    spinors = np.array([axis_spinors(normalize(start))[:, 0] for start in starts])
    a, b = np.moveaxis(np.einsum('tij,sj->sti', moves, spinors), -1, 0)
    mixed = 2 * a.conj() * b
    paths = np.stack([mixed.real, mixed.imag, abs(a) ** 2 - abs(b) ** 2], axis=-1)
    return paths / (abs(a) ** 2 + abs(b) ** 2)[..., None], rays, closed


def plot_sky(
    g: np.ndarray,
    ax: Optional['Axes3D'] = None,
    view_angles: Tuple[float, float] = (18, 12),
) -> 'Axes3D':
    """
    Draw how a Lorentz transformation moves the directions of light rays.

    The lines are the paths of light rays if the transformation is applied
    little by little. The dots are the rays that stay in place. Lines behind the
    sphere are faint. The sphere stays empty if every ray stays in place.

    Parameters
    ----------
    g : np.ndarray
        Any invertible 2×2 matrix, see :func:`spinor_viz.lorentz.lorentz_matrix`.
    ax : Axes3D, optional
        Axes to draw on.
    view_angles : Tuple[float, float]
        Elevation and azimuth in degrees.

    Returns
    -------
    Axes3D
    """
    ax = plot_directions(np.zeros((0, 3)), (), ax=ax, view_angles=view_angles)
    tilt, turn = np.radians(view_angles)
    viewer = np.array([np.cos(tilt) * np.cos(turn), np.cos(tilt) * np.sin(turn), np.sin(tilt)])
    paths, rays, closed = _sky_paths(g)
    for path in paths:
        facing = path @ viewer
        for part, alpha in ((facing > 0, 1), (facing <= 0, ALPHA_BELOW)):
            ax.plot(*np.where(part[:, None], path, np.nan).T, color=COLOR_FLOW,
                    linewidth=1.4, alpha=alpha)
        at = int(np.clip(np.argmax(facing), 1, 799)) if closed else 400
        if facing[at] > 0:
            ahead = normalize(path[at + 1] - path[at - 1])
            ax.quiver(*path[at], *(0.2 * ahead), color=COLOR_FLOW, linewidth=1.6,
                      arrow_length_ratio=0.9)
    if len(rays):
        ax.scatter(*(1.02 * rays).T, s=70, color=COLOR_FIXED, depthshade=False)
    return ax


def plot_wedge(
    psi: np.ndarray,
    ax: Optional['Axes3D'] = None,
    view_angles: Tuple[float, float] = (12, -65),
) -> 'Axes3D':
    """
    Draw the two light rays of a Dirac spinor as a wedge in the light cone.

    The vertical direction is energy. The other two span the plane of the two
    rays. The current ``j`` is one diagonal of the wedge, and ``j₅`` is the
    other one, from the tip of ``l`` to the tip of ``n``. The size is chosen so
    that ``j`` has the same height for all spinors. If the wedge is closed,
    ``n`` starts at the tip of ``l``, and ``j₅`` is left out.

    Parameters
    ----------
    psi : np.ndarray
        The four components, see :mod:`spinor_viz.dirac`.
    ax : Axes3D, optional
        Axes to draw on.
    view_angles : Tuple[float, float]
        Elevation and azimuth in degrees.

    Returns
    -------
    Axes3D
    """
    b = dirac_bilinears(psi)
    if b.vector[0] == 0:
        raise ValueError("The zero spinor has no wedge")
    if ax is None:
        ax = plt.figure(figsize=(5, 5)).add_subplot(projection='3d')
    l, n = (b.vector - b.axial) / (2 * b.vector[0]), (b.vector + b.axial) / (2 * b.vector[0])
    first, second = (ray[1:] / ray[0] if ray[0] > 1e-12 else None for ray in (l, n))
    first, second = (second if first is None else first), (first if second is None else second)
    # Horizontal axes: across the wedge, and along the direction halfway between the rays
    across, along = second - first, second + first
    if np.linalg.norm(across) < 1e-9:
        across = np.cross(along, np.eye(3)[np.argmin(np.abs(along))])
    across = normalize(across)
    if np.linalg.norm(along) < 1e-9:
        along = np.cross(across, np.eye(3)[np.argmin(np.abs(across))])
    along = normalize(along)
    l, n = (np.array([v[1:] @ across, v[1:] @ along, v[0]]) for v in (l, n))

    ax.computed_zorder = False
    height, turn = np.array([[0.0], [1.0]]), np.linspace(0, 2 * np.pi, 61)
    ax.plot_surface(height * np.cos(turn), height * np.sin(turn), height * np.ones_like(turn),
                    color=COLOR_SURFACE, alpha=0.13, linewidth=0, zorder=1)
    ax.plot(np.cos(turn), np.sin(turn), 1, color=COLOR_SURFACE, linewidth=0.8, zorder=1)
    ax.add_collection3d(Poly3DCollection([[np.zeros(3), l, l + n, n]], color=COLOR_SURFACE,
                                         alpha=0.25, linewidth=0, zorder=2))
    # A closed wedge is a single line: draw n from the tip of l, and j as a pale line below
    closed = np.linalg.norm(np.cross(l, n)) < 1e-9
    zero, side, above = np.zeros(3), np.array([0.13, 0, 0]), np.array([0, 0, 0.1])
    arrows = [
        ('j', zero, l + n, COLOR_POLES[0], l + n + above),
        ('l', zero, l, COLOR_NULL[0], l / 2 - side if closed else 1.1 * l + above),
        ('n', l if closed else zero, n, COLOR_NULL[1], l + n / 2 + side if closed else 1.1 * n + above),
        ('j₅', l, n - l, COLOR_POLES[1], l + (n - l) / 4 + above),
    ]
    for label, start, vector, color, place in arrows[:3] if closed else arrows:
        size = np.linalg.norm(vector)
        if size < 1e-9:
            continue
        pale = closed and label == 'j'
        ax.quiver(*start, *vector, color=color, linewidth=9 if pale else 2.4, zorder=3,
                  alpha=0.35 if pale else 1, arrow_length_ratio=0 if pale else 0.07 / size)
        ax.text(*place, label, color=color, fontsize=13, ha='center', va='center', zorder=4)
    for setter, limits in ((ax.set_xlim, (-1, 1)), (ax.set_ylim, (-1, 1)), (ax.set_zlim, (0, 1.1))):
        setter(*limits)
    ax.set_box_aspect((2, 2, 1.1), zoom=1.35)
    ax.set_axis_off()
    ax.view_init(*view_angles)
    return ax


def plot_rest_motion(
    psi: np.ndarray,
    angle: float = 0,
    ax: Optional['Axes3D'] = None,
    view_angles: Tuple[float, float] = (18, -60),
) -> 'Axes3D':
    """
    Draw how the mass turns the left-handed part of a Dirac spinor at rest.

    The arrow is the pole of the left-handed part, and the small triangle at its
    tip is the flag. The solid line is the path of the pole, and the dashed line
    is the path of the corner of the flag. The gray line is the spin, which stays.

    Parameters
    ----------
    psi : np.ndarray
        The four components at the start, see :mod:`spinor_viz.dirac`.
    angle : float
        The moment to draw, as the angle ``2mt`` in radians.
    ax : Axes3D, optional
        Axes to draw on.
    view_angles : Tuple[float, float]
        Elevation and azimuth in degrees.

    Returns
    -------
    Axes3D
    """
    now = rest_motion(psi, angle)
    if np.linalg.norm(now[:2]) <= 1e-9 * np.linalg.norm(now):
        raise ValueError("The left-handed part is zero at this moment")
    tensor = dirac_bilinears(now).tensor
    spin = np.array([tensor[2, 3], tensor[3, 1], tensor[1, 2]])
    left = [rest_motion(psi, turn)[:2] for turn in np.linspace(0, 2 * np.pi, 181)]
    triads = np.array([spinor_triad(s) if np.linalg.norm(s) > 1e-9 * np.linalg.norm(now)
                       else np.full((3, 3), np.nan) for s in left])

    ax = plot_directions(np.zeros((0, 3)), (), ax=ax, view_angles=view_angles)
    ax.computed_zorder = False
    tilt, turn = np.radians(view_angles)
    viewer = np.array([np.cos(tilt) * np.cos(turn), np.cos(tilt) * np.sin(turn), np.sin(tilt)])
    if np.linalg.norm(spin) > 1e-9 * np.vdot(now, now).real:
        spin = normalize(spin)
        ax.plot(*np.outer([-1.1, 1.1], spin).T, color=COLOR_SURFACE, linewidth=1.6, zorder=2)
        ax.quiver(*spin, *(0.22 * spin), color=COLOR_SURFACE, linewidth=1.6,
                  arrow_length_ratio=0.7, zorder=2)
        beside = np.cross(spin, viewer)
        beside *= 0.2 / max(np.linalg.norm(beside), 1e-9)
        ax.text(*(1.16 * spin + beside), 'spin', color='black', fontsize=12, ha='center', va='center')
    corner = np.array([0.45, 0, 0.84])
    for path, color, style in ((triads[:, 2], COLOR_FLOW, '-'), (corner @ triads, COLOR_FIXED, '--')):
        for part, alpha in ((path @ viewer > 0, 1), (path @ viewer <= 0, ALPHA_BELOW)):
            ax.plot(*np.where(part[:, None], path, np.nan).T, style, color=color,
                    linewidth=1.6, alpha=alpha, zorder=3)
    _draw_pole_and_flag(ax, now[:2], COLOR_FLOW, COLOR_FIXED)
    return ax


def plot_spinor_sum(
    s: Union[Spinor, np.ndarray],
    axis: np.ndarray,
    angle: float,
    ax: Optional['Axes3D'] = None,
    view_angles: Tuple[float, float] = (48, -60),
) -> 'Axes3D':
    """
    Draw a spinor, the same spinor turned around an axis, and their sum.

    The first is blue, the second red and the sum green. Each has an arrow, its
    pole, with the flag at the tip. The sum points halfway along the turn, which
    the green dot marks. The length of its arrow is its squared norm, divided by
    the value without a turn. The thin line is the way of the pole.

    Parameters
    ----------
    s : Spinor or np.ndarray
        The first spinor.
    axis : np.ndarray
        The axis of the turn, of any length.
    angle : float
        The turn in radians. After a full turn the second spinor is ``-s``.
    ax : Axes3D, optional
        Axes to draw on.
    view_angles : Tuple[float, float]
        Elevation and azimuth in degrees.

    Returns
    -------
    Axes3D
    """
    axis = np.asarray(axis, dtype=float)
    if axis.shape != (3,) or np.linalg.norm(axis) < 1e-12:
        raise ValueError("The axis is a 3D vector that is not zero")
    axis = normalize(axis)
    pole = spinor_triad(s)[2]
    first = s.components if isinstance(s, Spinor) else np.asarray(s, dtype=complex).flatten()
    second, halfway = (spinor_rotation(turn * axis) @ first for turn in (angle, angle / 2))
    total = first + second
    length = np.vdot(total, total).real / (4 * np.vdot(first, first).real)

    ax = plot_directions(np.zeros((0, 3)), (), ax=ax, view_angles=view_angles)
    ax.computed_zorder = False
    ax.plot(*np.outer([-1.1, 1.1], axis).T, '--', color=COLOR_SURFACE, linewidth=1.2, zorder=2)
    way = np.linspace(0, np.degrees(np.clip(angle, -2 * np.pi, 2 * np.pi)), 181)
    ax.plot(*rotate_vector_around_axis(np.tile(pole, (181, 1)), axis, way).T,
            color='black', linewidth=1, zorder=3)
    middle = spinor_triad(halfway)[2]
    ax.plot(*middle[:, None], 'o', color=COLOR_UP, markersize=6, zorder=6)

    labels = {'1': 1.2 * pole, '2': 1.2 * spinor_triad(second)[2]}
    _draw_pole_and_flag(ax, first, COLOR_FLOW, COLOR_FLOW)
    _draw_pole_and_flag(ax, second, COLOR_FIXED, COLOR_FIXED)
    if length > 1e-9:
        _draw_pole_and_flag(ax, total, COLOR_UP, COLOR_UP, length)
        labels['sum'] = (1.2 if length > 0.7 else length + 0.2) * middle    # not on the dot
    while labels:
        name, place = labels.popitem()
        near = [other for other, there in labels.items() if np.linalg.norm(there - place) < 0.25]
        for other in near:
            labels.pop(other)
        ax.text(*place, ', '.join([*near, name]), color='black', fontsize=12,
                ha='center', va='center', zorder=7)
    return ax


def _draw_pole_and_flag(
    ax: 'Axes3D',
    s: np.ndarray,
    color: str,
    flag_color: str,
    length: float = 1,
) -> None:
    """Draw the pole of a 2-spinor as an arrow, with its flag as a triangle at the tip."""
    flag, _, pole = length * spinor_triad(s)
    ax.quiver(0, 0, 0, *pole, color=color, linewidth=2.6, arrow_length_ratio=0.12, zorder=4)
    ax.add_collection3d(Poly3DCollection(
        [[pole, 0.68 * pole, 0.84 * pole + 0.45 * flag]],
        color=flag_color, alpha=0.85, linewidth=0, zorder=5))


def _leaning_frame(pole: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Return rows ``right, away, up`` such that ``pole`` leans to the right."""
    up = normalize(np.asarray(up, dtype=float))
    right = np.asarray(pole, dtype=float) - (pole @ up) * up
    if np.linalg.norm(right) < 1e-9:
        right = np.cross(up, np.eye(3)[np.argmin(np.abs(up))])
    right = normalize(right)
    return np.array([right, np.cross(up, right), up])


def _angle_between(a: np.ndarray, b: np.ndarray) -> float:
    """Return the angle between two vectors, accurate near 0 and π."""
    a, b = normalize(np.asarray(a, dtype=float)), normalize(np.asarray(b, dtype=float))
    return float(2 * np.arctan2(np.linalg.norm(a - b), np.linalg.norm(a + b)))


def _draw_sphere(ax: 'Axes3D') -> None:
    """Draw a faint unit sphere."""
    u, v = np.linspace(0, 2 * np.pi, 37)[:, None], np.linspace(0, np.pi, 19)
    sphere = np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.ones_like(u) * np.cos(v)
    ax.plot_wireframe(*sphere, color=COLOR_SURFACE, alpha=0.18, linewidth=0.5,
                      rstride=3, cstride=3)


def _frame_sphere(ax: 'Axes3D', view_angles: Tuple[float, float]) -> None:
    """Fit the view to a unit sphere and hide the axes."""
    for setter in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        setter(-1, 1)
    ax.set_box_aspect((1, 1, 1), zoom=1.25)
    ax.set_axis_off()
    ax.view_init(*view_angles)
