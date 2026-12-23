"""
Spinor Visualization Package

Interactive visualization of spinors using the dihedral representation.
"""

from spinor_viz.core import (
    Spinor,
    pauli,
    spinor_rotation,
    spinor_to_halfangles,
    halfangles_to_spinor,
    spinor_to_bloch_vector,
    fix_gauge,
)
from spinor_viz.geometry import (
    DihedralFace,
    DihedralGeometry,
    dihedral_geometry,
)
from spinor_viz.compton import (
    compton_geometric,
    compton_helicity,
    compton_line_parts,
    compton_momenta,
    compton_trace,
    compton_triangle,
    minkowski,
)
from spinor_viz.momentum import (
    invariant_mass_squared,
    little_group,
    momentum_matrix,
    null_momentum,
    pole_weights,
    slash,
    spin_axis,
    split_momentum,
    splitting_surface,
)
from spinor_viz.transport import (
    charge_conjugate,
    geodesic_transporter,
    horizontal_lift,
    in_phase,
    lift_phase,
    midpoint,
    overlap_product,
    pencil_angle,
    pencil_tilt,
    ray_transporter,
    su2_axis_angle,
    transporter,
)
from spinor_viz.visualization import (
    create_interactive_3d,
    plot_spinor_2d,
    plot_spinor_3d,
    plot_complex,
    plot_compton_triangle,
    plot_pole_weights,
    plot_splitting_3d,
    plot_splitting_section,
)

__version__ = "0.1.0"

__all__ = [
    "Spinor",
    "pauli",
    "spinor_rotation",
    "spinor_to_halfangles",
    "halfangles_to_spinor",
    "spinor_to_bloch_vector",
    "fix_gauge",
    "DihedralFace",
    "DihedralGeometry",
    "dihedral_geometry",
    "compton_geometric",
    "compton_helicity",
    "compton_line_parts",
    "compton_momenta",
    "compton_trace",
    "compton_triangle",
    "minkowski",
    "invariant_mass_squared",
    "little_group",
    "momentum_matrix",
    "null_momentum",
    "pole_weights",
    "slash",
    "spin_axis",
    "split_momentum",
    "splitting_surface",
    "charge_conjugate",
    "geodesic_transporter",
    "horizontal_lift",
    "in_phase",
    "lift_phase",
    "midpoint",
    "overlap_product",
    "pencil_angle",
    "pencil_tilt",
    "ray_transporter",
    "su2_axis_angle",
    "transporter",
    "create_interactive_3d",
    "plot_spinor_2d",
    "plot_spinor_3d",
    "plot_complex",
    "plot_compton_triangle",
    "plot_pole_weights",
    "plot_splitting_3d",
    "plot_splitting_section",
]
