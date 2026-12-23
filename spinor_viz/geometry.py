"""
Geometry of the dihedral representation.

A spinor fixes a plane (normal to its Bloch vector) that meets the reference
xy-plane at the dihedral angle θ. The two *dihedral faces* are parallel to the
bisector planes of that angle. They are always perpendicular to each other, so
θ is not the angle between them.

Each face carries an oriented marker, whose angle is the argument of the
matching spinor component. The angle is measured from the directed hinge
``z × n``, counterclockwise about the face normal, for both faces.
"""

from dataclasses import dataclass
from typing import Union

import numpy as np

from spinor_viz.core import Spinor

PLACEMENTS = ("offset", "central")

_TOL = 1e-8


@dataclass(frozen=True)
class DihedralFace:
    """
    One face circle with its phase marker.

    Attributes
    ----------
    center, radius, normal :
        The circle; ``normal`` is the unit normal that orients the face.
    hinge, transverse :
        Orthonormal in-plane axes; ``hinge`` is the zero of the marker angle
        and ``transverse = normal × hinge``.
    marker_angle :
        Argument of the spinor component, in (-π, π].
    contact :
        Point where the circle touches the equator (offset placement).
    visible :
        False when the component vanishes. The face then has no marker.
    """

    center: np.ndarray
    radius: float
    normal: np.ndarray
    hinge: np.ndarray
    transverse: np.ndarray
    marker_angle: float
    contact: np.ndarray
    visible: bool

    @property
    def marker_direction(self) -> np.ndarray:
        """Unit vector along the marker."""
        return (np.cos(self.marker_angle) * self.hinge
                + np.sin(self.marker_angle) * self.transverse)

    @property
    def marker_tip(self) -> np.ndarray:
        """Point of the circle the marker points to."""
        return self.center + self.radius * self.marker_direction

    @property
    def marker_corner(self) -> np.ndarray:
        """End of the real part of the marker, laid along the hinge."""
        return self.center + self.radius * np.cos(self.marker_angle) * self.hinge

    def circle(self, n_points: int = 101) -> np.ndarray:
        """
        Sample the circle as an array of shape (n_points, 3).

        An odd number of points includes both ends of the hinge diameter.
        """
        t = np.linspace(0, 2 * np.pi, n_points)
        return self.center + self.radius * (
            np.outer(np.cos(t), self.hinge) + np.outer(np.sin(t), self.transverse)
        )


@dataclass(frozen=True)
class DihedralGeometry:
    """The full scene: sphere radius, angles, and the two faces."""

    sphere_radius: float
    theta: float
    phi: float
    shared_point: np.ndarray
    up: DihedralFace
    down: DihedralFace
    placement: str


def dihedral_geometry(
    spinor: Union[Spinor, np.ndarray],
    placement: str = "offset",
) -> DihedralGeometry:
    """
    Compute the dihedral faces of a spinor.

    Parameters
    ----------
    spinor : Spinor or np.ndarray
        The spinor ψ. The sphere has radius ``u = ψ†ψ``.
    placement : {"offset", "central"}
        - ``"offset"``: the faces are shifted to share the highest point of the
          rotated equator. Their radii are ``u cos(θ/2)`` and ``u sin(θ/2)``,
          so the disk areas are proportional to the Born weights.
        - ``"central"``: the faces pass through the center, giving two great
          circles. The same values are then the semi-minor axes of their
          projections onto the xy-plane.

    Notes
    -----
    When one component vanishes, φ is undefined. It is set to 0, and the
    surviving marker shows the phase of the other component.

    The hinge reverses when the Bloch vector crosses a pole, so the marker of
    the larger face reverses in space there, although the spinor and the marker
    angle vary smoothly. This is not the sign change of the spinor.
    """
    if placement not in PLACEMENTS:
        raise ValueError(f"placement must be one of {PLACEMENTS}, got {placement!r}")
    if isinstance(spinor, Spinor):
        spinor = spinor.components
    s = np.asarray(spinor, dtype=complex).flatten()
    if len(s) != 2:
        raise ValueError("Spinor must be a 2-element vector")

    norm = np.linalg.norm(s)
    u = float(norm ** 2)
    has_up, has_down = np.abs(s) > _TOL * max(norm, 1.0)
    psi_up, psi_down = np.angle(s)
    phi = float((psi_down - psi_up) % (2 * np.pi)) if has_up and has_down else 0.0
    half_theta = float(np.arctan2(abs(s[1]), abs(s[0])))
    c, d = np.cos(half_theta), np.sin(half_theta)

    e_r = np.array([np.cos(phi), np.sin(phi), 0.0])
    e_z = np.array([0.0, 0.0, 1.0])
    hinge = np.array([-np.sin(phi), np.cos(phi), 0.0])

    def face(normal, radius, offset, psi, contact, visible) -> DihedralFace:
        if placement == "central":
            center, radius = np.zeros(3), u
        else:
            center = offset * normal
        return DihedralFace(
            center=center, radius=float(radius), normal=normal, hinge=hinge,
            transverse=np.cross(normal, hinge), marker_angle=float(psi),
            contact=contact, visible=bool(visible),
        )

    return DihedralGeometry(
        sphere_radius=u,
        theta=2 * half_theta,
        phi=phi,
        shared_point=u * (-np.cos(2 * half_theta) * e_r + np.sin(2 * half_theta) * e_z),
        up=face(d * e_r + c * e_z, u * c, u * d, psi_up, u * e_r, has_up),
        down=face(-c * e_r + d * e_z, u * d, u * c, psi_down, -u * e_r, has_down),
        placement=placement,
    )
