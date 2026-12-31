"""
Many spins and many levels: rings, graphs and simplices.

A fully entangled pair is a transporter (see :mod:`spinor_viz.pairs`). This
module asks what becomes of it when there are more spins, or more levels.

- **Rings.** A pattern of linked rings says which spins stay entangled when
  others are lost. Each link of two rings is one transporter, and the pattern
  does not depend on which one.
- **A third spin as a dial.** In a state of three spins, the result of the third
  one selects the transporter between the other two. The link breaks when the
  third spin is found along one of two directions. They coincide for the W state.
- **Graphs.** Transporters on the edges multiply along a path. Around a closed
  loop only the total rotation is independent of the axes used at the corners.
- **Simplices.** The state of a system with ``d`` levels splits the simplex of
  its ``d`` results into parts whose volumes are the Born probabilities.

A state of ``n`` spins is an array of shape ``(2, ..., 2)``, with 0 for ↑ and 1
for ↓. Rings and spins are numbered from 0.
"""

from itertools import combinations, permutations
from typing import Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from spinor_viz.pairs import Random, axis_spinors, pair_from_matrix, spin_direction

_TOL = 1e-12

Links = Iterable[Sequence[int]]


def _normalized(state: np.ndarray) -> np.ndarray:
    """Return a complex copy with unit norm."""
    state = np.asarray(state, dtype=complex)
    norm = np.linalg.norm(state)
    if norm < _TOL:
        raise ValueError("The zero state cannot be normalized")
    return state / norm


def _three_spins(state: np.ndarray) -> np.ndarray:
    """Return a normalized state of three spins."""
    state = np.asarray(state)
    if state.size != 8:
        raise ValueError("A state of three spins has eight amplitudes")
    return _normalized(state.reshape(2, 2, 2))


def ring_state(links: Links, rotations: Optional[Sequence[Sequence[np.ndarray]]] = None) -> np.ndarray:
    """
    Return the state of Quinta and André for a pattern of linked rings.

    The state is an equal sum of one piece per link. In each piece, the rings
    of that link share ``(↑...↑ + ↓...↓)/√2``. Every ring also carries a label
    that says which piece it is in, so it has two levels per link.

    Parameters
    ----------
    links : iterable of sequences of int
        The sets of rings that are linked together, such as ``[(0, 1), (0, 2)]``
        for a chain or ``[(0, 1, 2)]`` for the Borromean rings.
    rotations : sequence, optional
        For each link, one SU(2) matrix per ring of that link, in the same
        order. By default nothing is rotated.

    Returns
    -------
    np.ndarray
        One axis per ring, each of length ``2 * len(links)``.
    """
    links = [tuple(link) for link in links]
    if not links or any(len(set(link)) != len(link) or len(link) < 2 for link in links):
        raise ValueError("Each link needs at least two different rings")
    rings = 1 + max(max(link) for link in links)
    state = np.zeros((2 * len(links),) * rings, dtype=complex)
    for k, link in enumerate(links):
        piece = np.zeros((2,) * rings, dtype=complex)
        piece[(0,) * rings] = 1
        piece[tuple(int(ring in link) for ring in range(rings))] = 1
        if rotations is not None:
            for ring, g in zip(link, rotations[k]):
                piece = np.moveaxis(np.tensordot(g, piece, (1, ring)), 0, ring)
        state[(slice(2 * k, 2 * k + 2),) * rings] = piece
    return _normalized(state)


def linked_sets(links: Links) -> Set[Tuple[int, ...]]:
    """
    Return the sets of rings that stay linked when all the others are cut.

    Cutting a ring removes every link it belongs to. A set stays linked if the
    links that remain connect all its rings.
    """
    links = [frozenset(link) for link in links]
    rings = sorted(frozenset().union(*links))
    found = set()
    for size in range(2, len(rings) + 1):
        for kept in combinations(rings, size):
            inside = [link for link in links if link <= set(kept)]
            reached = {kept[0]}
            while any(link & reached and not link <= reached for link in inside):
                reached = reached.union(*(link for link in inside if link & reached))
            if reached == set(kept):
                found.add(kept)
    return found


def negativity(state: np.ndarray, first: Sequence[int], second: Sequence[int]) -> float:
    """
    Return the entanglement left between two groups when the others are lost.

    It is the sum of the negative eigenvalues of the partial transpose, without
    the sign: 0 for separate groups and 1/2 for a fully entangled pair of spins.
    """
    state = _normalized(state)
    first, second = tuple(first), tuple(second)
    lost = tuple(k for k in range(state.ndim) if k not in first + second)
    a = int(np.prod([state.shape[k] for k in first]))
    b = int(np.prod([state.shape[k] for k in second]))
    m = state.transpose(first + second + lost).reshape(a, b, -1)
    if not lost:
        return float((np.linalg.svd(m[..., 0], compute_uv=False).sum() ** 2 - 1) / 2)
    swapped = np.einsum("ijk,lmk->imlj", m, m.conj(), optimize=True).reshape(a * b, a * b)
    values = np.linalg.eigvalsh(swapped)
    return float(-values[values < 0].sum())


def stays_linked(state: np.ndarray, rings: Sequence[int], tol: float = 1e-9) -> bool:
    """
    Say whether a group of rings stays entangled when the others are lost.

    The group needs at least two rings, and must show negativity across every
    way of splitting it in two.
    """
    rings = tuple(rings)
    if len(set(rings)) != len(rings) or len(rings) < 2:
        raise ValueError("A group needs at least two different rings")
    splits = [
        (rings[:1] + rest, tuple(r for r in rings[1:] if r not in rest))
        for size in range(len(rings) - 1) for rest in combinations(rings[1:], size)
    ]
    return all(negativity(state, *split) > tol for split in splits)


def measure_spin(state: np.ndarray, which: int, axis: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Measure one spin of many along ``axis``.

    Returns
    -------
    probabilities : np.ndarray
        Chances of the outcomes + and -.
    states : list of np.ndarray
        The state of the other spins after each outcome. It is zero when that
        outcome cannot happen.
    """
    state = _normalized(state)
    left = [np.tensordot(state, xi.conj(), (which, 0)) for xi in axis_spinors(axis).T]
    size = np.array([np.linalg.norm(s) for s in left])
    return size**2, [s / n if n > _TOL else np.zeros_like(s) for s, n in zip(left, size)]


def link_strength(state: np.ndarray, directions: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return what finding the third of three spins along a direction does.

    Parameters
    ----------
    state : np.ndarray
        A state of three spins.
    directions : np.ndarray
        Unit vectors, shape (..., 3).

    Returns
    -------
    chances, strengths : np.ndarray
        The chance of finding the third spin along each direction, and the
        concurrence of the other two in that case.
    """
    state = _three_spins(state)
    x, y, z = np.moveaxis(np.asarray(directions, dtype=float), -1, 0)
    half = np.arctan2(np.hypot(x, y), z) / 2
    found = np.stack([np.cos(half) + 0j, np.sin(half) * np.exp(1j * np.arctan2(y, x))])
    m = np.tensordot(state, found.conj(), (2, 0))
    chances = (np.abs(m) ** 2).sum(axis=(0, 1))
    determinant = np.abs(m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0])
    return chances, 2 * determinant / np.where(chances > _TOL, chances, 1)


def _pencil(state: np.ndarray) -> Tuple[complex, complex, complex]:
    """Return the coefficients of the determinant as a quadratic form in the third spinor."""
    up, down = np.moveaxis(_three_spins(state), 2, 0)
    a, c = np.linalg.det(up), np.linalg.det(down)
    return a, np.linalg.det(up + down) - a - c, c


def breaking_points(state: np.ndarray) -> np.ndarray:
    """
    Return the two directions of the third spin that break the link.

    If the third of three spins is found along either of them, the other two
    are separate. The directions are opposite for the GHZ state, and equal for
    the W state. Rows of the result are unit vectors.

    Raises
    ------
    ValueError
        If the other two spins are separate whatever happens to the third.
    """
    a, b, c = _pencil(state)
    if max(abs(a), abs(b), abs(c)) < _TOL:
        raise ValueError("The first two spins are never linked")
    root = np.sqrt(b * b - 4 * a * c + 0j)
    t = -(b + root if abs(b + root) >= abs(b - root) else b - root) / 2
    if abs(t) < _TOL:
        pairs = [(0, 1), (0, 1)] if abs(a) >= abs(c) else [(1, 0), (1, 0)]
    else:
        pairs = [(t, a), (c, t)]
    return np.array([spin_direction(np.conj(np.array(p, dtype=complex))) for p in pairs])


def three_tangle(state: np.ndarray) -> float:
    """
    Return the entanglement that belongs to all three spins together.

    It is 1 for the GHZ state, and 0 when the breaking points coincide, as for
    the W state.
    """
    a, b, c = _pencil(state)
    return float(4 * abs(b * b - 4 * a * c))


def pair_concurrence(state: np.ndarray, first: int, second: int) -> float:
    """Return the concurrence of two spins when all the others are lost."""
    state = _normalized(state)
    m = np.moveaxis(state, (first, second), (0, 1)).reshape(4, -1)
    flip = np.fliplr(np.diag([-1, 1, 1, -1]))
    values = np.linalg.svd(m.T @ flip @ m, compute_uv=False)
    return float(max(0, 2 * values[0] - values.sum()))


def loop_rotation(rotations: Sequence[np.ndarray]) -> np.ndarray:
    """Return the total rotation of transporters applied one after the other."""
    total = np.eye(2, dtype=complex)
    for g in rotations:
        total = np.asarray(g) @ total
    return total


def loop_chance(rotations: Sequence[np.ndarray]) -> float:
    """
    Return the chance that every corner of a closed loop is found in a singlet.

    Each edge is a fully entangled pair with the given transporter, and each
    corner holds two spins, one from each of its edges. For ``n`` edges and a
    total rotation by the angle ``Ω`` the chance is ``4**(1 - n) cos²(Ω/2)``.
    """
    singlet = pair_from_matrix(np.eye(2)).conj()
    path = np.eye(2, dtype=complex)
    for g in rotations:
        path = path @ pair_from_matrix(g) @ singlet
    return float(abs(np.trace(path)) ** 2)


def tetrahedron(arrows: np.ndarray) -> np.ndarray:
    """
    Return the tetrahedron whose faces are given by four arrows that add to zero.

    Each arrow is normal to a face, points outwards, and has the length of that
    face's area. Vertex ``i`` of the result is the one opposite to face ``i``,
    and the vertices are centered on the origin.
    """
    arrows = np.asarray(arrows, dtype=float)
    if arrows.shape != (4, 3):
        raise ValueError("A tetrahedron needs four arrows")
    if np.linalg.norm(arrows.sum(axis=0)) > 1e-9 * np.linalg.norm(arrows):
        raise ValueError("The arrows do not add up to zero")
    volume = arrows[0] @ np.cross(arrows[1], arrows[2])
    if abs(volume) < _TOL:
        raise ValueError("The arrows lie in a plane")
    edges = np.cross(arrows[[1, 2, 0]], arrows[[2, 0, 1]])
    edges *= -np.sign(volume) * np.sqrt(2 / abs(volume))
    vertices = np.vstack([edges, np.zeros(3)])
    return vertices - vertices.mean(axis=0)


def simplex_points(levels: int, count: int, rng: Random = None) -> np.ndarray:
    """Return points spread evenly over the simplex, as ``levels`` shares that add to 1."""
    return np.random.default_rng(rng).dirichlet(np.ones(levels), count)


def simplex_outcomes(probabilities: np.ndarray, points: np.ndarray) -> np.ndarray:
    """
    Return the result given by each point of the simplex.

    The point with coordinates ``probabilities`` splits the simplex into one
    part for each corner, on the side opposite to it. The part opposite to
    corner ``i`` holds the share ``probabilities[i]`` of the volume, and gives
    the result ``i``.
    """
    p = np.asarray(probabilities, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(p > 0, np.asarray(points, dtype=float) / p, np.inf)
    return np.argmin(ratio, axis=-1)


def antisymmetric_state(levels: int) -> np.ndarray:
    """
    Return the state of ``levels`` particles that changes sign in every exchange.

    Each particle has that many levels. Two levels give the singlet.
    """
    state = np.zeros((levels,) * levels, dtype=complex)
    for order in permutations(range(levels)):
        state[order] = np.linalg.det(np.eye(levels)[list(order)])
    return _normalized(state)
