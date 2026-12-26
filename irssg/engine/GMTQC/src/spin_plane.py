"""Align the coset representation with the pure spin mirror of a plane."""
import numpy as np

OP_TOL = 1e-4
FRAME_TOL = 1e-9


def plane_basis(rotations):
    """Columns are in-plane x, y and a common fixed normal in the input basis.

    The finite O(2) quotient is stored in a 3D chart with a trivial
    normal component. Its nontrivial mirror need not be in the xy chart.
    Pick the normal in the common +1 space, not in the reversing space.
    """
    u = np.asarray(rotations, dtype=float)
    identity = np.eye(3)
    if u.ndim != 3 or u.shape[1:] != (3, 3) or len(u) == 0 or not np.isfinite(u).all():
        raise ValueError("Missing or invalid coplanar action")
    if np.max(abs(u @ u.transpose(0, 2, 1) - identity)) > FRAME_TOL:
        raise ValueError("Nonorthogonal spin operation")
    if np.max(abs(u[:, :, 2] - identity[2])) <= FRAME_TOL:
        return identity
    _, singular, axes = np.linalg.svd((u - identity).reshape(-1, 3), full_matrices=False)
    fixed = axes[singular <= FRAME_TOL]
    if not len(fixed):
        raise ValueError("No common fixed normal for the coplanar quotient")
    projection = fixed.T @ fixed
    # A multidimensional fixed space allows equivalent frames. Coordinate
    # choices are independent of all crystallographic data and labels.
    def unit_axis(projector, order):
        candidates = projector[:, order]
        axis = candidates[:, np.argmax(np.linalg.norm(candidates, axis=0))]
        return axis / np.linalg.norm(axis)
    n = unit_axis(projection, [2, 1, 0])
    x = unit_axis(identity - np.outer(n, n), [0, 1, 2])
    basis = np.column_stack((x, np.cross(n, x), n))
    if abs(np.linalg.det(basis)-1) > FRAME_TOL or np.max(abs(u @ n - n)) > FRAME_TOL:
        raise ValueError("Invalid right-handed spin frame")
    return basis


def in_plane(rotations):
    """Use one SO(3) conjugation for every coset; do not change spatial data."""
    basis = plane_basis(rotations)
    changed = not np.array_equal(basis, np.eye(3))
    aligned = (basis.T @ np.asarray(rotations) @ basis) if changed else rotations
    v = np.asarray(aligned)
    if np.max(abs(v[:, :, 2] - np.eye(3)[2])) > FRAME_TOL:
        raise ValueError("The spin-plane normal was not preserved")
    # Distinct H cosets must act differently on the ordered spin plane.
    planar = v[:, :2, :2]
    dist = np.max(abs(planar[:, None] - planar[None, :]), axis=(2, 3))
    if np.count_nonzero(dist < OP_TOL) != len(v):
        raise ValueError("Non-faithful coplanar spin quotient")
    return aligned
