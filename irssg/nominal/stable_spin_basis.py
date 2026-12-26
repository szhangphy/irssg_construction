import numpy as np
from scipy.spatial.transform import Rotation
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]],
                  [[1, 0], [0, -1]]], dtype=complex)

def stable_spinor(basis):
    """Lift a proper orthogonal basis using a stable unit quaternion."""
    basis = np.asarray(basis, dtype=float)
    if basis.shape != (3, 3) or not np.isfinite(basis).all():
        raise ValueError('Invalid spin basis')
    np.testing.assert_allclose(basis.T @ basis, np.eye(3), rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(basis), 1, rtol=0, atol=1e-12)
    x, y, z, w = Rotation.from_matrix(basis).as_quat()
    spinor = np.array([[w - 1j*z, -y - 1j*x],
                       [y - 1j*x, w + 1j*z]])
    np.testing.assert_allclose(spinor.conj().T @ spinor, np.eye(2), rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(spinor), 1, rtol=0, atol=1e-12)
    # Verify the lift's convention, not just its normalization.
    np.testing.assert_allclose(spinor @ PAULI @ spinor.conj().T,
                               np.einsum('ij,iab->jab', basis, PAULI), rtol=0, atol=1e-12)
    return spinor
