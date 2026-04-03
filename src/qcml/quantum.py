import numpy as np

SIGMA_X = np.array([[0, 1], [1, 0]], dtype=complex)
SIGMA_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
SIGMA_Z = np.array([[1, 0], [0, -1]], dtype=complex)
IDENTITY_2 = np.eye(2, dtype=complex)
PROJECTOR_RYDBERG = np.array([[0, 0], [0, 1]], dtype=complex)

KET_0 = np.array([[1.0], [0.0]], dtype=complex)
KET_1 = np.array([[0.0], [1.0]], dtype=complex)
KET_G = KET_0
KET_R = KET_1


def kron_n(operators: list[np.ndarray]) -> np.ndarray:
    """Compute the Kronecker product of a non-empty sequence of operators."""
    if not operators:
        raise ValueError("kron_n requires at least one operator.")

    tensor_op = operators[0]
    for operator in operators[1:]:
        tensor_op = np.kron(tensor_op, operator)
    return tensor_op


def operator_on_site(operator: np.ndarray, site: int, num_qubits: int) -> np.ndarray:
    """Place a single-qubit operator on one site of an N-qubit Hilbert space."""
    return kron_n([operator if index == site else IDENTITY_2 for index in range(num_qubits)])
