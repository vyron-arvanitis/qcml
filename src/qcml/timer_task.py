import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm

from .quantum import KET_0, KET_1, SIGMA_X, SIGMA_Z, operator_on_site


def random_coupling(
    num_qubits: int,
    low: float = -0.5,
    high: float = 0.5,
    same: bool = False,
) -> np.ndarray:
    """Generate a symmetric Ising coupling matrix."""
    if same:
        couplings = np.full((num_qubits, num_qubits), 0.5)
    else:
        couplings = np.random.uniform(low, high, size=(num_qubits, num_qubits))
        couplings = (couplings + couplings.T) / 2.0

    np.fill_diagonal(couplings, 0.0)
    return couplings


def ising_hamiltonian(num_qubits: int, couplings: np.ndarray, g: float = 1.0) -> np.ndarray:
    """Construct the transverse-field Ising Hamiltonian."""
    if couplings.shape != (num_qubits, num_qubits):
        raise ValueError("couplings must be an NxN matrix.")

    hamiltonian = np.zeros((2**num_qubits, 2**num_qubits), dtype=complex)
    for i in range(num_qubits):
        hamiltonian += g * operator_on_site(SIGMA_Z, i, num_qubits)
        for j in range(i + 1, num_qubits):
            hamiltonian += couplings[i, j] * operator_on_site(SIGMA_X, i, num_qubits) @ operator_on_site(
                SIGMA_X, j, num_qubits
            )

    return hamiltonian


def infinite_temperature_state(num_qubits: int) -> np.ndarray:
    """Return the maximally mixed density matrix."""
    dimension = 2**num_qubits
    return np.eye(dimension, dtype=complex) / dimension


def quantum_state(signal_value: float) -> NDArray[np.complex128]:
    """Generate a single-qubit pure state from a scalar input signal in [0, 1]."""
    return np.sqrt(1 - signal_value) * KET_0 + np.sqrt(signal_value) * KET_1


def density_matrix(signal_value: float) -> NDArray[np.complex128]:
    """Construct the one-qubit density matrix for an input signal value."""
    psi = quantum_state(signal_value)
    return psi @ psi.conj().T


def partial_trace_first_qubit(rho: NDArray[np.complex128], num_qubits: int) -> NDArray[np.complex128]:
    """Trace out the first qubit from an N-qubit density matrix."""
    dim_rest = 2 ** (num_qubits - 1)
    reshaped = rho.reshape(2, dim_rest, 2, dim_rest)
    return np.einsum("ijik->jk", reshaped)


def inject_input_state(
    rho_input: NDArray[np.complex128],
    rho_previous: NDArray[np.complex128],
    num_qubits: int,
) -> NDArray[np.complex128]:
    """Replace the first qubit with the provided single-qubit state."""
    return np.kron(rho_input, partial_trace_first_qubit(rho_previous, num_qubits))


def evolution_matrix(hamiltonian: np.ndarray, tau: float, virtual_nodes: int) -> np.ndarray:
    """Construct the unitary evolution operator for one virtual-node subinterval."""
    return expm(-1j * hamiltonian * (tau / virtual_nodes))


def evolve_system_measure(
    hamiltonian: np.ndarray,
    input_signal: np.ndarray,
    total_steps: int,
    virtual_nodes: int,
    num_qubits: int,
    tau: float = 1.0,
) -> np.ndarray:
    """Evolve the system and collect [bias, z-expectations] features."""
    features = np.zeros((total_steps, 1 + num_qubits * virtual_nodes))
    features[:, 0] = 1.0

    rho_previous = infinite_temperature_state(num_qubits)
    unitary = evolution_matrix(hamiltonian, tau, virtual_nodes)

    for t in range(total_steps):
        rho = inject_input_state(density_matrix(float(input_signal[t])), rho_previous, num_qubits)
        rho_previous = rho

        for node in range(virtual_nodes):
            rho = unitary @ rho @ unitary.conj().T
            for qubit in range(num_qubits):
                column = 1 + node * num_qubits + qubit
                z_op = operator_on_site(SIGMA_Z, qubit, num_qubits)
                features[t, column] = np.real(np.trace(rho @ z_op))

    return features


def generate_target_signals(total_steps: int, cue_time: int, timer_delays: list[int]) -> np.ndarray:
    """Generate one target pulse per requested delay."""
    targets = np.zeros((total_steps, len(timer_delays)), dtype=int)
    for index, delay in enumerate(timer_delays):
        threshold = cue_time + delay
        if threshold < total_steps:
            targets[threshold, index] = 1
    return targets


def fit_linear_readout(features: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit a linear readout with the pseudo-inverse and return weights and predictions."""
    weights = np.linalg.pinv(features) @ targets
    predictions = features @ weights
    return weights, predictions


def plot_timer_predictions(
    timesteps: np.ndarray,
    target_signal: np.ndarray,
    predictions: np.ndarray,
    timer_delays: list[int],
    virtual_nodes: int,
    coupling_type: str = "random",
) -> None:
    """Plot target and predicted timer-task outputs."""
    fig, axes = plt.subplots(nrows=len(timer_delays), ncols=1, figsize=(10, 8), sharex=True)
    if len(timer_delays) == 1:
        axes = [axes]

    for index, delay in enumerate(timer_delays):
        ax = axes[index]
        ax.plot(timesteps, target_signal[:, index], label="Target", linestyle="--")
        ax.plot(timesteps, predictions[:, index], label="Prediction", alpha=0.8)
        ax.set_ylabel("Signal")
        ax.set_title(rf"Timer Delay $\tau$ = {delay}")
        ax.legend(loc="upper right")
        ax.grid(True)

        if index == 0:
            info_text = f"Virtual Nodes V = {virtual_nodes}\nCoupling J: {coupling_type}"
            ax.text(
                0.01,
                0.95,
                info_text,
                transform=ax.transAxes,
                fontsize=10,
                verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
            )

    axes[-1].set_xlabel("Timestep (k)")
    plt.tight_layout()
    plt.show()
