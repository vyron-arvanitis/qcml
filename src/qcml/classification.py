from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

from .quantum import KET_G, PROJECTOR_RYDBERG, SIGMA_X, SIGMA_Z, operator_on_site


@dataclass
class MnistPcaData:
    x_train: np.ndarray
    x_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    pca_components: int


def rydberg_hamiltonian(
    num_qubits: int,
    deltas: np.ndarray,
    interaction_dimension: float,
    coupling_strength: float,
    omega: float,
    spacing: float,
) -> np.ndarray:
    """Construct the Rydberg Hamiltonian for a 1D chain."""
    hamiltonian = np.zeros((2**num_qubits, 2**num_qubits), dtype=complex)

    for site in range(num_qubits):
        hamiltonian += (omega / 2.0) * operator_on_site(SIGMA_X, site, num_qubits)

    for site in range(num_qubits):
        hamiltonian += -deltas[site] * operator_on_site(PROJECTOR_RYDBERG, site, num_qubits)

    for i in range(num_qubits):
        for j in range(i + 1, num_qubits):
            distance = spacing * abs(i - j)
            interaction = coupling_strength / (distance**interaction_dimension)
            hamiltonian += (
                interaction
                * operator_on_site(PROJECTOR_RYDBERG, i, num_qubits)
                @ operator_on_site(PROJECTOR_RYDBERG, j, num_qubits)
            )

    return hamiltonian


def build_observables(num_qubits: int) -> list[np.ndarray]:
    """Build single-site Z and pairwise ZZ observables."""
    observables: list[np.ndarray] = []

    for site in range(num_qubits):
        observables.append(operator_on_site(SIGMA_Z, site, num_qubits))

    for i in range(num_qubits):
        for j in range(i + 1, num_qubits):
            observables.append(
                operator_on_site(SIGMA_Z, i, num_qubits) @ operator_on_site(SIGMA_Z, j, num_qubits)
            )

    return observables


def simulate_dynamics(
    deltas: np.ndarray,
    observables: list[np.ndarray],
    num_qubits: int,
    coupling_strength: float = 0.0,
    omega: float = 2 * np.pi,
    interaction_dimension: float = 6,
    spacing: float = 10,
    total_time: float = 4.0,
    dt: float = 0.5,
) -> np.ndarray:
    """Simulate time evolution and return the flattened expectation-value feature vector."""
    hamiltonian = rydberg_hamiltonian(
        num_qubits=num_qubits,
        deltas=deltas,
        interaction_dimension=interaction_dimension,
        coupling_strength=coupling_strength,
        omega=omega,
        spacing=spacing,
    )

    initial_state = KET_G
    for _ in range(num_qubits - 1):
        initial_state = np.kron(initial_state, KET_G)

    propagator = expm(-1j * hamiltonian * dt)
    state = initial_state
    steps = int(total_time / dt)
    features: list[float] = []

    for _ in range(steps):
        for observable in observables:
            expectation = np.einsum("i,ij,j->", np.conj(state), observable, state).real
            features.append(float(expectation))
        state = propagator @ state

    return np.array(features, dtype=float)


def load_mnist_pca_data(
    n_components: int = 8,
    data_root: str = "./data",
    separate_test_scaling: bool = True,
) -> MnistPcaData:
    """Load MNIST, flatten, apply PCA, and scale each component to [-6, 6]."""
    from sklearn.decomposition import PCA
    from torchvision import datasets, transforms

    transform = transforms.ToTensor()
    train_dataset = datasets.MNIST(root=data_root, train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root=data_root, train=False, download=True, transform=transform)

    x_train = train_dataset.data.float() / 255.0
    x_test = test_dataset.data.float() / 255.0

    x_train_flat = x_train.reshape(-1, 28 * 28)
    x_test_flat = x_test.reshape(-1, 28 * 28)

    pca = PCA(n_components=n_components)
    x_train_pca = pca.fit_transform(x_train_flat)
    x_test_pca = pca.transform(x_test_flat)

    x_train_scaled = scale_features(x_train_pca, x_train_pca.min(axis=0), x_train_pca.max(axis=0))
    if separate_test_scaling:
        x_test_scaled = scale_features(x_test_pca, x_test_pca.min(axis=0), x_test_pca.max(axis=0))
    else:
        x_test_scaled = scale_features(x_test_pca, x_train_pca.min(axis=0), x_train_pca.max(axis=0))

    return MnistPcaData(
        x_train=x_train_scaled,
        x_test=x_test_scaled,
        y_train=train_dataset.targets.numpy(),
        y_test=test_dataset.targets.numpy(),
        pca_components=n_components,
    )


def scale_features(
    values: np.ndarray,
    min_values: np.ndarray,
    max_values: np.ndarray,
    lower: float = -6.0,
    upper: float = 6.0,
) -> np.ndarray:
    """Scale features component-wise into a fixed interval."""
    span = np.where(max_values - min_values == 0, 1.0, max_values - min_values)
    return (upper - lower) * (values - min_values) / span + lower


def generate_qrc_feature_matrix(
    delta_matrix: np.ndarray,
    observables: list[np.ndarray],
    num_qubits: int,
    coupling_strength: float,
    total_time: float = 4.0,
    dt: float = 0.5,
) -> np.ndarray:
    """Generate one QRC feature vector per sample."""
    feature_rows = [
        simulate_dynamics(
            deltas=delta_values,
            observables=observables,
            num_qubits=num_qubits,
            coupling_strength=coupling_strength,
            total_time=total_time,
            dt=dt,
        )
        for delta_values in delta_matrix
    ]
    return np.asarray(feature_rows, dtype=float)


def to_torch_split(features: np.ndarray, labels: np.ndarray, num_samples: int | None = None):
    """Convert numpy feature arrays and labels into sliced torch tensors."""
    import torch

    if num_samples is not None:
        features = features[:num_samples]
        labels = labels[:num_samples]

    x_tensor = torch.tensor(features, dtype=torch.float32)
    y_tensor = torch.tensor(labels, dtype=torch.long)
    return x_tensor, y_tensor
