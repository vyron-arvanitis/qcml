import torch
from torch import nn


class LinearClassifier(nn.Module):
    """Single-layer linear classifier."""

    def __init__(self, input_dim: int = 288, num_classes: int = 10):
        super().__init__()
        self.linear = nn.Linear(input_dim, num_classes)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.linear(inputs)


class FeedForwardNN(nn.Module):
    """Small feed-forward classifier used in the PCA baseline notebook."""

    def __init__(self, input_dim: int = 288, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs)
