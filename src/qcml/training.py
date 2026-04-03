import os

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from torch import nn, optim
from torch.optim.lr_scheduler import ReduceLROnPlateau


def train_classifier(
    model: nn.Module,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    epochs: int = 400,
    lr: float = 87e-3,
    patience: int = 25,
    min_delta: float = 1e-5,
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Train a classifier with LR scheduling and early stopping."""
    model = model.to(x_train.device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=patience)

    train_accs: list[float] = []
    test_accs: list[float] = []
    train_losses: list[float] = []
    test_losses: list[float] = []
    best_val_loss = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        outputs = model(x_train)
        loss = loss_fn(outputs, y_train)
        loss.backward()
        optimizer.step()

        train_losses.append(loss.item())
        preds = outputs.argmax(dim=1)
        train_accs.append((preds == y_train).float().mean().item())

        model.eval()
        with torch.no_grad():
            val_outputs = model(x_test)
            val_loss = loss_fn(val_outputs, y_test)
            val_preds = val_outputs.argmax(dim=1)
            val_acc = (val_preds == y_test).float().mean().item()

        test_losses.append(val_loss.item())
        test_accs.append(val_acc)

        scheduler.step(val_loss)
        if val_loss.item() < best_val_loss - min_delta:
            best_val_loss = val_loss.item()
            best_state = model.state_dict()
        if scheduler.num_bad_epochs >= patience:
            print(f"Early stopping at epoch {epoch}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return train_accs, test_accs, train_losses, test_losses


def predict_logits(model: nn.Module, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Run inference and return predicted labels and logits."""
    model.eval()
    with torch.no_grad():
        logits = model(inputs)
        predictions = logits.argmax(dim=1)
    return predictions, logits


def plot_classifier_results(
    train_losses,
    test_losses,
    train_accs,
    test_accs,
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    test_acc: float,
    title: str,
    save_path: str | None = None,
) -> None:
    """Plot losses, accuracies, and the confusion matrix."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(train_losses, label="Train Loss")
    axes[0].plot(test_losses, label="Test Loss")
    axes[0].set_title("Training and Test Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(train_accs, label="Train Acc")
    axes[1].plot(test_accs, label="Test Acc")
    axes[1].set_title(f"Accuracy Curves {title}")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True)

    cm = confusion_matrix(y_true.cpu(), y_pred.cpu())
    disp = ConfusionMatrixDisplay(cm)
    disp.plot(ax=axes[2], cmap="Blues", colorbar=True)
    axes[2].set_title(f"Confusion Matrix\n(Test Acc={test_acc:.4f})")

    plt.tight_layout()
    if save_path:
        directory = os.path.dirname(save_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
