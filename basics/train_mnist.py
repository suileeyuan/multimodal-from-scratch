"""A minimal training script using synthetic data.

This file focuses on the standard training loop structure so it can run
without external datasets. It can later be replaced with real MNIST data.
"""

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from mlp import SimpleMLP


def build_fake_mnist(num_samples: int = 512) -> TensorDataset:
    images = torch.randn(num_samples, 28 * 28)
    labels = torch.randint(0, 10, (num_samples,))
    return TensorDataset(images, labels)


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def evaluate(model: nn.Module, dataloader: DataLoader, device: torch.device) -> float:
    model.eval()
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            predictions = logits.argmax(dim=1)
            total_correct += (predictions == labels).sum().item()
            total_samples += labels.size(0)

    return total_correct / total_samples


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = build_fake_mnist()
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)

    model = SimpleMLP(input_dim=28 * 28, hidden_dim=128, num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    for epoch in range(5):
        train_loss = train_one_epoch(model, dataloader, criterion, optimizer, device)
        train_acc = evaluate(model, dataloader, device)
        print(
            f"epoch={epoch + 1} "
            f"train_loss={train_loss:.4f} "
            f"train_acc={train_acc:.4f}"
        )


if __name__ == "__main__":
    main()
