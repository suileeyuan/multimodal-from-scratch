"""A tiny MLP example for classification-style learning."""

import torch
from torch import nn


class SimpleMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def demo() -> None:
    model = SimpleMLP(input_dim=16, hidden_dim=32, num_classes=4)
    x = torch.randn(2, 16)
    logits = model(x)
    print("logits shape:", logits.shape)


if __name__ == "__main__":
    demo()
