"""A tiny linear layer example for learning PyTorch modules."""

import torch
from torch import nn


class MyLinear(nn.Module):
    """A minimal reimplementation of a fully connected layer."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.02)
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight.t() + self.bias


def demo() -> None:
    x = torch.randn(4, 8)
    layer = MyLinear(in_features=8, out_features=3)
    y = layer(x)
    print("input shape:", x.shape)
    print("output shape:", y.shape)


if __name__ == "__main__":
    demo()
