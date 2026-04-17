"""A minimal self-attention example."""

import math

import torch
from torch import nn


class SelfAttention(nn.Module):
    """Single-head self-attention for learning purposes."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        scale = math.sqrt(q.size(-1))
        attn_scores = q @ k.transpose(-2, -1) / scale
        attn_weights = torch.softmax(attn_scores, dim=-1)
        output = attn_weights @ v
        return self.out_proj(output), attn_weights


def demo() -> None:
    x = torch.randn(2, 5, 16)
    module = SelfAttention(dim=16)
    output, weights = module(x)
    print("output shape:", output.shape)
    print("attention weights shape:", weights.shape)


if __name__ == "__main__":
    demo()
