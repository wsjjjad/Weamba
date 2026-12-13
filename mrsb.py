"""Weamba multi-router scanning, Section 3.3 and Figure 3."""
from functools import lru_cache

import torch
from torch import nn


@lru_cache(maxsize=16)
def routes(height, width, device):
    """Zero-based patch indices. Each route visits every patch once."""
    grid = torch.arange(height * width).view(height, width)
    z = grid.flatten()
    snake = grid.clone()
    snake[1::2] = snake[1::2].flip(1)
    diagonal = [
        row * width + col
        for total in range(height + width - 1)
        for row in range(max(0, total - width + 1), min(height, total + 1))
        for col in [total - row]
    ]
    order = torch.stack((z, snake.flatten(), torch.tensor(diagonal)))
    return order.to(device), order.argsort(dim=1).to(device)


class MRSB(nn.Module):
    """Apply a shared sequence model to Z, S and W paths on a BHWC grid."""

    def __init__(self, sequence_model):
        super().__init__()
        self.sequence_model = sequence_model

    def forward(self, x):
        batch, height, width, channels = x.shape
        order, inverse = routes(height, width, x.device)
        tokens = x.flatten(1, 2)
        streams = tokens[:, order].flatten(0, 1).contiguous()
        scanned = self.sequence_model(streams).reshape(batch, 3, -1, channels)
        # Align each path with the original pixel grid before fusion.
        aligned = scanned.gather(2, inverse[None, :, :, None].expand_as(scanned))
        return aligned.mean(dim=1).reshape_as(x)
