"""Local feature modulation, equations 7–8. Adapted from MambaIR ChannelAttention."""
from torch import nn


class LFMB(nn.Module):
    """Reweight channels of a normalized BHWC feature map."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        features = x.permute(0, 3, 1, 2)
        return x * self.attention(features).permute(0, 2, 3, 1)
