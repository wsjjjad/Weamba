"""Reference local-enhanced state space module for BCHW restoration features."""
from torch import nn
from lfmb import LFMB
from mrsb import MRSB


class LSSM(nn.Module):
    def __init__(self, channels=32, sequence_model=None):
        super().__init__()
        if sequence_model is None:
            from mamba_ssm import Mamba
            sequence_model = Mamba(d_model=channels)
        self.norm = nn.LayerNorm(channels)
        self.local = LFMB(channels)
        self.project = nn.Linear(channels, 2 * channels)
        self.spatial = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.SiLU(),
        )
        self.scan = MRSB(sequence_model)
        self.scan_norm = nn.LayerNorm(channels)
        self.gate = nn.SiLU()
        self.out = nn.Linear(channels, channels)
        self.ffn = nn.Sequential(
            nn.LayerNorm(channels), nn.Linear(channels, 2 * channels),
            nn.GELU(), nn.Linear(2 * channels, channels),
        )

    def forward(self, x):
        skip = x.permute(0, 2, 3, 1)
        features = self.norm(skip)
        local = self.local(features)
        content, gate = self.project(features).chunk(2, dim=-1)
        content = self.spatial(content.permute(0, 3, 1, 2))
        context = self.scan(content.permute(0, 2, 3, 1))
        global_features = self.out(self.scan_norm(context) * self.gate(gate))
        fused = skip + local + global_features
        return (fused + self.ffn(fused)).permute(0, 3, 1, 2).contiguous()
