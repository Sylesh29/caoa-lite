"""Symmetry Encoder Module (SEM): binary symmetric-vs-not classifier on the canonical CAD cloud.

Paper: Point Transformer V3 run on the CAD (not the scan); here a small PointNet. The
64-d embedding feeds the OCAM heads; the logit is supervised with BCE.
"""

from __future__ import annotations

import torch
from torch import nn

from caoa_lite.models.encoders import PointNetEncoder


class SEMNet(nn.Module):
    def __init__(self, widths: list[int] = (64, 128, 256), emb_dim: int = 64):
        super().__init__()
        self.encoder = PointNetEncoder(3, list(widths), 128)
        self.emb = nn.Sequential(nn.ReLU(inplace=True), nn.Linear(128, emb_dim), nn.ReLU(inplace=True))
        self.cls = nn.Linear(emb_dim, 1)
        self.emb_dim = emb_dim

    def forward(self, cad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e = self.emb(self.encoder(cad))
        return self.cls(e).squeeze(-1), e
