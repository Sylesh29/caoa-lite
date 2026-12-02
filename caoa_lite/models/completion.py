"""PCN-style coarse-to-fine completion with a folding decoder (stand-in for ODGNet / CAPCM).

Encoder: PointNet -> global feature ``g``. Coarse: MLP(g) -> ``n_coarse`` points.
Fine: each coarse point is expanded with a ``grid x grid`` 2D patch; an MLP over
``[grid offset, coarse point, g]`` predicts a residual (Yuan et al. 2018).

Input is xyz (object only) or xyz + flag (+1 object, -1 context), already normalised by the
partial cloud's centroid and bounding radius. Outputs are in the same normalised frame.
"""

from __future__ import annotations

import torch
from torch import nn

from caoa_lite.geometry.chamfer import chamfer_l1
from caoa_lite.models.encoders import PointNetEncoder, mlp


class CompletionNet(nn.Module):
    def __init__(
        self,
        in_ch: int = 3,
        widths: list[int] = (64, 128, 256),
        gdim: int = 512,
        n_coarse: int = 128,
        grid: int = 2,
        hidden: int = 256,
        grid_scale: float = 0.05,
    ):
        super().__init__()
        self.in_ch, self.n_coarse, self.grid = in_ch, n_coarse, grid
        self.encoder = PointNetEncoder(in_ch, list(widths), gdim)
        self.coarse = mlp([gdim, 512, 512, n_coarse * 3])
        g = torch.linspace(-grid_scale, grid_scale, grid)
        gx, gy = torch.meshgrid(g, g, indexing="ij")
        self.register_buffer("grid_pts", torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1))
        # first folding layer split so the global feature is projected once per sample, not per point
        self.fold_g = nn.Linear(gdim, hidden)
        self.fold_p = nn.Linear(2 + 3, hidden, bias=False)
        self.fold = nn.Sequential(nn.ReLU(inplace=True), mlp([hidden, hidden, 3]))

    @property
    def n_fine(self) -> int:
        return self.n_coarse * self.grid**2

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = x.shape[0]
        g = self.encode(x)
        coarse = self.coarse(g).view(B, self.n_coarse, 3)
        G = self.grid**2
        rep = coarse.unsqueeze(2).expand(B, self.n_coarse, G, 3).reshape(B, -1, 3)
        grid = self.grid_pts.unsqueeze(0).unsqueeze(0).expand(B, self.n_coarse, G, 2).reshape(B, -1, 2)
        h = self.fold_p(torch.cat([grid, rep], dim=-1)) + self.fold_g(g).unsqueeze(1)
        fine = self.fold(h) + rep
        return coarse, fine


def completion_loss(coarse: torch.Tensor, fine: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Chamfer L1 on coarse and fine outputs (equal weights)."""
    return chamfer_l1(coarse, gt) + chamfer_l1(fine, gt)
