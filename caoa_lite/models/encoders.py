"""Point cloud encoders in pure PyTorch (stand-ins for the paper's MinkowskiEngine FCNN).

Both take ``(B, N, C)`` and return a global feature ``(B, out_dim)``.
Point-wise MLPs use ``nn.Linear`` on the channel-last layout, which is noticeably faster
on CPU than ``Conv1d`` with BatchNorm at these sizes.
"""

from __future__ import annotations

import torch
from torch import nn


def mlp(dims: list[int], last_act: bool = False) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2 or last_act:
            layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class PointNetEncoder(nn.Module):
    """Shared point-wise MLP followed by max pooling (Qi et al. 2017), without the T-Nets."""

    def __init__(self, in_ch: int = 3, widths: list[int] = (64, 128, 256), out_dim: int = 256):
        super().__init__()
        self.point_mlp = mlp([in_ch, *widths], last_act=False)
        self.head = nn.Sequential(nn.ReLU(inplace=True), nn.Linear(widths[-1], out_dim))
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.point_mlp(x).max(dim=1).values
        return self.head(f)


def knn(x: torch.Tensor, k: int) -> torch.Tensor:
    d = torch.cdist(x, x)
    return d.topk(k, dim=-1, largest=False).indices  # (B, N, k)


class EdgeConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int):
        super().__init__()
        self.k = k
        self.net = mlp([2 * in_ch, out_ch, out_ch], last_act=True)

    def forward(self, x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        nb = torch.gather(x.unsqueeze(1).expand(B, N, N, C), 2, idx.unsqueeze(-1).expand(B, N, self.k, C))
        center = x.unsqueeze(2).expand_as(nb)
        e = torch.cat([center, nb - center], dim=-1)
        return self.net(e).max(dim=2).values


class DGCNNEncoder(nn.Module):
    """Small DGCNN (Wang et al. 2019): two EdgeConv layers on a fixed xyz kNN graph. Optional, slower."""

    def __init__(self, in_ch: int = 3, widths: list[int] = (64, 128, 256), out_dim: int = 256, k: int = 16):
        super().__init__()
        self.k = k
        self.ec1 = EdgeConv(in_ch, widths[0], k)
        self.ec2 = EdgeConv(widths[0], widths[1], k)
        self.lin = mlp([widths[0] + widths[1], widths[-1]], last_act=True)
        self.head = nn.Linear(widths[-1], out_dim)
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        idx = knn(x[..., :3], self.k)
        f1 = self.ec1(x, idx)
        f2 = self.ec2(f1, idx)
        f = self.lin(torch.cat([f1, f2], dim=-1)).max(dim=1).values
        return self.head(f)


def make_encoder(kind: str, in_ch: int, widths, out_dim: int) -> nn.Module:
    if kind == "pointnet":
        return PointNetEncoder(in_ch, list(widths), out_dim)
    if kind == "dgcnn":
        return DGCNNEncoder(in_ch, list(widths), out_dim)
    raise ValueError(f"unknown encoder {kind!r}")
