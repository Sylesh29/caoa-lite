"""Batched Chamfer distance in pure torch, chunked to bound memory.

Conventions (as in PCN and most completion papers):

* ``chamfer_l1`` = (mean_a min ||a-b|| + mean_b min ||b-a||) / 2
* ``chamfer_l2`` = mean_a min ||a-b||^2 + mean_b min ||b-a||^2
"""

from __future__ import annotations

import torch


def _nn_index(a: torch.Tensor, b: torch.Tensor, chunk: int) -> torch.Tensor:
    """Index into ``b`` of each point of ``a``'s nearest neighbour; no gradient needed for the search."""
    with torch.no_grad():
        return torch.cat([torch.cdist(a[:, i : i + chunk], b).argmin(dim=2) for i in range(0, a.shape[1], chunk)], 1)


def _gather(b: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    return torch.gather(b, 1, idx.unsqueeze(-1).expand(*idx.shape, b.shape[-1]))


def nn_sq_dists(a: torch.Tensor, b: torch.Tensor, chunk: int = 2048) -> tuple[torch.Tensor, torch.Tensor]:
    """Squared nearest-neighbour distances a->b and b->a.

    The search runs without autograd, then distances are recomputed on the matched pairs.
    This gives the same gradient as differentiating through ``min(cdist)`` at O(N) backward cost.
    """
    squeeze = a.dim() == 2
    if squeeze:
        a, b = a[None], b[None]
    d_ab = ((a - _gather(b, _nn_index(a, b, chunk))) ** 2).sum(-1)
    d_ba = ((b - _gather(a, _nn_index(b, a, chunk))) ** 2).sum(-1)
    if squeeze:
        return d_ab[0], d_ba[0]
    return d_ab, d_ba


def chamfer_l1(a: torch.Tensor, b: torch.Tensor, chunk: int = 2048, reduce: bool = True) -> torch.Tensor:
    d_ab, d_ba = nn_sq_dists(a, b, chunk)
    eps = 1e-12
    per = 0.5 * ((d_ab + eps).sqrt().mean(-1) + (d_ba + eps).sqrt().mean(-1))
    return per.mean() if reduce else per


def chamfer_l2(a: torch.Tensor, b: torch.Tensor, chunk: int = 2048, reduce: bool = True) -> torch.Tensor:
    d_ab, d_ba = nn_sq_dists(a, b, chunk)
    per = d_ab.mean(-1) + d_ba.mean(-1)
    return per.mean() if reduce else per
