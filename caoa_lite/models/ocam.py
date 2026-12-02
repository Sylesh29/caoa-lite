"""Object CAD Alignment Module (OCAM): siamese 9 DoF pose network.

A shared encoder embeds the object cloud (raw partial or completed, centred at its own
centroid) and the canonical CAD cloud. ``[f_obj, f_cad, (sem embedding)]`` feeds three heads:

* translation offset from the object centroid (3)
* rotation as a 6D representation -> Gram-Schmidt -> 3x3 matrix
* per-axis log scale (3) -> exp

Loss (paper Eq. 6 and 7): ``2 L1(t) + 3 L1(R) + 2 L1(s) (+ 5 Chamfer)``, where the Chamfer
term is used when SEM is on. We compute it between the CAD transformed by the predicted pose
and the CAD under the ground-truth pose (not against the partial scan), so it stays well
defined for heavily cropped inputs.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from caoa_lite.data.symmetry import SYM_CLASSES
from caoa_lite.geometry.chamfer import chamfer_l1
from caoa_lite.geometry.transforms import apply_pose_torch, rot6d_to_matrix, rot_z_torch
from caoa_lite.models.encoders import make_encoder, mlp


class OCAM(nn.Module):
    def __init__(
        self,
        encoder: str = "pointnet",
        widths: list[int] = (64, 128, 256),
        feat_dim: int = 256,
        sem_dim: int = 0,
        canonical_yaw: bool = False,
    ):
        super().__init__()
        self.canonical_yaw = canonical_yaw
        self.encoder = make_encoder(encoder, 3, widths, feat_dim)
        self.sem_dim = sem_dim
        d = 2 * feat_dim + sem_dim
        self.head_t = mlp([d, 256, 128, 3])
        self.head_r = mlp([d, 256, 128, 6])
        self.head_s = mlp([d, 256, 128, 3])
        with torch.no_grad():
            self.head_r[-1].weight.mul_(0.01)
            self.head_r[-1].bias.copy_(torch.tensor([1.0, 0, 0, 0, 1.0, 0]))
            self.head_s[-1].weight.mul_(0.01)
            self.head_s[-1].bias.zero_()
            self.head_t[-1].weight.mul_(0.1)
            self.head_t[-1].bias.zero_()

    def forward(self, obj: torch.Tensor, cad: torch.Tensor, sem: torch.Tensor | None = None) -> dict:
        """``obj`` is centred at its centroid, ``cad`` is canonical; translation is centroid-relative."""
        Rc = principal_yaw(obj) if self.canonical_yaw else None
        if Rc is not None:  # express the object in its principal-axis frame (rotation about z only)
            obj = torch.einsum("bji,bnj->bni", Rc, obj)
        f = [self.encoder(obj), self.encoder(cad)]
        if self.sem_dim:
            if sem is None:
                raise ValueError("this OCAM was built with SEM; pass the SEM embedding")
            f.append(sem)
        h = torch.cat(f, dim=-1)
        t, R = self.head_t(h), rot6d_to_matrix(self.head_r(h))
        if Rc is not None:  # back to the input frame
            t, R = torch.einsum("bij,bj->bi", Rc, t), Rc @ R
        return {"t": t, "R": R, "s": torch.exp(self.head_s(h).clamp(-2, 2))}


def principal_yaw(obj: torch.Tensor) -> torch.Tensor:
    """Rotation about z aligning x with the principal horizontal axis of a centred cloud (closed form).

    ``theta = 0.5 * atan2(2 c_xy, c_xx - c_yy)`` is the major-axis angle of the 2x2 xy covariance.
    The result is defined up to the shape's own ambiguity (a 180 deg flip), which the network
    resolves from the shape itself. Gradients do not flow through the frame."""
    with torch.no_grad():
        x, y = obj[..., 0], obj[..., 1]
        cxx, cyy, cxy = (x * x).mean(-1), (y * y).mean(-1), (x * y).mean(-1)
        theta = 0.5 * torch.atan2(2 * cxy, cxx - cyy)
        return rot_z_torch(theta).to(obj.dtype)


def _sym_rot_targets(R_gt: torch.Tensor, sym: torch.Tensor) -> torch.Tensor:
    """All symmetry-equivalent GT rotations, (B, 4, 3, 3); unused slots repeat the identity element."""
    B = R_gt.shape[0]
    ks = torch.arange(4, dtype=R_gt.dtype, device=R_gt.device)
    order = torch.tensor([1, 2, 4, 4], device=R_gt.device)[sym]  # inf approximated by 4 here
    ang = 2 * np.pi * (ks[None, :] % order[:, None]) / order[:, None]
    G = rot_z_torch(ang.reshape(-1)).reshape(B, 4, 3, 3)
    return R_gt[:, None] @ G


def ocam_loss(
    pred: dict,
    t_gt: torch.Tensor,
    R_gt: torch.Tensor,
    s_gt: torch.Tensor,
    cad: torch.Tensor,
    gt_cad: torch.Tensor,
    sym: torch.Tensor,
    weights: tuple[float, float, float, float] = (2.0, 3.0, 2.0, 5.0),
    use_chamfer: bool = False,
    sym_aware: bool = False,
) -> tuple[torch.Tensor, dict]:
    """All positions relative to the object centroid. ``sym`` indexes SYM_CLASSES."""
    w_t, w_r, w_s, w_cd = weights
    l_t = (pred["t"] - t_gt).abs().mean()
    l_s = (pred["s"] - s_gt).abs().mean()
    if sym_aware:
        cands = _sym_rot_targets(R_gt, sym)
        per = (pred["R"][:, None] - cands).abs().mean(dim=(-1, -2))  # (B, 4)
        l_r_each = per.min(dim=1).values
        inf = sym == SYM_CLASSES.index("inf")
        # continuous symmetry: only the up axis (third column) is determined
        up = (pred["R"][:, :, 2] - R_gt[:, :, 2]).abs().mean(-1)
        l_r = torch.where(inf, up, l_r_each).mean()
    else:
        l_r = (pred["R"] - R_gt).abs().mean()
    loss = w_t * l_t + w_r * l_r + w_s * l_s
    parts = {"t": l_t.item(), "r": l_r.item(), "s": l_s.item()}
    if use_chamfer:
        posed = apply_pose_torch(cad, pred["R"], pred["s"], pred["t"])
        l_cd = chamfer_l1(posed, gt_cad)
        loss = loss + w_cd * l_cd
        parts["cd"] = l_cd.item()
    return loss, parts


def yaw_augment(obj, gt_cad, R, t, generator: torch.Generator | None = None):
    """Rotate a centred training example about the vertical axis through the centroid.

    Exact for this data: z is up and the object cloud and GT are both expressed relative to
    the object centroid, so ``Rz(a)`` applied to inputs and targets gives another valid sample.
    """
    B = obj.shape[0]
    a = torch.rand(B, generator=generator, device=obj.device) * 2 * np.pi
    Rz = rot_z_torch(a).to(obj.dtype)
    rot = lambda p: torch.einsum("bij,bnj->bni", Rz, p)  # noqa: E731
    return rot(obj), rot(gt_cad), Rz @ R, torch.einsum("bij,bj->bi", Rz, t)
