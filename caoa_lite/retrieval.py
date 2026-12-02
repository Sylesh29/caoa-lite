"""CAD retrieval by nearest neighbour in the completion encoder's feature space.

The paper retrieves a ShapeNet model with PointNet++-style descriptors of the completed
cloud. Here every library CAD is embedded with the completion encoder (same normalisation
as at training time) under ``n_yaw`` yaw rotations, since a PointNet feature is not
rotation invariant; a query takes the best cosine similarity over yaws. The search is
restricted to the object's class, which in a real pipeline comes from instance segmentation.
"""

from __future__ import annotations

import numpy as np
import torch

from caoa_lite.data.dataset import normalize
from caoa_lite.geometry.transforms import rot_z


class Retriever:
    def __init__(self, encode_fn, lib_clouds: np.ndarray, lib_cls: list[str], n_yaw: int = 12):
        """``encode_fn`` maps normalised (B, N, 3) numpy clouds to (B, D) features."""
        self.encode_fn = encode_fn
        self.lib_cls = np.asarray(lib_cls)
        self.n_yaw = n_yaw
        views = []
        for k in range(n_yaw):
            Rz = rot_z(2 * np.pi * k / n_yaw).astype(np.float32)
            views.append(lib_clouds @ Rz.T)
        views = np.concatenate(views)  # (n_yaw * L, N, 3)
        feats = self._embed(views).reshape(n_yaw, len(lib_clouds), -1)
        self.lib_feats = feats.transpose(1, 0, 2)  # (L, n_yaw, D)

    def _embed(self, clouds: np.ndarray) -> np.ndarray:
        c, r = normalize(clouds)
        x = (clouds - c[:, None]) / r[:, None, None]
        f = self.encode_fn(x.astype(np.float32))
        return f / (np.linalg.norm(f, axis=-1, keepdims=True) + 1e-8)

    def query(self, clouds: np.ndarray, classes: list[str] | None = None) -> np.ndarray:
        q = self._embed(clouds)  # (B, D)
        sim = np.einsum("bd,lyd->bly", q, self.lib_feats).max(-1)  # (B, L)
        if classes is not None:
            mask = self.lib_cls[None, :] == np.asarray(classes)[:, None]
            sim = np.where(mask, sim, -np.inf)
        return sim.argmax(1)


def completion_encode_fn(model, device, batch: int = 256):
    """Wrap a completion network's encoder; adds the +1 object flag for context models."""

    @torch.no_grad()
    def fn(x: np.ndarray) -> np.ndarray:
        if model.in_ch == 4:
            x = np.concatenate([x, np.ones((*x.shape[:2], 1), np.float32)], axis=2)
        out = []
        for i in range(0, len(x), batch):
            out.append(model.encode(torch.as_tensor(x[i : i + batch]).to(device)).cpu().numpy())
        return np.concatenate(out)

    return fn
