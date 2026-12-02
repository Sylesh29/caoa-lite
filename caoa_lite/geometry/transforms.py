"""9 DoF pose utilities.

Convention used everywhere in this repo: a canonical CAD point ``x`` (z up, bounding box
centred at the origin) maps to the world as ``X = R @ diag(s) @ x + t``.
"""

from __future__ import annotations

import numpy as np
import torch


def rot_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)


def rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def compose(R: np.ndarray, s: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Return the 4x4 matrix ``[R diag(s) | t]``."""
    M = np.eye(4)
    M[:3, :3] = np.asarray(R) @ np.diag(np.asarray(s, dtype=np.float64))
    M[:3, 3] = t
    return M


def decompose(M: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inverse of :func:`compose` for matrices of the form ``R diag(s)`` with ``s > 0``."""
    A = np.asarray(M[:3, :3], dtype=np.float64)
    s = np.linalg.norm(A, axis=0)
    R = A / s
    # Re-orthonormalise against numerical drift.
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R, s, np.asarray(M[:3, 3], dtype=np.float64).copy()


def apply_pose(pts: np.ndarray, R: np.ndarray, s: np.ndarray, t: np.ndarray) -> np.ndarray:
    return (np.asarray(pts) * np.asarray(s)) @ np.asarray(R).T + np.asarray(t)


def invert_pose(pts_world: np.ndarray, R: np.ndarray, s: np.ndarray, t: np.ndarray) -> np.ndarray:
    return ((np.asarray(pts_world) - t) @ np.asarray(R)) / np.asarray(s)


def geodesic_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    """Angle of ``R1^T R2`` in degrees."""
    cos = (np.trace(np.asarray(R1).T @ np.asarray(R2)) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def kabsch(A: np.ndarray, B: np.ndarray, with_scale: bool = False):
    """Best similarity transform mapping points ``A`` onto ``B`` (Umeyama when ``with_scale``).

    Returns ``(R, c, t)`` with ``B ~= c * A @ R.T + t``.
    """
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    mu_a, mu_b = A.mean(0), B.mean(0)
    A0, B0 = A - mu_a, B - mu_b
    H = A0.T @ B0 / len(A)
    U, S, Vt = np.linalg.svd(H)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
    R = Vt.T @ D @ U.T
    c = 1.0
    if with_scale:
        var_a = (A0**2).sum() / len(A)
        c = float(np.trace(np.diag(S) @ D) / var_a)
    t = mu_b - c * mu_a @ R.T
    return R, c, t


# ---------------------------------------------------------------- torch versions


def rot6d_to_matrix(x: torch.Tensor) -> torch.Tensor:
    """6D representation (two columns) -> rotation matrix by Gram-Schmidt (Zhou et al. 2019)."""
    a1, a2 = x[..., 0:3], x[..., 3:6]
    b1 = torch.nn.functional.normalize(a1, dim=-1)
    b2 = torch.nn.functional.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


def matrix_to_rot6d(R: torch.Tensor) -> torch.Tensor:
    return torch.cat([R[..., :, 0], R[..., :, 1]], dim=-1)


def rot_z_torch(a: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(a), torch.sin(a)
    z, o = torch.zeros_like(a), torch.ones_like(a)
    return torch.stack([c, -s, z, s, c, z, z, z, o], dim=-1).reshape(*a.shape, 3, 3)


def apply_pose_torch(pts: torch.Tensor, R: torch.Tensor, s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Batched ``(pts * s) @ R^T + t`` with pts (B, N, 3), R (B, 3, 3), s (B, 3), t (B, 3)."""
    return torch.einsum("bij,bnj->bni", R, pts * s[:, None, :]) + t[:, None, :]
