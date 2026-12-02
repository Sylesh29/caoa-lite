"""Automatic rotational symmetry labels about the canonical up axis.

We sample points on the CAD surface, rotate them about z by 180 deg, 90 deg and 8 random
non-trivial angles, and measure how far the rotated points sit from the *original
surface* (exact unsigned distance via open3d ray-casting). Small distance means the shape
maps onto itself.

Labels: ``inf`` (all small), ``4fold`` (90 deg small), ``2fold`` (180 deg small), ``none``.
The SEM model trains on the binary version (symmetric vs not), following the paper's
finding that the 4-class formulation hurt.
"""

from __future__ import annotations

import numpy as np
import open3d as o3d
import trimesh

from caoa_lite.geometry.transforms import rot_z

SYM_CLASSES = ["none", "2fold", "4fold", "inf"]
SYM_ORDER = {"none": 1, "2fold": 2, "4fold": 4, "inf": 0}  # 0 == continuous


def _distance_fn(mesh: trimesh.Trimesh):
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor(np.asarray(mesh.vertices, dtype=np.float32)),
        o3d.core.Tensor(np.asarray(mesh.faces, dtype=np.uint32)),
    )

    def dist(pts: np.ndarray) -> np.ndarray:
        return scene.compute_distance(o3d.core.Tensor(pts.astype(np.float32))).numpy()

    return dist


def symmetry_scores(mesh: trimesh.Trimesh, n: int = 4096, seed: int = 0, n_random: int = 8) -> dict:
    """Return the 95th percentile surface distance, relative to the bbox diagonal, per test angle."""
    pts, _ = trimesh.sample.sample_surface(mesh, n, seed=seed)
    center = np.asarray(mesh.bounds.mean(axis=0))
    pts = np.asarray(pts) - center
    diag = float(np.linalg.norm(mesh.extents))
    dist = _distance_fn(mesh)

    rng = np.random.default_rng(seed)
    rand_angles = rng.uniform(np.radians(10), np.radians(80), size=n_random) + rng.integers(0, 4, n_random) * np.pi / 2

    def score(a: float) -> float:
        rot = pts @ rot_z(a).T + center
        return float(np.quantile(dist(rot), 0.95) / diag)

    return {
        "180": score(np.pi),
        "90": score(np.pi / 2),
        "random": [score(a) for a in rand_angles],
    }


def symmetry_label(mesh: trimesh.Trimesh, tol: float = 0.01, n: int = 4096, seed: int = 0) -> str:
    s = symmetry_scores(mesh, n=n, seed=seed)
    if s["90"] < tol and s["180"] < tol and max(s["random"]) < tol:
        return "inf"
    if s["90"] < tol and s["180"] < tol:
        return "4fold"
    if s["180"] < tol:
        return "2fold"
    return "none"


def label_library(lib, tol: float = 0.01, n: int = 4096) -> None:
    for shape in lib:
        shape.sym = symmetry_label(shape.mesh, tol=tol, n=n, seed=shape.id)


def symmetry_group(sym: str, n_inf: int = 36) -> list[np.ndarray]:
    """Rotations about z that map a shape with label ``sym`` onto itself."""
    order = SYM_ORDER[sym]
    k = n_inf if order == 0 else order
    return [rot_z(2 * np.pi * i / k) for i in range(k)]
