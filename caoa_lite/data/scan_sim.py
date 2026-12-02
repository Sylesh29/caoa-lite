"""SN Indoor style partial scan simulator (paper Sec. "Synthetic data").

Recipe, as in the paper:

1. Ray-cast the object (inside its room, so other objects occlude it) from a virtual camera
   1.5 to 4 m away at 1.2 to 1.8 m height. Angular resolution is fixed, so the point density
   on the object falls with distance.
2. Re-cast from 1 to 2 extra cameras jittered by up to +-10 cm and merge (handheld scan).
3. Crop with random non-linear surfaces ``w = a1 sin(b1 u + c1) + a2 cos(b2 v + c2) + d1 u + d2 v + e``
   in a random frame, repeatedly, until the target fraction is removed (easy 25 %, medium 50 %, hard 75 %).
4. Add Gaussian noise (sigma 5 mm).
"""

from __future__ import annotations

import numpy as np
import open3d as o3d
import trimesh

FLOOR_ID = -1


class RayScene:
    """open3d ray-casting scene over a list of meshes; hit ids index into that list."""

    def __init__(self, meshes: list[trimesh.Trimesh]):
        self.scene = o3d.t.geometry.RaycastingScene()
        self.ids = []
        for m in meshes:
            gid = self.scene.add_triangles(
                o3d.core.Tensor(np.asarray(m.vertices, dtype=np.float32)),
                o3d.core.Tensor(np.asarray(m.faces, dtype=np.uint32)),
            )
            self.ids.append(gid)
        self._lookup = {g: i for i, g in enumerate(self.ids)}

    def cast(self, eye, target, deg_per_px: float, fov_deg: float) -> tuple[np.ndarray, np.ndarray]:
        """Return hit points (M, 3) and the mesh index (M,) of each hit."""
        n_px = max(16, int(round(fov_deg / deg_per_px)))
        rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
            fov_deg=float(fov_deg),
            center=o3d.core.Tensor(np.asarray(target, dtype=np.float32)),
            eye=o3d.core.Tensor(np.asarray(eye, dtype=np.float32)),
            up=o3d.core.Tensor(np.array([0, 0, 1], dtype=np.float32)),
            width_px=n_px,
            height_px=n_px,
        )
        ans = self.scene.cast_rays(rays)
        t = ans["t_hit"].numpy().reshape(-1)
        r = rays.numpy().reshape(-1, 6)
        ok = np.isfinite(t)
        pts = r[ok, :3] + r[ok, 3:] * t[ok, None]
        gids = ans["geometry_ids"].numpy().reshape(-1)[ok]
        idx = np.array([self._lookup.get(int(g), -2) for g in gids], dtype=np.int64)
        return pts.astype(np.float32), idx


def sample_camera(
    rng: np.random.Generator,
    target: np.ndarray,
    room_size: float | None = None,
    dist_range=(1.5, 4.0),
    height_range=(1.2, 1.8),
    margin: float = 0.2,
) -> np.ndarray:
    """Random eye position looking at ``target``; kept inside the room when ``room_size`` is set."""
    for _ in range(200):
        az = rng.uniform(0, 2 * np.pi)
        d = rng.uniform(*dist_range)
        eye = np.array([target[0] + d * np.cos(az), target[1] + d * np.sin(az), rng.uniform(*height_range)])
        if room_size is None or (margin < eye[0] < room_size - margin and margin < eye[1] < room_size - margin):
            return eye
        dist_range = (dist_range[0] * 0.9, max(dist_range[0] * 0.9, dist_range[1] * 0.9))
    return np.array([room_size / 2, room_size / 2, height_range[0]])


def multi_view_scan(
    rs: RayScene,
    target_idx: int,
    center: np.ndarray,
    radius: float,
    rng: np.random.Generator,
    deg_per_px: float = 0.35,
    room_size: float | None = None,
    n_cams: int | None = None,
    jitter: float = 0.10,
):
    """Scan one object from 2 to 3 jittered cameras. Returns (object_pts, other_pts, other_ids, eye)."""
    eye = sample_camera(rng, center, room_size)
    n_cams = n_cams or int(rng.integers(2, 4))
    obj, other, other_ids = [], [], []
    for k in range(n_cams):
        e = eye if k == 0 else eye + np.array([*rng.uniform(-jitter, jitter, 2), rng.uniform(-jitter, jitter)])
        dist = np.linalg.norm(e - center)
        fov = float(np.clip(2 * np.degrees(np.arctan(1.4 * radius / max(dist, 1e-3))), 10, 120))
        pts, idx = rs.cast(e, center, deg_per_px, fov)
        obj.append(pts[idx == target_idx])
        other.append(pts[idx != target_idx])
        other_ids.append(idx[idx != target_idx])
    return np.concatenate(obj), np.concatenate(other), np.concatenate(other_ids), eye


def nonlinear_crop(pts: np.ndarray, frac: float, rng: np.random.Generator, max_iter: int = 20) -> np.ndarray:
    """Boolean keep-mask removing ``frac`` of ``pts`` with repeated random non-linear surfaces.

    Each pass picks a random frame (u, v, w) around the object centroid and a random surface
    ``w = f(u, v)``, then removes the points above it. The offset ``e`` is chosen per pass so the
    total removed fraction lands on the target.
    """
    n = len(pts)
    keep = np.ones(n, dtype=bool)
    target_removed = int(round(frac * n))
    if n == 0 or target_removed <= 0:
        return keep
    c = pts.mean(0)
    scale = np.linalg.norm(pts - c, axis=1).max() + 1e-6
    for _ in range(max_iter):
        need = target_removed - (~keep).sum()
        if need <= 0:
            break
        # Remove between a third and all of what is still needed in this pass, so 1 to ~3 cuts happen.
        this = need if need < 0.15 * n else int(rng.uniform(0.35, 1.0) * need)
        this = max(1, this)
        q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        local = (pts - c) @ q / scale
        u, v, w = local[:, 0], local[:, 1], local[:, 2]
        a1, a2 = rng.uniform(0.05, 0.3, 2)
        b1, b2 = rng.uniform(1.0, 6.0, 2)
        c1, c2 = rng.uniform(0, 2 * np.pi, 2)
        d1, d2 = rng.uniform(-0.5, 0.5, 2)
        h = w - (a1 * np.sin(b1 * u + c1) + a2 * np.cos(b2 * v + c2) + d1 * u + d2 * v)
        cand = np.where(keep)[0]
        order = cand[np.argsort(-h[cand])]  # highest above the surface first == choosing offset e
        keep[order[:this]] = False
    return keep


def resample(pts: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Exactly ``n`` points: random subset if enough, otherwise sampling with replacement."""
    if len(pts) == 0:
        return np.zeros((n, pts.shape[1] if pts.ndim == 2 else 3), dtype=np.float32)
    idx = rng.choice(len(pts), n, replace=len(pts) < n)
    return pts[idx]


def add_noise(pts: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    return (pts + rng.normal(scale=sigma, size=pts.shape)).astype(np.float32)


def scan_isolated_object(
    mesh_world: trimesh.Trimesh,
    rng: np.random.Generator,
    crop_frac: float = 0.5,
    sigma: float = 0.005,
    deg_per_px: float = 0.35,
    n_cams: int | None = None,
) -> np.ndarray:
    """Convenience wrapper: scan a single posed mesh with no room around it."""
    rs = RayScene([mesh_world])
    center = mesh_world.bounds.mean(0)
    radius = float(np.linalg.norm(mesh_world.extents) / 2)
    obj, _, _, _ = multi_view_scan(rs, 0, center, radius, rng, deg_per_px, None, n_cams)
    keep = nonlinear_crop(obj, crop_frac, rng)
    return add_noise(obj[keep], sigma, rng)
