"""Synthetic rooms: floor, two walls and 3 to 8 non-overlapping objects.

Rooms give each object (a) realistic occlusion from its neighbours, (b) context points
inside a box of the object's size plus ``r_ctxt`` (the paper's CAPCM context input), and (c)
material for simulated instance-segmentation errors (points bleeding in from neighbours).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import trimesh

from caoa_lite.geometry.transforms import apply_pose, rot_x, rot_z


@dataclass
class ObjectPose:
    shape_id: int
    R: np.ndarray
    s: np.ndarray
    t: np.ndarray

    def to_dict(self) -> dict:
        return {"shape_id": self.shape_id, "R": self.R.tolist(), "s": self.s.tolist(), "t": self.t.tolist()}

    @staticmethod
    def from_dict(d: dict) -> ObjectPose:
        return ObjectPose(int(d["shape_id"]), np.array(d["R"]), np.array(d["s"]), np.array(d["t"]))


@dataclass
class SceneSpec:
    id: int
    room_size: float
    objects: list[ObjectPose] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"id": self.id, "room_size": self.room_size, "objects": [o.to_dict() for o in self.objects]}

    @staticmethod
    def from_dict(d: dict) -> SceneSpec:
        return SceneSpec(int(d["id"]), float(d["room_size"]), [ObjectPose.from_dict(o) for o in d["objects"]])


def sample_pose(
    rng: np.random.Generator, extents: np.ndarray, xy: np.ndarray, vertices: np.ndarray | None = None
) -> tuple[np.ndarray, ...]:
    """Yaw in [0, 360), tilt up to 5 deg, per-axis scale in [0.8, 1.25], resting on the floor at ``xy``."""
    yaw = rng.uniform(0, 2 * np.pi)
    tilt = np.radians(rng.uniform(0, 5))
    axis_angle = rng.uniform(0, 2 * np.pi)
    R_tilt = rot_z(axis_angle) @ rot_x(tilt) @ rot_z(-axis_angle) if tilt > 0 else np.eye(3)
    R = R_tilt @ rot_z(yaw)
    s = rng.uniform(0.8, 1.25, size=3)
    if vertices is None:  # fall back to the bounding-box corners
        vertices = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * extents / 2
    # lowest point of the tilted, scaled shape sits on the floor
    z = -((np.asarray(vertices) * s) @ R.T)[:, 2].min()
    return R, s, np.array([xy[0], xy[1], z])


def footprint_radius(extents: np.ndarray, s: np.ndarray) -> float:
    return float(np.linalg.norm(extents[:2] * s[:2]) / 2)


def build_scene(
    scene_id: int,
    shape_pool: list,
    rng: np.random.Generator,
    room_size: float = 6.0,
    n_min: int = 3,
    n_max: int = 8,
    class_pool: dict | None = None,
) -> SceneSpec:
    """Place ``n_min..n_max`` objects without footprint overlap. Classes are sampled uniformly."""
    spec = SceneSpec(scene_id, room_size)
    n = int(rng.integers(n_min, n_max + 1))
    placed: list[tuple[np.ndarray, float]] = []
    class_pool = class_pool or _by_class(shape_pool)
    classes = sorted(class_pool)
    # Place large classes first so they still fit; each object gets many position tries, so
    # classes stay roughly balanced instead of small objects crowding out sofas and beds.
    picks = [classes[rng.integers(len(classes))] for _ in range(n)]
    picks.sort(key=lambda c: -np.mean([np.prod(s.extents[:2]) for s in class_pool[c]]))
    for cls in picks:
        shape = class_pool[cls][rng.integers(len(class_pool[cls]))]
        r = footprint_radius(shape.extents, np.full(3, 1.25))
        if 2 * r > room_size - 0.6:
            continue
        for _ in range(60):
            xy = rng.uniform(0.3 + r, room_size - 0.3 - r, size=2)
            if all(np.linalg.norm(xy - p) >= r + q + 0.1 for p, q in placed):
                R, s, t = sample_pose(rng, shape.extents, xy, shape.mesh.vertices)
                spec.objects.append(ObjectPose(shape.id, R, s, t))
                placed.append((xy, r))
                break
    return spec


def _by_class(shapes) -> dict:
    out: dict = {}
    for sh in shapes:
        out.setdefault(sh.cls, []).append(sh)
    return out


def room_meshes(room_size: float) -> list[trimesh.Trimesh]:
    """Floor plus two walls (x = 0 and y = 0 planes) as thin closed boxes."""
    L, th, H = room_size, 0.05, 2.6
    floor = trimesh.creation.box([L, L, th])
    floor.apply_translation([L / 2, L / 2, -th / 2])
    wall_x = trimesh.creation.box([th, L, H])
    wall_x.apply_translation([-th / 2, L / 2, H / 2])
    wall_y = trimesh.creation.box([L, th, H])
    wall_y.apply_translation([L / 2, -th / 2, H / 2])
    return [floor, wall_x, wall_y]


def posed_mesh(shape, pose: ObjectPose) -> trimesh.Trimesh:
    m = shape.mesh.copy()
    m.vertices = apply_pose(np.asarray(m.vertices), pose.R, pose.s, pose.t)
    return m


def scene_meshes(spec: SceneSpec, library: list) -> tuple[list[trimesh.Trimesh], int]:
    """All meshes for ray casting: posed objects first, then room geometry. Returns (meshes, n_objects)."""
    objs = [posed_mesh(library[o.shape_id], o) for o in spec.objects]
    return objs + room_meshes(spec.room_size), len(objs)


def context_crop(other_pts: np.ndarray, obj_mesh: trimesh.Trimesh, r_ctxt: float) -> np.ndarray:
    """Context points inside a box of size (object dims + ``r_ctxt``) around the object.

    This follows the paper's CAPCM context definition (object dims + 100 cm), i.e. the
    object's world AABB grown by ``r_ctxt / 2`` on every side.
    """
    lo, hi = obj_mesh.bounds[0] - r_ctxt / 2, obj_mesh.bounds[1] + r_ctxt / 2
    m = np.all((other_pts >= lo) & (other_pts <= hi), axis=1)
    return other_pts[m]


# ---------------------------------------------------------------- segmentation noise


SEG_PARAMS = {
    "gt": (0.0, 0.0, False),
    "mild": (0.05, 0.05, False),  # bleed, drop, contiguous drop
    "predicted": (0.15, 0.20, True),
}


def apply_seg_noise(obj: np.ndarray, ctx: np.ndarray, mode: str, rng: np.random.Generator) -> np.ndarray:
    """Mimic instance segmentation errors on an object's points.

    * ``gt``: unchanged.
    * ``mild``: 5 % of points dropped at random, plus 5 % bleed from the nearest context points.
    * ``predicted``: a contiguous 20 % chunk dropped (nearest points to a random seed), plus 15 % bleed.
    Percentages are relative to the object's own point count.
    """
    if mode not in SEG_PARAMS:
        raise ValueError(f"unknown segmentation mode {mode!r}")
    bleed, drop, contiguous = SEG_PARAMS[mode]
    n = len(obj)
    if n == 0 or (bleed == 0 and drop == 0):
        return obj
    n_drop = int(round(drop * n))
    if contiguous:
        seed = obj[rng.integers(n)]
        order = np.argsort(np.linalg.norm(obj - seed, axis=1))
        keep = np.ones(n, bool)
        keep[order[:n_drop]] = False
    else:
        keep = np.ones(n, bool)
        keep[rng.choice(n, n_drop, replace=False)] = False
    out = obj[keep]
    n_bleed = int(round(bleed * n))
    if n_bleed > 0 and len(ctx) > 0:
        # context points closest to the object's bounding box (floor under legs, walls, neighbours)
        lo, hi = obj.min(0), obj.max(0)
        d = np.linalg.norm(np.maximum(np.maximum(lo - ctx, ctx - hi), 0.0), axis=1)
        k = min(len(ctx), n_bleed * 3)
        near = np.argpartition(d, k - 1)[:k]
        pick = rng.choice(near, n_bleed, replace=len(near) < n_bleed)
        out = np.concatenate([out, ctx[pick]])
    return out.astype(np.float32)


def rotation_tilt_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
