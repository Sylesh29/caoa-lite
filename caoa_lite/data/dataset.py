"""Dataset generation (cached) and torch Datasets for completion, symmetry and pose.

A *sample* is one object instance inside a synthetic room, stored as a dict:

``obj``   raw partial scan after crop + noise, (M, 3), variable M
``ctx``   context points around the object (floor, walls, neighbours), (K, 3)
``gt``    ``n_gt`` points sampled uniformly on the posed CAD mesh, (n_gt, 3)
``R, s, t`` 9 DoF ground truth, ``shape_id``, ``cls``, ``sym``, ``difficulty``, ``scene_id``

Segmentation noise and resampling to a fixed point count are applied later, when arrays
are prepared, so the same raw scans serve every segmentation mode.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch
import trimesh
from torch.utils.data import Dataset

from caoa_lite.config import DIFFICULTIES, SEG_MODES, Config
from caoa_lite.data.procedural import CadShape, build_library
from caoa_lite.data.scan_sim import RayScene, add_noise, multi_view_scan, nonlinear_crop, resample
from caoa_lite.data.scene import (
    SceneSpec,
    apply_seg_noise,
    build_scene,
    context_crop,
    scene_meshes,
)
from caoa_lite.data.symmetry import label_library
from caoa_lite.geometry.transforms import apply_pose
from caoa_lite.utils import ROOT, log

DIFF_NAMES = list(DIFFICULTIES)


def cad_points(shape: CadShape, n: int, seed: int = 0) -> np.ndarray:
    pts, _ = trimesh.sample.sample_surface(shape.mesh, n, seed=seed)
    return np.asarray(pts, dtype=np.float32)


def _cap(pts: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    if len(pts) <= n:
        return pts.astype(np.float32)
    return pts[rng.choice(len(pts), n, replace=False)].astype(np.float32)


def generate_split(
    library: list[CadShape],
    cfg: Config,
    split: str,
    n_objects: int,
    seed: int,
    style: str = "sn_indoor",
) -> tuple[list[dict], list[SceneSpec]]:
    """Generate ``n_objects`` scanned instances from rooms built with ``split`` shapes.

    ``style='sn_indoor'`` follows the paper's recipe (multi-view, crop, noise, in-room occlusion).
    ``style='pcn'`` mimics PCN-like training data: one clean view of the isolated object,
    no crop, no noise. Used only for the Table B completion comparison.
    """
    d = cfg.data
    pool = [s for s in library if s.split == split and s.cls in d.classes]
    rng = np.random.default_rng([seed, 0 if split == "train" else 1, 0 if style == "sn_indoor" else 1])
    samples: list[dict] = []
    scenes: list[SceneSpec] = []
    scene_id = 0
    while len(samples) < n_objects:
        spec = build_scene(scene_id, pool, rng, d.room_size, d.min_objects, d.max_objects)
        meshes, n_obj = scene_meshes(spec, library)
        rs = RayScene(meshes) if style == "sn_indoor" else None
        kept_any = False
        for i, op in enumerate(spec.objects):
            if len(samples) >= n_objects:
                break
            shape = library[op.shape_id]
            obj_mesh = meshes[i]
            center = obj_mesh.bounds.mean(0)
            radius = float(np.linalg.norm(obj_mesh.extents) / 2)
            difficulty = DIFF_NAMES[len(samples) % 3]
            obj = np.zeros((0, 3), np.float32)
            ctx = np.zeros((0, 3), np.float32)
            for _attempt in range(4):
                if style == "sn_indoor":
                    raw, other, _, _ = multi_view_scan(rs, i, center, radius, rng, d.deg_per_px, d.room_size)
                    if len(raw) < 64:
                        continue
                    keep = nonlinear_crop(raw, DIFFICULTIES[difficulty], rng)
                    obj = add_noise(raw[keep], d.noise_sigma, rng)
                    ctx = add_noise(context_crop(other, obj_mesh, d.r_ctxt), d.noise_sigma, rng)
                else:
                    iso = RayScene([obj_mesh])
                    raw, _, _, _ = multi_view_scan(iso, 0, center, radius, rng, d.deg_per_px, None, n_cams=1)
                    obj = raw.astype(np.float32)
                if len(obj) >= 32:
                    break
            if len(obj) < 32:
                continue  # fully occluded even after retries; skip this instance
            gt = apply_pose(cad_points(shape, d.n_gt, seed=int(rng.integers(1 << 30))), op.R, op.s, op.t)
            samples.append(
                {
                    "obj": _cap(obj, d.max_raw_points, rng),
                    "ctx": _cap(ctx, d.max_ctx_points, rng),
                    "gt": gt.astype(np.float32),
                    "R": op.R.astype(np.float32),
                    "s": op.s.astype(np.float32),
                    "t": op.t.astype(np.float32),
                    "shape_id": shape.id,
                    "cls": shape.cls,
                    "sym": shape.sym,
                    "difficulty": difficulty if style == "sn_indoor" else "clean",
                    "scene_id": spec.id,
                    "obj_index": i,
                    "split": split,
                }
            )
            kept_any = True
        if kept_any:
            scenes.append(spec)
        scene_id += 1
    return samples, scenes


def build_dataset(cfg: Config) -> dict:
    d = cfg.data
    log("building CAD library")
    library = build_library(d.classes, d.n_shapes_per_class, cfg.seed, d.train_shape_frac)
    if d.use_modelnet:
        from caoa_lite.data.modelnet import load_modelnet_library

        extra = load_modelnet_library(d.modelnet_root, d.classes, start_id=len(library))
        library += extra
    label_library(library)
    log(f"library: {len(library)} shapes; generating {d.n_train} train / {d.n_test} test scans")
    train, train_scenes = generate_split(library, cfg, "train", d.n_train, cfg.seed)
    test, test_scenes = generate_split(library, cfg, "test", d.n_test, cfg.seed)
    out = {
        "library": library,
        "train": train,
        "test": test,
        "train_scenes": [s.to_dict() for s in train_scenes],
        "test_scenes": [s.to_dict() for s in test_scenes],
    }
    if d.pcn_style_train:
        out["pcn_train"], _ = generate_split(library, cfg, "train", d.n_train, cfg.seed, style="pcn")
    return out


def load_or_build(cfg: Config, rebuild: bool = False) -> dict:
    """Load the cached dataset for this data config, generating it on first use."""
    path = ROOT / cfg.cache_dir / f"dataset-{cfg.data_hash()}.pkl"
    if path.exists() and not rebuild:
        with open(path, "rb") as f:
            return pickle.load(f)
    data = build_dataset(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    log(f"cached dataset at {path}")
    return data


# ---------------------------------------------------------------- array preparation


def seg_mode_for(i: int, mode: str, rng: np.random.Generator) -> str:
    return SEG_MODES[rng.integers(len(SEG_MODES))] if mode == "mix" else mode


def prepare_partials(samples: list[dict], n_points: int, seg_mode: str, seed: int) -> tuple[np.ndarray, list[str]]:
    """Apply segmentation noise (``mix`` draws a mode per sample) and resample to ``n_points``."""
    rng = np.random.default_rng([seed, 7])
    out = np.zeros((len(samples), n_points, 3), np.float32)
    modes = []
    for i, smp in enumerate(samples):
        m = seg_mode_for(i, seg_mode, rng)
        pts = apply_seg_noise(smp["obj"], smp["ctx"], m, rng)
        out[i] = resample(pts, n_points, rng)
        modes.append(m)
    return out, modes


def prepare_context(samples: list[dict], n_points: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng([seed, 11])
    out = np.zeros((len(samples), n_points, 3), np.float32)
    for i, smp in enumerate(samples):
        ctx = smp["ctx"] if len(smp["ctx"]) else smp["obj"]
        out[i] = resample(ctx, n_points, rng)
    return out


def normalize(partial: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-sample centroid and bounding radius of the partial cloud: (B, 3), (B,)."""
    c = partial.mean(1)
    r = np.linalg.norm(partial - c[:, None], axis=2).max(1) + 1e-6
    return c.astype(np.float32), r.astype(np.float32)


def completion_inputs(partial: np.ndarray, context: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalised completion network input: xyz (B, N, 3) or xyz+flag (B, 2N, 4)."""
    c, r = normalize(partial)
    x = (partial - c[:, None]) / r[:, None, None]
    if context is None:
        return x.astype(np.float32), c, r
    xc = (context - c[:, None]) / r[:, None, None]
    flag_o = np.ones((*x.shape[:2], 1), np.float32)
    flag_c = -np.ones((*xc.shape[:2], 1), np.float32)
    inp = np.concatenate([np.concatenate([x, flag_o], 2), np.concatenate([xc, flag_c], 2)], 1)
    return inp.astype(np.float32), c, r


# ---------------------------------------------------------------- torch datasets


class ArrayDataset(Dataset):
    """Dict-of-arrays dataset; every array shares the leading dimension."""

    def __init__(self, **arrays):
        lens = {len(v) for v in arrays.values()}
        if len(lens) != 1:
            raise ValueError(f"arrays have different lengths: { {k: len(v) for k, v in arrays.items()} }")
        self.arrays = {k: torch.as_tensor(np.asarray(v)) for k, v in arrays.items()}
        self.n = lens.pop()

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i):
        return {k: v[i] for k, v in self.arrays.items()}


class CompletionDataset(ArrayDataset):
    """Inputs normalised by the partial's centroid and radius; targets normalised the same way."""

    def __init__(self, samples: list[dict], n_points: int, seg_mode: str, seed: int, with_context: bool):
        partial, _ = prepare_partials(samples, n_points, seg_mode, seed)
        ctx = prepare_context(samples, n_points, seed) if with_context else None
        x, c, r = completion_inputs(partial, ctx)
        gt = np.stack([s["gt"] for s in samples])
        y = (gt - c[:, None]) / r[:, None, None]
        super().__init__(x=x, y=y.astype(np.float32), center=c, radius=r)


class SymmetryDataset(ArrayDataset):
    """Canonical CAD clouds with binary (symmetric vs not) and 4-class labels."""

    def __init__(self, shapes: list[CadShape], n_points: int, n_views: int, seed: int):
        from caoa_lite.data.symmetry import SYM_CLASSES

        xs, yb, y4 = [], [], []
        for sh in shapes:
            for v in range(n_views):
                xs.append(cad_points(sh, n_points, seed=seed * 1000 + sh.id * 10 + v))
                yb.append(float(sh.symmetric))
                y4.append(SYM_CLASSES.index(sh.sym))
        super().__init__(x=np.stack(xs), y=np.array(yb, np.float32), y4=np.array(y4))


class PoseDataset(ArrayDataset):
    """Object cloud (raw partial or completed, world frame), canonical CAD cloud, 9 DoF target."""

    def __init__(
        self,
        obj_pts: np.ndarray,
        cad_pts: np.ndarray,
        samples: list[dict],
        gt_cad: np.ndarray,
        sym_idx: np.ndarray,
        sem_emb: np.ndarray | None = None,
    ):
        arrays = dict(
            obj=obj_pts.astype(np.float32),
            cad=cad_pts.astype(np.float32),
            gt_cad=gt_cad.astype(np.float32),
            R=np.stack([s["R"] for s in samples]).astype(np.float32),
            s=np.stack([s["s"] for s in samples]).astype(np.float32),
            t=np.stack([s["t"] for s in samples]).astype(np.float32),
            sym=sym_idx.astype(np.int64),
        )
        if sem_emb is not None:
            arrays["sem"] = sem_emb.astype(np.float32)
        super().__init__(**arrays)


def library_split(library: list[CadShape], split: str) -> list[CadShape]:
    return [s for s in library if s.split == split]


def cache_path(cfg: Config) -> Path:
    return ROOT / cfg.cache_dir / f"dataset-{cfg.data_hash()}.pkl"


def scan_scene(
    spec: SceneSpec, library: list[CadShape], cfg: Config, difficulty: str, seg_mode: str, seed: int
) -> list[dict]:
    """Re-scan every object of a stored scene at a chosen difficulty and segmentation mode.

    Used by the demo and the exporter, so the scan can be regenerated live with new settings.
    """
    d = cfg.data
    rng = np.random.default_rng([seed, 99])
    meshes, _ = scene_meshes(spec, library)
    rs = RayScene(meshes)
    out = []
    for i, op in enumerate(spec.objects):
        shape = library[op.shape_id]
        m = meshes[i]
        center, radius = m.bounds.mean(0), float(np.linalg.norm(m.extents) / 2)
        raw, other, _, _ = multi_view_scan(rs, i, center, radius, rng, d.deg_per_px, d.room_size)
        if len(raw) < 16:
            raw = np.asarray(m.sample(256), np.float32)
        keep = nonlinear_crop(raw, DIFFICULTIES[difficulty], rng)
        obj = add_noise(raw[keep], d.noise_sigma, rng)
        ctx = add_noise(context_crop(other, m, d.r_ctxt), d.noise_sigma, rng)
        seg = apply_seg_noise(obj, ctx, seg_mode, rng)
        out.append(
            {
                "partial": resample(seg, d.n_points, rng),
                "ctx": resample(ctx if len(ctx) else obj, d.n_points, rng),
                "cls": shape.cls,
                "sym": shape.sym,
                "shape_id": shape.id,
                "R": op.R,
                "s": op.s,
                "t": op.t,
            }
        )
    return out
