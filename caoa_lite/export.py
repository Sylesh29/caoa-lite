"""Export an aligned synthetic scene for Unity, Blender or a web viewer.

Writes ``scene.glb`` (one node per object, named ``<class>_<index>``, plus the room),
``scan.ply`` (the segmented partial scans) and ``aligned.ply`` (points on the aligned CADs).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh

from caoa_lite.data.scene import SceneSpec, room_meshes
from caoa_lite.geometry.transforms import apply_pose
from caoa_lite.pipeline import CAOAPipeline, align_scene

PALETTE = np.array(
    [
        [230, 159, 0],
        [86, 180, 233],
        [0, 158, 115],
        [240, 228, 66],
        [0, 114, 178],
        [213, 94, 0],
        [204, 121, 167],
        [150, 150, 150],
    ],
    dtype=np.uint8,
)


def build_export_scene(results: list[dict], library: list, room_size: float) -> trimesh.Scene:
    scene = trimesh.Scene()
    for j, m in enumerate(room_meshes(room_size)):
        m.visual.face_colors = [205, 205, 200, 255] if j == 0 else [225, 225, 220, 255]
        scene.add_geometry(m, node_name=["floor", "wall_x", "wall_y"][j], geom_name=f"room_{j}")
    for i, r in enumerate(results):
        mesh = library[r["pred_shape_id"]].mesh.copy()
        mesh.vertices = apply_pose(np.asarray(mesh.vertices), r["pred"]["R"], r["pred"]["s"], r["pred"]["t"])
        mesh.visual.face_colors = np.append(PALETTE[i % len(PALETTE)], 255)
        name = f"{r['cls']}_{i}"
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    return scene


def export_scene(
    run_dir: Path,
    scene_index: int = 0,
    variant: str = "completion_sem",
    seed: int = 0,
    difficulty: str = "medium",
    seg_mode: str = "predicted",
) -> list[Path]:
    import pickle

    from caoa_lite.data.dataset import cache_path

    run_dir = Path(run_dir)
    pipe = CAOAPipeline.load(run_dir, variant, seed)
    with open(cache_path(pipe.cfg), "rb") as f:
        specs = pickle.load(f)["test_scenes"]
    spec = SceneSpec.from_dict(specs[scene_index % len(specs)])
    results = align_scene(pipe, spec, difficulty, seg_mode, seed=scene_index)
    out_dir = run_dir / "export"
    out_dir.mkdir(parents=True, exist_ok=True)
    glb = out_dir / "scene.glb"
    build_export_scene(results, pipe.library, spec.room_size).export(glb)
    scan = np.concatenate([r["partial"] for r in results])
    cols = np.concatenate(
        [np.tile(np.append(PALETTE[i % len(PALETTE)], 255), (len(r["partial"]), 1)) for i, r in enumerate(results)]
    )
    scan_ply = out_dir / "scan.ply"
    trimesh.PointCloud(scan, colors=cols).export(scan_ply)
    aligned = []
    for r in results:
        pts = pipe.cad_clouds[r["pred_shape_id"]]
        aligned.append(apply_pose(pts, r["pred"]["R"], r["pred"]["s"], r["pred"]["t"]))
    aligned_ply = out_dir / "aligned.ply"
    trimesh.PointCloud(np.concatenate(aligned)).export(aligned_ply)
    return [glb, scan_ply, aligned_ply]
