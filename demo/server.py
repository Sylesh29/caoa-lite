"""FastAPI demo: pick a test scene, re-scan it at a chosen difficulty and segmentation quality,
run the pipeline live, and return point clouds, meshes and per-object errors as JSON.

Run with ``make demo`` (or ``python -m uvicorn demo.server:app --port 8000``).
Set ``CAOA_RUN`` to choose a run directory (default ``runs/latest``).
"""

from __future__ import annotations

import os
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from caoa_lite.config import DIFFICULTIES, SEG_MODES
from caoa_lite.data.dataset import cache_path
from caoa_lite.data.scene import SceneSpec
from caoa_lite.geometry.transforms import apply_pose
from caoa_lite.pipeline import VARIANTS, CAOAPipeline, align_scene, with_variant
from caoa_lite.utils import ROOT

RUN_DIR = Path(os.environ.get("CAOA_RUN", ROOT / "runs" / "latest"))
STATIC = Path(__file__).parent / "static"

app = FastAPI(title="CAOA Lite demo")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@lru_cache(maxsize=1)
def base_pipeline() -> CAOAPipeline:
    if not (RUN_DIR / "models").exists():
        raise HTTPException(503, f"no trained run at {RUN_DIR}; run `make all` first")
    return CAOAPipeline.load(RUN_DIR, "completion_sem", 0)


@lru_cache(maxsize=8)
def pipeline_for(variant: str) -> CAOAPipeline:
    base = base_pipeline()
    return base if variant == base.variant else with_variant(base, RUN_DIR, variant, 0)


@lru_cache(maxsize=1)
def scenes() -> list[dict]:
    with open(cache_path(base_pipeline().cfg), "rb") as f:
        return pickle.load(f)["test_scenes"]


def available_variants() -> list[str]:
    return [v for v in VARIANTS if (RUN_DIR / "models" / f"ocam_{v}_s0.pt").exists()]


def _r(a, nd=3) -> list:
    return np.round(np.asarray(a, dtype=np.float64), nd).reshape(-1).tolist()


def _mesh(shape, R, s, t) -> dict:
    v = apply_pose(np.asarray(shape.mesh.vertices), R, s, t)
    return {"vertices": _r(v), "faces": np.asarray(shape.mesh.faces).reshape(-1).tolist()}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/info")
def info():
    p = base_pipeline()
    return {
        "run": RUN_DIR.name,
        "config": p.cfg.name,
        "variants": available_variants(),
        "difficulties": list(DIFFICULTIES),
        "seg_modes": SEG_MODES,
        "n_scenes": len(scenes()),
    }


@app.get("/api/scenes")
def list_scenes(limit: int = 50):
    lib = base_pipeline().library
    out = []
    for i, s in enumerate(scenes()[:limit]):
        out.append(
            {"index": i, "n_objects": len(s["objects"]), "classes": [lib[o["shape_id"]].cls for o in s["objects"]]}
        )
    return out


@app.get("/api/scene/{index}")
def run_scene(
    index: int,
    difficulty: str = Query("medium"),
    seg: str = Query("predicted"),
    variant: str = Query("completion_sem"),
    retrieval: str = Query("nn"),
    seed: int = Query(0),
):
    if difficulty not in DIFFICULTIES or seg not in SEG_MODES or retrieval not in ("nn", "oracle"):
        raise HTTPException(400, "bad difficulty, segmentation mode or retrieval")
    if variant not in available_variants():
        raise HTTPException(400, f"variant must be one of {available_variants()}")
    all_scenes = scenes()
    if not 0 <= index < len(all_scenes):
        raise HTTPException(404, "no such scene")
    pipe = pipeline_for(variant)
    spec = SceneSpec.from_dict(all_scenes[index])
    results = align_scene(pipe, spec, difficulty, seg, seed=index * 1000 + seed, retrieval=retrieval)
    lib = pipe.library
    objects = []
    for i, r in enumerate(results):
        e = r["errors"]
        objects.append(
            {
                "id": i,
                "cls": r["cls"],
                "sym": r["sym"],
                "partial": _r(r["partial"]),
                "completion": _r(r["completed"]) if r["completed"] is not None else None,
                "aligned_cad": _mesh(lib[r["pred_shape_id"]], r["pred"]["R"], r["pred"]["s"], r["pred"]["t"]),
                "retrieved_cad": _mesh(lib[r["pred_shape_id"]], r["R"], r["s"], r["t"]),
                "gt_cad": _mesh(lib[r["shape_id"]], r["R"], r["s"], r["t"]),
                "retrieved_exact": r["pred_shape_id"] == r["shape_id"],
                "errors": {"t_m": round(e["t_err"], 3), "r_deg": round(e["r_err"], 1), "s": round(e["s_err"], 3)},
                "pass": {"t": e["t_ok"], "r": e["r_ok"], "s": e["s_ok"], "all": e["correct"]},
            }
        )
    n_ok = sum(o["pass"]["all"] for o in objects)
    return {
        "index": index,
        "room_size": spec.room_size,
        "objects": objects,
        "accuracy": round(100 * n_ok / max(1, len(objects)), 1),
        "variant": variant,
        "difficulty": difficulty,
        "seg": seg,
        "retrieval": retrieval,
    }
