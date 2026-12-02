"""End-to-end inference: partial object -> (optional) completion -> CAD retrieval -> 9 DoF alignment."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from caoa_lite.config import Config, load_config
from caoa_lite.data.dataset import cad_points, completion_inputs, load_or_build
from caoa_lite.retrieval import Retriever, completion_encode_fn
from caoa_lite.train import build_completion, build_ocam, predict_completion, predict_ocam, sem_embed
from caoa_lite.utils import get_device

# variant name -> (completion model used for the OCAM input, uses SEM, symmetry-aware L1)
VARIANTS: dict[str, tuple[str | None, bool, bool]] = {
    "no_completion": (None, False, False),
    "completion": ("sn_obj", False, False),
    "completion_sem": ("sn_obj", True, False),
    "ctx_completion_sem": ("sn_ctx", True, False),
    "completion_sem_symL1": ("sn_obj", True, True),
    "pcn_completion": ("pcn_obj", False, False),  # completion trained on PCN-style clean data
}
MAIN_VARIANTS = ["no_completion", "completion", "completion_sem"]


def subsample(clouds: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """Fixed random subset of ``n`` points (the same indices for every cloud in the batch)."""
    if clouds.shape[1] == n:
        return clouds
    idx = np.random.default_rng(seed).permutation(clouds.shape[1])[:n]
    if clouds.shape[1] < n:
        idx = np.random.default_rng(seed).choice(clouds.shape[1], n, replace=True)
    return clouds[:, idx]


def complete(model, partial: np.ndarray, context: np.ndarray | None, device) -> np.ndarray:
    """Run completion and return the fine output in world coordinates."""
    x, c, r = completion_inputs(partial, context if model.in_ch == 4 else None)
    fine, _ = predict_completion(model, x, device)
    return fine * r[:, None, None] + c[:, None]


@dataclass
class CAOAPipeline:
    cfg: Config
    library: list
    cad_clouds: np.ndarray  # (L, n_cad, 3) canonical
    completions: dict  # name -> CompletionNet
    sem_embs: np.ndarray | None  # (L, D) SEM embeddings of every library CAD
    sem_probs: np.ndarray | None
    ocam: torch.nn.Module
    variant: str
    retriever: Retriever | None
    device: torch.device

    @property
    def completion_name(self) -> str | None:
        return VARIANTS[self.variant][0]

    def run(
        self,
        partial: np.ndarray,
        classes: list[str],
        context: np.ndarray | None = None,
        retrieval: str = "nn",
        gt_shape_ids: np.ndarray | None = None,
    ) -> dict:
        """``partial`` (B, N, 3) world-frame object points after segmentation."""
        timings = {}
        n_pose = self.cfg.ocam.n_points
        completed = None
        t0 = time.perf_counter()
        if self.completion_name:
            completed = complete(self.completions[self.completion_name], partial, context, self.device)
        timings["completion_s"] = time.perf_counter() - t0
        obj_in = completed if completed is not None else partial

        t0 = time.perf_counter()
        if retrieval == "oracle":
            if gt_shape_ids is None:
                raise ValueError("oracle retrieval needs gt_shape_ids")
            shape_ids = np.asarray(gt_shape_ids)
        else:
            shape_ids = self.retriever.query(obj_in, classes)
        timings["retrieval_s"] = time.perf_counter() - t0

        cad = subsample(self.cad_clouds[shape_ids], n_pose, seed=1)
        sem = self.sem_embs[shape_ids] if VARIANTS[self.variant][1] else None
        t0 = time.perf_counter()
        pose = predict_ocam(self.ocam, subsample(obj_in, n_pose, seed=2), cad, sem, self.device)
        timings["pose_s"] = time.perf_counter() - t0
        return {"completed": completed, "shape_ids": shape_ids, **pose, "timings": timings}

    @classmethod
    def load(cls, run_dir: str | Path, variant: str = "completion_sem", seed: int = 0) -> CAOAPipeline:
        run_dir = Path(run_dir)
        cfg = load_config(str(run_dir / "config.yaml"))
        device = get_device(cfg.device)
        data = load_or_build(cfg)
        library = data["library"]
        cad_clouds = library_clouds(library, cfg.data.n_cad)
        models = run_dir / "models"
        completions = {}
        for name, in_ch in (("sn_obj", 3), ("sn_ctx", 4), ("pcn_obj", 3)):
            p = models / f"completion_{name}.pt"
            if p.exists():
                m = build_completion(cfg, in_ch).to(device)
                m.load_state_dict(torch.load(p, map_location=device))
                completions[name] = m.eval()
        sem_embs = sem_probs = None
        if (models / "sem.pt").exists():
            from caoa_lite.models.sem import SEMNet

            sem = SEMNet(cfg.sem.widths, cfg.sem.emb_dim).to(device)
            sem.load_state_dict(torch.load(models / "sem.pt", map_location=device))
            sem_probs, sem_embs = sem_embed(sem.eval(), cad_clouds, device)
        use_sem = VARIANTS[variant][1]
        ocam = build_ocam(cfg, use_sem).to(device)
        ocam.load_state_dict(torch.load(models / f"ocam_{variant}_s{seed}.pt", map_location=device))
        retriever = None
        if "sn_obj" in completions:
            retriever = Retriever(
                completion_encode_fn(completions["sn_obj"], device), cad_clouds, [s.cls for s in library]
            )
        return cls(
            cfg,
            library,
            cad_clouds,
            completions,
            sem_embs,
            sem_probs,
            ocam.eval(),
            variant,
            retriever,
            device,
        )


def library_clouds(library: list, n: int) -> np.ndarray:
    return np.stack([cad_points(s, n, seed=10_000 + s.id) for s in library])


def save_model(model: torch.nn.Module, path: Path, meta: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    if meta:
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2))


def align_scene(
    pipe: CAOAPipeline,
    spec,
    difficulty: str = "medium",
    seg_mode: str = "predicted",
    seed: int = 0,
    retrieval: str = "nn",
) -> list[dict]:
    """Scan a stored scene and run the pipeline on every object. Returns per-object results with errors."""
    from caoa_lite.data.dataset import scan_scene
    from caoa_lite.eval.metrics import alignment_errors

    objs = scan_scene(spec, pipe.library, pipe.cfg, difficulty, seg_mode, seed)
    partial = np.stack([o["partial"] for o in objs])
    ctx = np.stack([o["ctx"] for o in objs])
    out = pipe.run(partial, [o["cls"] for o in objs], ctx, retrieval, np.array([o["shape_id"] for o in objs]))
    results = []
    for i, o in enumerate(objs):
        pred = {"R": out["R"][i], "s": out["s"][i], "t": out["t"][i]}
        results.append(
            {
                **o,
                "completed": None if out["completed"] is None else out["completed"][i],
                "pred": pred,
                "pred_shape_id": int(out["shape_ids"][i]),
                "errors": alignment_errors(pred, o, o["sym"]),
            }
        )
    return results


def with_variant(pipe: CAOAPipeline, run_dir: str | Path, variant: str, seed: int = 0) -> CAOAPipeline:
    """Same library, completion and SEM models, different OCAM checkpoint (cheap to switch in the demo)."""
    from dataclasses import replace

    ocam = build_ocam(pipe.cfg, VARIANTS[variant][1]).to(pipe.device)
    path = Path(run_dir) / "models" / f"ocam_{variant}_s{seed}.pt"
    ocam.load_state_dict(torch.load(path, map_location=pipe.device))
    return replace(pipe, ocam=ocam.eval(), variant=variant)
