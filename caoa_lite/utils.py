"""Seeding, run directories, provenance and small helpers."""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def get_device(pref: str = "auto") -> torch.device:
    if pref == "cuda" or (pref == "auto" and torch.cuda.is_available()):
        return torch.device("cuda")
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    return torch.device("cpu")


def git_hash() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10
        )
        h = out.stdout.strip() or "no-commits"
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, timeout=10
        ).stdout.strip()
        return h + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def new_run_dir(cfg, run: str | None = None) -> Path:
    """Create ``runs/<timestamp>/`` (or reuse ``run``) and write config + provenance."""
    if run:
        path = Path(run)
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = ROOT / cfg.runs_dir / f"{stamp}-{cfg.name}"
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.yaml").write_text(yaml.safe_dump(cfg.model_dump(), sort_keys=False))
    meta = {"git": git_hash(), "seed": cfg.seed, "config": cfg.name, "created": datetime.now().isoformat()}
    meta_path = path / "meta.json"
    if meta_path.exists():
        meta = {
            **json.loads(meta_path.read_text()),
            "updated": datetime.now().isoformat(),
            "git": meta["git"],
        }
    save_json(meta_path, meta)
    return path


def publish_latest(run_dir: Path, runs_root: Path | None = None) -> Path:
    """Mirror a finished run to ``runs/latest`` (a copy: symlinks are unreliable on Windows)."""
    runs_root = runs_root or run_dir.parent
    latest = runs_root / "latest"
    if latest.resolve() == run_dir.resolve():
        return latest
    if latest.exists():
        shutil.rmtree(latest)
    shutil.copytree(run_dir, latest)
    (latest / "SOURCE_RUN.txt").write_text(str(run_dir.name) + "\n")
    return latest


def save_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default))


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


@contextmanager
def timer(label: str, store: dict | None = None):
    t0 = time.perf_counter()
    yield
    dt = time.perf_counter() - t0
    if store is not None:
        store[label] = store.get(label, 0.0) + dt
    log(f"{label}: {dt:.1f}s")
