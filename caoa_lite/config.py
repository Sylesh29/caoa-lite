"""Typed configuration loaded from YAML, with ``key=value`` command line overrides.

Example::

    cfg = load_config("small", ["ocam.epochs=3", "data.n_train=200"])
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"

CLASSES = ["chair", "table", "sofa", "bed", "cabinet", "bookshelf", "lamp", "bathtub"]
DIFFICULTIES = {"easy": 0.25, "medium": 0.50, "hard": 0.75}
SEG_MODES = ["gt", "mild", "predicted"]
# Bump when data generation code changes, so cached datasets are rebuilt.
DATA_VERSION = 2


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataConfig(_Strict):
    classes: list[str] = CLASSES
    n_shapes_per_class: int = 40
    train_shape_frac: float = 0.75
    n_train: int = 2000
    n_test: int = 800
    n_points: int = 512  # partial input points after resampling
    n_gt: int = 512  # ground-truth complete points sampled from the posed CAD
    n_cad: int = 512  # canonical CAD cloud points
    max_raw_points: int = 4096  # cap stored raw scan points per object
    max_ctx_points: int = 2048  # cap stored context points per object
    r_ctxt: float = 1.0  # context box margin (m), paper default is 100 cm
    noise_sigma: float = 0.005
    deg_per_px: float = 0.35  # angular resolution, so density falls with distance
    room_size: float = 6.0
    min_objects: int = 3
    max_objects: int = 8
    use_modelnet: bool = False
    modelnet_root: str = "data/ModelNet40"
    pcn_style_train: bool = True  # also build PCN-style clean single-view training scans (Table B)


class CompletionConfig(_Strict):
    gdim: int = 512
    widths: list[int] = [64, 128, 256]
    n_coarse: int = 128
    grid: int = 2  # fine points = n_coarse * grid**2
    hidden: int = 256
    epochs: int = 10
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4


class SemConfig(_Strict):
    widths: list[int] = [64, 128, 256]
    emb_dim: int = 64
    epochs: int = 30
    batch_size: int = 32
    lr: float = 1e-4 * 10  # paper uses 1e-4 for a much longer schedule; see README
    weight_decay: float = 1e-3


class OcamConfig(_Strict):
    encoder: Literal["pointnet", "dgcnn"] = "pointnet"
    widths: list[int] = [64, 128, 256]
    feat_dim: int = 256
    n_points: int = 256  # points per branch
    epochs: int = 10
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    w_t: float = 2.0
    w_r: float = 3.0
    w_s: float = 2.0
    w_cd: float = 5.0
    yaw_augment: bool = True
    canonical_yaw: bool = True  # PCA yaw canonicalisation inside OCAM (our addition, see README)


class EvalConfig(_Strict):
    seg_mode: Literal["gt", "mild", "predicted"] = "predicted"
    bootstrap: int = 1000
    seeds: list[int] = [0, 1, 2]
    icp_max_objects: int = 800
    runtime_objects: int = 50
    n_failures: int = 10


class Config(_Strict):
    name: str = "small"
    seed: int = 0
    device: Literal["auto", "cpu", "cuda"] = "auto"
    runs_dir: str = "runs"
    cache_dir: str = "data/cache"
    data: DataConfig = DataConfig()
    completion: CompletionConfig = CompletionConfig()
    sem: SemConfig = SemConfig()
    ocam: OcamConfig = OcamConfig()
    eval: EvalConfig = EvalConfig()

    def data_hash(self) -> str:
        """Stable hash of everything that changes the generated dataset."""
        blob = json.dumps({"data": self.data.model_dump(), "seed": self.seed, "v": DATA_VERSION}, sort_keys=True)
        return hashlib.sha1(blob.encode()).hexdigest()[:10]


def _parse_value(raw: str):
    try:
        return yaml.safe_load(raw)
    except yaml.YAMLError:
        return raw


def _set_dotted(d: dict, key: str, value) -> None:
    parts = key.split(".")
    cur = d
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
        if not isinstance(cur, dict):
            raise ValueError(f"cannot set {key}: {p} is not a section")
    cur[parts[-1]] = value


def parse_overrides(overrides: list[str] | None) -> tuple[str, dict]:
    """Split ``config=small`` from the remaining ``a.b=c`` overrides."""
    name = "small"
    out: dict = {}
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must look like key=value, got {item!r}")
        k, v = item.split("=", 1)
        if k == "config":
            name = v
        else:
            _set_dotted(out, k, _parse_value(v))
    return name, out


def _deep_merge(base: dict, extra: dict) -> dict:
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_merge(base[k], v)
        else:
            base[k] = v
    return base


def load_config(name: str = "small", overrides: list[str] | dict | None = None) -> Config:
    """Load ``configs/<name>.yaml`` (or a path) and apply overrides."""
    path = Path(name)
    if not path.suffix:
        path = CONFIG_DIR / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"config not found: {path}")
    raw = yaml.safe_load(path.read_text()) or {}
    if isinstance(overrides, list):
        _, overrides = parse_overrides(overrides)
    _deep_merge(raw, overrides or {})
    raw.setdefault("name", path.stem)
    return Config.model_validate(raw)
