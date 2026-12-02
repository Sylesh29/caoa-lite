"""Adapter stub for the real data: ScanNet v2 + Scan2CAD + S2C Completion (+ ShapeNetCore).

None of these are downloaded or committed: all are gated behind research terms. Once access
is granted, place the files as below and implement :func:`load_real_split` against them.

Expected layout (``data/real/``)::

    scannet/scans/<scene_id>/<scene_id>_vh_clean_2.ply            ScanNet v2 reconstructed mesh
    scannet/scans/<scene_id>/<scene_id>_vh_clean_2.0.010000.segs.json
    scannet/scans/<scene_id>/<scene_id>.aggregation.json           instance segmentation
    scan2cad/full_annotations.json                                 Scan2CAD alignments
    s2c_completion/S2CCompletion_annotations.json                  S2C Completion annotations
    shapenet/ShapeNetCore.v2/<catid>/<id>/models/model_normalized.obj

The S2C Completion schema below is our reading of github.com/kumarhiranya/S2CCompletion and
**must be checked by hand** before use (we could not read the full README).
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from caoa_lite.utils import ROOT

REAL_ROOT = ROOT / "data" / "real"


class DataNotFoundError(FileNotFoundError):
    pass


class Trs(BaseModel):
    translation: list[float]  # metres
    rotation: list[float]  # quaternion (w, x, y, z)
    scale: list[float]


class AlignedModel(BaseModel):
    catid_cad: str
    id_cad: str
    trs: Trs
    sym: str = "__SYM_NONE"  # __SYM_NONE | __SYM_ROTATE_UP_2 | __SYM_ROTATE_UP_4 | __SYM_ROTATE_UP_INF
    bbox: list[float] | None = None
    center: list[float] | None = None


class Scan2CADScene(BaseModel):
    """One entry of Scan2CAD ``full_annotations.json``."""

    id_scan: str
    trs: Trs  # scan -> world
    aligned_models: list[AlignedModel]


class S2CEntry(BaseModel):
    """One S2C Completion record (schema to be verified against the released JSON)."""

    scannet_instance_id: int  # -1 means no matching ScanNet instance
    catid_cad: str | None = None
    id_cad: str | None = None


SCAN2CAD_SYM = {
    "__SYM_NONE": "none",
    "__SYM_ROTATE_UP_2": "2fold",
    "__SYM_ROTATE_UP_4": "4fold",
    "__SYM_ROTATE_UP_INF": "inf",
}

REQUIRED = {
    "ScanNet v2": REAL_ROOT / "scannet" / "scans",
    "Scan2CAD": REAL_ROOT / "scan2cad" / "full_annotations.json",
    "S2C Completion": REAL_ROOT / "s2c_completion" / "S2CCompletion_annotations.json",
    "ShapeNetCore v2": REAL_ROOT / "shapenet" / "ShapeNetCore.v2",
}


def check_real_data(root: Path | None = None) -> dict[str, bool]:
    paths = REQUIRED if root is None else {k: root / v.relative_to(REAL_ROOT) for k, v in REQUIRED.items()}
    return {k: Path(p).exists() for k, p in paths.items()}


def load_scan2cad(path: Path | None = None) -> list[Scan2CADScene]:
    import json

    path = path or REQUIRED["Scan2CAD"]
    if not Path(path).exists():
        raise DataNotFoundError(
            f"Scan2CAD annotations not found at {path}. Request access (Google form in the Scan2CAD repo), "
            "then place full_annotations.json there."
        )
    return [Scan2CADScene.model_validate(x) for x in json.loads(Path(path).read_text())]


def load_s2c_completion(path: Path | None = None) -> dict[str, list[S2CEntry]]:
    import json

    path = path or REQUIRED["S2C Completion"]
    if not Path(path).exists():
        raise DataNotFoundError(f"S2C Completion annotations not found at {path}. See README 'Plugging in real data'.")
    raw = json.loads(Path(path).read_text())
    return {scene: [S2CEntry.model_validate(e) for e in entries] for scene, entries in raw.items()}


def load_real_split(split: str = "val"):
    """Entry point the experiment driver would call for real data."""
    status = check_real_data()
    missing = [k for k, ok in status.items() if not ok]
    if missing:
        raise DataNotFoundError(
            "Real data not available: missing " + ", ".join(missing) + f" under {REAL_ROOT}. "
            "These datasets are gated; nothing is downloaded automatically. See README 'Plugging in real data'."
        )
    raise NotImplementedError(
        "Real-data loading is not implemented yet: segment ScanNet instances, match them to Scan2CAD "
        "alignments via S2C Completion's scannet_instance_id, and emit samples in the dict format of "
        "caoa_lite.data.dataset.generate_split."
    )
