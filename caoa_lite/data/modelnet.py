"""Optional ModelNet40 loader for the same indoor classes.

ModelNet40 is free to download (no gate), but it is ~2 GB unzipped, so nothing is fetched
automatically: ``python -m caoa_lite.cli fetch_modelnet`` prints the URL and the size the
server reports, and downloads only with ``--yes``. If ``data/ModelNet40`` is absent the loader
returns an empty list and the pipeline runs on procedural shapes alone.

Meshes are rotated to z-up (``up_axis``), scaled so their height matches a typical metric
height for the class, and canonicalised like the procedural shapes.
"""

from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import trimesh

from caoa_lite.data.procedural import CadShape, canonicalize
from caoa_lite.utils import ROOT, log

MODELNET_URL = "http://modelnet.cs.princeton.edu/ModelNet40.zip"
# our class -> ModelNet40 folder
CLASS_MAP = {
    "chair": "chair",
    "table": "table",
    "sofa": "sofa",
    "bed": "bed",
    "cabinet": "dresser",
    "bookshelf": "bookshelf",
    "lamp": "lamp",
    "bathtub": "bathtub",
}
TYPICAL_HEIGHT = {
    "chair": 0.85,
    "table": 0.75,
    "sofa": 0.85,
    "bed": 1.0,
    "cabinet": 1.0,
    "bookshelf": 1.5,
    "lamp": 1.4,
    "bathtub": 0.6,
}


def describe_download() -> str:
    size = "unknown"
    try:
        req = urllib.request.Request(MODELNET_URL, method="HEAD")
        with urllib.request.urlopen(req, timeout=15) as r:
            n = int(r.headers.get("Content-Length", 0))
            size = f"{n / 1e9:.2f} GB (server-reported)" if n else "not reported by server"
    except OSError as e:
        size = f"could not query ({e.__class__.__name__})"
    return f"ModelNet40: {MODELNET_URL}\nsize: {size}\ndestination: {ROOT / 'data'}"


def download_modelnet(dest: Path | None = None) -> Path:
    dest = dest or ROOT / "data"
    dest.mkdir(parents=True, exist_ok=True)
    zpath = dest / "ModelNet40.zip"
    if not zpath.exists():
        log(f"downloading {MODELNET_URL}")
        urllib.request.urlretrieve(MODELNET_URL, zpath)
    with zipfile.ZipFile(zpath) as z:
        for member in z.namelist():
            target = (dest / member).resolve()
            if not str(target).startswith(str(dest.resolve())):
                raise RuntimeError(f"unsafe path in archive: {member}")
        z.extractall(dest)
    return dest / "ModelNet40"


def _load_off(path: Path) -> trimesh.Trimesh:
    # Some ModelNet OFF files put the counts on the header line ("OFF123 456 0"); fix that up.
    text = path.read_text(errors="ignore")
    if text.startswith("OFF") and not text.startswith("OFF\n") and not text.startswith("OFF\r"):
        text = "OFF\n" + text[3:]
    import io

    return trimesh.load(io.StringIO(text), file_type="off", force="mesh")


def load_modelnet_library(
    root: str | Path, classes: list[str], start_id: int = 0, max_per_class: int = 60, up_axis: str = "z"
) -> list[CadShape]:
    root = Path(root)
    if not root.is_absolute():
        root = ROOT / root
    if not root.exists():
        log(f"ModelNet40 not found at {root}; continuing with procedural shapes only")
        return []
    out: list[CadShape] = []
    for cls in classes:
        folder = CLASS_MAP.get(cls)
        if folder is None:
            continue
        for split in ("train", "test"):
            files = sorted((root / folder / split).glob("*.off"))[: max_per_class // 2]
            for f in files:
                try:
                    m = _load_off(f)
                except (ValueError, IndexError):
                    continue
                if up_axis == "y":
                    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
                m.apply_scale(TYPICAL_HEIGHT[cls] / max(m.extents[2], 1e-6))
                out.append(
                    CadShape(
                        id=start_id + len(out),
                        cls=cls,
                        variant=-1,
                        mesh=canonicalize(m),
                        params={"source": f.name},
                        split=split,
                    )
                )
    log(f"loaded {len(out)} ModelNet40 shapes")
    return out
