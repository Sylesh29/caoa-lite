"""Parametric indoor furniture generator (stand-in for ShapeNet CAD models).

Every shape is a union of closed primitives (boxes, cylinders, cones), so each mesh is
watertight in trimesh's sense. Shapes are built resting on z = 0 with z up, in metres,
then canonicalised so that the axis-aligned bounding box is centred at the origin
(see ``geometry/transforms.py`` for the pose convention).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import trimesh

from caoa_lite.config import CLASSES


@dataclass
class CadShape:
    id: int
    cls: str
    variant: int
    mesh: trimesh.Trimesh  # canonical: bbox centred at origin
    params: dict = field(default_factory=dict)
    sym: str = "none"  # none | 2fold | 4fold | inf
    split: str = "train"

    @property
    def extents(self) -> np.ndarray:
        return np.asarray(self.mesh.extents)

    @property
    def symmetric(self) -> bool:
        return self.sym != "none"


# ---------------------------------------------------------------- primitives


def _box(ext, center) -> trimesh.Trimesh:
    m = trimesh.creation.box(extents=np.maximum(np.asarray(ext, float), 1e-3))
    m.apply_translation(center)
    return m


def _cyl(r, h, center, sections=24) -> trimesh.Trimesh:
    m = trimesh.creation.cylinder(radius=r, height=h, sections=sections)
    m.apply_translation(center)
    return m


def _cone(r, h, base_z, xy=(0.0, 0.0), sections=24) -> trimesh.Trimesh:
    m = trimesh.creation.cone(radius=r, height=h, sections=sections)
    m.apply_translation([xy[0], xy[1], base_z])
    return m


def _legs(w, d, h, t, inset, round_legs) -> list[trimesh.Trimesh]:
    out = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            c = [sx * (w / 2 - inset - t / 2), sy * (d / 2 - inset - t / 2), h / 2]
            out.append(_cyl(t / 2, h, c, 12) if round_legs else _box([t, t, h], c))
    return out


# ---------------------------------------------------------------- classes


def _chair(rng):
    w = rng.uniform(0.40, 0.55)
    d = w if rng.random() < 0.3 else rng.uniform(0.40, 0.55)
    seat_h = rng.uniform(0.42, 0.50)
    seat_t = rng.uniform(0.04, 0.07)
    leg_t = rng.uniform(0.025, 0.05)
    round_legs = bool(rng.random() < 0.4)
    has_back = bool(rng.random() < 0.85)
    has_arms = has_back and bool(rng.random() < 0.3)
    pedestal = bool(rng.random() < 0.15)
    parts = [_box([w, d, seat_t], [0, 0, seat_h - seat_t / 2])]
    if pedestal:
        parts.append(_cyl(0.03, seat_h - seat_t, [0, 0, (seat_h - seat_t) / 2], 12))
        for k in range(5):
            a = 2 * np.pi * k / 5
            parts.append(
                _box([0.28, 0.04, 0.03], [0.14 * np.cos(a), 0.14 * np.sin(a), 0.015]).apply_transform(
                    trimesh.transformations.rotation_matrix(a, [0, 0, 1], [0.14 * np.cos(a), 0.14 * np.sin(a), 0])
                )
            )
    else:
        parts += _legs(w, d, seat_h - seat_t, leg_t, 0.01, round_legs)
    back_h = 0.0
    if has_back:
        back_h = rng.uniform(0.35, 0.50)
        bt = rng.uniform(0.025, 0.05)
        parts.append(_box([w, bt, back_h], [0, -d / 2 + bt / 2, seat_h + back_h / 2]))
    if has_arms:
        ah = rng.uniform(0.18, 0.25)
        for sx in (-1, 1):
            parts.append(_box([0.04, d * 0.8, 0.04], [sx * (w / 2 - 0.02), 0.0, seat_h + ah]))
            parts.append(_box([0.03, 0.03, ah], [sx * (w / 2 - 0.02), d * 0.3, seat_h + ah / 2]))
    params = dict(
        w=w,
        d=d,
        seat_h=seat_h,
        leg_t=leg_t,
        round_legs=round_legs,
        back=has_back,
        arms=has_arms,
        pedestal=pedestal,
        back_h=back_h,
    )
    return parts, params


def _table(rng):
    h = rng.uniform(0.70, 0.78)
    top_t = rng.uniform(0.03, 0.05)
    kind = rng.choice(["rect", "square", "round"], p=[0.5, 0.25, 0.25])
    parts = []
    if kind == "round":
        r = rng.uniform(0.40, 0.60)
        parts.append(_cyl(r, top_t, [0, 0, h - top_t / 2], 32))
        pedestal = bool(rng.random() < 0.6)
        if pedestal:
            parts.append(_cyl(rng.uniform(0.04, 0.07), h - top_t, [0, 0, (h - top_t) / 2], 24))
            parts.append(_cyl(r * 0.55, 0.03, [0, 0, 0.015], 32))
        else:
            s = r * 1.2
            parts += _legs(s, s, h - top_t, 0.04, 0.0, True)
        params = dict(kind=kind, r=float(r), h=h, pedestal=pedestal)
    else:
        w = rng.uniform(0.8, 1.8) if kind == "rect" else rng.uniform(0.7, 1.1)
        d = rng.uniform(0.6, 1.0) if kind == "rect" else w
        if kind == "rect" and abs(w - d) < 0.15:
            w = d + 0.3
        leg_t = rng.uniform(0.04, 0.07)
        parts.append(_box([w, d, top_t], [0, 0, h - top_t / 2]))
        parts += _legs(w, d, h - top_t, leg_t, rng.uniform(0.0, 0.08), bool(rng.random() < 0.3))
        params = dict(kind=kind, w=w, d=d, h=h, leg_t=leg_t)
    return parts, params


def _sofa(rng):
    w = rng.uniform(1.6, 2.4)
    d = rng.uniform(0.8, 1.0)
    seat_h = rng.uniform(0.40, 0.46)
    back_h = rng.uniform(0.75, 0.95)
    arm_mode = rng.choice(["both", "one", "none"], p=[0.7, 0.15, 0.15])
    l_shape = bool(rng.random() < 0.25)
    arm_w = rng.uniform(0.12, 0.25)
    bt = rng.uniform(0.15, 0.25)
    parts = [
        _box([w, d, seat_h - 0.08], [0, 0, (seat_h - 0.08) / 2 + 0.08]),
        _box([w, bt, back_h - seat_h], [0, -d / 2 + bt / 2, seat_h + (back_h - seat_h) / 2]),
    ]
    parts += _legs(w, d, 0.08, 0.05, 0.05, False)
    arm_h = seat_h + rng.uniform(0.15, 0.25)
    sides = {"both": (-1, 1), "one": (1,), "none": ()}[arm_mode]
    for sx in sides:
        parts.append(_box([arm_w, d, arm_h - 0.08], [sx * (w / 2 + arm_w / 2), 0, (arm_h - 0.08) / 2 + 0.08]))
    if l_shape:
        ext = rng.uniform(0.6, 0.9)
        parts.append(_box([d, ext, seat_h - 0.08], [-w / 2 + d / 2, d / 2 + ext / 2, (seat_h - 0.08) / 2 + 0.08]))
    params = dict(w=w, d=d, seat_h=seat_h, back_h=back_h, arms=str(arm_mode), l_shape=l_shape)
    return parts, params


def _bed(rng):
    w = rng.uniform(0.9, 1.9)
    l = rng.uniform(1.9, 2.2)
    mh = rng.uniform(0.45, 0.60)
    hb = rng.uniform(0.9, 1.3)
    foot = bool(rng.random() < 0.4)
    parts = [
        _box([w, l, mh - 0.15], [0, 0, 0.15 + (mh - 0.15) / 2]),
        _box([w + 0.06, 0.06, hb], [0, -l / 2 - 0.03, hb / 2]),
    ]
    parts += _legs(w, l, 0.15, 0.06, 0.02, False)
    if foot:
        fh = rng.uniform(0.5, 0.7)
        parts.append(_box([w + 0.06, 0.05, fh], [0, l / 2 + 0.025, fh / 2]))
    if rng.random() < 0.6:
        parts.append(_box([w * 0.8, 0.35, 0.12], [0, -l / 2 + 0.25, mh + 0.06]))  # pillow
    return parts, dict(w=w, l=l, mh=mh, hb=hb, foot=foot)


def _cabinet(rng):
    w = rng.uniform(0.4, 1.2)
    d = rng.uniform(0.35, 0.6)
    if rng.random() < 0.25:
        d = w = rng.uniform(0.45, 0.6)
    h = rng.uniform(0.6, 2.0)
    plinth = rng.uniform(0.05, 0.12)
    parts = [
        _box([w - 0.04, d - 0.04, plinth], [0, 0, plinth / 2]),
        _box([w, d, h - plinth], [0, 0, plinth + (h - plinth) / 2]),
    ]
    doors = bool(rng.random() < 0.5)
    if doors:
        n = 2 if w > 0.7 else 1
        for i in range(n):
            x = -w / 2 + w * (i + 0.5) / n
            parts.append(
                _box(
                    [0.03, 0.06, 0.16],
                    [
                        x + (0.12 if n == 1 else (0.1 if i == 0 else -0.1)) * w,
                        d / 2 + 0.03,
                        plinth + (h - plinth) * 0.6,
                    ],
                )
            )
            parts.append(_box([w / n - 0.04, 0.03, (h - plinth) * 0.85], [x, d / 2 + 0.015, plinth + (h - plinth) / 2]))
    return parts, dict(w=w, d=d, h=h, doors=doors)


def _bookshelf(rng):
    w = rng.uniform(0.6, 1.2)
    d = rng.uniform(0.25, 0.40)
    h = rng.uniform(0.9, 2.0)
    t = rng.uniform(0.02, 0.035)
    n = int(rng.integers(2, 6))
    parts = [
        _box([t, d, h], [-w / 2 + t / 2, 0, h / 2]),
        _box([t, d, h], [w / 2 - t / 2, 0, h / 2]),
        _box([w, d, t], [0, 0, h - t / 2]),
        _box([w, d, t], [0, 0, t / 2 + 0.05]),
        _box([w, t / 2, h], [0, -d / 2 + t / 4, h / 2]),  # back panel makes it non-symmetric
        _box([w - 2 * t, 0.02, 0.05], [0, d / 2 - 0.01, 0.025]),  # kick plate
    ]
    for i in range(1, n + 1):
        z = 0.05 + (h - 0.05) * i / (n + 1)
        parts.append(_box([w - 2 * t, d - t / 2, t], [0, t / 4, z]))
    return parts, dict(w=w, d=d, h=h, shelves=n)


def _lamp(rng):
    floor = bool(rng.random() < 0.6)
    h = rng.uniform(1.2, 1.7) if floor else rng.uniform(0.4, 0.7)
    br = rng.uniform(0.12, 0.2) if floor else rng.uniform(0.07, 0.12)
    sr = rng.uniform(0.15, 0.25) if floor else rng.uniform(0.12, 0.2)
    sh = rng.uniform(0.2, 0.35) if floor else rng.uniform(0.15, 0.25)
    arc = bool(rng.random() < 0.25)
    parts = [_cyl(br, 0.03, [0, 0, 0.015], 32)]
    if arc:
        off = rng.uniform(0.3, 0.5)
        parts.append(_cyl(0.015, h, [0, 0, h / 2], 12))
        parts.append(_box([off, 0.03, 0.03], [off / 2, 0, h]))
        parts.append(_cone(sr * 0.8, sh, h - sh, (off, 0.0)))
    else:
        parts.append(_cyl(0.015 if floor else 0.03, h - sh * 0.5, [0, 0, (h - sh * 0.5) / 2], 12))
        if rng.random() < 0.5:
            parts.append(_cyl(sr, sh, [0, 0, h - sh / 2 + sh * 0.3], 32))
        else:
            parts.append(_cone(sr, sh, h - sh * 0.4))
    return parts, dict(h=h, floor=floor, arc=arc)


def _bathtub(rng):
    l = rng.uniform(1.5, 1.8)
    w = rng.uniform(0.7, 0.85)
    h = rng.uniform(0.5, 0.6)
    t = 0.06
    parts = [
        _box([l, w, t], [0, 0, t / 2]),
        _box([l, t, h], [0, -w / 2 + t / 2, h / 2]),
        _box([l, t, h], [0, w / 2 - t / 2, h / 2]),
        _box([t, w, h], [-l / 2 + t / 2, 0, h / 2]),
        _box([t, w, h], [l / 2 - t / 2, 0, h / 2]),
    ]
    faucet = bool(rng.random() < 0.5)
    if faucet:
        parts.append(_cyl(0.02, 0.2, [-l / 2 + 0.03, 0, h + 0.1], 12))
        parts.append(_box([0.15, 0.04, 0.04], [-l / 2 + 0.09, 0, h + 0.2]))
    return parts, dict(l=l, w=w, h=h, faucet=faucet)


BUILDERS = {
    "chair": _chair,
    "table": _table,
    "sofa": _sofa,
    "bed": _bed,
    "cabinet": _cabinet,
    "bookshelf": _bookshelf,
    "lamp": _lamp,
    "bathtub": _bathtub,
}


def canonicalize(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Translate so the axis-aligned bounding box is centred at the origin."""
    mesh = mesh.copy()
    mesh.apply_translation(-mesh.bounds.mean(axis=0))
    return mesh


def make_shape(cls: str, variant: int, seed: int = 0) -> tuple[trimesh.Trimesh, dict]:
    """Deterministic shape for ``(cls, variant, seed)``. Returned mesh rests on z=0 (not canonical)."""
    if cls not in BUILDERS:
        raise KeyError(f"unknown class {cls!r}; choose from {sorted(BUILDERS)}")
    rng = np.random.default_rng([seed, CLASSES.index(cls), variant])
    parts, params = BUILDERS[cls](rng)
    mesh = trimesh.util.concatenate(parts)
    mesh.apply_translation([0, 0, -mesh.bounds[0, 2]])
    params = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in params.items()}
    return mesh, params


def build_library(classes: list[str], n_per_class: int, seed: int = 0, train_frac: float = 0.75) -> list[CadShape]:
    """All procedural shapes, canonicalised, with a per-class train/test shape split.

    Symmetry labels are filled in by :func:`caoa_lite.data.symmetry.label_library`.
    """
    lib: list[CadShape] = []
    for cls in classes:
        n_train = int(round(n_per_class * train_frac))
        for v in range(n_per_class):
            mesh, params = make_shape(cls, v, seed)
            lib.append(
                CadShape(
                    id=len(lib),
                    cls=cls,
                    variant=v,
                    mesh=canonicalize(mesh),
                    params=params,
                    split="train" if v < n_train else "test",
                )
            )
    return lib
