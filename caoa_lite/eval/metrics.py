"""Scan2CAD alignment accuracy.

An alignment is correct when translation error <= 20 cm, rotation error <= 20 deg and
scale error <= 20 %. Rotation error is symmetry aware: it is the minimum over the CAD
model's rotational symmetry group about the up axis, and for ``inf`` symmetry yaw is
ignored (only the up-axis tilt is compared).

When a 4-fold symmetry element of 90 or 270 deg is the best match, x and y scales swap
(``G^T diag(s) G`` permutes them), so the scale error is measured against the swapped
ground truth. For ``inf`` the x/y order is ambiguous and the better order is used. This
detail is our choice; Scan2CAD's evaluation script compares scales directly.
"""

from __future__ import annotations

import numpy as np

from caoa_lite.data.symmetry import SYM_ORDER
from caoa_lite.geometry.transforms import geodesic_deg, rot_z

T_THRESH = 0.20
R_THRESH = 20.0
S_THRESH = 0.20


def translation_error(t_pred, t_gt) -> float:
    return float(np.linalg.norm(np.asarray(t_pred) - np.asarray(t_gt)))


def rotation_error(R_pred, R_gt, sym: str = "none") -> tuple[float, int]:
    """Symmetry-aware geodesic error in degrees and the index k of the best group element."""
    R_pred, R_gt = np.asarray(R_pred, float), np.asarray(R_gt, float)
    if sym == "inf":
        up_p, up_g = R_pred[:, 2], R_gt[:, 2]
        cos = np.clip(up_p @ up_g / (np.linalg.norm(up_p) * np.linalg.norm(up_g)), -1, 1)
        return float(np.degrees(np.arccos(cos))), 0
    order = SYM_ORDER[sym]
    errs = [geodesic_deg(R_pred, R_gt @ rot_z(2 * np.pi * k / order)) for k in range(order)]
    k = int(np.argmin(errs))
    return float(errs[k]), k


def scale_error(s_pred, s_gt, sym: str = "none", k: int = 0) -> float:
    s_pred, s_gt = np.asarray(s_pred, float), np.asarray(s_gt, float)
    swapped = s_gt[[1, 0, 2]]
    if sym == "4fold" and k % 2 == 1:
        return float(np.mean(np.abs(s_pred / swapped - 1)))
    direct = float(np.mean(np.abs(s_pred / s_gt - 1)))
    if sym == "inf":
        return min(direct, float(np.mean(np.abs(s_pred / swapped - 1))))
    return direct


def alignment_errors(pred: dict, gt: dict, sym: str) -> dict:
    """``pred``/``gt`` hold R (3x3), s (3,), t (3,). Returns errors and pass flags."""
    t_err = translation_error(pred["t"], gt["t"])
    r_err, k = rotation_error(pred["R"], gt["R"], sym)
    s_err = scale_error(pred["s"], gt["s"], sym, k)
    t_ok, r_ok, s_ok = t_err <= T_THRESH, r_err <= R_THRESH, s_err <= S_THRESH
    return {
        "t_err": t_err,
        "r_err": r_err,
        "s_err": s_err,
        "t_ok": bool(t_ok),
        "r_ok": bool(r_ok),
        "s_ok": bool(s_ok),
        "correct": bool(t_ok and r_ok and s_ok),
    }


def class_average(correct: np.ndarray, classes: np.ndarray) -> float:
    """Mean over classes of per-class accuracy (Scan2CAD 'class avg')."""
    correct = np.asarray(correct, float)
    classes = np.asarray(classes)
    accs = [correct[classes == c].mean() for c in np.unique(classes)]
    return float(np.mean(accs) * 100) if accs else float("nan")


def overall_average(correct: np.ndarray) -> float:
    """Instance-level accuracy (Scan2CAD 'avg')."""
    correct = np.asarray(correct, float)
    return float(correct.mean() * 100) if len(correct) else float("nan")


def summarize(records: list[dict], by: str | None = None) -> dict:
    """Class average and overall accuracy, optionally grouped by a record key."""
    if not records:
        return {}
    correct = np.array([r["correct"] for r in records])
    classes = np.array([r["cls"] for r in records])
    out = {
        "class_avg": class_average(correct, classes),
        "overall": overall_average(correct),
        "n": len(records),
    }
    if by:
        keys = np.array([r[by] for r in records])
        out["groups"] = {
            str(g): {
                "class_avg": class_average(correct[keys == g], classes[keys == g]),
                "overall": overall_average(correct[keys == g]),
                "n": int((keys == g).sum()),
            }
            for g in sorted(set(keys.tolist()))
        }
    return out


def bootstrap_ci(records: list[dict], n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Percentile bootstrap CI over instances for class avg and overall accuracy."""
    correct = np.array([r["correct"] for r in records], float)
    classes = np.array([r["cls"] for r in records])
    uniq = np.unique(classes)
    cls_idx = np.searchsorted(uniq, classes)
    rng = np.random.default_rng(seed)
    n = len(correct)
    idx = rng.integers(0, n, size=(n_boot, n))
    c = correct[idx]
    overall = c.mean(1) * 100
    k = idx.shape[0]
    sums = np.zeros((k, len(uniq)))
    cnts = np.zeros((k, len(uniq)))
    ci = cls_idx[idx]
    for j in range(len(uniq)):
        m = ci == j
        sums[:, j] = (c * m).sum(1)
        cnts[:, j] = m.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        per = sums / cnts
    cls_avg = np.nanmean(per, axis=1) * 100
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {
        "class_avg": [float(np.percentile(cls_avg, lo)), float(np.percentile(cls_avg, hi))],
        "overall": [float(np.percentile(overall, lo)), float(np.percentile(overall, hi))],
    }
