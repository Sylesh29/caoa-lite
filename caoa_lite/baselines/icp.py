"""Classical, learning-free baseline: PCA yaw initialisation + multi-start ICP with scale.

The scan is registered *onto* the canonical CAD cloud (partial -> complete is the direction
in which every source point has a true correspondence), then the similarity transform is
inverted to give the CAD -> world 9 DoF pose. ICP only estimates a uniform scale, so the
per-axis scale output is that uniform value on every axis.
"""

from __future__ import annotations

import numpy as np
import open3d as o3d

from caoa_lite.geometry.transforms import decompose, rot_z


def _pcd(pts: np.ndarray) -> o3d.geometry.PointCloud:
    p = o3d.geometry.PointCloud()
    p.points = o3d.utility.Vector3dVector(np.asarray(pts, dtype=np.float64))
    return p


def _xy_principal_angle(pts: np.ndarray) -> float:
    xy = pts[:, :2] - pts[:, :2].mean(0)
    w, v = np.linalg.eigh(xy.T @ xy)
    major = v[:, np.argmax(w)]
    return float(np.arctan2(major[1], major[0]))


def icp_align(
    scan: np.ndarray,
    cad: np.ndarray,
    n_yaw: int = 0,
    coarse: float = 0.25,
    fine: float = 0.06,
    max_iter: int = 40,
    scale_range=(0.7, 1.4),
) -> dict:
    """Estimate ``R, s, t`` such that ``scan ~= R diag(s) cad + t``.

    Starts: the scan's principal xy direction aligned to the CAD's (4 sign/axis flips), plus
    ``n_yaw`` uniform yaw starts. Each start runs rigid ICP then ICP with uniform scaling;
    the start with the best fitness-weighted residual wins.
    """
    scan = np.asarray(scan, np.float64)
    cad = np.asarray(cad, np.float64)
    src = _pcd(scan)
    tgt = _pcd(cad)
    c_scan = scan.mean(0)
    phi_scan = _xy_principal_angle(scan)
    phi_cad = _xy_principal_angle(cad)
    starts = [phi_cad - phi_scan + k * np.pi / 2 for k in range(4)]
    starts += [2 * np.pi * k / n_yaw for k in range(n_yaw)]
    rigid = o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=False)
    scaled = o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=True)
    crit = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=max_iter)
    best, best_score = None, np.inf
    for a in starts:
        T0 = np.eye(4)
        T0[:3, :3] = rot_z(a)
        T0[:3, 3] = -rot_z(a) @ c_scan  # scan centroid -> CAD origin (box centre)
        r1 = o3d.pipelines.registration.registration_icp(src, tgt, coarse, T0, rigid, crit)
        r2 = o3d.pipelines.registration.registration_icp(src, tgt, fine, r1.transformation, scaled, crit)
        T = np.asarray(r2.transformation)
        sc = np.cbrt(np.linalg.det(T[:3, :3]))
        if not (scale_range[0] <= 1 / max(sc, 1e-6) <= scale_range[1]):
            T, sc = np.asarray(r1.transformation), 1.0
            fit, rmse = r1.fitness, r1.inlier_rmse
        else:
            fit, rmse = r2.fitness, r2.inlier_rmse
        score = (rmse + 1e-4) / max(fit, 1e-3)
        if score < best_score:
            best, best_score = T, score
    # invert scan->cad similarity to get cad->world
    Ti = np.linalg.inv(best)
    R, s, t = decompose(Ti)
    s = np.full(3, float(np.mean(s)))
    return {"R": R, "s": s, "t": t, "score": float(best_score)}
