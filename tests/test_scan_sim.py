import numpy as np
import pytest
import trimesh

from caoa_lite.data.scan_sim import RayScene, add_noise, multi_view_scan, nonlinear_crop, resample, sample_camera


@pytest.mark.parametrize("frac", [0.25, 0.50, 0.75])
def test_crop_fraction_within_5_percent(rng, frac):
    for _ in range(5):
        pts = rng.normal(size=(int(rng.integers(500, 4000)), 3))
        keep = nonlinear_crop(pts, frac, rng)
        removed = 1 - keep.mean()
        assert abs(removed - frac) <= 0.05


def test_crop_zero_fraction_keeps_everything(rng):
    assert nonlinear_crop(rng.normal(size=(100, 3)), 0.0, rng).all()


def test_resample_exact_count(rng):
    assert resample(rng.normal(size=(5000, 3)), 2048, rng).shape == (2048, 3)
    assert resample(rng.normal(size=(100, 3)), 2048, rng).shape == (2048, 3)
    assert resample(np.zeros((0, 3)), 16, rng).shape == (16, 3)


def test_noise_sigma(rng):
    pts = np.zeros((20000, 3))
    assert np.std(add_noise(pts, 0.005, rng)) == pytest.approx(0.005, rel=0.05)


def test_raycast_hits_only_target_ids(rng):
    a = trimesh.creation.box([1, 1, 1])
    b = trimesh.creation.box([1, 1, 1])
    b.apply_translation([3, 0, 0])
    rs = RayScene([a, b])
    obj, other, ids, _ = multi_view_scan(rs, 0, np.zeros(3), 0.9, rng, deg_per_px=0.5, n_cams=2)
    assert len(obj) > 100
    assert np.all(np.abs(obj) <= 0.5 + 1e-4)
    assert set(np.unique(ids)).issubset({1})


def test_density_falls_with_distance(rng):
    box = trimesh.creation.box([1, 1, 1])
    rs = RayScene([box])
    near, _ = rs.cast([2.0, 0, 0], [0, 0, 0], 0.3, 40)
    far, _ = rs.cast([4.0, 0, 0], [0, 0, 0], 0.3, 40)
    assert len(near) > 2 * len(far)


def test_camera_inside_room(rng):
    for _ in range(50):
        eye = sample_camera(rng, np.array([0.5, 0.5, 0.4]), room_size=6.0)
        assert 0 < eye[0] < 6 and 0 < eye[1] < 6 and 1.2 <= eye[2] <= 1.8
