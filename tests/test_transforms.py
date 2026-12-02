import numpy as np
import pytest
import torch

from caoa_lite.geometry.transforms import (
    apply_pose,
    apply_pose_torch,
    compose,
    decompose,
    geodesic_deg,
    invert_pose,
    kabsch,
    matrix_to_rot6d,
    random_rotation,
    rot6d_to_matrix,
    rot_z,
)


def test_compose_then_decompose_is_identity(rng):
    for _ in range(20):
        R = random_rotation(rng)
        s = rng.uniform(0.5, 2.0, 3)
        t = rng.normal(size=3)
        R2, s2, t2 = decompose(compose(R, s, t))
        np.testing.assert_allclose(R2, R, atol=1e-9)
        np.testing.assert_allclose(s2, s, atol=1e-9)
        np.testing.assert_allclose(t2, t, atol=1e-12)


def test_random_rotation_is_proper(rng):
    R = random_rotation(rng)
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(R) == pytest.approx(1.0)


def test_apply_then_invert_pose(rng):
    pts = rng.normal(size=(100, 3))
    R, s, t = random_rotation(rng), rng.uniform(0.8, 1.25, 3), rng.normal(size=3)
    np.testing.assert_allclose(invert_pose(apply_pose(pts, R, s, t), R, s, t), pts, atol=1e-10)


def test_rot6d_gram_schmidt_gives_rotation():
    x = torch.randn(64, 6)
    R = rot6d_to_matrix(x)
    eye = torch.eye(3).expand(64, 3, 3)
    torch.testing.assert_close(R @ R.transpose(1, 2), eye, atol=1e-5, rtol=0)
    torch.testing.assert_close(torch.linalg.det(R), torch.ones(64), atol=1e-5, rtol=0)


def test_rot6d_roundtrip(rng):
    R = torch.tensor(np.stack([random_rotation(rng) for _ in range(8)]), dtype=torch.float64)
    torch.testing.assert_close(rot6d_to_matrix(matrix_to_rot6d(R)), R)


def test_kabsch_recovers_similarity(rng):
    A = rng.normal(size=(200, 3))
    R, c, t = random_rotation(rng), 1.7, rng.normal(size=3)
    B = c * A @ R.T + t
    R2, c2, t2 = kabsch(A, B, with_scale=True)
    np.testing.assert_allclose(R2, R, atol=1e-8)
    assert c2 == pytest.approx(c)
    np.testing.assert_allclose(t2, t, atol=1e-8)


def test_geodesic_of_yaw():
    assert geodesic_deg(np.eye(3), rot_z(np.radians(30))) == pytest.approx(30.0)
    assert geodesic_deg(np.eye(3), rot_z(np.pi)) == pytest.approx(180.0)


def test_apply_pose_torch_matches_numpy(rng):
    pts = rng.normal(size=(2, 50, 3))
    R = np.stack([random_rotation(rng) for _ in range(2)])
    s, t = rng.uniform(0.8, 1.2, (2, 3)), rng.normal(size=(2, 3))
    out = apply_pose_torch(torch.tensor(pts), torch.tensor(R), torch.tensor(s), torch.tensor(t)).numpy()
    for b in range(2):
        np.testing.assert_allclose(out[b], apply_pose(pts[b], R[b], s[b], t[b]), atol=1e-10)
