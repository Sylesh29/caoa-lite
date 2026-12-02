import numpy as np
import pytest

from caoa_lite.data.procedural import build_library
from caoa_lite.data.scene import (
    SceneSpec,
    apply_seg_noise,
    build_scene,
    context_crop,
    posed_mesh,
    rotation_tilt_deg,
)


@pytest.fixture(scope="module")
def lib():
    return build_library(["chair", "table", "sofa", "lamp"], 6, seed=0)


def test_scene_objects_do_not_overlap_and_rest_on_floor(lib, rng):
    for k in range(5):
        spec = build_scene(k, lib, rng, 6.0, 3, 8)
        assert 1 <= len(spec.objects) <= 8
        meshes = [posed_mesh(lib[o.shape_id], o) for o in spec.objects]
        for m in meshes:
            assert m.bounds[0, 2] == pytest.approx(0.0, abs=1e-6)
            assert np.all(m.bounds[0, :2] > 0) and np.all(m.bounds[1, :2] < 6.0)
        xy = [m.bounds[:, :2].mean(0) for m in meshes]
        for i in range(len(xy)):
            for j in range(i + 1, len(xy)):
                assert np.linalg.norm(xy[i] - xy[j]) > 0.3


def test_pose_ranges(lib, rng):
    spec = build_scene(0, lib, rng, 6.0, 8, 8)
    for o in spec.objects:
        assert np.all((o.s >= 0.8) & (o.s <= 1.25))
        assert rotation_tilt_deg(o.R) <= 5.0 + 1e-6


def test_scene_spec_roundtrip(lib, rng):
    spec = build_scene(3, lib, rng)
    back = SceneSpec.from_dict(spec.to_dict())
    assert back.id == 3 and len(back.objects) == len(spec.objects)
    np.testing.assert_allclose(back.objects[0].R, spec.objects[0].R)


def test_seg_noise_counts(rng):
    obj = rng.normal(size=(1000, 3)).astype(np.float32)
    ctx = rng.normal(size=(500, 3)).astype(np.float32) + 3
    assert len(apply_seg_noise(obj, ctx, "gt", rng)) == 1000
    assert len(apply_seg_noise(obj, ctx, "mild", rng)) == 1000 - 50 + 50
    assert len(apply_seg_noise(obj, ctx, "predicted", rng)) == 1000 - 200 + 150
    with pytest.raises(ValueError):
        apply_seg_noise(obj, ctx, "perfect", rng)


def test_predicted_drop_is_contiguous(rng):
    obj = rng.uniform(-1, 1, size=(2000, 3)).astype(np.float32)
    out = apply_seg_noise(obj, np.zeros((0, 3), np.float32), "predicted", rng)
    kept = {tuple(p) for p in out}
    dropped = np.array([p for p in obj if tuple(p) not in kept])
    assert len(dropped) == 400
    # a contiguous chunk is far more compact than a random 20 % subset
    assert dropped.std(0).mean() < 0.8 * obj.std(0).mean()


def test_context_crop_respects_box(lib):
    from caoa_lite.data.scene import ObjectPose

    m = posed_mesh(lib[0], ObjectPose(0, np.eye(3), np.ones(3), np.array([2.0, 2.0, 0.5])))
    pts = np.random.default_rng(1).uniform(-1, 6, size=(5000, 3))
    c = context_crop(pts, m, 1.0)
    assert len(c) > 0
    assert np.all(c >= m.bounds[0] - 0.5 - 1e-9) and np.all(c <= m.bounds[1] + 0.5 + 1e-9)
