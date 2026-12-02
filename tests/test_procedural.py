import numpy as np
import pytest

from caoa_lite.config import CLASSES
from caoa_lite.data.procedural import build_library, canonicalize, make_shape


@pytest.mark.parametrize("cls", CLASSES)
def test_every_class_is_watertight_and_on_floor(cls):
    for v in range(5):
        m, params = make_shape(cls, v, seed=0)
        assert m.is_watertight, f"{cls} variant {v} not watertight"
        assert m.bounds[0, 2] == pytest.approx(0.0, abs=1e-9)
        assert isinstance(params, dict)


def test_shapes_are_deterministic():
    a, _ = make_shape("sofa", 3, seed=1)
    b, _ = make_shape("sofa", 3, seed=1)
    c, _ = make_shape("sofa", 4, seed=1)
    np.testing.assert_array_equal(a.vertices, b.vertices)
    assert a.vertices.shape != c.vertices.shape or not np.allclose(a.vertices, c.vertices)


def test_chair_has_metric_size():
    ext = np.mean([make_shape("chair", v)[0].extents for v in range(20)], axis=0)
    assert 0.35 < ext[0] < 0.7 and 0.35 < ext[1] < 0.7 and 0.6 < ext[2] < 1.1


def test_canonical_bbox_is_centred():
    m = canonicalize(make_shape("bed", 0)[0])
    np.testing.assert_allclose(m.bounds.mean(0), 0, atol=1e-9)


def test_library_split_and_ids():
    lib = build_library(["chair", "lamp"], 8, seed=0, train_frac=0.75)
    assert [s.id for s in lib] == list(range(16))
    assert sum(s.split == "train" for s in lib) == 12
    assert {s.cls for s in lib} == {"chair", "lamp"}


def test_unknown_class_raises():
    with pytest.raises(KeyError):
        make_shape("piano", 0)
