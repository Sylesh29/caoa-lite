import numpy as np
import pytest

from caoa_lite.config import load_config, parse_overrides
from caoa_lite.data.dataset import ArrayDataset, completion_inputs, normalize


def test_parse_overrides():
    name, d = parse_overrides(["config=tiny", "ocam.epochs=3", "data.classes=[chair, lamp]", "eval.seg_mode=gt"])
    assert name == "tiny"
    assert d == {"ocam": {"epochs": 3}, "data": {"classes": ["chair", "lamp"]}, "eval": {"seg_mode": "gt"}}


def test_load_config_overrides_and_validation():
    cfg = load_config("tiny", ["ocam.epochs=7"])
    assert cfg.ocam.epochs == 7 and cfg.name == "tiny"
    with pytest.raises(ValueError):
        load_config("tiny", ["ocam.nonexistent=1"])
    with pytest.raises(ValueError):
        parse_overrides(["no_equals_sign"])


def test_data_hash_tracks_data_config_only():
    a = load_config("tiny")
    assert a.data_hash() == load_config("tiny", ["ocam.epochs=9"]).data_hash()
    assert a.data_hash() != load_config("tiny", ["data.n_train=10"]).data_hash()


def test_completion_inputs_normalisation_and_flags(rng):
    partial = rng.normal(size=(3, 100, 3)).astype(np.float32) * 2 + 5
    ctx = rng.normal(size=(3, 100, 3)).astype(np.float32)
    x, c, r = completion_inputs(partial, None)
    np.testing.assert_allclose(x.mean(1), 0, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(x, axis=2).max(1), 1, atol=1e-4)
    xc, _, _ = completion_inputs(partial, ctx)
    assert xc.shape == (3, 200, 4)
    assert np.all(xc[:, :100, 3] == 1) and np.all(xc[:, 100:, 3] == -1)
    c2, r2 = normalize(partial)
    np.testing.assert_allclose(c, c2)


def test_array_dataset_length_check():
    ds = ArrayDataset(a=np.zeros((4, 2)), b=np.ones(4))
    assert len(ds) == 4 and set(ds[1]) == {"a", "b"}
    with pytest.raises(ValueError):
        ArrayDataset(a=np.zeros(3), b=np.zeros(4))
