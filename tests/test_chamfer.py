import numpy as np
import pytest
import torch

from caoa_lite.geometry.chamfer import chamfer_l1, chamfer_l2, nn_sq_dists


def _ref(a, b):
    d = ((a[:, None] - b[None]) ** 2).sum(-1)
    dab, dba = d.min(1), d.min(0)
    return 0.5 * (np.sqrt(dab).mean() + np.sqrt(dba).mean()), dab.mean() + dba.mean()


def test_zero_on_identical():
    a = torch.rand(2, 100, 3, dtype=torch.float64)
    assert chamfer_l1(a, a).item() == pytest.approx(0.0, abs=1e-5)
    assert chamfer_l2(a, a).item() == pytest.approx(0.0, abs=1e-12)


def test_symmetric():
    a, b = torch.rand(3, 80, 3), torch.rand(3, 120, 3)
    assert chamfer_l1(a, b).item() == pytest.approx(chamfer_l1(b, a).item(), rel=1e-5)
    assert chamfer_l2(a, b).item() == pytest.approx(chamfer_l2(b, a).item(), rel=1e-5)


def test_matches_bruteforce_numpy(rng):
    a, b = rng.random((90, 3)), rng.random((70, 3))
    l1, l2 = _ref(a, b)
    ta, tb = torch.tensor(a), torch.tensor(b)
    assert chamfer_l1(ta, tb).item() == pytest.approx(l1, rel=1e-6)
    assert chamfer_l2(ta, tb).item() == pytest.approx(l2, rel=1e-6)


def test_chunking_does_not_change_result():
    a, b = torch.rand(2, 333, 3, dtype=torch.float64), torch.rand(2, 211, 3, dtype=torch.float64)
    assert chamfer_l1(a, b, chunk=17).item() == pytest.approx(chamfer_l1(a, b, chunk=4096).item(), rel=1e-10)


def test_per_sample_reduction_matches_batch():
    a, b = torch.rand(4, 50, 3), torch.rand(4, 60, 3)
    per = chamfer_l1(a, b, reduce=False)
    assert per.shape == (4,)
    assert per.mean().item() == pytest.approx(chamfer_l1(a, b).item(), rel=1e-6)


def test_unbatched_input_and_gradients():
    a = torch.rand(40, 3, requires_grad=True)
    b = torch.rand(30, 3)
    d_ab, d_ba = nn_sq_dists(a, b)
    assert d_ab.shape == (40,) and d_ba.shape == (30,)
    chamfer_l1(a, b).backward()
    assert torch.isfinite(a.grad).all()
