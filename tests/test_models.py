import numpy as np
import torch

from caoa_lite.data.symmetry import SYM_CLASSES
from caoa_lite.geometry.transforms import apply_pose_torch, rot_z_torch
from caoa_lite.models.completion import CompletionNet, completion_loss
from caoa_lite.models.encoders import DGCNNEncoder, PointNetEncoder
from caoa_lite.models.ocam import OCAM, ocam_loss, yaw_augment
from caoa_lite.models.sem import SEMNet


def test_encoders_output_shape_and_permutation_invariance():
    x = torch.randn(2, 64, 3)
    perm = x[:, torch.randperm(64)]
    for enc in (PointNetEncoder(3, [16, 32], 24), DGCNNEncoder(3, [16, 32, 32], 24, k=8)):
        enc.eval()
        out = enc(x)
        assert out.shape == (2, 24)
        torch.testing.assert_close(out, enc(perm), atol=1e-5, rtol=1e-5)


def test_completion_shapes_with_and_without_context():
    for in_ch in (3, 4):
        net = CompletionNet(in_ch, [16, 32], gdim=32, n_coarse=16, grid=2, hidden=16)
        coarse, fine = net(torch.randn(3, 50, in_ch))
        assert coarse.shape == (3, 16, 3) and fine.shape == (3, 64, 3) and net.n_fine == 64


def test_completion_overfits_one_batch():
    torch.manual_seed(0)
    net = CompletionNet(3, [32, 64], gdim=64, n_coarse=32, grid=2, hidden=32)
    x, y = torch.randn(4, 64, 3), torch.randn(4, 128, 3) * 0.5
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    first = completion_loss(*net(x), y).item()
    for _ in range(60):
        loss = completion_loss(*net(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.7 * first


def test_sem_outputs():
    logit, emb = SEMNet([16, 32], emb_dim=8)(torch.randn(5, 40, 3))
    assert logit.shape == (5,) and emb.shape == (5, 8)


def test_ocam_outputs_valid_pose():
    net = OCAM("pointnet", [16, 32], feat_dim=16, sem_dim=8)
    p = net(torch.randn(3, 40, 3), torch.randn(3, 40, 3), torch.randn(3, 8))
    eye = torch.eye(3).expand(3, 3, 3)
    torch.testing.assert_close(p["R"] @ p["R"].transpose(1, 2), eye, atol=1e-5, rtol=0)
    assert (p["s"] > 0).all() and p["t"].shape == (3, 3)
    # identity initialisation of the rotation and scale heads
    assert torch.allclose(p["s"], torch.ones_like(p["s"]), atol=0.2)


def _batch(R, sym_name):
    B = R.shape[0]
    cad = torch.randn(B, 30, 3)
    s = torch.ones(B, 3)
    t = torch.zeros(B, 3)
    return cad, s, t, torch.full((B,), SYM_CLASSES.index(sym_name))


def test_symmetry_aware_loss_accepts_equivalent_rotation():
    R_gt = torch.eye(3).expand(2, 3, 3)
    R_pred = rot_z_torch(torch.full((2,), np.pi))
    cad, s, t, sym = _batch(R_gt, "2fold")
    pred = {"R": R_pred, "s": s, "t": t}
    loss_plain, parts_plain = ocam_loss(pred, t, R_gt, s, cad, cad, sym, sym_aware=False)
    loss_sym, parts_sym = ocam_loss(pred, t, R_gt, s, cad, cad, sym, sym_aware=True)
    assert parts_sym["r"] < 1e-6 < parts_plain["r"]


def test_chamfer_term_is_zero_at_gt_pose():
    R = torch.eye(3).expand(2, 3, 3)
    cad, s, t, sym = _batch(R, "none")
    gt_cad = apply_pose_torch(cad, R, s, t)
    _, parts = ocam_loss({"R": R, "s": s, "t": t}, t, R, s, cad, gt_cad, sym, use_chamfer=True)
    assert parts["cd"] < 1e-3


def test_yaw_augment_keeps_pose_consistent():
    torch.manual_seed(0)
    cad = torch.randn(4, 50, 3)
    R = rot_z_torch(torch.rand(4))
    s = torch.rand(4, 3) + 0.8
    t = torch.randn(4, 3) * 0.1
    gt_cad = apply_pose_torch(cad, R, s, t)
    obj = gt_cad[:, :20].clone()
    obj2, gt2, R2, t2 = yaw_augment(obj, gt_cad, R, t, torch.Generator().manual_seed(1))
    torch.testing.assert_close(apply_pose_torch(cad, R2, s, t2), gt2, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(obj2, gt2[:, :20], atol=1e-5, rtol=1e-5)


def test_principal_yaw_recovers_major_axis():
    from caoa_lite.models.ocam import principal_yaw

    g = torch.Generator().manual_seed(0)
    pts = torch.randn(1, 500, 3, generator=g) * torch.tensor([1.0, 0.2, 0.3])
    rot = rot_z_torch(torch.tensor([np.radians(30.0)], dtype=torch.float32))
    Rc = principal_yaw(torch.einsum("bij,bnj->bni", rot, pts))
    ang = torch.rad2deg(torch.atan2(Rc[0, 1, 0], Rc[0, 0, 0])).item()
    assert abs(ang - 30.0) < 3.0


def test_canonical_yaw_ocam_is_yaw_equivariant():
    torch.manual_seed(0)
    net = OCAM("pointnet", [16, 32], feat_dim=16, canonical_yaw=True).eval()
    obj = torch.randn(1, 200, 3) * torch.tensor([1.0, 0.3, 0.3])
    cad = torch.randn(1, 50, 3)
    rot = rot_z_torch(torch.tensor([0.4]))
    p1 = net(obj, cad)
    p2 = net(torch.einsum("bij,bnj->bni", rot, obj), cad)
    torch.testing.assert_close(p2["R"], rot @ p1["R"], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(p2["t"], torch.einsum("bij,bj->bi", rot, p1["t"]), atol=1e-4, rtol=1e-4)
