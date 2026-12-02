import numpy as np

from caoa_lite.baselines.icp import icp_align
from caoa_lite.data.procedural import canonicalize, make_shape
from caoa_lite.eval.metrics import alignment_errors
from caoa_lite.geometry.transforms import apply_pose, rot_z


def test_icp_recovers_pose_of_clean_full_cloud():
    m = canonicalize(make_shape("sofa", 1)[0])
    cad = np.asarray(m.sample(1500, seed=0) if "seed" in m.sample.__code__.co_varnames else m.sample(1500))
    gt = {"R": rot_z(0.7), "s": np.ones(3), "t": np.array([2.0, 3.0, 0.4])}
    scan = apply_pose(cad[:1000], gt["R"], gt["s"], gt["t"])
    pred = icp_align(scan, cad)
    assert alignment_errors(pred, gt, "none")["correct"]
