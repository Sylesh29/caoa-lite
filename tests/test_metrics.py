import numpy as np
import pytest

from caoa_lite.eval.metrics import (
    alignment_errors,
    bootstrap_ci,
    class_average,
    overall_average,
    rotation_error,
    scale_error,
    summarize,
)
from caoa_lite.geometry.transforms import rot_x, rot_z


def _gt():
    return {"R": rot_z(0.3), "s": np.array([1.0, 1.1, 0.9]), "t": np.array([1.0, 2.0, 0.4])}


def test_identity_pose_is_correct():
    g = _gt()
    for sym in ("none", "2fold", "4fold", "inf"):
        e = alignment_errors(g, g, sym)
        assert e["correct"] and e["t_err"] == 0 and e["r_err"] == pytest.approx(0, abs=1e-5)


def test_180_yaw_is_correct_for_2fold_only():
    g = _gt()
    p = {**g, "R": g["R"] @ rot_z(np.pi)}
    assert alignment_errors(p, g, "2fold")["correct"]
    assert not alignment_errors(p, g, "none")["correct"]
    assert alignment_errors(p, g, "none")["r_err"] == pytest.approx(180, abs=1e-4)


def test_90_yaw_on_4fold_swaps_scale_axes():
    g = {"R": np.eye(3), "s": np.array([1.2, 0.9, 1.0]), "t": np.zeros(3)}
    p = {"R": rot_z(np.pi / 2), "s": np.array([0.9, 1.2, 1.0]), "t": np.zeros(3)}
    r_err, k = rotation_error(p["R"], g["R"], "4fold")
    assert r_err == pytest.approx(0, abs=1e-5) and k % 2 == 1
    assert scale_error(p["s"], g["s"], "4fold", k) == pytest.approx(0)
    assert alignment_errors(p, g, "4fold")["correct"]


def test_inf_ignores_yaw_but_not_tilt():
    g = _gt()
    assert rotation_error(g["R"] @ rot_z(1.234), g["R"], "inf")[0] == pytest.approx(0, abs=1e-5)
    assert rotation_error(rot_x(np.radians(30)) @ g["R"], g["R"], "inf")[0] == pytest.approx(30, abs=1e-4)


def test_scale_125_fails():
    g = _gt()
    p = {**g, "s": g["s"] * 1.25}
    e = alignment_errors(p, g, "none")
    assert e["s_err"] == pytest.approx(0.25) and not e["correct"]


def test_translation_threshold():
    g = _gt()
    assert alignment_errors({**g, "t": g["t"] + [0.19, 0, 0]}, g, "none")["correct"]
    assert not alignment_errors({**g, "t": g["t"] + [0.21, 0, 0]}, g, "none")["correct"]


def test_class_average_vs_overall():
    correct = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    classes = np.array(["a", "a", "a", "a", "b", "b", "b", "b"])
    assert overall_average(correct) == pytest.approx(37.5)
    assert class_average(correct, classes) == pytest.approx((75 + 0) / 2)


def test_summarize_groups_and_bootstrap():
    rng = np.random.default_rng(0)
    recs = [
        {"correct": bool(rng.random() < 0.6), "cls": c, "difficulty": d}
        for c in "abc"
        for d in ("easy", "hard")
        for _ in range(30)
    ]
    s = summarize(recs, by="difficulty")
    assert set(s["groups"]) == {"easy", "hard"} and s["n"] == 180
    ci = bootstrap_ci(recs, 300)
    assert ci["overall"][0] <= s["overall"] <= ci["overall"][1]
    assert ci["class_avg"][0] <= s["class_avg"] <= ci["class_avg"][1]
