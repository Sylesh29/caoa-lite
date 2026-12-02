import numpy as np
import trimesh

from caoa_lite.data.symmetry import SYM_CLASSES, symmetry_group, symmetry_label


def _table(w, d):
    parts = [trimesh.creation.box([w, d, 0.04])]
    parts[0].apply_translation([0, 0, 0.73])
    for sx in (-1, 1):
        for sy in (-1, 1):
            leg = trimesh.creation.box([0.05, 0.05, 0.71])
            leg.apply_translation([sx * (w / 2 - 0.05), sy * (d / 2 - 0.05), 0.355])
            parts.append(leg)
    m = trimesh.util.concatenate(parts)
    m.apply_translation(-m.bounds.mean(0))
    return m


def test_cylinder_is_inf():
    assert symmetry_label(trimesh.creation.cylinder(radius=0.3, height=0.8, sections=64)) == "inf"


def test_square_table_is_4fold():
    assert symmetry_label(_table(1.0, 1.0)) == "4fold"


def test_rectangular_table_is_2fold():
    assert symmetry_label(_table(1.6, 0.8)) == "2fold"


def test_l_shaped_sofa_is_none():
    a = trimesh.creation.box([2.0, 0.9, 0.45])
    b = trimesh.creation.box([0.9, 0.8, 0.45])
    b.apply_translation([-0.55, 0.85, 0])
    m = trimesh.util.concatenate([a, b])
    m.apply_translation(-m.bounds.mean(0))
    assert symmetry_label(m) == "none"


def test_symmetry_group_sizes():
    assert len(symmetry_group("none")) == 1
    assert len(symmetry_group("2fold")) == 2
    assert len(symmetry_group("4fold")) == 4
    assert len(symmetry_group("inf")) == 36
    assert SYM_CLASSES == ["none", "2fold", "4fold", "inf"]
    np.testing.assert_allclose(symmetry_group("2fold")[1] @ symmetry_group("2fold")[1], np.eye(3), atol=1e-12)
