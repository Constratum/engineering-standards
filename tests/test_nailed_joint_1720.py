"""NZS AS 1720.1 Clause 4.2 nailed joints, Table 4.1 and Equation 4.2(2)."""

import pytest

from as_standards.AS_NZS_1720_1_2022 import NailedJoint as AuNailedJoint
from nz_standards.NZS_AS_1720_1_2022 import NailedJoint as NzNailedJoint


def _nz_end_grain(diameter_mm, joint_group, t1_mm=45, tp_mm=55):
    return NzNailedJoint().design_capacity_type1_joint_4_2_3_2(
        1,
        diameter_mm,
        joint_group,
        True,
        True,
        t1_mm,
        tp_mm,
        1.14,
        1.0,
        1.0,
        1.0,
        diameter_mm,
    )


def test_jd4_3_75_end_grain_design_capacity():
    # 0.8 * 1.14 * 0.6 * 1110 N
    assert _nz_end_grain(3.75, "JD4") == pytest.approx(607.392)


def test_jd4_3_15_end_grain_design_capacity():
    # 0.8 * 1.14 * 0.6 * 810 N
    assert _nz_end_grain(3.15, "JD4") == pytest.approx(443.232)


def test_untabulated_diameter_raises():
    with pytest.raises(ValueError, match="Table 4.1"):
        NzNailedJoint().get_characteristic_capacity_lateral(4.0, "JD4", True)


def test_penetration_reduces_in_proportion_to_the_governing_thickness():
    # D = 3.75 mm, 10D = 37.5 mm, t1 = 20 mm, tp above 10D.
    factor = NzNailedJoint().penetration_factor(3.75, 20, 55)
    assert factor == pytest.approx(20 / 37.5)
    reduced = _nz_end_grain(3.75, "JD4", t1_mm=20, tp_mm=55)
    assert reduced == pytest.approx(607.392 * 20 / 37.5)


def test_penetration_below_5d_is_non_loadbearing():
    with pytest.raises(ValueError, match="5D"):
        NzNailedJoint().penetration_factor(4.0, 19, 55)


def test_seasoned_joint_group_is_not_converted():
    with pytest.raises(ValueError, match="JD1 to JD6"):
        NzNailedJoint().get_characteristic_capacity_lateral(3.75, "J4", True)


def test_au_category_1_phi_is_table_2_2():
    # 0.85 * 1.14 * 0.6 * 1110 N
    capacity = AuNailedJoint().design_capacity_type1_joint_4_2_3_2(
        1,
        3.75,
        "JD4",
        True,
        True,
        45,
        55,
        1.14,
        1.0,
        1.0,
        1.0,
        3.75,
        1,
    )
    assert capacity == pytest.approx(0.85 * 1.14 * 0.6 * 1110)


def test_au_member_category_is_required():
    with pytest.raises(ValueError, match="member_category"):
        AuNailedJoint().design_capacity_type1_joint_4_2_3_2(
            1,
            3.75,
            "JD4",
            True,
            True,
            45,
            55,
            1.14,
            1.0,
            1.0,
            1.0,
            3.75,
            None,
        )
