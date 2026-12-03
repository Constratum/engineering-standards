"""Full rectangular punching perimeter, as the V2 slab sheet uses it.

The sheet's perimeter is 2(L + d) + 2(B + d) at every position. The position
only changes alpha_s. The printed interior example is a 2700 mm by 900 mm
loaded area, d = 125 mm and f'c = 25 MPa: bo = 7700 mm and Vc = 1062.5 kN.
"""

import pytest

from nz_standards.NZS_3101_1_22006 import SlabPunchingShearCapacity_12_7


def _sheet(**overrides):
    values = dict(
        thickness_slab=125,
        concrete_strength=25,
        length_base_plate=2700,
        width_base_plate=900,
        position_load_area="interior",
        critical_section_shape="rectangular_full",
    )
    values.update(overrides)
    return SlabPunchingShearCapacity_12_7(**values)


def test_v2_interior_example_is_7700_mm_and_1062_5_kN():
    section = _sheet().punching_section(39_000)

    assert section["perimeter_mm"] == pytest.approx(7700)
    assert section["vc_b_MPa"] == pytest.approx(85 / 77)
    assert section["Vc_kN"] == pytest.approx(1062.5)
    assert section["force_ratio"] == pytest.approx(52 / 1062.5)


def test_full_perimeter_stays_the_same_at_an_edge_and_a_corner():
    for position, alpha_term in (("edge", 15), ("corner", 10)):
        calculator = _sheet(position_load_area=position)
        section = calculator.punching_section(39_000)
        vc_b = (1 / 6) * ((alpha_term * 125 / 7700) + 1) * 5

        assert section["perimeter_mm"] == pytest.approx(7700)
        assert section["vc_b_MPa"] == pytest.approx(vc_b)
        assert section["Vc_kN"] == pytest.approx(vc_b * 7700 * 125 / 1000)


def test_full_perimeter_does_not_need_the_free_edge_direction():
    section = _sheet(position_load_area="edge").punching_section(0)

    assert section["perimeter_mm"] == pytest.approx(7700)
    assert section["force_ratio"] == 0.0


def test_unknown_shape_is_rejected():
    with pytest.raises(ValueError, match="rectangular_full"):
        SlabPunchingShearCapacity_12_7(
            125, 25, 110, 110, "interior", critical_section_shape="square"
        )
