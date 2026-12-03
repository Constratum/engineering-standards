"""AS/NZS 4600:2018 effective-width clauses for a closed box.

The reference section is the 100 x 50 x 1.42 beam, fy = 300 MPa, used in the
Penrose beam calculation. Reported rounded values:

- flange fcr 688.3 MPa, lambda 0.660, fully effective
- web bending fcr 973.0 MPa, lambda 0.547, fully effective
- Ms 5.855 kN.m, phi_bs Ms 5.562 kN.m
- lu 8903 mm, Mo 53.63 kN.m, lambda_b 0.330, phi_bb Mb 5.270 kN.m
- shear 23.67 kN per web, 47.34 kN total, phi Vv 42.61 kN
- uniform compression Ae 516.66 mm^2, phi Ns 131.75 kN
"""

import pytest

from as_standards import AS_NZS_4600_2018 as au
from nz_standards import AS_NZS_4600_2018 as nz

D = 100.0
B = 50.0
T = 1.42
FY = 300.0
E = 210000.0
G = 80769.23
NU = 0.3
LB = 2700.0
CB = 1.0
A = 622.54
IY = 237327.15
J = 527746.73
ZX = 19516.96
BF = B - 2.0 * T
HW = D - 2.0 * T

CLAUSE_FUNCTIONS = (
    "plate_buckling_stress_2_2_1_2",
    "plate_slenderness_2_2_1_2",
    "effective_width_factor_2_2_1_2",
    "effective_width_2_2_1_2",
    "web_buckling_coefficient_2_2_3_2",
    "web_effective_widths_2_2_3_2",
    "section_moment_capacity_3_3_2_2",
    "closed_box_lateral_buckling_3_3_3_2_2",
    "critical_moment_3_3_3_2_1",
    "web_shear_capacity_3_3_4_1",
    "combined_bending_and_shear_3_3_5",
    "flexural_buckling_stress_3_4_2",
    "compression_member_capacity_3_4_1",
    "closed_box_uniform_compression_effective_area_2_2_1_2",
)


def test_nz_and_as_clause_functions_match():
    for name in CLAUSE_FUNCTIONS:
        assert getattr(nz, name).__code__.co_code == getattr(au, name).__code__.co_code


def test_reference_box_matches_the_reported_calculation():
    be_f, rho_f, lam_f, fcr_f = nz.effective_width_2_2_1_2(BF, T, FY, 4.0, E, NU)
    assert fcr_f == pytest.approx(688.3, abs=0.05)
    assert lam_f == pytest.approx(0.660, abs=0.001)
    assert rho_f == 1.0
    assert be_f == pytest.approx(BF)

    f1 = FY * (D / 2.0 - T) / (D / 2.0)
    web = nz.web_effective_widths_2_2_3_2(HW, T, f1, -f1, E, NU)
    assert web["k"] == pytest.approx(24.0)
    assert web["fcr"] == pytest.approx(973.0, abs=0.05)
    assert web["slenderness"] == pytest.approx(0.547, abs=0.001)
    assert web["ineffective_width"] == 0.0

    Ms = nz.section_moment_capacity_3_3_2_2(ZX, FY)
    assert Ms / 1e6 == pytest.approx(5.855, abs=0.001)
    assert 0.95 * Ms / 1e6 == pytest.approx(5.562, abs=0.001)

    lu, Mo, lam_b, My = nz.closed_box_lateral_buckling_3_3_3_2_2(
        LB, CB, FY, ZX, E, G, J, IY
    )
    assert lu == pytest.approx(8903, abs=1.0)
    assert Mo / 1e6 == pytest.approx(53.63, abs=0.01)
    assert lam_b == pytest.approx(0.330, abs=0.001)
    Mc, lam_b_c = nz.critical_moment_3_3_3_2_1(My, Mo)
    assert lam_b_c == pytest.approx(lam_b)
    assert Mc == pytest.approx(My)
    assert 0.90 * Mc / 1e6 == pytest.approx(5.270, abs=0.001)

    Vv = nz.web_shear_capacity_3_3_4_1(HW, T, FY, E, 5.34)
    assert Vv / 1000.0 == pytest.approx(23.67, abs=0.01)
    assert 0.90 * 2.0 * Vv / 1000.0 == pytest.approx(42.61, abs=0.01)

    Ae, be_flange, be_web = nz.closed_box_uniform_compression_effective_area_2_2_1_2(
        A, B, D, T, FY, E, NU
    )
    assert be_flange == pytest.approx(BF)
    assert be_web == pytest.approx(59.88, abs=0.02)
    assert Ae == pytest.approx(516.66, abs=0.02)
    assert 0.85 * Ae * FY / 1000.0 == pytest.approx(131.75, abs=0.02)


def test_member_compression_at_the_beam_length():
    fn_x, _, lam_x = nz.flexural_buckling_stress_3_4_2(FY, E, LB, 39.61)
    fn_y, foc_y, lam_y = nz.flexural_buckling_stress_3_4_2(FY, E, LB, 19.52)
    assert lam_y > 1.5
    assert lam_x < lam_y
    fn = min(fn_x, fn_y)
    assert fn == pytest.approx(0.877 * foc_y)
    Ae, _, _ = nz.closed_box_uniform_compression_effective_area_2_2_1_2(
        A, B, D, T, fn, E, NU
    )
    Nc = nz.compression_member_capacity_3_4_1(Ae, fn)
    # le = 2700 mm about the stored minor radius. fn is below fy, so the
    # webs are less ineffective than they are at fy.
    assert fn == pytest.approx(95.006, abs=0.01)
    assert Ae == pytest.approx(603.51, rel=0.002)
    assert Nc / 1000.0 == pytest.approx(57.333, rel=0.002)
    assert 0.85 * Nc / 1000.0 == pytest.approx(48.733, rel=0.002)


def test_long_closed_box_reduces_the_critical_moment():
    My = 1.0e6
    Mo = My / (1.0**2)
    Mc, lam = nz.critical_moment_3_3_3_2_1(My, Mo)
    assert lam == pytest.approx(1.0)
    assert Mc == pytest.approx(1.11 * My * (1.0 - 10.0 / 36.0))
    Mc_elastic, lam_elastic = nz.critical_moment_3_3_3_2_1(My, My / (1.5**2))
    assert lam_elastic == pytest.approx(1.5)
    assert Mc_elastic == pytest.approx(My / 1.5**2)


def test_slender_web_keeps_only_part_of_the_compression_zone():
    web = nz.web_effective_widths_2_2_3_2(200.0, 0.5, 500.0, -500.0, 200000.0, 0.3)
    assert web["psi"] == pytest.approx(-1.0)
    assert web["k"] == pytest.approx(24.0)
    assert web["slenderness"] > 0.673
    assert web["rho"] < 1.0
    assert web["be1"] == pytest.approx(web["be"] / 4.0)
    assert web["be2"] == pytest.approx(web["be"] / 2.0)
    assert web["ineffective_width"] > 0.0


def test_interaction_uses_section_moment_not_member_moment():
    Ms = 5.855088e6
    Vv = 47340.0
    ratio = nz.combined_bending_and_shear_3_3_5(
        3.825e6, 6970.0, 0.95, Ms, 0.90, Vv
    )
    assert ratio < 1.0
    assert ratio == pytest.approx((3.825e6 / (0.95 * Ms)) ** 2 + (6970.0 / (0.90 * Vv)) ** 2)


@pytest.mark.parametrize(
    "call",
    [
        lambda: nz.plate_buckling_stress_2_2_1_2(0, E, NU, T, BF),
        lambda: nz.plate_buckling_stress_2_2_1_2(4, E, 1.0, T, BF),
        lambda: nz.effective_width_factor_2_2_1_2(-0.1),
        lambda: nz.web_buckling_coefficient_2_2_3_2(1.1),
        lambda: nz.web_effective_widths_2_2_3_2(HW, T, 0.0, -1.0, E, NU),
        lambda: nz.section_moment_capacity_3_3_2_2(0, FY),
        lambda: nz.closed_box_lateral_buckling_3_3_3_2_2(0, CB, FY, ZX, E, G, J, IY),
        lambda: nz.web_shear_capacity_3_3_4_1(HW, T, FY, E, 0),
        lambda: nz.flexural_buckling_stress_3_4_2(FY, E, LB, 0),
        lambda: nz.compression_member_capacity_3_4_1(0, 100),
        lambda: nz.closed_box_uniform_compression_effective_area_2_2_1_2(
            A, T, D, T, FY, E, NU
        ),
    ],
)
def test_clause_functions_reject_invalid_input(call):
    with pytest.raises(ValueError):
        call()
