import math

import numpy as np
import pandas as pd

## Section 1.5.2: Design Stresses

data_1_5_2 = {
    "Applicable Standard": [
        "AS/NZS 1163",
        "AS/NZS 1163",
        "AS/NZS 1163",
        "AS 1397",
        "AS 1397",
        "AS 1397",
        "AS 1397",
        "AS 1397",
        "AS 1397",
        "AS 1397",
        "AS 1397",
        "AS/NZS 1594",
        "AS/NZS 1594",
        "AS/NZS 1594",
        "AS/NZS 1594",
        "AS/NZS 1594",
        "AS/NZS 1594",
        "AS/NZS 1594",
        "AS/NZS 1594",
        "AS/NZS 1594",
        "AS/NZS 1594",
        "AS/NZS 1594",
        "AS/NZS 1594",
        "AS/NZS 1594",
        "AS/NZS 1594",
        "AS/NZS 1595",
        "AS/NZS 1595",
        "AS/NZS 1595",
        "AS/NZS 1595",
        "AS/NZS 1595",
        "AS/NZS 3678",
        "AS/NZS 3678",
        "AS/NZS 3678",
        "AS/NZS 3678",
        "AS/NZS 3678",
        "AS/NZS 3678",
        "AS/NZS 3678",
        "AS/NZS 3678",
        "AS/NZS 3678",
        "AS/NZS 3678",
        "AS/NZS 3678",
        "AS/NZS 3678",
        "AS/NZS 3678",
        "AS/NZS 3678",
        "AS/NZS 3678",
        "AS/NZS 3678",
        "AS/NZS 3678",
        "AS/NZS 3678",
        "AS/NZS 3678",
        "AS/NZS 3678",
        "AS/NZS 3678",
        "AS/NZS 3678",
        "AS/NZS 3678",
        "AS/NZS 3678",
        "AS/NZS 3678",
        "AS/NZS 3678",
    ],
    "Grade": [
        "C250 and C250L0",
        "C350 and C350L0",
        "C450 and C450L0",
        "G250",
        "G300",
        "G350",
        "G450",
        "G500",
        "G550‡ (t ≥ 0.9 mm)",
        "G550‡ (0.9 mm > t ≥ 0.6 mm)",
        "G550‡ (t < 0.6 mm)",
        "HA1",
        "HA3",
        "HA4N",
        "HA200",
        "HA250, HU250",
        "HA250/1",
        "HA300, HU300",
        "HA300/1, HU300/1",
        "HW350",
        "HW350",
        "HA400",
        "XF300",
        "XF400",
        "XF500",
        "CA220",
        "CA260",
        "CW300",
        "CA350",
        "CA500",
        "200 (t ≤ 8 mm)",
        "200 (8 mm < t ≤ 12 mm)",
        "250, 250L15 (t ≤ 8 mm)",
        "250, 250L15 (8 mm < t ≤ 12 mm)",
        "250, 250L15 (12 mm < t ≤ 20 mm)",
        "250, 250L15 (20 mm < t ≤ 25 mm)",
        "300, 300L15 (t ≤ 8 mm)",
        "300, 300L15 (8 mm < t ≤ 12 mm)",
        "300, 300L15 (12 mm < t ≤ 20 mm)",
        "300, 300L15 (20 mm < t ≤ 25 mm)",
        "350, 350L15 (t ≤ 8 mm)",
        "350, 350L15 (8 mm < t ≤ 12 mm)",
        "350, 350L15 (12 mm < t ≤ 20 mm)",
        "350, 350L15 (20 mm < t ≤ 25 mm)",
        "400, 400L15 (t ≤ 8 mm)",
        "400, 400L15 (8 mm < t ≤ 12 mm)",
        "400, 400L15 (12 mm < t ≤ 20 mm)",
        "400, 400L15 (20 mm < t ≤ 25 mm)",
        "450, 450L15 (t ≤ 8 mm)",
        "450, 450L15 (8 mm < t ≤ 12 mm)",
        "450, 450L15 (12 mm < t ≤ 20 mm)",
        "450, 450L15 (20 mm < t ≤ 25 mm)",
        "WR350, WR350/L0 (t ≤ 8 mm)",
        "WR350, WR350/L0 (8 mm < t ≤ 12 mm)",
        "WR350, WR350/L0 (12 mm < t ≤ 20 mm)",
        "WR350, WR350/L0 (20 mm < t ≤ 25 mm)",
    ],
    "Yield stress (fy) MPa": [
        250,
        350,
        450,
        250,
        300,
        350,
        450,
        500,
        550,
        495,
        413,
        200,
        200,
        170,
        200,
        250,
        250,
        300,
        300,
        350,
        340,
        380,
        300,
        380,
        480,
        210,
        250,
        300,
        350,
        500,
        200,
        200,
        280,
        260,
        250,
        250,
        320,
        310,
        300,
        280,
        360,
        360,
        350,
        340,
        400,
        400,
        380,
        360,
        450,
        450,
        450,
        420,
        340,
        340,
        340,
        340,
    ],
    "Tensile strength (fu) MPa": [
        320,
        430,
        500,
        320,
        340,
        420,
        480,
        520,
        550,
        495,
        413,
        300,
        300,
        280,
        300,
        350,
        350,
        400,
        430,
        430,
        450,
        460,
        440,
        460,
        570,
        340,
        350,
        450,
        430,
        510,
        300,
        300,
        410,
        410,
        410,
        410,
        430,
        430,
        430,
        430,
        450,
        450,
        450,
        450,
        480,
        480,
        480,
        480,
        520,
        520,
        520,
        500,
        450,
        450,
        450,
        450,
    ],
}

# Create DataFrame
table_1_5_2 = pd.DataFrame(data_1_5_2)


# Connection API expected by the AU/NZ racking engineering methods.
# All capacities in this API are factored, in N; lengths are mm and stresses MPa.
BRACE_CONNECTION_API_VERSION = 1


def positive(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive finite number.")
    try:
        value = float(value)
    except (ValueError, TypeError):
        raise ValueError(f"{name} must be a positive finite number.") from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number.")
    return value


def count(value, name):
    value = positive(value, name)
    if not value.is_integer():
        raise ValueError(f"{name} must be an integer.")
    return int(value)


## Section 3: Axial Tension
def tension_section_capacity_3_2_1(fy, Ag, fu=None, An=None, kt=1.0):
    """Clauses 3.2.1-3.2.3, Table 1.6.3.

    The current two-argument call remains valid:
    tension_section_capacity_3_2_1(fy, Ag). phi_t is 0.90.
    fu and An are used only when both are supplied. kt is 1.0 unless given.
    """
    phi_t = 0.90
    Nt_g = phi_t * Ag * fy
    if fu is None and An is None:
        Nt = Nt_g
    else:
        if fu is None or An is None:
            raise ValueError("fu and An must be supplied together.")
        fy = positive(fy, "fy")
        Ag = positive(Ag, "Ag")
        fu = positive(fu, "fu")
        An = positive(An, "An")
        kt = positive(kt, "kt")
        if An > Ag or kt > 1:
            raise ValueError("An must not exceed Ag; kt must not exceed 1.")
        Nt_g = phi_t * Ag * fy
        Nt_net = phi_t * (0.85 * kt * An * fu)
        Nt = min(Nt_g, Nt_net)
    return Nt


## Section 5: Connection
### Section 5.2: Welded Connections
def butt_weld_shear_capacity_5_2_2_2(length, throat, fuw, fy):
    """Minimum of weld-metal and base-metal shear, per weld line."""
    length = positive(length, "length")
    throat = positive(throat, "throat")
    fuw = positive(fuw, "fuw")
    fy = positive(fy, "fy")
    Vw_weld_metal = 0.80 * 0.60 * fuw
    Vw_base_metal = 0.90 * fy / math.sqrt(3)
    Vw = min(Vw_weld_metal, Vw_base_metal) * length * throat
    return Vw


def fillet_weld_capacity_5_2_3(length, throat, fuw, t1, fu1, t2, fu2,
                             loading, inclination_failure):
    """Concentric longitudinal/transverse loading, per full-size weld line.

    The sheet checks in 5.2.3.2/3 apply to BOTH sheets. The additional weld-metal
    check in 5.2.3.4 applies when the thinner connected sheet is >= 2.5 mm.
    Oblique/eccentric weld groups require a separate force-distribution analysis.
    """
    length = positive(length, "length")
    throat = positive(throat, "throat")
    fuw = positive(fuw, "fuw")
    t1 = positive(t1, "t1")
    fu1 = positive(fu1, "fu1")
    t2 = positive(t2, "t2")
    fu2 = positive(fu2, "fu2")
    if loading not in ("longitudinal", "transverse"):
        raise ValueError("fillet loading must be longitudinal or transverse.")
    if not isinstance(inclination_failure, bool):
        raise ValueError("inclination_failure must be a boolean.")
    sheet_limits = []
    for t, fu in ((t1, fu1), (t2, fu2)):
        if loading == "longitudinal":
            ratio = length / t
            if ratio < 25:
                phi_sheet = 0.60 * (1 - 0.01 * ratio)
            else:
                phi_sheet = 0.55 * 0.75
            Vw_sheet = phi_sheet * t * length * fu
        else:
            if inclination_failure:
                phi_sheet = 0.55
            else:
                phi_sheet = 0.60
            Vw_sheet = phi_sheet * t * length * fu
        sheet_limits.append(Vw_sheet)
    limits = list(sheet_limits)
    if min(t1, t2) >= 2.5:
        Vw_weld_metal = 0.60 * 0.75 * throat * length * fuw
        limits.append(Vw_weld_metal)
    Vw = min(limits)
    return Vw


### Section 5.3: Bolted Connections
def modified_net_shear_area(plate_width, t, hole_diameter, no_bolts):
    """
    Calculate the modified net shear area for bolted connections in cold-formed steel structures.

    Returns:
    float: Modified net shear area.
    """

    # Calculating net area reduction due to bolt holes
    # Assuming staggered holes impact according to sf (stagger factor)
    net_area_reduction = (plate_width - (no_bolts * hole_diameter)) * t

    return net_area_reduction


### Section 5.3.2: Tearout
def design_shear_force_tearout_5_3_2(fy_bolt, fu_bolt, t, e):
    """Factored connected-sheet tearout (N), Clause 5.3.2.

    The argument names fy_bolt and fu_bolt are unchanged. Pass the connected
    sheet yield and tensile strengths, in MPa. t and e are in mm.
    """
    fy_bolt = positive(fy_bolt, "fy_bolt")
    fu_bolt = positive(fu_bolt, "fu_bolt")
    t = positive(t, "t")
    e = positive(e, "e")
    if fu_bolt / fy_bolt >= 1.05:
        phi = 0.70
    else:
        phi = 0.60
    Vf = t * e * fu_bolt
    Vf_tearout = phi * Vf
    return Vf_tearout


### Section 5.3.3: Net section tension
def net_section_connection_5_3_3(fu, An, d, sf):
    """Equation 5.3.3(2) with phi=0.80, in addition to Clause 3.2."""
    fu = positive(fu, "fu")
    An = positive(An, "An")
    d = positive(d, "d")
    sf = positive(sf, "sf")
    if d >= sf:
        raise ValueError("Bolt spacing / connected width sf must exceed d.")
    phi = 0.80
    Nt_net = phi * (0.9 + 0.1 * d / sf) * An * fu
    return Nt_net


# Data for Table 5.3.4.2(A)
data_table_5_3_4_2_a = {
    "Type of bearing": [
        "Single shear and outside sheets of double shear connection with washers under both bolt head and nut",
        "Single shear and outside sheets of double shear connection without washers under both head and nut, or with only one washer",
        "Single shear and outside sheets of double shear connection using oversized or short-slotted holes parallel to the applied load without washers under both head and nut, or with only one washer",
        "Single shear and outside sheets of double shear connection using short-slotted holes perpendicular to the applied load without washers under both head and nut, or with only one washer",
        "Inside sheet of double shear connection with or without washers",
        "Inside sheet of double shear connection using oversized or short slotted holes parallel to the applied load with or without washers",
        "Inside sheet of double shear connection using short slotted holes perpendicular to the applied load with or without washers",
    ],
    "alpha": [1.00, 0.75, 0.70, 0.55, 1.33, 1.10, 0.90],
}
# Create DataFrame for Table 5.3.4.2(A)
table_5_3_4_2_a = pd.DataFrame(data_table_5_3_4_2_a)


# Stable short names for the same rows; the existing table owns the factors.
BEARING_FACTORS = dict(zip(
    ('single_or_outer_with_two_washers', 'single_or_outer_without_two_washers', 'single_or_outer_oversized_or_parallel_slot', 'single_or_outer_transverse_slot', 'inside_double_shear', 'inside_double_shear_oversized_or_parallel_slot', 'inside_double_shear_transverse_slot'),
    data_table_5_3_4_2_a["alpha"],
))


#### Table 5_3_4_2_B: Bearing Factor (C)
def table_5_3_4_2_b(t, d):
    """Bearing factor C from Table 5.3.4.2(B). t and d are in mm."""
    t = positive(t, "t")
    d = positive(d, "d")
    if d / t < 10:
        C = 3
    elif d / t > 22:
        C = 1.8
    else:
        C = 4 - 0.1 * d / t
    return C


def bearing_capacity_5_3_4_2(fu_bolt, bearing_type, d_bolt, t):
    """Factored connected-sheet bearing capacity (N), Clause 5.3.4.2.

    The argument names and the full Table 5.3.4.2(A) descriptions are unchanged.
    The short BEARING_FACTORS names are also accepted. fu_bolt is the sheet
    tensile strength in MPa. d_bolt and t are in mm.
    """
    fu_bolt = positive(fu_bolt, "fu_bolt")
    d_bolt = positive(d_bolt, "d_bolt")
    t = positive(t, "t")
    if bearing_type in BEARING_FACTORS:
        alpha = BEARING_FACTORS[bearing_type]
    else:
        matches = table_5_3_4_2_a.loc[
            table_5_3_4_2_a["Type of bearing"] == bearing_type, "alpha"
        ]
        if len(matches) != 1:
            raise ValueError(f"Unknown bearing_type {bearing_type!r}.")
        alpha = float(matches.iloc[0])
    C = table_5_3_4_2_b(t, d_bolt)
    phi = 0.60
    Vb = alpha * C * d_bolt * t * fu_bolt * phi
    return Vb


def bolt_shear_capacity_5_3_5_1(bolt_grade, n_n, Ac, n_x, Ao):
    """
    Calculate the nominal shear capacity of a bolt.

    Parameters:
    f_uf : float
        Minimum tensile strength of a bolt (in MPa).
    n_n : int
        Number of shear planes with threads intercepting the shear plane.
    A_d : float
        Minor diameter area of a bolt (in mm^2).
    n_x : int
        Number of shear planes without threads intercepting the shear plane.
    A_o : float
        Plain shank area of a bolt (in mm^2).

    Returns:
    V_rv : float
        The nominal shear capacity of a bolt (in kN).
    """
    # Capacity reduction factor (φ)
    phi = 0.8

    if bolt_grade == "4.6":
        f_uf = 400
    else:
        f_uf = 830

    # Calculate the nominal shear capacity (V_rv)
    V_rv = 0.62 * f_uf * (n_n * Ac + n_x * Ao) * phi

    return V_rv


def bolt_tension_capacity_5_3_5_2(bolt_grade, As_tension):

    phi = 0.9

    if bolt_grade == "4.6":
        f_uf = 400
    else:
        f_uf = 830
    Nft = phi * f_uf * As_tension
    return Nft


def bolt_combined_shear_tension_5_3_5_3(
    Nu, Vu, bolt_grade, As_tension, n_n, Ac, n_x, Ao
):
    Nft = bolt_tension_capacity_5_3_5_2(bolt_grade, As_tension)
    Vfv = bolt_shear_capacity_5_3_5_1(bolt_grade, n_n, Ac, n_x, Ao)

    unity = (Nu / Nft) ** 2 + (Vu / Vfv) ** 2
    if unity <= 1:
        compliance = True
    else:
        compliance = False
    return unity, compliance


## Section 5: Connections
### Section 5.4: Screwed Connections
def calculate_shear_capacity_screwed_connection_5_4_2_1(
    d_f, s_f, t1, t2, f_u1, f_u2, fy_1, e, a_n=None, single_screw=True
):
    """
    Calculate the nominal shear capacity (V_w) of the screwed connection
    """
    Nt = calculate_tension_in_connected_part_5_4_2_3(d_f, s_f, f_u1, a_n, single_screw)
    Vw = calculate_nominal_bearing_capacity_5_4_2_4(t2, t1, d_f, f_u1, f_u2)
    Vfv = conc_shear_tearout_5_4_2_5(f_u1, fy_1, t2, e)
    Vw = min(Nt, Vw, Vfv)

    return Vw


def calculate_tension_in_connected_part_5_4_2_3(
    d_f, s_f, f_u, a_n=None, single_screw=True
):
    """
    Calculate the nominal tensile capacity (N_t) of the net section of the connected part
    based on the clauses given in the structural standard provided in the image.

    Parameters:
    φ (float): Capacity reduction factor of screwed connection subject to tension. = 0.65 for tension in the connected part - Table 1.6.3
    d_t (float): Nominal screw diameter.
    s_f (float): Spacing of screws perpendicular to the line of the force, or width of sheet, in the case of a single screw.
    f_u (float): Ultimate strength of the material.
    a_n (float, optional): Net area of the connected part. Required if multiple screws in the line parallel to the force.
    single_screw (bool): Indicates whether it's for a single screw/single row of screws or multiple screws in line.

    Returns:
    float: The design tensile force (N_t') on the net section of the connected part.
    """

    # For a single screw or a single row of screws perpendicular to the force
    if single_screw:
        N_t = min((2.5 * d_f / s_f) * a_n * f_u, a_n * f_u)
    else:
        # For multiple screws in the line parallel to the force
        if a_n is None:
            raise ValueError(
                "Net area (a_n) must be provided for multiple screws in line."
            )
        N_t = a_n * f_u

    # The design tensile force (N_t') is then calculated
    phi = 0.65
    N_tension = phi * N_t

    return N_tension


def get_bearing_factor_table_5_4_2_4(d_f, t1):
    """
    Determine the bearing factor (C) based on Table 5.4.2.4

    Parameters:
    d_t (float): Nominal screw diameter.
    t1 (float): Thickness of the sheet in contact with the screw head.

    Returns:
    float: The bearing factor (C).
    """
    # Ratio of fastener diameter to member thickness, d/t
    ratio = d_f / t1

    # Determine C based on the ratio
    if ratio < 6:
        C = 2.7
    elif ratio <= 13:
        C = 3.3 - 0.1 * ratio
    else:
        C = 2.0

    return C


def calculate_nominal_bearing_capacity_5_4_2_4(t2, t1, d_f, f_u1, f_u2):
    """
    Calculate the nominal bearing capacity (V_b) based on the provided parameters,
    taking into account the appropriate conditions from the standard.

    Parameters:
    t2 (float): Thickness of the sheet not in contact with the screw head.
    t1 (float): Thickness of the sheet in contact with the screw head.
    d_t (float): Nominal screw diameter.
    f_u1 (float): Tensile strength of the sheet in contact with the screw head.
    f_u2 (float): Tensile strength of the sheet not in contact with the screw head.

    Returns:
    float: The nominal bearing capacity (V_b) of the connected part.
    """
    # Get the bearing factor (C) from Table 5.4.2.4
    C = get_bearing_factor_table_5_4_2_4(d_f, t1)

    # Apply the condition for t2/t1 ≤ 1.0
    if t2 / t1 <= 1.0:
        v_b = min(
            4.2 * (t2**1.5) * (d_f**0.5) * f_u2,
            C * t1 * d_f * f_u1,
            C * t2 * d_f * f_u2,
        )
    # Apply the condition for t2/t1 > 1.0
    if t2 / t1 >= 2.5:
        v_b = min(C * t1 * d_f * f_u1, C * t2 * d_f * f_u2)
    if 1.0 < t2 / t1 < 2.5:
        v_b_1 = min(
            4.2 * (t2**1.5) * (d_f**0.5) * f_u2,
            C * t1 * d_f * f_u1,
            C * t2 * d_f * f_u2,
        )
        v_b_2 = min(C * t1 * d_f * f_u1, C * t2 * d_f * f_u2)
        v_b = v_b_1 + v_b_2 / 2
    # V_b shall be taken as the smallest of the calculated options

    return v_b


def conc_shear_tearout_5_4_2_5(fu, fy, t, e):
    """
    Calculate the design shear force as limited by end distance shall satifisy
    V_fv<phi*V_fv

    Parameters:
    fu (float): Ultimate tensile strength of the connected part.
    fy (float): Yield strength of the connected part.
    t (float): Thickness of the connected part.
    e (float): Edge distance from the center of the fastener to the edge of the connected part.

    """
    if fu / fy >= 1.05:
        phi = 0.7
    if fu / fy < 1.05:
        phi = 0.6

    v_fv = phi * t * e * fu
    return v_fv


def calculate_effective_pull_over_diameter_5_4_3_2(d_h, t_w, d_w, t1, washer_type):
    """
    Calculate the effective pull-over diameter (d_p) based on clause 5.4.3.2(4) of the standard.

    Parameters:
    d_h (float): Screw head diameter or hex washer head integral washer diameter.
    t_w (float): Steel washer thickness.
    d_w (float): Steel washer diameter.

    Returns:
    float: The effective pull-over diameter (d_p).
    """
    if washer_type == "independent":
        d_p = min(d_h + 2 * t_w + t1, d_w)
    elif washer_type == "integral":
        # Should not be exceeding 20 mm
        d_p = min(d_h, 20)
    return d_p


def calculate_nominal_capacity_pull_out_5_4_3_2(
    d_h, d_f, t_w, d_w, t1, t2, f_u1, f_u2, washer_type
):
    """
    Calculate the nominal pull-out capacity (N_uo) and pull-through capacity (N_w)
    based on clauses 5.4.3.2(2) and 5.4.3.2(3) of the standard.

    Parameters:
    t (float): Thickness of the connected sheet.
    d_p (float): Effective pull-over diameter.
    f_u (float): Ultimate tensile strength of the material.

    Returns:
    float, float: The nominal pull-out capacity (N_uo), pull-through capacity (N_w).
    """

    d_p = calculate_effective_pull_over_diameter_5_4_3_2(d_h, t_w, d_w, t1, washer_type)
    # Nominal pull-out capacity for t > 0.9 mm
    N_uo = 0.85 * t2 * d_f * f_u2
    # Nominal pull-through capacity
    N_ov = 1.5 * t1 * d_p * f_u1

    Nt = min(N_uo, N_ov)
    phi = 0.5

    pull_out_capacity = phi * Nt
    return pull_out_capacity


# Section 7: Direct Strength Method

### Global Buckling


def foc_without_holes_D1_1_1_2(r_x, r_y, x_o, y_o, le_x, le_y, le_z, E, Ag, J, Iw, G):
    """
    D1.1.1.1 Section not subject to torsional or flexural-torsional buckling:

    le = effective lenght of member
    r = raduis of gyration of the full, unreduced cross-section

    """
    ro1 = np.sqrt(r_x**2 + r_y**2 + x_o**2 + y_o**2)
    beta = 1 - (x_o / ro1) ** 2
    # Elastic buckling stress in an axially loaded compression member for flexural buckling about the x-axis
    fox = (np.pi**2 * E) / ((le_x / r_x) ** 2)
    # Elastic buckling stress in an axially loaded compression member for flexural buckling about the y-axis
    foy = (np.pi**2 * E) / ((le_y / r_y) ** 2)
    # Elastic buckling stress in an axially loaded compression member for torsional buckling
    # foz = (G * J / Ag * ro1**2) * (1 + (np.pi**2 * E * Iw) / (G * J * le_z**2))
    foz = ((G * J) / (Ag * ro1**2)) * (1 + (np.pi**2 * E * Iw) / (G * J * le_z**2))
    # foxz = (1 / 2 * beta) * (
    #     (fox + foy) - np.sqrt((fox - foz) ** 2 - 4 * beta * foz * fox)
    # )
    foxz = (1 / (2 * beta)) * (
        (fox + foz) - (np.sqrt((fox + foz) ** 2 - (4 * beta * fox * foz)))
    )
    foc = min(foxz, foy)
    return fox, foy, foz, foxz, foc


def weighted_avg_cross_sectional_properties_table_D1_1_2_1(
    A_g, A_net, Lg, L_net, Ig, I_net, J_net, x_o_net, y_o_net, x_o_g, y_o_g
):
    """
    Calculate the weighted average of the cross-sectional properties of the member.

    Parameters:
    """
    A_avg = (A_g * Lg + A_net * L_net) / (Lg + L_net)
    Ix_avg = (Ig * Lg + I_net * L_net) / (Lg + L_net)
    Iy_avg = (Ig * Lg + I_net * L_net) / (Lg + L_net)
    J_avg = (J_net * L_net) / (L_net)
    ro1_avg = np.sqrt(x_o_avg**2 + y_o_avg**2 + (Ix_avg + Iy_avg) / A_avg)
    x_o_avg = (x_o_net * L_net) / (L_net)
    y_o_avg = (y_o_net * L_net) / (L_net)

    return A_avg, Ix_avg, Iy_avg, J_avg, ro1_avg, x_o_avg, y_o_avg


def foc_with_holes_D1_1_2_1(
    r_x_avg,
    r_y_avg,
    x_o_avg,
    y_o_avg,
    le_x,
    le_y,
    le_z,
    E,
    Ag,
    Ix_avg,
    Iy_avg,
    J_avg,
    Iw_net,
    G,
):
    ro1_avg = np.sqrt(r_x_avg**2 + r_y_avg**2 + x_o_avg**2 + y_o_avg**2)
    beta = 1 - (x_o_avg / ro1_avg) ** 2
    # Elastic buckling stress in an axially loaded compression member for flexural buckling about the x-axis
    fox = (np.pi**2 * E * Ix_avg) / (Ag * le_x**2)
    # Elastic buckling stress in an axially loaded compression member for flexural buckling about the y-axis
    foy = (np.pi**2 * E * Iy_avg) / (Ag * le_y**2)
    # Elastic buckling stress in an axially loaded compression member for torsional buckling
    # foz = (G * J / Ag * ro1**2) * (1 + (np.pi**2 * E * Iw) / (G * J * le_z**2))
    foz = ((G * J_avg) / (Ag * ro1_avg**2)) * (
        1 + (np.pi**2 * E * Iw_net) / (G * J_avg * le_z**2)
    )
    # foxz = (1 / 2 * beta) * (
    #     (fox + foy) - np.sqrt((fox - foz) ** 2 - 4 * beta * foz * fox)
    # )
    foxz = (1 / (2 * beta)) * (
        (fox + foz) - (np.sqrt((fox + foz) ** 2 - (4 * beta * fox * foz)))
    )
    foc = min(foxz, foy)

    return fox, foy, foz, foxz, foc


# def landa_C(foc, Ny, Ag):
#     """
#       Calculate the non-dimensional slenderness (λc).

#     Parameters:
#     Ny : float
#         Nominal yield capacity of the member in compression
#     Nc : float
#         Least of the elastic compression member buckling load in flexural, torsional, and flexural-torsional buckling

#     """
#     Noc = Ag * foc
#     λc = np.sqrt(Ny / Noc)

#     return λc


def compression_global_buckling_without_holes_7_2_1_2_1(Noc, Ny):
    """
    The nominal member capacity of a member in compression (Nce) for flexural,
    torsional or flexural-torsional buckling shall be calculated as follows:

    """
    λc = (Ny / Noc) ** 0.5

    if λc <= 1.5:
        Nce = (0.658 ** (λc**2)) * Ny
    else:
        Nce = (0.877 / (λc**2)) * Ny

    return Nce


def compression_global_buckling_with_holes_7_2_1_2_2(Noc, Ny):
    """
    The nominal member capacity of a member in compression (Nce) for flexural,
    torsional or flexural-torsional buckling of compression members with holes
    shall be calculated in accordance with Clause 7_2_1_2_1 except that foc shall be determined including the influence of holes.

    """
    λc = (Ny / Noc) ** 0.5

    if λc <= 1.5:
        Nce = (0.658 ** (λc**2)) * Ny
    else:
        Nce = (0.877 / (λc**2)) * Ny

    return Nce


### Local Buckling


def compression_local_buckling_without_holes_7_2_1_3_1(Nce, Nol):
    """
    Calculate the nominal member capacity (Nc) for local buckling.

    Parameters:
    float
        Nominal member capacity in compression for local buckling (N or kips)
    """
    λl = (Nce / Nol) ** 0.5

    if λl <= 0.776:
        Ncl = Nce
    else:
        Ncl = Nce * ((1 - 0.15 * ((Nol / Nce) ** 0.4)) * ((Nol / Nce) ** 0.4))
    return Ncl


def compression_local_buckling_with_holes_7_2_1_3_2(Nce, Nol, Ny_net):
    """
    Calculate the nominal member capacity (Nc) for local buckling.

    float
        Nominal member capacity in compression for local buckling (N or kips)
    """
    λl = (Nce / Nol) ** 0.5

    if λl <= 0.776:
        Ncl = min(Nce, Ny_net)
    else:
        Ncl = min(
            Nce * ((1 - 0.15 * ((Nol / Nce) ** 0.4)) * ((Nol / Nce) ** 0.4)), Ny_net
        )
    return Ncl


### Distortional buckling


def compression_distorsional_buckling_without_holes_7_2_1_4_1(Ny, Nod):
    λd = (Ny / Nod) ** 0.5
    if λd <= 0.561:
        Ncd = Ny
    else:
        Ncd = (1 - 0.25 * (Nod / Ny) ** 0.6) * ((Nod / Ny) ** 0.6) * Ny

    return Ncd


def compression_distorsional_buckling_with_holes_7_2_1_4_2(Ny, Nod, Ny_net):
    λd = (Ny / Nod) ** 0.5
    λd1 = 0.561 * (Ny_net / Ny)
    λd2 = 0.561 * (14 * ((Ny / Ny_net) ** 0.4) - 13)
    Nd2 = (1 - 0.25 * (1 / λd2) ** 1.2) * ((1 / λd2) ** 1.2) * Ny_net

    if λd <= λd1:
        Ncd = Ny_net
    else:
        Ncd = Ny_net - ((Ny_net - Nd2) / (λd2 - λd1)) * (λd - λd1)

    return Ncd


## Compression Capacity


def compression_capacity_7_2_1_1(Ncd, Ncl, Nce):
    """
    Calculate the compression capacity of the member.

    Parameters:
    Ncd : float
        Nominal member capacity in compression for distortional buckling (N or kips)
    Ncl : float
        Nominal member capacity in compression for local buckling (N or kips)
    Nce : float
        Nominal member capacity in compression for flexural, torsional or flexural-torsional buckling (N or kips)

    Returns:
    float
        Compression capacity of the member (N or kips)
    """
    Nc = min(Ncd, Ncl, Nce)
    return Nc


# Design of members subject to bending
## General Buckling
def calc_cb_D_2_1_1_2(fy, le):
    M_max = fy * le**2 / 8
    M3 = 7 * fy * le**2 / 128
    M4 = 3 * fy * le**2 / 32
    M5 = 15 * fy * le**2 / 128
    cb = 12.5 * M_max / (2.5 * M_max + 3 * M3 + 4 * M4 + 3 * M5)

    return cb


def calc_Beta_E2(t, xc, a, b, c, Iy, x_o, section_type):
    beta_w = ((1 * t * xc * a**3) / 12) + t * (xc**3) * a
    beta_f = 0.5 * t * ((b + xc) ** 4 - xc**4) + (
        0.25 * a**2 * t * ((b + xc) ** 2 - xc**2)
    )
    if section_type == "c_shaped":
        beta_l = 0.0
    elif section_type == "outer_lipped":
        beta_l = (2 * c * t * (xc + b) ** 3) + (
            2 / 3 * t * (xc + b) * ((a / 2 + c) ** 3 - (a / 2) ** 3)
        )
    else:
        beta_l = (2 * c * t * (xc + b) ** 3) + (
            2 / 3 * t * (xc + b) * ((a / 2) ** 3 - (a / 2 - c) ** 3)
        )

    beta_y = (beta_w + beta_f + beta_l) / Iy - 2 * x_o

    return beta_y


def calc_Mo_D_2_1_1_2_a(cb, Ag, ro1, foy, foz):
    Mo = cb * Ag * ro1 * (foy * foz) ** 0.5

    return Mo


def calc_Mo_D_2_1_1_2_b(Ag, ro1, beta_y, fox, foz, lips_tension):
    ctf = 1.0  # if the bending moment at any point within an unbraced length is larger than that at both ends of this length, Ctf shall be taken as unity

    if lips_tension == "Yes":
        cs = 1.0
    else:
        cs = -1.0

    Mo = (
        cs
        * Ag
        * fox
        * ((beta_y / 2) + cs * ((beta_y / 2) ** 2 + (ro1**2 * foz / fox)) ** 0.5)
    ) / ctf

    return Mo


def calc_Mo_D_2_1_1_3(E, cb, d, Iyc, length):
    Mo = (np.pi**2 * E * cb * d * Iyc) / (2 * length**2)
    return Mo


def bending_global_buckling_without_holes_7_2_2_2_2(My, Mo):
    if Mo < 0.56 * My:
        Mbe = Mo
    elif Mo >= 0.56 * My and Mo <= 2.78 * My:
        Mbe = (10 / 9) * My * (1 - (10 * My) / (36 * Mo))
    else:
        Mbe = My

    return Mbe


def bending_global_buckling_with_holes_7_2_2_2_3(My, Mo):
    if Mo < 0.56 * My:
        Mbe = Mo
    elif Mo >= 0.56 * My and Mo <= 2.78 * My:
        Mbe = (10 / 9) * My * (1 - (10 * My) / (36 * Mo))
    else:
        Mbe = My

    return Mbe


## Local Buckling
def bending_local_buckling_without_holes_7_2_2_3_2(Mbe, Mol):
    """

    Returns:
    float
        Nominal member capacity in compression for local buckling (N or kips)
    """
    λl = (Mbe / Mol) ** 0.5

    if λl <= 0.776:
        Mbl = Mbe
    else:
        Mbl = Mbe * ((1 - 0.15 * ((Mol / Mbe) ** 0.4)) * ((Mol / Mbe) ** 0.4))
    return Mbl


def bending_local_buckling_with_holes_7_2_2_3_3(Mbe, Mol, My_net):
    λl = (Mbe / Mol) ** 0.5

    if λl <= 0.776:
        Mbl = min(Mbe, My_net)
    else:
        Mbl = min(
            Mbe * ((1 - 0.15 * ((Mol / Mbe) ** 0.4)) * ((Mol / Mbe) ** 0.4)), My_net
        )
    return Mbl


## Distortional Buckling
def bending_distorsional_buckling_without_holes_7_2_2_4_2(My, Mod):
    λd = (My / Mod) ** 0.5
    if λd <= 0.673:
        Mbd = My
    else:
        Mbd = (1 - 0.25 * (Mod / My) ** 0.6) * ((Mod / My) ** 0.6) * My

    return Mbd


def bending_distorsional_buckling_with_holes_7_2_2_4_3(My, Mod, My_net):
    λd = (My / Mod) ** 0.5
    λd1 = 0.673 * (My_net / My) ** 3
    λd2 = 0.673 * (1.7 * ((My / My_net) ** 2.7) - 0.7)
    Md2 = (1 - 0.22 * (1 / λd2)) * ((1 / λd2)) * My

    if λd <= λd1:
        Mbd = My_net
    else:
        Mbd = My_net - ((My_net - Md2) / (λd2 - λd1)) * (λd - λd1)

    return Mbd


def bending_capacity_7_2_2_2(Mbd, Mbl, Mbe):
    """
    Calculate the bending capacity of the member.

    Parameters:
    Mbd : float
        Nominal member capacity in compression for distortional buckling (N or kips)
    Mbl : float
        Nominal member capacity in compression for local buckling (N or kips)
    Mbe : float
        Nominal member capacity in compression for flexural, torsional or flexural-torsional buckling (N or kips)

    Returns:
    float
        Compression capacity of the member (N or kips)
    """
    Mb = min(Mbd, Mbl, Mbe)
    return Mb


## Design of members subject to shear
def shear_capacity_without_transverse_web_stiffeners_7_2_3_2(
    fy: float,
    h: float,
    t: float,
    Vcr: float,
):
    """
    Clause 7.2.3.2: Beams without transverse web stiffeners.

    Computes the nominal shear capacity Vv for a beam web without transverse stiffeners.

    Parameters:
    fy : float
        Design yield stress of the web material.
    h : float
        Depth of flat portion of web measured along plane of web.
    t : float
        Web thickness.
    Vcr : float
        Elastic shear buckling force of the web (from rational analysis or Appendix D3).

    Returns:
    tuple[float, float, float]
        (Vv, lambda_v, Vy) where:
        - Vv is the nominal shear capacity
        - lambda_v is the web shear slenderness
        - Vy is the web yield shear force (0.6 * Aw * fy)
    """
    Aw = h * t
    Vy = 0.6 * Aw * fy

    if Vcr <= 0:
        raise ValueError("Vcr must be positive for shear capacity calculation.")

    lambda_v = np.sqrt(Vy / Vcr)

    if lambda_v <= 0.815:
        Vv = Vy
    elif lambda_v <= 1.227:
        Vv = 0.815 * np.sqrt(Vy * Vcr)
    else:
        Vv = Vcr

    return Vv, lambda_v, Vy


def combined_bending_and_shear_7_2_3_5(
    M_star: float,
    V_star: float,
    Ms: float,
    Vv: float,
    *,
    with_transverse_web_stiffeners: bool = False,
    Mb: float | None = None,
    phi_b: float = 0.9,
    phi_v: float = 0.9,
):
    """
    Clause 7.2.3.5: Combined bending and shear.

    - For beams with unstiffened webs:
      (M*/(phi_b*Ms))^2 + (V*/(phi_v*Vv))^2 <= 1.0

    - For beams with transverse web stiffeners:
      M* <= phi_b*Mb and V* <= phi_v*Vv
      If (M*/(phi_b*Ms)) > 0.5 and (V*/(phi_v*Vv)) > 0.7 then
      0.6*(M*/(phi_b*Ms)) + (V*/(phi_v*Vv)) <= 1.3

    Returns (compliance, unity), where `unity` is the governing normalized ratio
    (<= 1.0 when compliant). For the 1.3 limit, unity is normalized by 1.3.
    """

    if not with_transverse_web_stiffeners:
        unity = (M_star / (phi_b * Ms)) ** 2 + (V_star / (phi_v * Vv)) ** 2
        compliance = unity <= 1.0
        return compliance, unity

    # Stiffened webs path
    if Mb is None:
        raise ValueError(
            "Mb must be provided when with_transverse_web_stiffeners=True."
        )

    moment_ratio = M_star / (phi_b * Mb)
    shear_ratio = V_star / (phi_v * Vv)

    basic_ok = (moment_ratio <= 1.0) and (shear_ratio <= 1.0)

    # Additional interaction check when both thresholds are exceeded
    ms_ratio_for_interaction = M_star / (phi_b * Ms)
    needs_interaction = (ms_ratio_for_interaction > 0.5) and (shear_ratio > 0.7)

    if needs_interaction:
        interaction = 0.6 * ms_ratio_for_interaction + shear_ratio
        interaction_unity = interaction / 1.3
        compliance = basic_ok and (interaction_unity <= 1.0)
        governing_unity = max(moment_ratio, shear_ratio, interaction_unity)
    else:
        compliance = basic_ok
        governing_unity = max(moment_ratio, shear_ratio)

    return compliance, governing_unity


## Appendix D3: Members in shear — elastic shear buckling force Vcr
def table_D3_kn(
    section_type: str,
    bf: float,
    d1: float,
    tf: float | None = None,
    tw: float | None = None,
):
    """
    Table D3 coefficient k_a (noted as k_n in the table) for open and hollow flange beams.

    Parameters:
    section_type : str
        One of: 'LC' (lipped channel), 'HFC' (hollow flange channel),
        'THFB' (triangular hollow flange beam), 'RHFB' (rectangular hollow flange beam).
    bf : float
        Flange width.
    d1 : float
        Flat portion depth of web.
    tf : float | None
        Flange thickness (required for 'RHFB').
    tw : float | None
        Web thickness (required for 'RHFB').

    Returns:
    float
        Coefficient k_a.
    """
    ratio_bf_d1 = bf / d1

    st = section_type.upper()
    if st in {"LC", "HFC", "THFB"}:
        if ratio_bf_d1 < 0.3:
            raise ValueError("bf/d1 must be >= 0.3 for LC/HFC/THFB per Table D3.")
        if st == "LC":
            return 0.23
        if st == "HFC":
            return 0.87
        if st == "THFB":
            return 0.90

    if st == "RHFB":
        if ratio_bf_d1 < 0.4:
            raise ValueError("bf/d1 must be >= 0.4 for RHFB per Table D3.")
        if tf is None or tw is None:
            raise ValueError("tf and tw must be provided for RHFB.")
        tf_tw = tf / tw
        if tf_tw < 0.5:
            raise ValueError("tf/tw must be >= 0.5 for RHFB per Table D3.")
        if tf_tw < 1.6:
            return 0.82 * tf_tw - 0.41
        return 0.90

    raise ValueError("Unsupported section_type. Use 'LC', 'HFC', 'THFB', or 'RHFB'.")


def elastic_shear_buckling_force_D3(
    E: float,
    nu: float,
    d1: float,
    t: float,
    *,
    web_condition: str = "unreinforced",
    a: float | None = None,
    section_type: str | None = None,
    bf: float | None = None,
    tf: float | None = None,
    tw: float | None = None,
):
    """
    Calculate the elastic shear buckling force of the web Vcr per Appendix D3.

    Vcr = (pi^2 * E * Aw * kv) / (12 * (1 - nu^2) * (d1/t)^2)

    Parameters:
    E : float
        Modulus of elasticity of steel.
    nu : float
        Poisson's ratio of steel.
    d1 : float
        Depth of flat portion of web along the plane of the web.
    t : float
        Web thickness.
    web_condition : str
        One of: 'unreinforced', 'stiffened', 'flange_restrained'.
    a : float | None
        Shear panel length / clear distance between transverse stiffeners.
        Required for 'stiffened' and 'flange_restrained'.
    section_type, bf, tf, tw :
        Parameters for Table D3 k_a when web_condition == 'flange_restrained'.

    Returns:
    tuple[float, float]
        (Vcr, kv)
    """

    Aw = d1 * t

    cond = web_condition.lower()
    if cond == "unreinforced":
        kv = 5.34
    elif cond == "stiffened":
        if a is None:
            raise ValueError("Parameter 'a' must be provided for stiffened webs.")
        ratio = a / d1
        if ratio < 1.0:
            kv = 4.00 + 5.34 / (ratio**2)
        else:
            kv = 5.34 + 4.00 / (ratio**2)
    elif cond == "flange_restrained":
        if a is None:
            raise ValueError(
                "Parameter 'a' must be provided for flange-restrained webs."
            )
        if section_type is None or bf is None:
            raise ValueError(
                "section_type and bf must be provided for flange-restrained webs."
            )
        ratio = a / d1
        # k_s
        if ratio < 1.0:
            ks = 4.0 + 5.34 / (ratio**2)
            kst = 5.34 / (ratio**2) + 2.31 / ratio - 3.44 + 8.39 * ratio
        else:
            ks = 5.34 + 4.0 / (ratio**2)
            kst = 8.98 + 5.61 / (ratio**2) - 1.99 / ratio

        ka = table_D3_kn(section_type, bf, d1, tf=tf, tw=tw)
        kv = ks + ka * (kst - ks)
    else:
        raise ValueError(
            "web_condition must be 'unreinforced', 'stiffened', or 'flange_restrained'."
        )

    Vcr = (np.pi**2 * E * Aw * kv) / (12.0 * (1.0 - nu**2) * (d1 / t) ** 2)
    return Vcr, kv


def combined_axial_compression_bending_7_2_4(Nc, Mbx, Mby, na, mbx, mby):
    phi_b = 0.9
    phi_c = 0.85
    unity = (na / (phi_c * Nc)) + (mbx / (phi_b * Mbx)) + (mby / (phi_b * Mby))
    if unity > 1:
        compliance = False
    else:
        compliance = True
    return compliance, unity


def combined_axial_tension_bending_7_2_5(Nt, Mbx, Mby, na, mtx, mty, Zx, Zy, fy):
    phi_b = 0.9
    phi_t = 0.9
    unity_1 = (mtx / (phi_b * Mbx)) + (mty / (phi_b * Mby)) - (na / (phi_t * Nt))
    Msxf = Zx * fy
    Msyf = Zy * fy
    unity_2 = (na / (phi_t * Nt)) + (mtx / (phi_b * Msxf)) + (mty / (phi_b * Msxf))

    max_unity = max(unity_1, unity_2)
    if max_unity > 1:
        compliance = False
    else:
        compliance = True
    return compliance, max_unity


def _finite(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number.")
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a finite number.") from None
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number.")
    return value


def _poisson_ratio(nu):
    nu = _finite(nu, "nu")
    if abs(nu) >= 1.0:
        raise ValueError("nu must have absolute value less than 1.")
    return nu


## Section 2.2: Effective widths for the Effective Width Method
def plate_buckling_stress_2_2_1_2(k, E, nu, t, b):
    """Clause 2.2.1.2 elastic plate buckling stress.

    fcr = k * pi^2 * E / (12 * (1 - nu^2)) * (t / b)^2
    """
    k = positive(k, "k")
    E = positive(E, "E")
    t = positive(t, "t")
    b = positive(b, "b")
    nu = _poisson_ratio(nu)
    return k * math.pi**2 * E / (12.0 * (1.0 - nu**2)) * (t / b) ** 2


def plate_slenderness_2_2_1_2(f_star, fcr):
    """Clause 2.2.1.2 plate slenderness lambda = sqrt(f* / fcr)."""
    f_star = positive(f_star, "f_star")
    fcr = positive(fcr, "fcr")
    return math.sqrt(f_star / fcr)


def effective_width_factor_2_2_1_2(slenderness):
    """Clause 2.2.1.2 effective-width factor rho.

    rho = 1 when lambda <= 0.673, otherwise (1 - 0.22 / lambda) / lambda.
    """
    slenderness = _finite(slenderness, "slenderness")
    if slenderness < 0.0:
        raise ValueError("slenderness must not be negative.")
    if slenderness <= 0.673:
        return 1.0
    rho = (1.0 - 0.22 / slenderness) / slenderness
    if rho > 1.0:
        return 1.0
    if rho < 0.0:
        raise ValueError("Effective width factor is negative.")
    return rho


def effective_width_2_2_1_2(b, t, f_star, k, E, nu):
    """Clause 2.2.1.2 effective width be = rho * b.

    Returns (be, rho, slenderness, fcr).
    """
    b = positive(b, "b")
    fcr = plate_buckling_stress_2_2_1_2(k, E, nu, t, b)
    slenderness = plate_slenderness_2_2_1_2(f_star, fcr)
    rho = effective_width_factor_2_2_1_2(slenderness)
    return rho * b, rho, slenderness, fcr


def web_buckling_coefficient_2_2_3_2(psi):
    """Clause 2.2.3.2 plate buckling coefficient for a stiffened web.

    k = 4 + 2(1 - psi)^3 + 2(1 - psi), with psi = f2 / f1 <= 1.
    """
    psi = _finite(psi, "psi")
    if psi > 1.0:
        raise ValueError("psi must not exceed 1. f1 is the compression edge.")
    one_minus = 1.0 - psi
    return 4.0 + 2.0 * one_minus**3 + 2.0 * one_minus


def web_effective_widths_2_2_3_2(h, t, f1, f2, E, nu):
    """Clause 2.2.3.2 effective widths of a stiffened web under a stress gradient.

    f1 is the compression-edge stress and f2 is the other edge. Compression is
    positive. Returns the retained widths, the ineffective compression width,
    and the plate slenderness values.
    """
    h = positive(h, "h")
    t = positive(t, "t")
    f1 = _finite(f1, "f1")
    f2 = _finite(f2, "f2")
    E = positive(E, "E")
    if f1 <= 0.0:
        raise ValueError("f1, the compression-edge stress, must be positive.")
    if f2 > f1:
        raise ValueError("f2 must not exceed f1. f1 is the compression edge.")
    psi = f2 / f1
    k = web_buckling_coefficient_2_2_3_2(psi)
    be, rho, slenderness, fcr = effective_width_2_2_1_2(h, t, f1, k, E, nu)
    be1 = be / (3.0 - psi)
    if psi <= -0.236:
        be2 = be / 2.0
    else:
        be2 = be - be1
    if f2 < 0.0:
        compression_depth = h / (1.0 - psi)
    else:
        compression_depth = h
    tension_depth = h - compression_depth
    ineffective_width = max(0.0, compression_depth - be1 - be2)
    return {
        "be": be,
        "be1": be1,
        "be2": be2,
        "compression_depth": compression_depth,
        "tension_depth": tension_depth,
        "ineffective_width": ineffective_width,
        "psi": psi,
        "k": k,
        "rho": rho,
        "slenderness": slenderness,
        "fcr": fcr,
    }


def section_moment_capacity_3_3_2_2(Ze, fy):
    """Clause 3.3.2.2 nominal section moment Ms = Ze * fy. Unfactored."""
    Ze = positive(Ze, "Ze")
    fy = positive(fy, "fy")
    return Ze * fy


def closed_box_lateral_buckling_3_3_3_2_2(Lb, Cb, fy, Zf, E, G, J, Iy):
    """Clause 3.3.3.2.2 closed-box limiting length and elastic buckling moment.

    lu = 0.36 * Cb * pi / (fy * Zf) * sqrt(E * G * J * Iy)
    Mo = Cb * pi / Lb * sqrt(E * G * J * Iy)

    Returns (lu, Mo, lambda_b, My).
    """
    Lb = positive(Lb, "Lb")
    Cb = positive(Cb, "Cb")
    fy = positive(fy, "fy")
    Zf = positive(Zf, "Zf")
    E = positive(E, "E")
    G = positive(G, "G")
    J = positive(J, "J")
    Iy = positive(Iy, "Iy")
    buckling_term = math.sqrt(E * G * J * Iy)
    My = Zf * fy
    lu = 0.36 * Cb * math.pi / (fy * Zf) * buckling_term
    Mo = Cb * math.pi / Lb * buckling_term
    lambda_b = math.sqrt(My / Mo)
    return lu, Mo, lambda_b, My


def critical_moment_3_3_3_2_1(My, Mo):
    """Clause 3.3.3.2.1 critical moment from lambda_b = sqrt(My / Mo).

    Mc = My when lambda_b <= 0.60.
    Mc = 1.11 * My * (1 - 10 * lambda_b^2 / 36) when 0.60 < lambda_b < 1.336.
    Mc = My / lambda_b^2 when lambda_b >= 1.336.
    Mc does not exceed My.

    Returns (Mc, lambda_b).
    """
    My = positive(My, "My")
    Mo = positive(Mo, "Mo")
    lambda_b = math.sqrt(My / Mo)
    if lambda_b <= 0.60:
        Mc = My
    elif lambda_b < 1.336:
        Mc = 1.11 * My * (1.0 - 10.0 * lambda_b**2 / 36.0)
    else:
        Mc = My / lambda_b**2
    if Mc > My:
        Mc = My
    return Mc, lambda_b


def web_shear_capacity_3_3_4_1(d1, tw, fy, E, kv):
    """Clause 3.3.4.1 nominal shear capacity of one web.

    Yielding: Vv = 0.64 * fy * d1 * tw when d1/tw <= sqrt(E*kv/fy).
    Inelastic: Vv = 0.64 * tw^2 * sqrt(E*kv*fy) up to 1.415 times that limit.
    Elastic: Vv = 0.905 * E * kv * tw^3 / d1 beyond it.
    """
    d1 = positive(d1, "d1")
    tw = positive(tw, "tw")
    fy = positive(fy, "fy")
    E = positive(E, "E")
    kv = positive(kv, "kv")
    slenderness = d1 / tw
    limit_1 = math.sqrt(E * kv / fy)
    limit_2 = 1.415 * limit_1
    if slenderness <= limit_1:
        Vv = 0.64 * fy * d1 * tw
    elif slenderness <= limit_2:
        Vv = 0.64 * tw**2 * math.sqrt(E * kv * fy)
    else:
        Vv = 0.905 * E * kv * tw**3 / d1
    if not math.isfinite(Vv) or Vv <= 0.0:
        raise ValueError("Web shear capacity is not positive.")
    return Vv


def combined_bending_and_shear_3_3_5(M_star, V_star, phi_b, Ms, phi_v, Vv):
    """Clause 3.3.5 combined bending and shear ratio.

    (M* / (phi_b * Ms))^2 + (V* / (phi_v * Vv))^2
    M* and V* are design-action magnitudes.
    """
    M_star = _finite(M_star, "M_star")
    V_star = _finite(V_star, "V_star")
    phi_b = positive(phi_b, "phi_b")
    Ms = positive(Ms, "Ms")
    phi_v = positive(phi_v, "phi_v")
    Vv = positive(Vv, "Vv")
    return (abs(M_star) / (phi_b * Ms)) ** 2 + (abs(V_star) / (phi_v * Vv)) ** 2


def flexural_buckling_stress_3_4_2(fy, E, le, r):
    """Clause 3.4.2 flexural buckling stress.

    foc = pi^2 * E / (le / r)^2
    lambda_c = sqrt(fy / foc)
    fn = fy * 0.658^(lambda_c^2) when lambda_c <= 1.5
    fn = 0.877 * fy / lambda_c^2 when lambda_c > 1.5

    Returns (fn, foc, lambda_c).
    """
    fy = positive(fy, "fy")
    E = positive(E, "E")
    le = positive(le, "le")
    r = positive(r, "r")
    foc = math.pi**2 * E / (le / r) ** 2
    lambda_c = math.sqrt(fy / foc)
    if lambda_c <= 1.5:
        fn = fy * (0.658 ** (lambda_c**2))
    else:
        fn = 0.877 * fy / lambda_c**2
    if not math.isfinite(fn) or fn <= 0.0:
        raise ValueError("Flexural buckling stress is not positive.")
    return fn, foc, lambda_c


def compression_member_capacity_3_4_1(Ae, fn):
    """Clause 3.4.1 nominal compression member capacity Nc = Ae * fn. Unfactored."""
    Ae = positive(Ae, "Ae")
    fn = positive(fn, "fn")
    return Ae * fn


def closed_box_uniform_compression_effective_area_2_2_1_2(
    gross_area, width, depth, thickness, f_star, E, nu
):
    """Effective area of a rectangular closed box in uniform compression.

    Flat widths are the outer width and depth minus two thicknesses, which is
    the sharp-corner flat. Both flanges and both webs are stiffened elements
    at k = 4. The ineffective flat area is removed from the supplied gross area,
    so corners and any extra interlocking material in that gross area stay.

    Returns (Ae, be_flange, be_web).
    """
    gross_area = positive(gross_area, "gross_area")
    width = positive(width, "width")
    depth = positive(depth, "depth")
    thickness = positive(thickness, "thickness")
    flange = width - 2.0 * thickness
    web = depth - 2.0 * thickness
    if flange <= 0.0 or web <= 0.0:
        raise ValueError(
            "Flat flange and web widths must be positive. "
            "width and depth must exceed twice the thickness."
        )
    be_flange, _, _, _ = effective_width_2_2_1_2(
        flange, thickness, f_star, 4.0, E, nu
    )
    be_web, _, _, _ = effective_width_2_2_1_2(web, thickness, f_star, 4.0, E, nu)
    lost = 2.0 * (flange - be_flange) * thickness + 2.0 * (web - be_web) * thickness
    area = gross_area - lost
    if not math.isfinite(area) or area <= 0.0:
        raise ValueError(
            f"Effective area {area} is not positive. Gross area {gross_area}, "
            f"ineffective area {lost}."
        )
    return area, be_flange, be_web
