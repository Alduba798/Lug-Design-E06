"""
AE2111-I WP4 - Solar array hinge attachment: sizing and optimisation (items 4.3 - 4.13)
=====================================================================================

ONE file for the whole group. Edit section 1 (INPUTS), run the file. It
    1. searches the design space (bolt size, rows, hole spacing, w/D1, pin size,
       material) and SIZES every candidate (t1, D1, t2, t3) from the reader checks,
    2. keeps the designs with every margin of safety >= 0 and ranks them by mass,
    3. prints the full step-by-step breakdown of the best design per material,
    4. saves the figures for the report in ./figures.

CONFIGURATION
    Two clevis fittings on ONE hinge axis. Each clevis = two ears (thickness t1)
    with gap h = b + 2c, where b = thickness of the array hinge tab and c = the
    clearance on each side. Each clevis sits on its own back-up plate, with one
    column of `rows` fasteners on each side of the clevis.

COORDINATES (reader Fig. 4.2)
    x : along the hinge (pin) axis        y : out of the wall        z : in the plate plane
    Origin O: hinge midpoint (on the pin axis, midway between the fittings).
    The plate / wall interface is at y = -y_pin (the pin is y_pin above the plate).

LOADS: per load case F = [Fx, Fy, Fz] [N] and M = [Mx, My, Mz] [N m] at O.

READER STEPS IMPLEMENTED
    4.1-4.2  loads at O, split over the two fittings by statics
    4.3      ear (lug) design with Bruhn D1.12 / D1.14 / D1.15 + oblique interaction
             (eq. 13), ear root bending (Fx, Fz >= 10 % P), pin shear and bending
    4.4      fastener pattern (bolt size, rows, spacing, edge distance)
    4.5-4.7  pattern c.g., in-plane fastener loads (eq. 4.2-4.4), bearing (eq. 4.5)
    4.8-4.9  out-of-plane fastener loads, pull-through of back-up plate and wall
    4.10     fastener selection (table), force ratio phi, bolt strength check
    4.11     thermal fastener loads (ESA eq. 6.3.21) added to bearing
    4.12     sizing / iteration: t1, t2, t3 are the minimum that passes, rounded
    EXTRA    back-up plate bending (the reader's load distribution assumes a rigid plate)
    4.13     material trade-off (two lug materials compared)

UNITS: SI inside the code (N, m, Pa, kg). Printouts in N, mm, MPa, g.
"""

import itertools
import math
import os
from dataclasses import dataclass, replace

import numpy as np


# =============================================================================
# 1. INPUTS   (everything marked PLACEHOLDER must be replaced by your values)
# =============================================================================

# ---- 4.1 loads at the hinge midpoint O, before safety factor ----
LOAD_CASES = {
    "launch": dict(F=[149.7987, 149.7987, 449.3961],       # [Fx, Fy, Fz]  N
                   M=[146.0, 146.0, 4.55e-6]),             # [Mx, My, Mz]  N m
    # "deployed": dict(F=[...], M=[...]),                  # add more cases here
}
SF = 1.2                     # safety factor on all loads            PLACEHOLDER - justify
RELEASED = ()                # moment components NOT carried by the fittings, e.g. ("Mz",)
                             # reader 4.1: assume the fittings DO carry Mx -> keep empty

# ---- array interface (fixed) ----
B_TAB = 0.010                # array hinge tab thickness b [m]
C_CLEAR = 0.001              # clearance each side of the tab c [m]
H_GAP = B_TAB + 2 * C_CLEAR  # ear gap h = b + 2c [m]
PLATE_GAP = 0.200            # clear gap between the two back-up plates [m]

# ---- detail geometry rules ----
FILLET = 0.002               # ear root fillet radius [m]
TOOL_GAP = 0.001             # washer edge -> fillet [m]
PIN_CLEAR = 0.002            # ear tip radius (w/2) + this = pin height above plate [m]
EDGE_FACTOR = 1.5            # edge distance e = 1.5 x hole diameter (reader 4.4)
T_MIN = 1.0e-3               # minimum practical thickness for t1, t2, t3 [m]  PLACEHOLDER
STOCK = 0.5e-3               # thicknesses are rounded UP to this step [m]
T3_BASELINE = 1.5e-3         # wall thickness from earlier WPs [m] (None if unknown) PLACEHOLDER

# ---- 4.11 temperatures from WP2 [deg C] ----
T_REF = 15.0                 # assembly temperature (reader suggestion)
T_PLATE = (-30.0, 80.0)      # min / max lug + back-up plate temperature  PLACEHOLDER (WP2)
T_WALL = (-30.0, 80.0)       # min / max wall temperature                 PLACEHOLDER (WP2)


@dataclass(frozen=True)
class Material:
    name: str
    F_ty: float          # tensile yield [Pa]
    F_tu: float          # tensile ultimate [Pa]
    F_bry: float         # bearing yield [Pa]
    E: float             # Young's modulus [Pa]
    alpha: float         # thermal expansion [1/K]
    rho: float           # density [kg/m^3]
    kt_curve: int = 1    # Bruhn Fig. D1.12 curve (Table D1.3) for this material/product form
    tau_y: float = None  # shear yield [Pa]; None -> F_ty / sqrt(3) (von Mises, reader 4.9)

    @property
    def tau(self):
        return self.tau_y if self.tau_y else self.F_ty / math.sqrt(3)


# ---- materials (PLACEHOLDER values - check against your data source, e.g. MMPDS) ----
AL7075 = Material("Al 7075-T6 plate", 503e6, 572e6, 758e6, 71.7e9, 23.4e-6, 2810, kt_curve=1)
TI64 = Material("Ti-6Al-4V", 880e6, 950e6, 1440e6, 114e9, 8.6e-6, 4430, kt_curve=1)
AL2024 = Material("Al 2024-T3", 345e6, 483e6, 641e6, 73.1e9, 23.2e-6, 2780, kt_curve=4)
A286 = Material("A286 steel", 655e6, 965e6, 1300e6, 201e9, 16.5e-6, 7940)

LUG_MATERIALS = [AL7075, TI64]   # ears + back-up plate: options for the 4.13 trade-off
WALL_MATERIAL = AL2024
PIN_MATERIAL = A286
BOLT_MATERIAL = A286


@dataclass(frozen=True)
class Bolt:
    name: str
    d: float          # nominal diameter (bearing uses this) [m]
    hole: float       # clearance hole, ISO 273 medium [m]
    washer: float     # washer OD, ISO 7089 (= Dfo for pull-through) [m]
    head: float       # socket head diameter, ISO 4762 [m]
    As: float         # tensile stress area [m^2]


BOLTS = [Bolt("M3", 3e-3, 3.4e-3, 7e-3, 5.5e-3, 5.03e-6),
         Bolt("M4", 4e-3, 4.5e-3, 9e-3, 7.0e-3, 8.78e-6),
         Bolt("M5", 5e-3, 5.5e-3, 10e-3, 8.5e-3, 14.2e-6),
         Bolt("M6", 6e-3, 6.6e-3, 12e-3, 10e-3, 20.1e-6),
         Bolt("M8", 8e-3, 9.0e-3, 16e-3, 13e-3, 36.6e-6)]

PIN_SIZES = [3e-3, 4e-3, 5e-3, 6e-3, 8e-3, 10e-3, 12e-3, 14e-3, 16e-3, 20e-3]

# ---- 4.12 design space searched ----
SEARCH = dict(
    material=LUG_MATERIALS,
    bolt=BOLTS,
    rows=[2, 3, 4, 5],              # fasteners per column (2 columns per fitting)
    pz_factor=[2.0, 2.5, 3.0],      # row spacing / D2 (reader: metal 2-3 D2)
    w_over_D=[2.0, 2.5, 3.0, 3.5],  # ear width / pin diameter
    pin_step=[0, 1],                # 0 = smallest pin that passes, 1 = one size up
)


# =============================================================================
# 2. BRUHN CURVES  (digitised from reader pages 16-17; accuracy ~ +-0.03)
# =============================================================================

# Fig. D1.12  K_t vs W/D (axially loaded lugs), curves of Table D1.3
_WD = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
KT_CURVES = {
    1: [1.00, 1.00, 0.98, 0.95, 0.93, 0.93, 0.91, 0.87, 0.77],
    2: [1.00, 0.98, 0.95, 0.92, 0.89, 0.86, 0.83, 0.80, 0.75],
    3: [1.00, 0.97, 0.93, 0.90, 0.86, 0.83, 0.80, 0.74, 0.72],
    4: [1.00, 0.95, 0.90, 0.86, 0.82, 0.78, 0.75, 0.72, 0.70],
}
# Fig. D1.14  K_bry vs e/D for t/D curves (all materials)
_ED = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0]
KBRY_CURVES = {
    0.06: [0.0, 0.50, 0.73, 0.82, 0.88, 0.96, 0.99, 1.00, 1.00],
    0.08: [0.0, 0.58, 0.85, 0.96, 1.03, 1.10, 1.12, 1.13, 1.13],
    0.10: [0.0, 0.60, 0.90, 1.03, 1.12, 1.20, 1.23, 1.24, 1.24],
    0.12: [0.0, 0.60, 0.93, 1.07, 1.17, 1.26, 1.30, 1.32, 1.32],
    0.15: [0.0, 0.60, 0.97, 1.14, 1.27, 1.35, 1.39, 1.41, 1.41],
    0.20: [0.0, 0.60, 1.00, 1.20, 1.33, 1.44, 1.48, 1.50, 1.50],
    0.30: [0.0, 0.60, 1.04, 1.30, 1.45, 1.57, 1.61, 1.63, 1.63],
    0.40: [0.0, 0.60, 1.04, 1.34, 1.48, 1.62, 1.68, 1.70, 1.70],
    0.60: [0.0, 0.60, 1.04, 1.34, 1.48, 1.64, 1.72, 1.75, 1.75],
}
# Fig. D1.15  curve 3: K_ty vs A_av/A_br (all aluminium and steel alloys)
_AA = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4]
KTY_CURVE3 = [0.0, 0.23, 0.46, 0.68, 0.86, 1.02, 1.16, 1.29]


def k_t(w_over_d, curve):
    return float(np.interp(w_over_d, _WD, KT_CURVES[curve]))


def k_bry(e_over_d, t_over_d):
    keys = sorted(KBRY_CURVES)
    vals = [np.interp(e_over_d, _ED, KBRY_CURVES[k]) for k in keys]
    return float(np.interp(min(t_over_d, keys[-1]), keys, vals))


def k_ty(aav_over_abr):
    return float(np.interp(aav_over_abr, _AA, KTY_CURVE3))


# =============================================================================
# 3. DESIGN + GEOMETRY
# =============================================================================

@dataclass(frozen=True)
class Design:
    mat: Material
    bolt: Bolt
    rows: int
    pz: float
    D1: float
    w: float
    t1: float
    t2: float
    t3: float


def geometry(d: Design):
    """All derived dimensions. Positions are measured from O (hinge midpoint)."""
    g = {}
    g["e"] = EDGE_FACTOR * d.bolt.hole                       # plate edge distance
    g["c"] = d.bolt.washer / 2 + FILLET + TOOL_GAP           # ear face -> hole centre
    g["a"] = H_GAP / 2 + d.t1 + g["c"]                       # clevis centre -> hole column
    g["px"] = 2 * g["a"]
    g["Lx"] = g["px"] + 2 * g["e"]
    g["Lz"] = max((d.rows - 1) * d.pz + 2 * g["e"], d.w + 2 * FILLET)
    g["s"] = PLATE_GAP + g["Lx"]                             # clevis centre-to-centre
    g["y_pin"] = d.w / 2 + PIN_CLEAR                         # pin height above plate
    zs = (np.arange(d.rows) - (d.rows - 1) / 2) * d.pz
    xs, zz, fit = [], [], []
    for k, xc in enumerate((-g["s"] / 2, g["s"] / 2)):
        for side in (-1, 1):
            for z in zs:
                xs.append(xc + side * g["a"]); zz.append(z); fit.append(k)
    g["hx"], g["hz"], g["hfit"] = np.array(xs), np.array(zz), np.array(fit)
    return g


# =============================================================================
# 4. LOADS  (4.1 - 4.2)
# =============================================================================

def case_loads(case):
    F = np.array(case["F"], float) * SF
    M = np.array(case["M"], float) * SF
    for i, n in enumerate(("Mx", "My", "Mz")):
        if n in RELEASED:
            M[i] = 0.0
    return F, M


def fitting_loads(F, M, s):
    """Pin load of each fitting (statics along the hinge axis, fittings at x = -+s/2).
    My -> opposite Fz,  Mz -> opposite Fy,  Fx and Mx shared equally."""
    out = []
    for xk in (-s / 2, s / 2):
        Fy = F[1] / 2 + M[2] * xk / (s**2 / 2)
        Fz = F[2] / 2 - M[1] * xk / (s**2 / 2)
        out.append(dict(Fx=F[0] / 2, Fy=Fy, Fz=Fz, Mx=M[0] / 2))
    return out


# =============================================================================
# 5. 4.3  EARS + PIN
# =============================================================================

def ear_checks(d: Design, g, fl):
    """One fitting load fl. Each ear takes half (reader 4.3, double lug)."""
    t, w, D = d.t1, d.w, d.D1
    m = d.mat
    Fx, Fy, Fz, Mx = fl["Fx"] / 2, fl["Fy"] / 2, fl["Fz"] / 2, fl["Mx"] / 2
    P = math.hypot(Fy, Fz)
    e = w / 2                                    # round-ended ear, hole at the centre
    A_t, A_br = (w - D) * t, D * t
    # Bruhn D1.12 / D1.14: axial (along ear = y)
    Kt = k_t(w / D, m.kt_curve)
    Kbry = k_bry(e / D, t / D)
    P_ax = min(Kt * A_t * m.F_ty, Kbry * A_br * m.F_ty)
    # Bruhn D1.15: transverse (z). Round ear: A1..A4 = (w - D)/2 t -> A_av/A_br = (w-D)/(2D)
    aav_abr = (w - D) / (2 * D)
    Kty = k_ty(aav_abr)
    P_tr = Kty * A_br * m.F_ty
    Ra, Rtr = abs(Fy) / P_ax, abs(Fz) / P_tr
    ms_bruhn = (Ra**1.6 + Rtr**1.6) ** -0.625 - 1 if (Ra + Rtr) > 0 else np.inf
    # root bending (reader 4.3: Fx, Fz at least 10 % of P)
    L = g["y_pin"]
    Fx_b, Fz_b = max(abs(Fx), 0.1 * P), max(abs(Fz), 0.1 * P)
    s_ax = abs(Fy) / (w * t)
    s_in = 6 * (Fz_b * L + abs(Mx)) / (t * w**2)
    s_out = 6 * (Fx_b * L) / (w * t**2)
    tau = math.hypot(Fx_b, Fz_b) / (w * t)
    s_vm = math.sqrt((s_ax + s_in + s_out) ** 2 + 3 * tau**2)
    # pin: double shear, bending over the tab (P of the whole fitting)
    P_fit = 2 * P
    A_pin = math.pi * D**2 / 4
    tau_pin = P_fit / (2 * A_pin)
    M_pin = P_fit / 2 * (t / 2 + C_CLEAR + B_TAB / 4)
    s_pin = 32 * M_pin / (math.pi * D**3)
    return dict(P_ear=P, Kt=Kt, Kbry=Kbry, Kty=Kty, aav_abr=aav_abr, P_ax=P_ax, P_tr=P_tr,
                Ra=Ra, Rtr=Rtr, s_ax=s_ax, s_in=s_in, s_out=s_out, tau=tau, s_vm=s_vm,
                tau_pin=tau_pin, s_pin=s_pin, M_pin=M_pin,
                MS={"lug Bruhn oblique (4.3)": ms_bruhn,
                    "lug root bending (4.3)": m.F_ty / s_vm - 1,
                    "pin shear": PIN_MATERIAL.tau / tau_pin - 1,
                    "pin bending": PIN_MATERIAL.F_ty / s_pin - 1})


# =============================================================================
# 6. 4.5 - 4.9  FASTENER LOADS (about the c.g. of all holes)
# =============================================================================

def fastener_loads(g, F, M):
    n = len(g["hx"])
    xcg, zcg = g["hx"].mean(), g["hz"].mean()                    # eq. 4.1 (equal holes)
    dx, dz = g["hx"] - xcg, g["hz"] - zcg
    r2 = dx**2 + dz**2
    # loads at O moved to the c.g. on the plate (y = -y_pin):  M_cg = M + (O - cg) x F
    Mcg = M + np.cross([-xcg, g["y_pin"], -zcg], F)
    k = Mcg[1] / r2.sum()                                          # eq. 4.4
    Px = F[0] / n + k * dz
    Pz = F[2] / n - k * dx
    P = np.hypot(Px, Pz)
    Fy = (F[1] / n
          + (Mcg[2] * dx / np.sum(dx**2) if np.any(dx) else 0)
          - (Mcg[0] * dz / np.sum(dz**2) if np.any(dz) else 0))   # 4.8
    return dict(xcg=xcg, zcg=zcg, Mcg=Mcg, r=np.sqrt(r2), Fx_n=F[0] / n, Fz_n=F[2] / n,
                F_My=np.abs(k) * np.sqrt(r2), Px=Px, Pz=Pz, P=P, Fy=Fy)


# =============================================================================
# 7. 4.10 - 4.11  FORCE RATIO + THERMAL
# =============================================================================

def force_ratio(d: Design):
    """phi = delta_a / (delta_a + delta_b) (reader 4.10). Attached parts: back-up plate
    + wall in series (reader eq. for delta_a). Bolt: head + grip + engaged thread
    (ESA 7.5.4 simplified: 0.4 d under head and in the nut)."""
    b = d.bolt
    ring = math.pi * (b.washer**2 - b.hole**2)
    da = 4 * d.t2 / (d.mat.E * ring) + 4 * d.t3 / (WALL_MATERIAL.E * ring)
    A_nom = math.pi * b.d**2 / 4
    db = (0.4 * b.d / A_nom + (d.t2 + d.t3) / A_nom + 0.4 * b.d / b.As) / BOLT_MATERIAL.E
    return da / (da + db)


def thermal_load(part: Material, temps, d: Design, phi):
    """ESA eq. 6.3.21: F_th = (alpha_c - alpha_b) dT E_b A_s (1 - phi), worst of min/max T."""
    return max(abs((part.alpha - BOLT_MATERIAL.alpha) * (T - T_REF)
                   * BOLT_MATERIAL.E * d.bolt.As * (1 - phi)) for T in temps)


# =============================================================================
# 8. EVALUATE A DESIGN  (all checks, all load cases)
# =============================================================================

def evaluate(d: Design):
    g = geometry(d)
    phi = force_ratio(d)
    Fth2 = thermal_load(d.mat, T_PLATE, d, phi)
    Fth3 = thermal_load(WALL_MATERIAL, T_WALL, d, phi)
    b = d.bolt
    ms, cases = {}, {}
    for name, case in LOAD_CASES.items():
        F, M = case_loads(case)
        fls = fitting_loads(F, M, g["s"])
        ears = [ear_checks(d, g, fl) for fl in fls]
        fa = fastener_loads(g, F, M)
        Pmax, Fymax = fa["P"].max(), np.abs(fa["Fy"]).max()
        A_bolt = math.pi * b.d**2 / 4
        sig_b = (Fymax + max(Fth2, Fth3)) / b.As
        tau_b = Pmax / A_bolt
        c_ms = {
            "back-up plate bearing (4.7)": d.mat.F_bry / (Pmax / (b.d * d.t2)) - 1,
            "back-up plate bearing + thermal (4.11)": d.mat.F_bry / ((Pmax + Fth2) / (b.d * d.t2)) - 1,
            "back-up plate pull-through (4.9)": d.mat.tau / (Fymax / (math.pi * b.washer * d.t2)) - 1,
            "wall bearing + thermal (4.11)": WALL_MATERIAL.F_bry / ((Pmax + Fth3) / (b.d * d.t3)) - 1,
            "wall pull-through (4.9)": WALL_MATERIAL.tau / (Fymax / (math.pi * b.washer * d.t3)) - 1,
            "back-up plate bending (rigid plate)": d.mat.F_ty / plate_bending(d, g, Fymax) - 1,
            "bolt tension + shear (4.10)": 1 / math.hypot(sig_b / BOLT_MATERIAL.F_ty,
                                                            tau_b / BOLT_MATERIAL.tau) - 1,
        }
        for e in ears:
            for k, v in e["MS"].items():
                c_ms[k] = min(v, c_ms.get(k, np.inf))
        for k, v in c_ms.items():
            ms[k] = min(v, ms.get(k, np.inf))
        cases[name] = dict(F=F, M=M, fittings=fls, ears=ears, fast=fa, Pmax=Pmax, Fymax=Fymax)
    return dict(design=d, geo=g, phi=phi, Fth2=Fth2, Fth3=Fth3, MS=ms, cases=cases,
                mass=mass(d, g), ok=min(ms.values()) >= 0)


def plate_bending(d: Design, g, Fy):
    """NOT in the reader. Eq. 4.2-4.8 assume a RIGID back-up plate. The out-of-plane
    bolt load Fy is carried from the bolt to the ear root by plate bending: cantilever
    of arm c (bolt centre -> ear face), width = row spacing pz (tributary width per bolt)."""
    b_eff = d.pz if d.rows > 1 else g["Lz"]
    return 6 * Fy * g["c"] / (b_eff * d.t2**2)


def mass(d: Design, g):
    """Approximate mass [kg] of both fittings: ears, plates, pins, bolts, wall doubler."""
    ear = d.t1 * (d.w * g["y_pin"] + math.pi * d.w**2 / 8 - math.pi * d.D1**2 / 4)
    n_per = 2 * d.rows
    plate = (g["Lx"] * g["Lz"] - n_per * math.pi * d.bolt.hole**2 / 4) * d.t2
    m_ears_plates = 2 * (2 * ear + plate) * d.mat.rho
    m_pins = 2 * math.pi * d.D1**2 / 4 * (H_GAP + 2 * d.t1 + 2 * d.D1) * PIN_MATERIAL.rho
    m_bolts = 2 * n_per * math.pi * d.bolt.d**2 / 4 * (d.t2 + d.t3 + 1.5 * d.bolt.d) * BOLT_MATERIAL.rho
    extra = d.t3 - T3_BASELINE if T3_BASELINE is not None else d.t3
    m_wall = 2 * max(0.0, extra) * g["Lx"] * g["Lz"] * WALL_MATERIAL.rho
    return dict(ears_plates=m_ears_plates, pins=m_pins, bolts=m_bolts, wall=m_wall,
                total=m_ears_plates + m_pins + m_bolts + m_wall)


# =============================================================================
# 9. SIZING  (4.12) - for one point of the design space
# =============================================================================

def _up(t):
    return max(T_MIN, math.ceil(t / STOCK - 1e-9) * STOCK)


def size(mat, bolt, rows, pz_factor, w_over_D, pin_step):
    """Smallest t1 / D1 / t2 / t3 that pass, for one discrete choice. None if impossible."""
    pz = pz_factor * bolt.d
    if pz < max(2 * bolt.hole, bolt.washer + 0.5e-3):     # holes / washers must not touch
        return None
    t1, D1 = T_MIN, PIN_SIZES[0]
    d = Design(mat, bolt, rows, pz, D1, w_over_D * D1, t1, T_MIN, T_MIN)
    for _ in range(6):                                      # fixed point: t1 <-> D1 <-> loads
        g = geometry(d)
        P_fit, Mpin_arm = 0.0, d.t1 / 2 + C_CLEAR + B_TAB / 4
        for case in LOAD_CASES.values():
            F, M = case_loads(case)
            for fl in fitting_loads(F, M, g["s"]):
                P_fit = max(P_fit, math.hypot(fl["Fy"], fl["Fz"]))
        D_sh = math.sqrt(2 * P_fit / (math.pi * PIN_MATERIAL.tau))
        D_bd = (32 * P_fit / 2 * Mpin_arm / (math.pi * PIN_MATERIAL.F_ty)) ** (1 / 3)
        ok = [D for D in PIN_SIZES if D >= max(D_sh, D_bd)]
        if len(ok) <= pin_step:
            return None
        D1 = ok[pin_step]
        d = replace(d, D1=D1, w=w_over_D * D1)
        t1 = _size_t1(d)
        if t1 is None:
            return None
        if math.isclose(t1, d.t1) and math.isclose(D1, d.D1):
            d = replace(d, t1=t1)
            break
        d = replace(d, t1=t1)
    # t2, t3: closed form, iterate a few times because phi (thermal) depends on them
    for _ in range(4):
        r = evaluate(d)
        need2 = need3 = T_MIN
        for c in r["cases"].values():
            P, Fy = c["Pmax"], c["Fymax"]
            g = r["geo"]
            b_eff = d.pz if d.rows > 1 else g["Lz"]
            need2 = max(need2, (P + r["Fth2"]) / (bolt.d * mat.F_bry),
                        Fy / (math.pi * bolt.washer * mat.tau),
                        math.sqrt(6 * Fy * g["c"] / (b_eff * mat.F_ty)))
            need3 = max(need3, (P + r["Fth3"]) / (bolt.d * WALL_MATERIAL.F_bry),
                        Fy / (math.pi * bolt.washer * WALL_MATERIAL.tau))
        t2, t3 = _up(need2), _up(need3)
        if math.isclose(t2, d.t2) and math.isclose(t3, d.t3):
            break
        d = replace(d, t2=t2, t3=t3)
    return evaluate(d)


def _ear_ms(d):
    g = geometry(d)
    worst = np.inf
    for case in LOAD_CASES.values():
        F, M = case_loads(case)
        for fl in fitting_loads(F, M, g["s"]):
            e = ear_checks(d, g, fl)["MS"]
            worst = min(worst, e["lug Bruhn oblique (4.3)"], e["lug root bending (4.3)"])
    return worst


def _size_t1(d, t_max=0.05):
    if _ear_ms(replace(d, t1=t_max)) < 0:
        return None
    lo, hi = T_MIN, t_max
    if _ear_ms(replace(d, t1=lo)) >= 0:
        return _up(lo)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if _ear_ms(replace(d, t1=mid)) >= 0 else (mid, hi)
    t = _up(hi)
    while _ear_ms(replace(d, t1=t)) < 0:
        t += STOCK
    return t


def optimise(verbose=True):
    results = []
    keys = list(SEARCH)
    for combo in itertools.product(*[SEARCH[k] for k in keys]):
        r = size(*combo)
        if r is not None:
            r["choice"] = dict(zip(keys, combo))
            results.append(r)
    feasible = [r for r in results if r["ok"]]
    feasible.sort(key=lambda r: r["mass"]["total"])
    best = {}
    for r in feasible:
        best.setdefault(r["design"].mat.name, r)
    if verbose:
        print(f"Design space: {len(results)} sized designs, {len(feasible)} with all MS >= 0")
    return feasible, best


# =============================================================================
# 10. REPORT PRINTOUT
# =============================================================================

def mm(x):
    return x * 1e3


def print_design(r):
    d, g = r["design"], r["geo"]
    print("\n" + "=" * 90)
    print(f"DESIGN: {d.mat.name} ears/plate, {d.bolt.name} bolts, {2*d.rows} per fitting"
          f"   mass = {r['mass']['total']*1e3:.1f} g")
    print("=" * 90)
    print("GEOMETRY [mm]")
    print(f"   h = b + 2c = {mm(B_TAB):.1f} + 2 x {mm(C_CLEAR):.1f} = {mm(H_GAP):.1f}")
    print(f"   ears: t1 = {mm(d.t1):.1f}, w = {mm(d.w):.1f}, D1 = {mm(d.D1):.0f}, "
          f"pin height = w/2 + {mm(PIN_CLEAR):.0f} = {mm(g['y_pin']):.1f}")
    print(f"   c = washer/2 + fillet + gap = {mm(d.bolt.washer/2):.1f} + {mm(FILLET):.1f} + "
          f"{mm(TOOL_GAP):.1f} = {mm(g['c']):.1f}")
    print(f"   a = h/2 + t1 + c = {mm(H_GAP/2):.1f} + {mm(d.t1):.1f} + {mm(g['c']):.1f} = {mm(g['a']):.1f}"
          f"   px = {mm(g['px']):.1f}   pz = {mm(d.pz):.1f}   e = {mm(g['e']):.2f}")
    base = f" (existing wall {mm(T3_BASELINE):.1f})" if T3_BASELINE else ""
    print(f"   plate {mm(g['Lx']):.1f} x {mm(g['Lz']):.1f}, t2 = {mm(d.t2):.1f};  wall t3 needed = {mm(d.t3):.1f}{base}"
          f";  fitting spacing s = {mm(PLATE_GAP):.0f} + {mm(g['Lx']):.1f} = {mm(g['s']):.1f}")
    for cname, c in r["cases"].items():
        F, M = c["F"], c["M"]
        print(f"\nLOAD CASE '{cname}' (x SF {SF}):  F = [{F[0]:.1f}, {F[1]:.1f}, {F[2]:.1f}] N"
              f"   M = [{M[0]:.2f}, {M[1]:.2f}, {M[2]:.3g}] N m")
        print("4.2 fitting loads [N, N m]")
        for k, fl in enumerate(c["fittings"]):
            print(f"   fitting {k}: Fx={fl['Fx']:.1f} Fy={fl['Fy']:.1f} Fz={fl['Fz']:.1f} Mx={fl['Mx']:.2f}")
        print("4.3 ears (per ear) and pin")
        for k, e in enumerate(c["ears"]):
            print(f"   fitting {k}: P_ear={e['P_ear']:.1f} N  Kt={e['Kt']:.2f} Kbry={e['Kbry']:.2f} "
                  f"Kty={e['Kty']:.2f} (Aav/Abr={e['aav_abr']:.2f})  Ra={e['Ra']:.3f} Rtr={e['Rtr']:.3f}")
            print(f"              root: axial {e['s_ax']/1e6:.1f}, in-plane bend {e['s_in']/1e6:.1f}, "
                  f"out-of-plane bend {e['s_out']/1e6:.1f}, shear {e['tau']/1e6:.1f} -> "
                  f"von Mises {e['s_vm']/1e6:.1f} MPa;  pin tau {e['tau_pin']/1e6:.1f}, "
                  f"sigma_b {e['s_pin']/1e6:.1f} MPa")
        fa = c["fast"]
        print(f"4.5-4.8 fasteners (cg x={mm(fa['xcg']):.1f}, z={mm(fa['zcg']):.1f} mm;  "
              f"Mcg = [{fa['Mcg'][0]:.2f}, {fa['Mcg'][1]:.2f}, {fa['Mcg'][2]:.2f}] N m)")
        print(f"   {'#':>3} {'x':>8} {'z':>6} {'r':>6} {'Fx/n':>7} {'Fz/n':>7} {'F_My':>7} "
              f"{'P_i':>7} {'F_y,i':>8}")
        for i in range(len(g["hx"])):
            print(f"   {i:3d} {mm(g['hx'][i]):8.2f} {mm(g['hz'][i]):6.1f} {mm(fa['r'][i]):6.1f} "
                  f"{fa['Fx_n']:7.1f} {fa['Fz_n']:7.1f} {fa['F_My'][i]:7.1f} {fa['P'][i]:7.1f} "
                  f"{fa['Fy'][i]:8.1f}")
        print(f"   P_max = {c['Pmax']:.1f} N   |F_y|max = {c['Fymax']:.1f} N")
    print(f"\n4.10 phi = {r['phi']:.3f}    4.11 thermal load per fastener: plate {r['Fth2']:.1f} N, "
          f"wall {r['Fth3']:.1f} N")
    print("4.12 MARGINS OF SAFETY")
    for k, v in sorted(r["MS"].items(), key=lambda kv: kv[1]):
        print(f"   {k:42s} {v:8.3f}{'   <-- governs' if v == min(r['MS'].values()) else ''}")
    m = r["mass"]
    print(f"MASS [g]: ears+plates {m['ears_plates']*1e3:.1f}, pins {m['pins']*1e3:.1f}, "
          f"bolts {m['bolts']*1e3:.1f}, wall doubler {m['wall']*1e3:.1f}  -> total {m['total']*1e3:.1f}")


def print_tradeoff(best):
    print("\n4.13 MATERIAL TRADE-OFF (best design per material)")
    print(f"   {'material':18s} {'bolt':>4} {'n':>3} {'t1':>5} {'w':>5} {'D1':>4} {'t2':>5} "
          f"{'t3':>5} {'mass [g]':>9} {'min MS':>7}  governing")
    for name, r in best.items():
        d = r["design"]
        gov = min(r["MS"], key=r["MS"].get)
        print(f"   {name:18s} {d.bolt.name:>4} {4*d.rows:3d} {mm(d.t1):5.1f} {mm(d.w):5.1f} "
              f"{mm(d.D1):4.0f} {mm(d.t2):5.1f} {mm(d.t3):5.1f} {r['mass']['total']*1e3:9.1f} "
              f"{min(r['MS'].values()):7.3f}  {gov}")


# =============================================================================
# 11. FIGURES FOR THE REPORT
# =============================================================================

C1, C2 = "#257de0", "#f47230"          # categorical slots 1-2 (blue, orange)
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"
STEEL, AL, TAB = "#b9b9b9", "#d9d9d9", "#9fd9c6"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def fig_geometry(r, path):
    """Dimensioned front view (x-y) and top view (x-z) of one fitting."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Circle, Wedge
    d, g = r["design"], r["geo"]
    k = 1e3
    a, h, t1, w, D1 = g["a"] * k, H_GAP * k, d.t1 * k, d.w * k, d.D1 * k
    Lx, Lz, t2, t3, yp, e = g["Lx"] * k, g["Lz"] * k, d.t2 * k, d.t3 * k, g["y_pin"] * k, g["e"] * k
    hole, wash = d.bolt.hole * k, d.bolt.washer * k
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))

    # front view: looking along -z, x horizontal, y up (plate at y=0)
    ax1.add_patch(Rectangle((-Lx / 2 - 6, -t2 - t3), Lx + 12, t3, fc=STEEL, ec=INK, lw=0.6))
    ax1.add_patch(Rectangle((-Lx / 2, -t2), Lx, t2, fc=AL, ec=INK, lw=0.6))
    for sgn in (-1, 1):
        x0 = sgn * (h / 2 + t1 / 2) - t1 / 2
        ax1.add_patch(Rectangle((x0, 0), t1, yp + w / 2, fc=AL, ec=INK, lw=0.6))
        xb = sgn * a
        ax1.add_patch(Rectangle((xb - d.bolt.d * k / 2, -t2 - t3 - 2), d.bolt.d * k,
                                t2 + t3 + 4, fc=STEEL, ec=INK, lw=0.5))
        ax1.add_patch(Rectangle((xb - wash / 2, 0), wash, 0.8, fc=STEEL, ec=INK, lw=0.5))
    ax1.add_patch(Rectangle((-B_TAB * k / 2, yp - w / 2), B_TAB * k, w + 8, fc=TAB, ec=INK, lw=0.6))
    ax1.add_patch(Rectangle((-h / 2 - t1 - 2, yp - D1 / 2), h + 2 * t1 + 4, D1, fc=STEEL, ec=INK, lw=0.6))
    top = yp + w / 2 + 12
    for x1, x2, lab, y in [(-h / 2, h / 2, f"h = {h:.0f}", top + 6),
                           (h / 2, h / 2 + t1, f"t1 = {t1:.1f}", top - 2),
                           (-a, a, f"px = {2*a:.1f}", top + 14)]:
        ax1.annotate("", (x1, y), (x2, y), arrowprops=dict(arrowstyle="<->", color=MUTED, lw=0.7))
        ax1.text((x1 + x2) / 2, y + 1.2, lab, ha="center", va="bottom", fontsize=8, color=INK)
    ax1.text(h / 2 + t1 + 3, yp, f"pin D1 = {D1:.0f}", fontsize=8, va="center", color=INK)
    xd = -h / 2 - t1 - 5
    ax1.annotate("", (xd, 0), (xd, yp), arrowprops=dict(arrowstyle="<->", color=MUTED, lw=0.7))
    ax1.text(xd - 1.5, yp / 2, f"pin height\n{yp:.1f}", ha="right", va="center", fontsize=8, color=INK)
    ax1.text(-Lx / 2 - 6, -t2 - t3 - 5, f"t2 = {t2:.1f}  (plate)    t3 = {t3:.1f}  (wall)",
             fontsize=8, va="top", color=INK)
    ax1.text(0, yp + w / 2 + 2, "tab", ha="center", fontsize=8, color=INK)
    ax1.set_title("Front view (along z)", fontsize=10, color=INK)
    ax1.set_xlim(-Lx / 2 - 10, Lx / 2 + 22)
    ax1.set_ylim(-t2 - t3 - 14, top + 24)

    # top view: x horizontal, z up
    ax2.add_patch(Rectangle((-Lx / 2, -Lz / 2), Lx, Lz, fc=AL, ec=INK, lw=0.6))
    for sgn in (-1, 1):
        x0 = sgn * (h / 2 + t1 / 2) - t1 / 2
        ax2.add_patch(Rectangle((x0, -w / 2), t1, w, fc="#bdbdbd", ec=INK, lw=0.6))
    zs = (np.arange(d.rows) - (d.rows - 1) / 2) * d.pz * k
    for sgn in (-1, 1):
        for z in zs:
            ax2.add_patch(Circle((sgn * a, z), wash / 2, fc="none", ec=MUTED, lw=0.5, ls="--"))
            ax2.add_patch(Circle((sgn * a, z), hole / 2, fc="white", ec=INK, lw=0.6))
    ax2.axhline(0, color=MUTED, lw=0.6, ls="-.")
    xw = h / 2 + t1 / 2
    ax2.text(-xw, w / 2 + 1, f"ear\nw = {w:.0f}", ha="center", va="bottom", fontsize=8, color=INK)
    ax2.annotate("", (a, -Lz / 2 - 3), (Lx / 2, -Lz / 2 - 3),
                 arrowprops=dict(arrowstyle="<->", color=MUTED, lw=0.7))
    ax2.text((a + Lx / 2) / 2, -Lz / 2 - 4.5, f"e = {e:.1f}", ha="center", va="top", fontsize=8)
    ax2.annotate("", (h / 2 + t1, Lz / 2 + 3), (a, Lz / 2 + 3),
                 arrowprops=dict(arrowstyle="<->", color=MUTED, lw=0.7))
    ax2.text((h / 2 + t1 + a) / 2, Lz / 2 + 4.5, f"c = {g['c']*k:.1f}", ha="center", fontsize=8)
    if d.rows > 1:
        ax2.annotate("", (-Lx / 2 - 3, zs[0]), (-Lx / 2 - 3, zs[1]),
                     arrowprops=dict(arrowstyle="<->", color=MUTED, lw=0.7))
        ax2.text(-Lx / 2 - 4.5, (zs[0] + zs[1]) / 2, f"pz = {d.pz*k:.1f}", ha="right",
                 va="center", fontsize=8)
    ax2.text(0, -Lz / 2 - 11, f"plate {Lx:.1f} x {Lz:.1f} mm, {d.bolt.name} with washers "
             f"(dashed)", ha="center", fontsize=8, color=INK)
    ax2.set_title("Top view of the back-up plate (along y)", fontsize=10, color=INK)
    ax2.set_xlim(-Lx / 2 - 22, Lx / 2 + 6)
    ax2.set_ylim(-Lz / 2 - 16, Lz / 2 + 10)
    for ax in (ax1, ax2):
        ax.set_aspect("equal")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def fig_inplane(r, path, case=None):
    """Plate view with in-plane load arrows on every fastener (4.6-4.7)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Circle
    d, g = r["design"], r["geo"]
    c = r["cases"][case or next(iter(r["cases"]))]
    fa, k = c["fast"], 1e3
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    scale = 0.35 * max(d.pz * k * max(d.rows - 1, 1), 10) / fa["P"].max()
    for ax, fit in zip(axes, (0, 1)):
        xc = (-1 if fit == 0 else 1) * g["s"] / 2 * k
        ax.add_patch(Rectangle((xc - g["Lx"] * k / 2, -g["Lz"] * k / 2), g["Lx"] * k, g["Lz"] * k,
                               fc="#f2f2f2", ec=MUTED, lw=0.6))
        for sgn in (-1, 1):
            x0 = xc + sgn * (H_GAP / 2 + d.t1 / 2) * k - d.t1 * k / 2
            ax.add_patch(Rectangle((x0, -d.w * k / 2), d.t1 * k, d.w * k, fc="#cfcfcf", ec=MUTED, lw=0.5))
        for i in np.where(g["hfit"] == fit)[0]:
            x, z = g["hx"][i] * k, g["hz"][i] * k
            ax.add_patch(Circle((x, z), d.bolt.hole * k / 2, fc="white", ec=INK, lw=0.6))
            ax.annotate("", (x + fa["Px"][i] * scale, z + fa["Pz"][i] * scale), (x, z),
                        arrowprops=dict(arrowstyle="-|>", color=C1, lw=1.6, mutation_scale=9))
            ax.text(x + 1.5, z - 1.2, f"{i}: {fa['P'][i]:.0f} N", fontsize=7, color=INK, va="top")
        ax.set_title(f"fitting {fit} (x = {xc:+.0f} mm)", fontsize=9, color=INK)
        ax.set_xlim(xc - g["Lx"] * k / 2 - 6, xc + g["Lx"] * k / 2 + 14)
        ax.set_ylim(-g["Lz"] * k / 2 - 8, g["Lz"] * k / 2 + 8)
        ax.set_aspect("equal")
        ax.set_xlabel("x [mm]", fontsize=9, color=MUTED)
        _style(ax)
    axes[0].set_ylabel("z [mm]", fontsize=9, color=MUTED)
    fig.suptitle(f"In-plane fastener loads P_i (eq. 4.2-4.4 about the common c.g.), "
                 f"P_max = {c['Pmax']:.0f} N", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def fig_fastener_bars(r, path, case=None):
    """In-plane P_i and out-of-plane F_y,i per fastener (two panels, shared x)."""
    import matplotlib.pyplot as plt
    c = r["cases"][case or next(iter(r["cases"]))]
    fa = c["fast"]
    n = np.arange(len(fa["P"]))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    a1.bar(n, fa["P"], color=C1, width=0.6)
    a1.set_ylabel("P_i  in-plane [N]", fontsize=9, color=MUTED)
    a1.set_title(f"Fastener loads per fastener, load case '{case or next(iter(r['cases']))}'",
                 fontsize=10, color=INK, loc="left")
    a2.bar(n, fa["Fy"], color=C1, width=0.6)
    a2.axhline(0, color=MUTED, lw=0.8)
    a2.set_ylabel("F_y,i  out-of-plane [N]\n(+ = pull-out)", fontsize=9, color=MUTED)
    a2.set_xlabel("fastener number", fontsize=9, color=MUTED)
    a2.set_xticks(n)
    for ax in (a1, a2):
        _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def fig_margins(best, path):
    """4.12 / 4.13: margin of safety per failure mode, best design of each material."""
    import matplotlib.pyplot as plt
    names = list(best)
    modes = sorted(next(iter(best.values()))["MS"])
    y = np.arange(len(modes))
    hgt = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(modes) + 1.4))
    for j, (name, col) in enumerate(zip(names, (C1, C2))):
        vals = [best[name]["MS"][m] for m in modes]
        shown = [min(v, 10) for v in vals]
        ax.barh(y + (j - (len(names) - 1) / 2) * hgt, shown, height=hgt * 0.9, color=col, label=name)
        for yy, v in zip(y + (j - (len(names) - 1) / 2) * hgt, vals):
            ax.text(min(v, 10) + 0.1, yy, f"{v:.2f}" if v < 10 else f"{v:.0f} >", va="center",
                    fontsize=7, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(modes, fontsize=8)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlim(-0.5, 11.5)
    ax.set_xlabel("margin of safety  (axis cut at 10)", fontsize=9, color=MUTED)
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    ax.set_title("Margins of safety of the lightest design per material", fontsize=10,
                 color=INK, loc="left")
    _style(ax)
    fig.subplots_adjust(left=0.36, right=0.97, top=0.92, bottom=0.2)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def fig_design_space(feasible, path):
    """4.12: mass of every passing design, by bolt size and material."""
    import matplotlib.pyplot as plt
    mats = list(dict.fromkeys(r["design"].mat.name for r in feasible))
    bnames = [b.name for b in BOLTS]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for j, (mname, col, mk) in enumerate(zip(mats, (C1, C2), ("o", "s"))):
        rs = [r for r in feasible if r["design"].mat.name == mname]
        xs = [bnames.index(r["design"].bolt.name) + (j - 0.5) * 0.25 + np.random.uniform(-0.06, 0.06)
              for r in rs]
        ax.scatter(xs, [r["mass"]["total"] * 1e3 for r in rs], s=14, color=col, marker=mk,
                   alpha=0.55, lw=0, label=mname)
        b = min(rs, key=lambda r: r["mass"]["total"])
        ax.scatter([bnames.index(b["design"].bolt.name) + (j - 0.5) * 0.25],
                   [b["mass"]["total"] * 1e3], s=70, facecolor="none", edgecolor=INK, lw=1.2)
    ax.set_xticks(range(len(bnames)))
    ax.set_xticklabels(bnames)
    ax.set_xlabel("bolt size", fontsize=9, color=MUTED)
    ax.set_ylabel("total attachment mass [g]", fontsize=9, color=MUTED)
    ax.set_title("Design space: every design with all MS >= 0 (circled = lightest)",
                 fontsize=10, color=INK, loc="left")
    ax.legend(fontsize=8, frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def fig_sensitivity(r, path):
    """How the governing margins change with t2 and t1 around the chosen design."""
    import matplotlib.pyplot as plt
    d = r["design"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, par, vals, lab in [(a1, "t2", np.arange(1, 6.01, 0.5) * 1e-3, "t2 [mm]"),
                               (a2, "t1", np.arange(1, 10.01, 0.5) * 1e-3, "t1 [mm]")]:
        res = [evaluate(replace(d, **{par: v}))["MS"] for v in vals]
        modes = [m for m in res[0] if (par == "t2" and ("plate" in m or "bolt" in m))
                 or (par == "t1" and ("lug" in m or "pin" in m))]
        for m, col in zip(modes, (C1, C2, "#00b894", "#f2a600", "#ee7fac")):
            ax.plot(vals * 1e3, [min(x[m], 20) for x in res], color=col, lw=2, label=m)
        ax.axvline(getattr(d, par) * 1e3, color=INK, lw=0.8, ls="--")
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xlabel(lab + "   (dashed = chosen)", fontsize=9, color=MUTED)
        ax.legend(fontsize=7, frameon=False)
        _style(ax)
    a1.set_ylabel("margin of safety (cut at 20)", fontsize=9, color=MUTED)
    fig.suptitle("Sensitivity of the margins to plate and ear thickness", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def fig_drawing(r, path):
    """Rough engineering drawing of one hinge fitting (clevis + back-up plate):
    first-angle projection - front view, left view (to the right), top view (below)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Circle, Arc, PathPatch
    from matplotlib.path import Path
    d, g = r["design"], r["geo"]
    k = 1e3
    a, h, t1, w, D1 = g["a"] * k, H_GAP * k, d.t1 * k, d.w * k, d.D1 * k
    Lx, Lz, t2, yp = g["Lx"] * k, g["Lz"] * k, d.t2 * k, g["y_pin"] * k
    e, hole, pz, fr = g["e"] * k, d.bolt.hole * k, d.pz * k, FILLET * k
    ytop = yp + w / 2
    zs = (np.arange(d.rows) - (d.rows - 1) / 2) * pz
    LW, THIN = 0.9, 0.45
    fig, ax = plt.subplots(figsize=(11.69, 8.27))

    def line(x, y, ls="-", lw=LW, c=INK):
        ax.plot(x, y, ls=ls, lw=lw, color=c, solid_capstyle="butt")

    def hidden(x, y):
        line(x, y, ls=(0, (3, 2)), lw=THIN)

    def centre(x, y):
        line(x, y, ls=(0, (8, 2, 1.5, 2)), lw=THIN, c=MUTED)

    def dim(p1, p2, off, text, vertical=False, txt_off=1.2):
        (x1, y1), (x2, y2) = p1, p2
        if not vertical:
            yd = off
            line([x1, x1], [y1, yd + np.sign(yd - y1) * 1], lw=THIN, c=MUTED)
            line([x2, x2], [y2, yd + np.sign(yd - y2) * 1], lw=THIN, c=MUTED)
            ax.annotate("", (x1, yd), (x2, yd), arrowprops=dict(arrowstyle="<|-|>", lw=THIN,
                        color=INK, mutation_scale=6, shrinkA=0, shrinkB=0))
            ax.text((x1 + x2) / 2, yd + txt_off, text, ha="center", va="bottom", fontsize=7)
        else:
            xd = off
            line([x1, xd + np.sign(xd - x1) * 1], [y1, y1], lw=THIN, c=MUTED)
            line([x2, xd + np.sign(xd - x2) * 1], [y2, y2], lw=THIN, c=MUTED)
            ax.annotate("", (xd, y1), (xd, y2), arrowprops=dict(arrowstyle="<|-|>", lw=THIN,
                        color=INK, mutation_scale=6, shrinkA=0, shrinkB=0))
            ax.text(xd - txt_off, (y1 + y2) / 2, text, ha="right", va="center", fontsize=7)

    # ---------------- FRONT VIEW (looking along z), origin = plate top centre ----------------
    ax.add_patch(Rectangle((-Lx / 2, -t2), Lx, t2, fc="none", ec=INK, lw=LW))
    for sg in (-1, 1):
        xi, xo = sg * h / 2, sg * (h / 2 + t1)
        line([xi, xi], [fr, ytop]); line([xo, xo], [fr, ytop]); line([xi, xo], [ytop, ytop])
        # root fillets
        for xs, side in ((xi, -sg), (xo, sg)):
            cx = xs + side * fr
            ang = (180, 270) if side > 0 else (270, 360)
            ax.add_patch(Arc((cx, fr), 2 * fr, 2 * fr, theta1=ang[0], theta2=ang[1], lw=LW, color=INK))
        # pin hole (hidden)
        hidden([min(xi, xo), max(xi, xo)], [yp - D1 / 2] * 2)
        hidden([min(xi, xo), max(xi, xo)], [yp + D1 / 2] * 2)
        # bolt holes (hidden) + centre lines
        for xb in (sg * a,):
            hidden([xb - hole / 2] * 2, [-t2, 0]); hidden([xb + hole / 2] * 2, [-t2, 0])
            centre([xb, xb], [-t2 - 2, 2])
    centre([-h / 2 - t1 - 3, h / 2 + t1 + 3], [yp, yp])
    centre([0, 0], [-t2 - 2, ytop + 3])
    ax.text(0, ytop + 22, "FRONT VIEW", ha="center", fontsize=8, weight="bold")
    dim((-h / 2, ytop), (h / 2, ytop), ytop + 5, f"h = {h:.0f}")
    dim((h / 2, ytop), (h / 2 + t1, ytop), ytop + 12, f"t1 = {t1:.1f}")
    dim((-h / 2 - t1, 0), (-h / 2 - t1, yp), -Lx / 2 - 4, f"{yp:.1f}", vertical=True)
    dim((-h / 2 - t1, 0), (-h / 2 - t1, ytop), -Lx / 2 - 13, f"{ytop:.1f}", vertical=True)
    dim((Lx / 2, -t2), (Lx / 2, 0), Lx / 2 + 6, "", vertical=True)
    ax.text(Lx / 2 + 7.5, -t2 / 2, f"t2 = {t2:.1f}", ha="left", va="center", fontsize=7)

    # ---------------- LEFT VIEW (looking along x), placed to the right ----------------
    X0 = Lx / 2 + 30 + Lz / 2
    ax.add_patch(Rectangle((X0 - Lz / 2, -t2), Lz, t2, fc="none", ec=INK, lw=LW))
    fa = np.linspace(1.5 * np.pi, 2 * np.pi, 12)          # left root fillet (concave)
    verts = [(X0 - w / 2 - fr + fr * np.cos(t), fr + fr * np.sin(t)) for t in fa]
    verts += [(X0 - w / 2, yp)]
    ang = np.linspace(np.pi, 0, 30)
    verts += [(X0 + w / 2 * np.cos(t), yp + w / 2 * np.sin(t)) for t in ang]
    fb = np.linspace(np.pi, 1.5 * np.pi, 12)              # right root fillet
    verts += [(X0 + w / 2 + fr + fr * np.cos(t), fr + fr * np.sin(t)) for t in fb]
    ax.add_patch(PathPatch(Path(verts), fc="none", ec=INK, lw=LW))
    ax.add_patch(Circle((X0, yp), D1 / 2, fc="none", ec=INK, lw=LW))
    centre([X0 - D1 / 2 - 3, X0 + D1 / 2 + 3], [yp, yp]); centre([X0, X0], [-t2 - 2, ytop + 3])
    for z in zs:
        hidden([X0 + z - hole / 2] * 2, [-t2, 0]); hidden([X0 + z + hole / 2] * 2, [-t2, 0])
    ax.text(X0, ytop + 22, "LEFT VIEW", ha="center", fontsize=8, weight="bold")
    dim((X0 - w / 2, yp), (X0 + w / 2, yp), ytop + 5, f"w = {w:.0f}  (R{w/2:.0f})")
    ax.annotate(f"Ø{D1:.0f} pin hole", (X0 + D1 / 2 * 0.7, yp + D1 / 2 * 0.7),
                (X0 + w / 2 + 4, yp + w / 2 + 2), fontsize=7,
                arrowprops=dict(arrowstyle="-", lw=THIN, color=INK))
    ax.annotate(f"R{fr:.0f} fillet", (X0 + w / 2 + fr * 0.3, fr * 0.3), (X0 + w / 2 + 5, -t2 - 6),
                fontsize=7, arrowprops=dict(arrowstyle="-", lw=THIN, color=INK))
    dim((X0 - Lz / 2, -t2), (X0 + Lz / 2, -t2), -t2 - 13, f"{Lz:.1f}")

    # ---------------- TOP VIEW (looking along -y), placed below ----------------
    Y0 = -t2 - 32 - Lz / 2
    ax.add_patch(Rectangle((-Lx / 2, Y0 - Lz / 2), Lx, Lz, fc="none", ec=INK, lw=LW))
    for sg in (-1, 1):
        x0 = sg * (h / 2 + t1 / 2) - t1 / 2
        ax.add_patch(Rectangle((x0, Y0 - w / 2), t1, w, fc="none", ec=INK, lw=LW))
        hidden([x0, x0 + t1], [Y0 - D1 / 2] * 2); hidden([x0, x0 + t1], [Y0 + D1 / 2] * 2)
        for z in zs:
            ax.add_patch(Circle((sg * a, Y0 + z), hole / 2, fc="none", ec=INK, lw=LW))
            centre([sg * a - hole / 2 - 1.5, sg * a + hole / 2 + 1.5], [Y0 + z] * 2)
        centre([sg * a] * 2, [Y0 - Lz / 2 - 2, Y0 + Lz / 2 + 2])
    centre([-Lx / 2 - 2, Lx / 2 + 2], [Y0, Y0])
    ax.text(0, Y0 - Lz / 2 - 30, "TOP VIEW", ha="center", fontsize=8, weight="bold")
    dim((-a, Y0 - Lz / 2), (a, Y0 - Lz / 2), Y0 - Lz / 2 - 6, f"px = {2*a:.1f}")
    dim((-Lx / 2, Y0 - Lz / 2), (Lx / 2, Y0 - Lz / 2), Y0 - Lz / 2 - 15, f"{Lx:.1f}")
    dim((a, Y0 + Lz / 2), (Lx / 2, Y0 + Lz / 2), Y0 + Lz / 2 + 4, f"{e:.1f}")
    if d.rows > 1:
        dim((-Lx / 2, Y0 + zs[0]), (-Lx / 2, Y0 + zs[1]), -Lx / 2 - 5, f"{pz:.1f}", vertical=True)
    dim((-Lx / 2, Y0 - Lz / 2), (-Lx / 2, Y0 + Lz / 2), -Lx / 2 - 16, f"{Lz:.1f}", vertical=True)
    n = 2 * d.rows
    ax.annotate(f"{n}x Ø{hole:.1f} thru\n({d.bolt.name} clearance)",
                (a + hole / 2 * 0.7, Y0 + zs[-1] + hole / 2 * 0.7), (Lx / 2 + 6, Y0 + Lz / 2 - 2),
                fontsize=7, arrowprops=dict(arrowstyle="-", lw=THIN, color=INK))

    # ---------------- TITLE BLOCK + NOTES ----------------
    bx, by, bw, bh = X0 - 8, Y0 - Lz / 2 - 32, 78, 40
    ax.add_patch(Rectangle((bx, by), bw, bh, fc="none", ec=INK, lw=LW))
    for yy in (by + 30, by + 22):
        line([bx, bx + bw], [yy, yy], lw=THIN)
    m = r["mass"]
    one_fitting = (m["ears_plates"]) / 2 * 1e3
    ax.text(bx + 2, by + 35, "HINGE FITTING (CLEVIS) - 2 REQUIRED", fontsize=8, weight="bold", va="center")
    ax.text(bx + 2, by + 26, f"Material: {d.mat.name}", fontsize=7, va="center")
    notes = [f"Fasteners: {n}x {d.bolt.name} ISO 4762 + ISO 7089 washer per fitting",
             f"Pin: Ø{D1:.0f} {PIN_MATERIAL.name}   Tab (array side): b = {B_TAB*k:.0f}",
             f"Mass: {one_fitting:.1f} g per fitting; {m['total']*1e3:.1f} g total (2 fittings, pins, bolts)",
             f"Lowest MS: {min(r['MS'].values()):.2f} ({min(r['MS'], key=r['MS'].get)})",
             "Dimensions in mm - first-angle projection - not to scale",
             "Rough drawing from WP4 sizing code; break sharp edges"]
    for i, t in enumerate(notes):
        ax.text(bx + 2, by + 19 - i * 3.3, t, fontsize=6.3, va="center")

    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-Lx / 2 - 26, bx + bw + 4)
    ax.set_ylim(by - 4, ytop + 28)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    fig.savefig(path.replace(".png", ".pdf"))
    plt.close(fig)


def make_figures(feasible, best, folder="figures"):
    os.makedirs(folder, exist_ok=True)
    for name, r in best.items():
        tag = name.split()[0].replace("-", "").lower()
        fig_geometry(r, f"{folder}/geometry_{tag}.png")
        fig_drawing(r, f"{folder}/drawing_{tag}.png")
        fig_inplane(r, f"{folder}/inplane_loads_{tag}.png")
        fig_fastener_bars(r, f"{folder}/fastener_loads_{tag}.png")
        fig_sensitivity(r, f"{folder}/sensitivity_{tag}.png")
    fig_margins(best, f"{folder}/margins_of_safety.png")
    fig_design_space(feasible, f"{folder}/design_space.png")
    print(f"\nfigures saved in ./{folder}")


# =============================================================================
# 12. RUN
# =============================================================================
if __name__ == "__main__":
    np.random.seed(0)
    feasible, best = optimise()
    for r in best.values():
        print_design(r)
    print_tradeoff(best)
    make_figures(feasible, best)