"""
=============================================================================
Temperature-Vacuum Swing Adsorption (TVSA) — Local Equilibrium (LE) Model
for Direct Air Capture of CO₂
=============================================================================

A one-dimensional, non-isothermal, dynamic packed-bed model for a four-step
TVSA cycle applied to Direct Air Capture (DAC) of CO₂ using zeolite sorbents
(Li-X or Na-X).

The Local Equilibrium (LE) formulation assumes that the solid-phase loading
is always at equilibrium with the local gas-phase concentration.  Mass-transfer
resistance is introduced through empirical kinetic correction factors applied
to the solid-phase accumulation term (dq/dt).

Governing equations (method of lines on normalised axial coordinate ζ = z/L):
  • Gas-phase mass balance with axial dispersion and convective transport
  • Solid-phase loading via chain-rule differentiation of the Sips isotherm
  • Gas-phase and column-wall energy balances

Adsorption equilibrium:
  Sips isotherm:  q = Q_s · (β·P)^n / [1 + (β·P)^n]

TVSA cycle steps:
  (1) Adsorption    — ambient air feed at atmospheric P and T
  (2) Evacuation    — instantaneous pressure/temperature transition (delay only)
  (3) Desorption    — release CO₂ at elevated T under partial vacuum
  (4) Repressurize  — restore pressure and cool bed (delay only)

Meteorological data (T, P) and CO₂ concentrations from ERA5 reanalysis
NetCDF files.

Numerical method:
  Spatial:  finite differences (central 2nd-order dispersion,
            backward 1st-order convection)
  Temporal: scipy.integrate.odeint (LSODA adaptive solver)
=============================================================================
"""

import math
import sys
import time
from dataclasses import dataclass
from enum import Enum, auto

import numpy as np
from scipy.integrate import odeint
from scipy.interpolate import interp1d
import netCDF4 as nc
import openpyxl

# =============================================================================
# Section 1 — Process-Step Enumeration
# =============================================================================

class StepType(Enum):
    ADSORPTION   = auto()
    EVACUATION   = auto()
    DESORPTION   = auto()
    REPRESSURIZE = auto()

# =============================================================================
# Section 2 — Parameter Structures
# =============================================================================

@dataclass
class ColumnParams:
    """Physical dimensions and transport parameters for the packed-bed column."""
    L: float        # Column length [m]
    D_i: float      # Inner diameter [m]
    D_o: float      # Outer diameter [m]
    eps: float      # Bed void fraction [-]
    u: float        # Superficial gas velocity [m/s]
    R: float        # Universal gas constant [Pa·m³/(mol·K)]

    @property
    def area(self) -> float:
        """Column cross-sectional area [m²]."""
        return math.pi * self.D_i ** 2 / 4.0

    @property
    def volume(self) -> float:
        """Total column volume [m³]."""
        return self.area * self.L

    @property
    def free_volume(self) -> float:
        """Void volume available for gas [m³]."""
        return self.volume * self.eps


@dataclass
class ThermalParams:
    """Thermal properties for gas, sorbent, and column wall.

    All thermal conductivities and heat transfer coefficients are in kW-based
    units to match the energy balance (kJ for energy, kW for power).
    """
    rho_g: float      # Gas (air) density [kg/m³]
    KL: float          # Effective axial thermal conductivity [kW/(m·K)]
    h_g: float         # Gas–wall heat transfer coefficient [kW/(m²·K)]
    U_out: float       # Outer-wall overall heat loss coefficient [kW/(m²·K)]
    Cp_s: float        # Sorbent specific heat capacity [kJ/(kg·K)]
    K_w: float         # Wall thermal conductivity [kW/(m·K)]
    rho_w: float       # Wall density [kg/m³]
    Cp_w: float        # Wall heat capacity [kJ/(kg·K)]
    DH_CO2: float      # Heat of adsorption for CO₂ [kJ/mol]
    DH_N2: float       # Heat of adsorption for N₂ [kJ/mol]


@dataclass
class GridParams:
    """Spatial discretisation parameters."""
    Nz: int            # Number of axial grid points
    dz: float          # Normalised grid spacing Δζ [-]
    z: np.ndarray      # Normalised axial coordinates ζ ∈ [0, 1]
    x: np.ndarray      # Physical axial coordinates z ∈ [0, L] [m]


# =============================================================================
# Section 3 — Sorbent Properties
# =============================================================================

SORBENT_DENSITY = {
    "Li-X": 590.0,   # [kg/m³]
    "Na-X": 600.0,   # [kg/m³]
}

def sorbent_density(sorbent: str) -> float:
    """Return particle density [kg/m³] for the selected sorbent."""
    return SORBENT_DENSITY[sorbent]


# =============================================================================
# Section 4 — Sips Isotherm
# =============================================================================

def _build_sips_interpolators(T_exp, qm_exp, beta_exp):
    """
    Build smoothed interpolation functions for Sips q_max and β parameters.

    Strategy: fit a higher-order spline to sparse experimental data, evaluate
    on a dense grid, then create a linear interpolator for robust extrapolation.
    """
    TT = np.linspace(200, 331, 132)  # Dense evaluation grid [K]

    qm_spline = interp1d(T_exp, qm_exp, kind='quadratic', fill_value='extrapolate')
    qm_dense = qm_spline(TT)
    qm_interp = interp1d(TT, qm_dense, kind='linear', fill_value='extrapolate')

    beta_spline = interp1d(T_exp, beta_exp, kind='cubic', fill_value='extrapolate')
    beta_dense = beta_spline(TT)
    beta_interp = interp1d(TT, beta_dense, kind='linear', fill_value='extrapolate')

    return qm_interp, beta_interp


# Experimental Sips isotherm data for CO₂ on Li-X zeolite
_LIX_CO2 = {
    "T":    np.array([215, 233, 253, 274, 293, 313, 331]),          # [K]
    "qm":   np.array([0.7, 0.59, 0.42, 0.3, 0.25, 0.2, 0.15]),    # [mol/kg]
    "beta": np.array([0.4, 0.2, 0.11, 0.05, 0.025, 0.016, 0.013]),  # [1/Pa]
}

# Experimental Sips isotherm data for CO₂ on Na-X zeolite
_NAX_CO2 = {
    "T":    np.array([215, 236, 254, 273, 293, 313, 331]),              # [K]
    "qm":   np.array([1.215, 0.96, 0.66, 0.42, 0.18, 0.085, 0.04]),   # [mol/kg]
    "beta": np.array([0.185, 0.098, 0.066, 0.035, 0.018, 0.008, 0.003]),  # [1/Pa]
}

# Pre-build interpolators (created once at import time)
_LIX_QM_INTERP, _LIX_BETA_INTERP = _build_sips_interpolators(
    _LIX_CO2["T"], _LIX_CO2["qm"], _LIX_CO2["beta"]
)
_NAX_QM_INTERP, _NAX_BETA_INTERP = _build_sips_interpolators(
    _NAX_CO2["T"], _NAX_CO2["qm"], _NAX_CO2["beta"]
)

# N₂ Sips parameters (temperature-independent, constant values)
_N2_PARAMS = {
    "Li-X": {"Q_s": 6.868,  "beta": 6.7936, "n": 0.3719},
    "Na-X": {"Q_s": 6.3134, "beta": 8.6964, "n": 0.5463},
}

# Default Sips heterogeneity exponent for CO₂
_CO2_SIPS_POWER = 0.4

# Floor values to prevent non-physical negative isotherm parameters
_QM_FLOOR   = 0.00079
_BETA_FLOOR = 0.000134


def sips_isotherm(sorbent: str, component: str, T: float, P: float):
    """
    Evaluate the Sips isotherm.

    Parameters
    ----------
    sorbent   : Sorbent name ("Li-X" or "Na-X").
    component : Gas species ("CO2" or "N2").
    T         : Temperature [K].
    P         : Partial pressure [Pa].

    Returns
    -------
    q     : Equilibrium loading [mol/kg].
    Q_s   : Saturation capacity [mol/kg].
    beta  : Sips affinity parameter [1/Pa].
    n     : Sips heterogeneity exponent [-].
    """
    if component == "CO2":
        n = _CO2_SIPS_POWER
        if sorbent == "Li-X":
            Q_s  = max(float(_LIX_QM_INTERP(T)),   _QM_FLOOR)
            beta = max(float(_LIX_BETA_INTERP(T)),  _BETA_FLOOR)
        else:  # Na-X
            Q_s  = max(float(_NAX_QM_INTERP(T)),    _QM_FLOOR)
            beta = max(float(_NAX_BETA_INTERP(T)),   _BETA_FLOOR)
    else:  # N2
        params = _N2_PARAMS[sorbent]
        Q_s  = params["Q_s"]
        beta = params["beta"]
        n    = params["n"]

    bP_n = (beta * P) ** n
    q = Q_s * bP_n / (1.0 + bP_n)

    return q, Q_s, beta, n


# =============================================================================
# Section 5 — Thermodynamic Property Functions
# =============================================================================
#
# All heat-capacity data from Engineering Toolbox:
#   CO₂: https://www.engineeringtoolbox.com/carbon-dioxide-d_974.html
#   Air: https://www.engineeringtoolbox.com/air-specific-heat-capacity-d_705.html

_T_CP_CO2 = np.array([
    175, 200, 225, 250, 275, 300, 325, 350, 375, 400,
    450, 500, 550, 600, 650, 700, 750, 800, 850, 900,
    950, 1000, 1050, 1100, 1150, 1200, 1250
])  # [K]

_CP_CO2_DATA = np.array([
    0.709, 0.735, 0.763, 0.791, 0.819, 0.846, 0.871, 0.895, 0.918, 0.939,
    0.978, 1.014, 1.046, 1.075, 1.102, 1.126, 1.148, 1.168, 1.187, 1.204,
    1.22, 1.234, 1.247, 1.259, 1.27, 1.28, 1.29
])  # [kJ/(kg·K)]

_T_AIR = np.array([
    81.61, 100, 120, 140, 160, 180, 200, 220, 240, 260,
    273.2, 280, 288.7, 300, 320, 340, 360, 380, 400, 500,
    600, 700, 800, 900, 1100, 1500, 1900
])  # [K]

_CP_AIR_DATA = np.array([
    1.089, 1.04, 1.022, 1.014, 1.011, 1.008, 1.007, 1.006, 1.006, 1.006,
    1.006, 1.006, 1.006, 1.006, 1.007, 1.009, 1.01, 1.012, 1.014, 1.03,
    1.051, 1.075, 1.099, 1.121, 1.159, 1.21, 1.241
])  # [kJ/(kg·K)]

_CV_AIR_DATA = np.array([
    0.75, 0.728, 0.7225, 0.7184, 0.7172, 0.7166, 0.7163, 0.7163, 0.7164,
    0.7168, 0.7171, 0.7173, 0.7175, 0.718, 0.7192, 0.7206, 0.7223, 0.7243,
    0.7266, 0.7424, 0.7641, 0.7877, 0.8117, 0.8338, 0.8716, 0.923, 0.9535
])  # [kJ/(kg·K)]

# Build quadratic interpolators (created once at import time)
_cp_co2_interp = interp1d(_T_CP_CO2, _CP_CO2_DATA, kind='quadratic',
                           fill_value='extrapolate')
_cp_air_interp = interp1d(_T_AIR, _CP_AIR_DATA, kind='quadratic',
                           fill_value='extrapolate')
_cv_air_interp = interp1d(_T_AIR, _CV_AIR_DATA, kind='quadratic',
                           fill_value='extrapolate')


def cp_co2(T: float) -> float:
    """CO₂ isobaric specific heat capacity [kJ/(kg·K)] at temperature T [K]."""
    return float(_cp_co2_interp(T))


def cp_air(T: float) -> float:
    """Dry-air isobaric specific heat capacity [kJ/(kg·K)] at temperature T [K]."""
    return float(_cp_air_interp(T))


def cv_air(T: float) -> float:
    """Dry-air isochoric specific heat capacity [kJ/(kg·K)] at temperature T [K]."""
    return float(_cv_air_interp(T))


# Isosteric heats of adsorption [kJ/mol]
_DH_TABLE = {
    ("Li-X", "CO2"): 51.0,
    ("Na-X", "CO2"): 45.0,
}

def heat_of_adsorption(sorbent: str, component: str) -> float:
    """Return isosteric heat of adsorption [kJ/mol]."""
    return _DH_TABLE[(sorbent, component)]


# =============================================================================
# Section 6 — PDE Right-Hand-Side Functions (Method of Lines)
# =============================================================================

def adsorption_rhs(y, t, col, th, grid, rho_p, c_in, T_in, T_out, sorbent,
                   De_CO2, De_N2):
    """
    Adsorption-step ODE right-hand side (Local Equilibrium model).

    State layout (4·Nz):  c₁ | c₂ | Tg | Tw

    The solid-phase loading rate dq/dt is obtained by implicit differentiation
    of the Sips isotherm via the chain rule:

        dq/dt = (∂q*/∂c) · dc/dt

    A kinetic correction factor (0.0001) is applied to dq/dt to introduce
    finite mass-transfer resistance in the LE formulation.

    Parameters
    ----------
    y       : State vector [c₁, c₂, Tg, Tw] flattened.
    t       : Current time [s].
    col     : ColumnParams instance.
    th      : ThermalParams instance.
    grid    : GridParams instance.
    rho_p   : Particle density [kg/m³].
    c_in    : Feed concentrations [CO₂, N₂] [mol/m³].
    T_in    : Gas inlet temperature [K].
    T_out   : Wall boundary temperature [K].
    sorbent : Sorbent name ("Li-X" or "Na-X").
    De_CO2  : CO₂ axial dispersion coefficient [m²/s].
    De_N2   : N₂ axial dispersion coefficient [m²/s].
    """
    Nz  = grid.Nz
    dz  = grid.dz
    L   = col.L
    eps = col.eps
    u   = col.u
    R   = col.R

    dydt = np.zeros_like(y)

    c1 = y[:Nz].copy()
    c2 = y[Nz:2*Nz].copy()
    Tg = y[2*Nz:3*Nz].copy()
    Tw = y[3*Nz:].copy()

    # Dirichlet inlet BCs
    c1[0] = c_in[0];  c2[0] = c_in[1]
    Tg[0] = T_in;     Tw[0] = T_out

    # Zero-gradient (Neumann) outlet BCs
    c1[-1] = c1[-2];  c2[-1] = c2[-2]
    Tg[-1] = Tg[-2];  Tw[-1] = Tw[-2]

    for i in range(1, Nz - 1):
        # First-order backward differences (convective terms)
        dc1dz = (c1[i] - c1[i-1]) / dz
        dc2dz = (c2[i] - c2[i-1]) / dz
        dTgdz = (Tg[i] - Tg[i-1]) / dz

        # Second-order central differences (dispersive/conductive terms)
        dc1dz2 = (c1[i+1] - 2*c1[i] + c1[i-1]) / dz**2
        dc2dz2 = (c2[i+1] - 2*c2[i] + c2[i-1]) / dz**2
        dTgdz2 = (Tg[i+1] - 2*Tg[i] + Tg[i-1]) / dz**2
        dTwdz2 = (Tw[i+1] - 2*Tw[i] + Tw[i-1]) / dz**2

        # Floor concentrations to avoid log/power domain errors
        c1[i] = max(c1[i], 1e-16)
        c2[i] = max(c2[i], 1e-16)

        # --- CO₂ mass balance ---
        P1 = c1[i] * R * Tg[i]                 # Partial pressure [Pa]
        _, Q_s1, beta1, n1 = sips_isotherm(sorbent, "CO2", Tg[i], P1)
        beta1_adj = beta1 / 101.325             # Unit adjustment for LE derivative

        # ∂q*/∂c via chain rule: dq/dc = ρ_p(1−ε)/ε × d(Sips)/d(c·R·T) × R·T
        dqdc1 = (rho_p * (1 - eps) / eps) * (
            n1 * beta1_adj * R * Tg[i] * Q_s1
            * (beta1_adj * c1[i] * R * Tg[i]) ** (n1 - 1)
            / (1 + (beta1_adj * c1[i] * R * Tg[i]) ** n1) ** 2
        )
        dc1dt = (eps * De_CO2 * dc1dz2 / L**2 - u * dc1dz / L) / (eps + dqdc1)
        dq1dt = dqdc1 * dc1dt * 0.0001         # Kinetic correction factor (adsorption)

        # --- N₂ mass balance ---
        P2 = c2[i] * R * Tg[i]
        _, Q_s2, beta2, n2 = sips_isotherm(sorbent, "N2", Tg[i], P2)
        beta2_adj = beta2 / 101.325
        dqdc2 = (rho_p * (1 - eps) / eps) * (
            n2 * beta2_adj * R * Tg[i] * Q_s2
            * (beta2_adj * c2[i] * R * Tg[i]) ** (n2 - 1)
            / (1 + (beta2_adj * c2[i] * R * Tg[i]) ** n2) ** 2
        )
        dc2dt = (eps * De_N2 * dc2dz2 / L**2 - u * dc2dz / L) / (eps + dqdc2)
        dq2dt = dqdc2 * dc2dt * 0.0001

        # --- Gas-phase energy balance ---
        dTgdt = -(
            th.rho_g * cp_air(Tg[i]) * u * dTgdz / L
            - th.KL * dTgdz2 / L**2
            - rho_p * (th.DH_CO2 * dq1dt + th.DH_N2 * dq2dt)
            + 4 * th.h_g * (Tg[i] - Tw[i]) / col.D_i
        ) / ((1 - eps) * th.rho_g * cv_air(Tg[i]) + eps * rho_p * th.Cp_s)

        # --- Wall energy balance ---
        dTwdt = (
            th.K_w * dTwdz2 / (th.rho_w * th.Cp_w)
            + th.h_g * (Tg[i] - Tw[i]) / L
            - th.U_out * (Tw[i] - T_in) / L
        )

        dydt[i]          = dc1dt
        dydt[Nz + i]     = dc2dt
        dydt[2*Nz + i]   = dTgdt
        dydt[3*Nz + i]   = dTwdt

    return dydt


def desorption_rhs(y, t, col, th, grid, rho_p, c_in, T_des, T_out, sorbent,
                   De_CO2, De_N2):
    """
    Desorption-step ODE right-hand side (Local Equilibrium model).

    State layout (4·Nz):  c₁ | c₂ | Tg | Tw

    Identical structure to adsorption_rhs but with a 10× larger kinetic
    correction factor (0.001) to model faster desorption at elevated T.
    """
    Nz  = grid.Nz
    dz  = grid.dz
    L   = col.L
    eps = col.eps
    u   = col.u
    R   = col.R

    dydt = np.zeros_like(y)

    c1 = y[:Nz].copy()
    c2 = y[Nz:2*Nz].copy()
    Tg = y[2*Nz:3*Nz].copy()
    Tw = y[3*Nz:].copy()

    c1[0] = c_in[0];  c2[0] = c_in[1]
    Tg[0] = T_des;    Tw[0] = T_out
    c1[-1] = c1[-2];  c2[-1] = c2[-2]
    Tg[-1] = Tg[-2];  Tw[-1] = Tw[-2]

    for i in range(1, Nz - 1):
        dc1dz  = (c1[i] - c1[i-1]) / dz
        dc2dz  = (c2[i] - c2[i-1]) / dz
        dTgdz  = (Tg[i] - Tg[i-1]) / dz

        dc1dz2 = (c1[i+1] - 2*c1[i] + c1[i-1]) / dz**2
        dc2dz2 = (c2[i+1] - 2*c2[i] + c2[i-1]) / dz**2
        dTgdz2 = (Tg[i+1] - 2*Tg[i] + Tg[i-1]) / dz**2
        dTwdz2 = (Tw[i+1] - 2*Tw[i] + Tw[i-1]) / dz**2

        c1[i] = max(c1[i], 1e-16)
        c2[i] = max(c2[i], 1e-16)

        # --- CO₂ ---
        P1 = c1[i] * R * Tg[i]
        _, Q_s1, beta1, n1 = sips_isotherm(sorbent, "CO2", Tg[i], P1)
        beta1_adj = beta1 / 101.325
        dqdc1 = (rho_p * (1 - eps) / eps) * (
            n1 * beta1_adj * R * Tg[i] * Q_s1
            * (beta1_adj * c1[i] * R * Tg[i]) ** (n1 - 1)
            / (1 + (beta1_adj * c1[i] * R * Tg[i]) ** n1) ** 2
        )
        dc1dt = (eps * De_CO2 * dc1dz2 / L**2 - u * dc1dz / L) / (eps + dqdc1)
        dq1dt = dqdc1 * dc1dt * 0.001          # Kinetic correction (desorption, 10× faster)

        # --- N₂ ---
        P2 = c2[i] * R * Tg[i]
        _, Q_s2, beta2, n2 = sips_isotherm(sorbent, "N2", Tg[i], P2)
        beta2_adj = beta2 / 101.325
        dqdc2 = (rho_p * (1 - eps) / eps) * (
            n2 * beta2_adj * R * Tg[i] * Q_s2
            * (beta2_adj * c2[i] * R * Tg[i]) ** (n2 - 1)
            / (1 + (beta2_adj * c2[i] * R * Tg[i]) ** n2) ** 2
        )
        dc2dt = (eps * De_N2 * dc2dz2 / L**2 - u * dc2dz / L) / (eps + dqdc2)
        dq2dt = dqdc2 * dc2dt * 0.001

        # --- Energy balances ---
        dTgdt = -(
            th.rho_g * cp_air(Tg[i]) * u * dTgdz / L
            - th.KL * dTgdz2 / L**2
            - rho_p * (th.DH_CO2 * dq1dt + th.DH_N2 * dq2dt)
            + 4 * th.h_g * (Tg[i] - Tw[i]) / col.D_i
        ) / ((1 - eps) * th.rho_g * cv_air(Tg[i]) + eps * rho_p * th.Cp_s)

        dTwdt = (
            th.K_w * dTwdz2 / (th.rho_w * th.Cp_w)
            + th.h_g * (Tg[i] - Tw[i]) / L
            - th.U_out * (Tw[i] - T_des) / L
        )

        dydt[i]          = dc1dt
        dydt[Nz + i]     = dc2dt
        dydt[2*Nz + i]   = dTgdt
        dydt[3*Nz + i]   = dTwdt

    return dydt


# =============================================================================
# Section 7 — ERA5 Data Loading
# =============================================================================

def load_era5_data(co2_path: str, air_path: str,
                   co2_idx=(19, 32), air_idx=(59, 97)):
    """
    Load ERA5 reanalysis data for CO₂ concentration and meteorological fields.

    Parameters
    ----------
    co2_path : Path to ERA5 NetCDF file containing total column CO₂.
    air_path : Path to ERA5 NetCDF file containing t2m and sp variables.
    co2_idx  : (lat, lon) grid indices in the CO₂ file for the target location.
    air_idx  : (lat, lon) grid indices in the meteorology file.

    Returns
    -------
    co2_conc : np.ndarray — CO₂ molar concentration [mol/m³] (time-sorted).
    T_amb    : np.ndarray — 2 m air temperature [K].
    P_amb    : np.ndarray — Surface pressure [Pa].
    """
    co2_ds = nc.Dataset(co2_path, 'r')
    co2_raw   = co2_ds.variables['tcco2'][:, co2_idx[0], co2_idx[1]]
    time_data = co2_ds.variables['time'][:]

    # Sort by time to ensure monotonicity
    sort_idx  = np.argsort(time_data)
    co2_sorted = co2_raw[sort_idx]

    # Convert to molar concentration: × ρ_air [kg/m³] / M_CO₂ [mg/mol]
    co2_conc = co2_sorted * 1.1839 / 44010

    air_ds = nc.Dataset(air_path, 'r')
    T_amb = air_ds.variables['t2m'][:, air_idx[0], air_idx[1]]   # [K]
    P_amb = air_ds.variables['sp'][:, air_idx[0], air_idx[1]]    # [Pa]

    return co2_conc, T_amb, P_amb


# =============================================================================
# Section 8 — Helper Functions
# =============================================================================

def extract_solution(sol: np.ndarray, Nz: int):
    """Unpack ODE solution matrix into (c₁, c₂, Tg, Tw) component arrays."""
    return sol[:, :Nz], sol[:, Nz:2*Nz], sol[:, 2*Nz:3*Nz], sol[:, 3*Nz:]


def apply_bc(c1, c2, Tg, Tw, c_in, T_gas_in, T_wall_in):
    """Apply Dirichlet inlet and zero-gradient outlet BCs to solution arrays."""
    c1[:, 0]  = c_in[0];   c1[:, -1] = c1[:, -2]
    c2[:, 0]  = c_in[1];   c2[:, -1] = c2[:, -2]
    Tg[:, 0]  = T_gas_in;  Tg[:, -1] = Tg[:, -2]
    Tw[:, 0]  = T_wall_in; Tw[:, -1] = Tw[:, -2]


def write_profiles_to_sheets(sheets, c1, c2, Tg, Tw, time_idx, col_num):
    """
    Write spatial profiles at a given time index to four Excel sheets.

    Returns the next available column number.
    """
    sheet1, sheet2, sheet3, sheet4 = sheets
    for row_i, val in enumerate(c1[time_idx, :], start=1):
        sheet1.cell(row=row_i, column=col_num, value=float(val))
    for row_i, val in enumerate(c2[time_idx, :], start=1):
        sheet2.cell(row=row_i, column=col_num, value=float(val))
    for row_i, val in enumerate(Tg[time_idx, :], start=1):
        sheet3.cell(row=row_i, column=col_num, value=float(val))
    for row_i, val in enumerate(Tw[time_idx, :], start=1):
        sheet4.cell(row=row_i, column=col_num, value=float(val))
    return col_num + 1


# =============================================================================
# Section 9 — Instantiate Parameters
# =============================================================================

SORBENT = "Li-X"                         # Options: "Li-X", "Na-X"

col = ColumnParams(
    L   = 2.5,                           # Column length [m]
    D_i = 1.0,                           # Inner diameter [m]
    D_o = 1.1,                           # Outer diameter [m]
    eps = 0.48,                          # Bed void fraction [-]
    u   = 2.5,                           # Superficial velocity [m/s] (= 1 × L)
    R   = 8.314,                         # Gas constant [Pa·m³/(mol·K)]
)

th = ThermalParams(
    rho_g  = 1.1839,                     # Gas (air) density [kg/m³]
    KL     = 0.0000257,                  # Effective axial thermal conductivity [kW/(m·K)]
    h_g    = 0.075,                      # Gas–wall heat transfer coefficient [kW/(m²·K)]
    U_out  = 0.212,                      # Outer-wall heat loss coefficient [kW/(m²·K)]
    Cp_s   = 0.8925,                     # Sorbent heat capacity [kJ/(kg·K)]
    K_w    = 0.0016,                     # Wall thermal conductivity [kW/(m·K)]
    rho_w  = 2050.0,                     # Wall density [kg/m³]
    Cp_w   = 0.840,                      # Wall heat capacity [kJ/(kg·K)]
    DH_CO2 = heat_of_adsorption(SORBENT, "CO2"),  # [kJ/mol]
    DH_N2  = 21.070,                     # Heat of adsorption for N₂ [kJ/mol]
)

Nz = 21                                 # Number of axial grid points
z  = np.linspace(0, 1, Nz)
grid = GridParams(
    Nz = Nz,
    dz = z[1] - z[0],                   # Normalised grid spacing Δζ
    z  = z,                              # Normalised coordinates ζ ∈ [0,1]
    x  = col.L * z,                      # Physical coordinates z ∈ [0, L] [m]
)

rho_p = sorbent_density(SORBENT)         # Particle density [kg/m³]

# Effective axial dispersion coefficients [m²/s]
DE_CO2 = 1e-5
DE_N2  = 1e-5

# Sorbent mass scaling from reference experiment
VOLUME_BASE    = 1.9634954084936207      # Reference column volume [m³]
M_SORBENT_BASE = 1378.0                 # Reference sorbent mass [kg]
M_SORBENT      = M_SORBENT_BASE * col.volume / VOLUME_BASE  # Scaled mass [kg]

# Desorption conditions
T_DES = 473.0                            # Desorption temperature [K] (200 °C)

# Step durations
EVAC_TIME       = 300                    # Evacuation step duration [s]
REPRESSURE_TIME = 300                    # Repressurisation step duration [s]
CALC_WINDOW     = 600                    # ODE integration window per iteration [s]
NT              = CALC_WINDOW * 10 + 1   # Number of time points per window

# ERA5 data reading intervals
READ_TEMP = 3600                         # Temperature/pressure update interval [s] (hourly)
READ_CO2  = 10800                        # CO₂ concentration update interval [s] (3-hourly)

# Total simulation duration
TOTAL_DAYS = 7
TOTAL_TIME = TOTAL_DAYS * 24 * 3600     # [s]

# Compression parameters
P_OUT_COMPRESSION = 8.0                  # Outlet compression pressure [bar]
GAMMA             = 1.28                 # Ratio of specific heats for compression [-]

# Clean-bed initial conditions
C0_CLEAN = [0.0, 0.0]                   # Initial gas concentrations [mol/m³]
C_IN_DES = [0.0, 0.0]                   # Desorption purge inlet concentrations [mol/m³]


# =============================================================================
# Section 10 — Load ERA5 Data
# =============================================================================

CO2_PATH = ("/your_path/file_name.nc")
AIR_PATH = ("/your_path/file_name.nc")

co2_conc, A_T, A_P = load_era5_data(CO2_PATH, AIR_PATH)


# =============================================================================
# Section 11 — Derived Initial Conditions
# =============================================================================

T_in_0  = A_T[0]                        # Initial ambient temperature [K]
P_in_0  = A_P[0]                        # Initial ambient pressure [Pa]
T_out_0 = A_T[0]                        # Outside wall temperature [K]

Pin_atm = P_in_0 / 101325.0             # Ambient pressure in [atm]

# Initial feed concentrations
c_co2_0 = co2_conc[0]                   # CO₂ concentration [mol/m³]
y1_0    = c_co2_0 * col.R * T_in_0 / P_in_0   # CO₂ mole fraction [-]
c_n2_0  = (1 - y1_0) * P_in_0 / (col.R * T_in_0)  # N₂ concentration [mol/m³]
c_in_ads = [c_co2_0, c_n2_0]

# Pressure-energy terms
delta_P_atm  = Pin_atm - 0.2            # Evacuation pressure drop [atm]

# Depressurisation energy: ΔP × V_column, converted to [kJ]
dec_pressure_energy = col.volume * delta_P_atm * 101.325   # [kJ]

# Compression energy (isentropic work model), converted to [kJ]
inc_pressure_energy = (
    0.1 * col.volume * (P_OUT_COMPRESSION / Pin_atm) ** ((GAMMA - 1) / GAMMA)
    - 0.1 * col.volume * (P_OUT_COMPRESSION / Pin_atm)
) * 101.325  # [kJ]


# =============================================================================
# Section 12 — Output Preparation (Excel)
# =============================================================================

workbook = openpyxl.Workbook()
sheet0 = workbook.active
sheet1 = workbook.create_sheet("CO2_Concentration")
sheet2 = workbook.create_sheet("N2_Concentration")
sheet3 = workbook.create_sheet("Inside_Temperature")
sheet4 = workbook.create_sheet("Wall_Temperature")
sheet5 = workbook.create_sheet("Adsorbed_amount")
sheet6 = workbook.create_sheet("Energy")

profile_sheets = (sheet1, sheet2, sheet3, sheet4)

# Headers for adsorbed-amount sheet
sheet5.cell(row=1, column=1, value='t_process [s]')
sheet5.cell(row=1, column=2, value='total_CO2 [kg]')
sheet5.cell(row=1, column=3, value='kg CO2 per cycle')

# Headers for energy sheet
energy_headers = [
    'P,T,C_CO2',
    'Adsorbed amount [kg]',
    'Ads cycle time [s]',
    'Des cycle time [s]',
    'Total Energy [kJ]',
    'inc_temp_energy [kJ]',
    'inc_pressure_energy [kJ]',
    'dec_temp_energy [kJ]',
    'dec_pressure_energy [kJ]',
]
for j, hdr in enumerate(energy_headers, start=1):
    sheet6.cell(row=1, column=j, value=hdr)


# =============================================================================
# Section 13 — Main TVSA Cycle Simulation
# =============================================================================

tic = time.time()

# Initial condition vector: [c₁, c₂, Tg, Tw]
IC = np.concatenate([
    np.full(Nz, C0_CLEAN[0]),           # c₁ = 0  (clean bed)
    np.full(Nz, C0_CLEAN[1]),           # c₂ = 0  (clean bed)
    np.full(Nz, T_out_0),               # Tg = ambient T
    np.full(Nz, T_out_0),               # Tw = ambient T
])
IC_restart = None                        # Stored IC for convergence-loop restart

# Cycle-tracking state
step      = StepType.ADSORPTION
t_process = 0.0                          # Cumulative elapsed time [s]
CYCLE     = 0.0                          # Cycle counter (4 steps = 1 full cycle)

# Cumulative CO₂ capture
Total_CO2 = 0.0

# Excel row/column counters
column_num = 1                           # Profile column index
cycle_num  = 2                           # Energy sheet row index
row_num    = 2                           # Adsorbed-amount sheet row index

# Saved variables between steps
ads_d = -1                               # Adsorption breakthrough time index
des_d = -1                               # Desorption completion time index
Total_CO2_0 = 0.0                        # Loading from last adsorption cycle
c1 = Tg = Tw = None                      # Solution arrays (shared between steps)
inc_temp_energy = 0.0                    # Heating energy for current cycle
T_ads_current = T_in_0                   # Current ambient temperature

while t_process < TOTAL_TIME:

    # ── Look up ambient conditions ────────────────────────────────────────
    i_co2  = int(t_process // READ_CO2)
    i_temp = int(t_process // READ_TEMP)

    T_ads_current = A_T[i_temp]          # Current ambient temperature [K]
    c_in_ads = [co2_conc[i_co2], c_n2_0]

    # ══════════════════════════════════════════════════════════════════════
    # STEP 1 — ADSORPTION
    # ══════════════════════════════════════════════════════════════════════
    if step == StepType.ADSORPTION:

        i_time = t_process
        err = 1.0
        Total_CO2_prev = 0.0

        # Running averages for ambient-condition logging
        avg_T     = 0.0
        avg_CO2   = 0.0
        avg_P     = 0.0
        avg_count = 0

        # Outer convergence loop: iterate until total CO₂ loading stabilises
        while err > 1e-3:

            # Update ambient fields at prescribed intervals
            if i_time % READ_CO2 == 0:
                nco2 = int(i_time / READ_CO2)
                c_in_ads = [co2_conc[nco2], c_n2_0]

            if i_time % READ_TEMP == 0:
                nTemp = int(i_time / READ_TEMP)
                T_ads_current = A_T[nTemp]

            t_step = np.linspace(i_time, i_time + CALC_WINDOW, NT)

            sol = odeint(
                adsorption_rhs, IC, t_step,
                args=(col, th, grid, rho_p, c_in_ads, T_ads_current,
                      T_out_0, SORBENT, DE_CO2, DE_N2)
            )

            c1, c2, Tg, Tw = extract_solution(sol, Nz)
            apply_bc(c1, c2, Tg, Tw, c_in_ads, T_in_0, T_out_0)

            # Accumulate ambient averages
            avg_T   += T_ads_current
            avg_CO2 += co2_conc[int(i_time // READ_CO2)] * 44010 / 1.1839  # → ppm
            avg_P   += A_P[int(i_time // READ_TEMP)]
            avg_count += 1

            # Breakthrough detection: c_out / c_in > threshold
            ads_d = -1
            for j in range(len(t_step)):
                if c1[j, -2] / c_in_ads[0] > 0.995:  # 99.5% breakthrough
                    tout  = t_step[j]
                    ads_d = j
                    break

            if ads_d == -1:
                # Not yet saturated — advance and continue
                IC = np.concatenate([c1[-1,:], c2[-1,:], Tg[-1,:], Tw[-1,:]])
                i_time += CALC_WINDOW

            else:
                # Column saturated — check loading convergence
                IC = np.concatenate([c1[ads_d,:], c2[ads_d,:],
                                     Tg[ads_d,:], Tw[ads_d,:]])

                # Compute average solid-phase CO₂ loading at breakthrough
                q_CO2 = np.array([
                    sips_isotherm(SORBENT, "CO2", Tg[ads_d, k],
                                  c1[ads_d, k] * col.R * Tg[ads_d, k])[0]
                    for k in range(Nz)
                ])
                Total_CO2_0 = np.mean(q_CO2)

                err = abs(Total_CO2_0 - Total_CO2_prev)
                Total_CO2_prev = Total_CO2_0

                if err > 1e-3:
                    # Convergence not reached — restart adsorption from cycle start
                    if CYCLE < 1:
                        IC = np.concatenate([
                            np.full(Nz, C0_CLEAN[0]),
                            np.full(Nz, C0_CLEAN[1]),
                            np.full(Nz, T_out_0),
                            np.full(Nz, T_out_0),
                        ])
                    else:
                        IC = IC_restart.copy()
                    i_time = t_process
                    ads_d = -1

                else:
                    # Converged — record results and transition
                    ads_time = tout - t_process

                    value_str = str([
                        avg_P / avg_count,
                        avg_T / avg_count,
                        avg_CO2 / avg_count,
                    ])
                    sheet6.cell(row=cycle_num, column=1, value=value_str)
                    sheet6.cell(row=cycle_num, column=2, value=Total_CO2_0)
                    sheet6.cell(row=cycle_num, column=3, value=ads_time)

                    column_num = write_profiles_to_sheets(
                        profile_sheets, c1, c2, Tg, Tw, ads_d, column_num
                    )

                    Total_CO2 += Total_CO2_0
                    Q_total_kg = Total_CO2 * 44.01 * M_SORBENT / 1000  # [kg]

                    sheet5.cell(row=row_num, column=1, value=t_process)
                    sheet5.cell(row=row_num, column=2, value=Q_total_kg)
                    sheet5.cell(row=row_num, column=3,
                                value=Total_CO2_0 * 44.01 * M_SORBENT / 1000)
                    row_num += 1

                    t_process = tout
                    step = StepType.EVACUATION
                    CYCLE += 0.25       # 4 steps per cycle → each = 0.25

    # ══════════════════════════════════════════════════════════════════════
    # STEP 2 — EVACUATION (heating, no mass transfer)
    # ══════════════════════════════════════════════════════════════════════
    elif step == StepType.EVACUATION:

        T_avg_ads = np.mean(Tg[ads_d, :])

        # Thermal energy to heat sorbent + adsorbed CO₂ from T_avg to T_des [kJ]
        inc_temp_energy = (
            (Total_CO2_0 * cp_co2(T_DES) + M_SORBENT * th.Cp_s)
            * (T_DES - T_avg_ads)
        )

        sheet6.cell(row=cycle_num, column=6, value=inc_temp_energy)
        sheet6.cell(row=cycle_num, column=9, value=dec_pressure_energy)

        t_process += EVAC_TIME
        step = StepType.DESORPTION
        CYCLE += 0.25

    # ══════════════════════════════════════════════════════════════════════
    # STEP 3 — DESORPTION (release CO₂ at elevated T)
    # ══════════════════════════════════════════════════════════════════════
    elif step == StepType.DESORPTION:

        i_time = t_process

        while step == StepType.DESORPTION:

            Q_total_kg = Total_CO2 * 44.01 * M_SORBENT / 1000

            sheet5.cell(row=row_num, column=1, value=t_process)
            sheet5.cell(row=row_num, column=2, value=Q_total_kg)
            sheet5.cell(row=row_num, column=3,
                        value=Total_CO2_0 * 44.01 * M_SORBENT / 1000)
            row_num += 1

            t_step = np.linspace(i_time, i_time + CALC_WINDOW, NT)

            sol = odeint(
                desorption_rhs, IC, t_step,
                args=(col, th, grid, rho_p, C_IN_DES, T_DES,
                      T_out_0, SORBENT, DE_CO2, DE_N2)
            )

            c1, c2, Tg, Tw = extract_solution(sol, Nz)
            # Post-solve BCs: inlet set to adsorption feed for comparison ratio
            apply_bc(c1, c2, Tg, Tw, c_in_ads, T_DES, T_out_0)

            # Desorption completion: c_out / c_in_ads < threshold
            des_d = -1
            for j in range(len(t_step)):
                if c1[j, -2] / c_in_ads[0] < 0.005:  # 0.5% of ads feed
                    tout  = t_step[j]
                    des_d = j
                    break

            if des_d == -1:
                # Not yet complete — advance
                IC = np.concatenate([c1[-1,:], c2[-1,:], Tg[-1,:], Tw[-1,:]])
                i_time += CALC_WINDOW
            else:
                # Desorption complete
                des_time = tout - t_process
                sheet6.cell(row=cycle_num, column=4, value=des_time)

                # Reset temperature to ambient for repressurisation
                IC = np.concatenate([
                    c1[des_d, :], c2[des_d, :],
                    np.full(Nz, T_in_0),
                    np.full(Nz, T_in_0),
                ])
                IC_restart = IC.copy()

                column_num = write_profiles_to_sheets(
                    profile_sheets, c1, c2, Tg, Tw, des_d, column_num
                )

                step = StepType.REPRESSURIZE
                t_process = tout
                CYCLE += 0.25

    # ══════════════════════════════════════════════════════════════════════
    # STEP 4 — REPRESSURIZE (cool bed, restore pressure)
    # ══════════════════════════════════════════════════════════════════════
    elif step == StepType.REPRESSURIZE:

        T_avg_des = np.mean(Tg[des_d, :])

        # Recoverable thermal energy from cooling sorbent [kJ]
        dec_temp_energy = M_SORBENT * th.Cp_s * (T_avg_des - T_ads_current)

        E_total = (abs(inc_temp_energy) + abs(inc_pressure_energy)
                   + abs(dec_temp_energy) + abs(dec_pressure_energy))

        sheet6.cell(row=cycle_num, column=5, value=E_total)
        sheet6.cell(row=cycle_num, column=7, value=inc_pressure_energy)
        sheet6.cell(row=cycle_num, column=8, value=dec_temp_energy)

        cycle_num += 1
        t_process += REPRESSURE_TIME
        step = StepType.ADSORPTION
        CYCLE += 0.25

    # Progress display
    progress = t_process / TOTAL_TIME * 100
    day_cal  = t_process / 86400.0       # 86400 = seconds per day
    sys.stdout.write(
        f"\rProgress: {progress:.4f}%, {step.name}, "
        f"Day= {day_cal:.2f}, CYCLE = {CYCLE:.2f}"
    )
    sys.stdout.flush()


# =============================================================================
# Section 14 — Export Results
# =============================================================================

print()  # Newline after progress bar

workbook.save("output_LE.xlsx")

toc = time.time()
print("=" * 50)
print(f"Total calculation time: {(toc - tic) / 60:.2f} min")
print("=" * 50)

