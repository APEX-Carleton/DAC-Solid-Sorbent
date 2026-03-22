# =============================================================================
# Temperature-Vacuum Swing Adsorption (TVSA) Model for Direct Air CO₂ Capture
# =============================================================================
#
# A one-dimensional, non-isothermal, dynamic packed-bed model for a four-step
# TVSA cycle applied to Direct Air Capture (DAC) of CO₂.
#
# Governing equations (method of lines on a normalised axial coordinate ζ=z/L):
#   • Gas-phase mass balance with axial dispersion and convective transport
#   • Solid-phase kinetics via the Linear Driving Force (LDF) approximation
#   • Gas/solid and column-wall energy balances
#
# Adsorption equilibrium (selectable):
#   1. Single-component Langmuir
#   2. Extended (multi-component) Langmuir
#   3. Ideal Adsorbed Solution Theory (IAST) with Langmuir kernels
#
# TVSA cycle steps:
#   (1) Adsorption   — ambient air feed at atmospheric P and T
#   (2) Evacuation    — heat bed to T_des; no mass transfer (pressure reduced)
#   (3) Desorption    — release CO₂ under vacuum at elevated T
#   (4) Repressurize  — cool bed back to ambient T; restore pressure
#
# Meteorological forcing (T, Td, P) and CO₂ concentrations are read from
# ERA5 reanalysis NetCDF files.
#
# Numerical method:
#   Spatial:  finite differences (central 2nd-order, backward 1st-order)
#   Temporal: DifferentialEquations.jl — QNDF (adsorption/heat) and
#             KenCarp4 (desorption)
# =============================================================================

using DifferentialEquations
using Plots
using XLSX
using DataFrames
using Statistics
using NetCDF
using NCDatasets

# =============================================================================
# Section 1 — Process-Step Enumeration
# =============================================================================

@enum StepType ADSORPTION EVACUATION DESORPTION REPRESSURIZE

# =============================================================================
# Section 2 — Generic Piecewise-Linear Interpolation with Damped Extrapolation
# =============================================================================
#
# All temperature-dependent Langmuir parameters (K_LDF, q_max, β) share the
# same interpolation logic.  A single generic function replaces six copies.

"""
    IsothermTable(T, Y, damp_lo, damp_hi, floor_val)

Immutable container for tabulated isotherm parameter data and extrapolation
control.  `damp_lo` / `damp_hi` ∈ (0,1] scale the boundary slope during
extrapolation; `floor_val` prevents non-physical negative values.
"""
struct IsothermTable
    T::Vector{Float64}
    Y::Vector{Float64}
    damp_lo::Float64
    damp_hi::Float64
    floor_val::Float64
end

"""
    interpolate(tbl::IsothermTable, T_query) → Float64

Evaluate a single temperature point against the piecewise-linear table.
Uses damped boundary slopes for extrapolation beyond the tabulated range.
"""
function interpolate(tbl::IsothermTable, T_query::Real)::Float64
    T, Y = tbl.T, tbl.Y
    n = length(T)

    if T_query < T[1]
        slope = (Y[2] - Y[1]) / (T[2] - T[1])
        return max(Y[1] + tbl.damp_lo * slope * (T_query - T[1]), tbl.floor_val)
    elseif T_query > T[end]
        slope = (Y[end] - Y[end-1]) / (T[end] - T[end-1])
        return max(Y[end] + tbl.damp_hi * slope * (T_query - T[end]), tbl.floor_val)
    else
        idx = searchsortedfirst(T, T_query) - 1
        idx = clamp(idx, 1, n - 1)
        t0, t1 = T[idx], T[idx+1]
        return Y[idx] + (Y[idx+1] - Y[idx]) * (T_query - t0) / (t1 - t0)
    end
end

# ── Tabulated isotherm data for zeolite 13X ──────────────────────────────────

const T_CO2       = [215.15, 236.15, 254.15, 273.15, 293.15, 313.15, 331.15]  # Tabulated temperatures [K] for CO₂ isotherms
const T_H2O_short = [273.15, 298.15, 323.15, 348.15, 373.15]                 # Tabulated temperatures [K] for H₂O q_max & β
const T_H2O_long  = [215.15, 255.15, 273.15, 298.15, 310.15, 323.15, 348.15, # Tabulated temperatures [K] for H₂O K_LDF
                      360.15, 373.15, 400.15, 473.15]

# K_LDF for CO₂ [1/s]
const K_CO2_TBL = IsothermTable(T_CO2,
    [0.0023, 0.0025, 0.005, 0.008, 0.014, 0.031, 0.061],  # K values [1/s]
    1.0,   # damp_lo  — lower extrapolation slope factor
    1.0,   # damp_hi  — upper extrapolation slope factor
    0.0)   # floor    — minimum allowed value

# q_max for CO₂ [mol/kg]
const QM_CO2_TBL = IsothermTable(T_CO2,
    [16.95, 14.32, 10.45, 7.64, 5.03, 3.25, 2.42],        # q_max values [mol/kg]
    0.7,   # damp_lo  — 70% of boundary slope for extrapolation below range
    0.3,   # damp_hi  — 30% of boundary slope for extrapolation above range
    0.01)  # floor    — minimum allowed value [mol/kg]

# β (Langmuir affinity) for CO₂ [1/kPa]
const BETA_CO2_TBL = IsothermTable(T_CO2,
    [16.05, 12.35, 9.26, 6.65, 4.36, 2.41, 1.18],         # β values [1/kPa]
    0.9,   # damp_lo  — 90% of boundary slope
    0.3,   # damp_hi  — 30% of boundary slope
    0.01)  # floor    — minimum allowed value [1/kPa]

# K_LDF for H₂O [1/s]
const K_H2O_TBL = IsothermTable(T_H2O_long,
    [0.0092, 0.02063, 0.032, 0.073, 0.1138, 0.1906667,     # K values [1/s]
     0.357333, 0.437333, 0.524, 0.704, 1.1906667],
    1.0,   # damp_lo
    1.0,   # damp_hi
    0.0)   # floor

# q_max for H₂O [mol/kg]
const QM_H2O_TBL = IsothermTable(T_H2O_short,
    [14.4997, 13.494, 11.7471, 10.2784, 9.2856],           # q_max values [mol/kg]
    0.7,   # damp_lo
    0.3,   # damp_hi
    0.01)  # floor [mol/kg]

# β (Langmuir affinity) for H₂O [1/kPa]
const BETA_H2O_TBL = IsothermTable(T_H2O_short,
    [140.3501, 76.4817, 35.6619, 13.5233, 5.2835],         # β values [1/kPa]
    0.9,   # damp_lo
    0.3,   # damp_hi
    0.01)  # floor [1/kPa]

# Convenience wrappers (scalar in, scalar out)
K_co2(T)    = interpolate(K_CO2_TBL,    T)
qm_co2(T)   = interpolate(QM_CO2_TBL,   T)
beta_co2(T)  = interpolate(BETA_CO2_TBL, T)
K_h2o(T)    = interpolate(K_H2O_TBL,    T)
qm_h2o(T)   = interpolate(QM_H2O_TBL,   T)
beta_h2o(T)  = interpolate(BETA_H2O_TBL, T)

# =============================================================================
# Section 3 — IAST (Ideal Adsorbed Solution Theory) Multi-Component Solver
# =============================================================================

"""
    iast_langmuir(P, qm, b) → q  [mol/kg]

Compute multi-component equilibrium loadings via IAST with Langmuir kernels.

The spreading pressure for a single-component Langmuir isotherm is:
    Ψᵢ(Pᵢ⁰) = qₘ,ᵢ ln(1 + bᵢ Pᵢ⁰)

Inverting gives the hypothetical pure-component pressure:
    Pᵢ⁰(Ψ) = [exp(Ψ/qₘ,ᵢ) − 1] / bᵢ

The unique Ψ satisfying  Σ Pᵢ/Pᵢ⁰(Ψ) = 1  is found by bisection.
Component loadings follow from the IAST mixing rule:
    1/qₜ = Σ xᵢ/qᵢ⁰ ,  qᵢ = xᵢ qₜ
"""
function iast_langmuir(P::AbstractVector, qm::AbstractVector,
                       b::AbstractVector)
    nc = length(P)
    # Filter out near-zero components (threshold 1e-15 avoids log(0) / division-by-zero)
    active = [i for i in 1:nc if P[i] > 1e-15 && qm[i] > 1e-15 && b[i] > 1e-15]

    isempty(active) && return zeros(nc)

    if length(active) == 1
        j = active[1]
        q = zeros(nc)
        q[j] = qm[j] * b[j] * P[j] / (1.0 + b[j] * P[j])
        return q
    end

    # Objective f(Ψ) = Σ Pᵢ / Pᵢ⁰(Ψ) − 1
    function f(Ψ)
        s = 0.0
        for i in active
            r = Ψ / qm[i]
            # r > 500 guard: avoids exp(r)−1 ≈ exp(r) overflow; 1e-30 guards division-by-zero
            Pi0 = r > 500.0 ? exp(r) / b[i] : (exp(r) - 1.0) / b[i]
            Pi0 > 1e-30 && (s += P[i] / Pi0)
        end
        return s - 1.0
    end

    # Bisection bracket: 1e-12 ≈ ε for spreading pressure; ×1000 safety factor on upper bound
    Ψ_lo = 1e-12
    Ψ_hi = maximum(qm[i] * log(1.0 + b[i] * P[i] * 1000.0) for i in active)
    Ψ_hi = max(Ψ_hi, 50.0)  # Minimum upper bound to ensure bracket always spans root

    while f(Ψ_lo) < 0.0;  Ψ_lo /= 10.0;  end
    while f(Ψ_hi) > 0.0;  Ψ_hi *= 2.0;   end

    # Bisection (≤ 200 iterations, relative tol ≈ 1e-12)
    Ψ = 0.5(Ψ_lo + Ψ_hi)
    for _ in 1:200
        Ψ = 0.5(Ψ_lo + Ψ_hi)
        f(Ψ) > 0 ? (Ψ_lo = Ψ) : (Ψ_hi = Ψ)
        (Ψ_hi - Ψ_lo) < 1e-12 * max(abs(Ψ_lo), 1e-30) && break
    end
    Ψ = 0.5(Ψ_lo + Ψ_hi)

    # Back-calculate mole fractions and loadings
    q  = zeros(nc)
    P0 = zeros(nc)
    x  = zeros(nc)
    q0 = zeros(nc)
    for i in active
        r = Ψ / qm[i]
        P0[i] = r > 500.0 ? exp(r) / b[i] : (exp(r) - 1.0) / b[i]
        x[i]  = P[i] / P0[i]
        q0[i] = qm[i] * b[i] * P0[i] / (1.0 + b[i] * P0[i])
    end

    inv_qT = sum(q0[i] > 1e-30 ? x[i] / q0[i] : 0.0 for i in active)  # 1/qT via IAST mixing rule
    if inv_qT > 1e-30
        qT = 1.0 / inv_qT
        for i in active;  q[i] = x[i] * qT;  end
    end
    return q
end

# =============================================================================
# Section 4 — Parameter Structures
# =============================================================================

"""Physical and transport parameters for the packed-bed column."""
struct ColumnParams
    L::Float64          # Column length [m]
    D_i::Float64        # Inner diameter [m]
    D_o::Float64        # Outer diameter [m]
    ε::Float64          # Bed void fraction [-]
    ρ_p::Float64        # Particle density [kg/m³]
    R::Float64          # Universal gas constant [Pa·m³/(mol·K)]
    u::Float64          # Superficial velocity [m/s]
end

"""Thermal properties for all phases."""
struct ThermalParams
    ρ_f::Float64        # Gas density [kg/m³]
    Cp_f::Float64       # Gas heat capacity [J/(kg·K)]
    Cp_p::Float64       # Particle heat capacity [J/(kg·K)]
    k_f::Float64        # Gas thermal conductivity [W/(m·K)]
    k_p::Float64        # Particle thermal conductivity [W/(m·K)]
    h_w::Float64        # Inner wall heat transfer coeff [W/(m²·K)]
    hg::Float64         # Gas–wall heat transfer coeff [W/(m²·K)]
    U_out::Float64      # Outer-wall heat loss coeff [W/(m²·K)]
    ρ_w::Float64        # Wall density [kg/m³]
    Cp_w::Float64       # Wall heat capacity [J/(kg·K)]
    K_w::Float64        # Wall thermal conductivity [W/(m·K)]
    ΔH::Vector{Float64} # Isosteric heats of adsorption [J/mol]
    Cp_s::Float64       # Sorbent specific heat [J/(kg·K)]
    Cp_CO2::Float64     # CO₂ specific heat [J/(kg·K)]
end

"""Spatial discretisation."""
struct GridParams
    Nz::Int
    dz::Float64
    z::StepRangeLen{Float64, Base.TwicePrecision{Float64}, Base.TwicePrecision{Float64}, Int64}
end

# =============================================================================
# Section 5 — Equilibrium Loading Computation (dispatch on isotherm type)
# =============================================================================

"""
    equilibrium_loading_ads(T, P1, P2, P3, iso, qm_n2, b_n2) → (q1*, q2*, q3*)

Compute equilibrium solid-phase loadings for the three-component adsorption
step (CO₂, N₂, H₂O).  `iso` is a `String` selecting the isotherm model.
"""
function equilibrium_loading_ads(T, P1, P2, P3, iso::String, qm_n2, b_n2)
    qm1  = qm_co2(T);   b1  = beta_co2(T)
    qm3  = qm_h2o(T);   b3  = beta_h2o(T)

    if iso == "Langmuir"
        q1 = qm1 * b1 * P1 / (1.0 + b1 * P1)
        q2 = qm_n2 * b_n2 * P2 / (1.0 + b_n2 * P2)
        q3 = qm3 * b3 * P3 / (1.0 + b3 * P3)
    elseif iso == "Multicomponent_Langmuir"
        denom = 1.0 + b1*P1 + b_n2*P2 + b3*P3
        q1 = qm1 * b1 * P1 / denom
        q2 = qm_n2 * b_n2 * P2 / denom
        q3 = qm3 * b3 * P3 / denom
    elseif iso == "IAST"
        qv = iast_langmuir([P1, P2, P3], [qm1, qm_n2, qm3], [b1, b_n2, b3])
        q1, q2, q3 = qv[1], qv[2], qv[3]
    end
    return q1, q2, q3
end

"""
    equilibrium_loading_des(T, P1, P2, iso, qm_n2, b_n2) → (q1*, q2*)

Two-component equilibrium for the desorption step (CO₂ + N₂).
"""
function equilibrium_loading_des(T, P1, P2, iso::String, qm_n2, b_n2)
    qm1 = qm_co2(T);  b1 = beta_co2(T)

    if iso == "Langmuir"
        q1 = qm1 * b1 * P1 / (1.0 + b1 * P1)
        q2 = qm_n2 * b_n2 * P2 / (1.0 + b_n2 * P2)
    elseif iso == "Multicomponent_Langmuir"
        denom = 1.0 + b1*P1 + b_n2*P2
        q1 = qm1 * b1 * P1 / denom
        q2 = qm_n2 * b_n2 * P2 / denom
    elseif iso == "IAST"
        qv = iast_langmuir([P1, P2], [qm1, qm_n2], [b1, b_n2])
        q1, q2 = qv[1], qv[2]
    end
    return q1, q2
end

# =============================================================================
# Section 6 — Boundary-Condition Helpers
# =============================================================================

"""Apply Dirichlet inlet and zero-gradient outlet BCs on a column vector."""
function apply_bc!(v::SubArray, inlet_val)
    v[1]   = inlet_val
    v[end] = v[end-1]
end

"""Apply BCs to all state fields after an adsorption solve."""
function enforce_bc_ads!(vs, cin, Tin)
    for (v, val) in zip((vs.c1, vs.c2, vs.c3), cin)
        v[1,:] .= val;  v[end,:] .= v[end-1,:]
    end
    for v in (vs.Tg, vs.Tw)
        v[1,:] .= Tin;  v[end,:] .= v[end-1,:]
    end
    for v in (vs.q1, vs.q2, vs.q3)
        v[end,:] .= v[end-1,:]
    end
end

"""Apply BCs to all state fields after a desorption solve."""
function enforce_bc_des!(vs, cin_des, Tdes)
    vs.c1[1,:] .= cin_des[1];  vs.c1[end,:] .= vs.c1[end-1,:]
    vs.c2[1,:] .= cin_des[2];  vs.c2[end,:] .= vs.c2[end-1,:]
    vs.c3[1,:] .= cin_des[3]
    vs.Tg[1,:] .= Tdes;  vs.Tg[end,:] .= vs.Tg[end-1,:]
    vs.Tw[1,:] .= Tdes;  vs.Tw[end,:] .= vs.Tw[end-1,:]
    vs.q1[end,:] .= vs.q1[end-1,:]
    vs.q2[end,:] .= vs.q2[end-1,:]
end

"""Apply BCs to temperature fields after a heat-only solve."""
function enforce_bc_heat!(vs, Tin)
    vs.Tg[1,:] .= Tin;  vs.Tg[end,:] .= vs.Tg[end-1,:]
    vs.Tw[1,:] .= Tin;  vs.Tw[end,:] .= vs.Tw[end-1,:]
end

# =============================================================================
# Section 7 — PDE Right-Hand-Side Functions (Method of Lines)
# =============================================================================

"""
    heat_transfer!(dydt, y, p, t)

Energy-only ODE for the evacuation and repressurization steps (no mass
transfer).  The state vector holds Tg and Tw along the column.
"""
function heat_transfer!(dydt, y, p, t)
    col, th, grid, T_in = p
    Nz = grid.Nz;  dz = grid.dz;  L = col.L
    ε = col.ε;  u = col.u;  ρp = col.ρ_p

    Tg = @view y[1:Nz]
    Tw = @view y[Nz+1:2Nz]

    Tg[1] = T_in;  Tw[1] = T_in
    Tg[end] = Tg[end-1];  Tw[end] = Tw[end-1]

    ρCp_eff = ε * th.ρ_f * th.Cp_f + (1-ε) * ρp * th.Cp_p
    k_eff   = ε * th.k_f + (1-ε) * th.k_p

    @inbounds for i in 2:Nz-1
        dTg_dz2 = (Tg[i+1] - 2Tg[i] + Tg[i-1]) / dz^2
        dTg_dz  = (Tg[i] - Tg[i-1]) / dz
        dydt[i] = (k_eff * dTg_dz2 / L^2
                    - th.ρ_f * th.Cp_f * u * dTg_dz / (L*ε)
                    - 4th.h_w / col.D_i * (Tg[i] - T_in)) / ρCp_eff

        dTw_dz2 = (Tw[i+1] - 2Tw[i] + Tw[i-1]) / dz^2
        dydt[Nz+i] = (th.K_w * dTw_dz2 / L^2
                       + th.hg * (Tg[i] - Tw[i]) / L
                       - th.U_out * (Tw[i] - T_in) / L) / (th.ρ_w * th.Cp_w)
    end
    dydt[1] = dydt[Nz] = dydt[Nz+1] = dydt[2Nz] = 0.0
end


"""
    adsorption!(dydt, y, p, t)

Three-component (CO₂, N₂, H₂O) adsorption-step ODE.

State layout (8 Nz):  c₁ | c₂ | c₃ | q₁ | q₂ | q₃ | Tg | Tw
"""
function adsorption!(dydt, y, p, t)
    col, th, grid, De, b_n2, qm_n2, k_n2, c_in, T_in, iso, t_start, is_first = p
    Nz = grid.Nz;  dz = grid.dz;  L = col.L
    ε = col.ε;  u = col.u;  ρp = col.ρ_p;  Rg = col.R

    c1 = @view y[1:Nz];       c2 = @view y[Nz+1:2Nz]
    c3 = @view y[2Nz+1:3Nz];  q1 = @view y[3Nz+1:4Nz]
    q2 = @view y[4Nz+1:5Nz];  q3 = @view y[5Nz+1:6Nz]
    Tg = @view y[6Nz+1:7Nz];  Tw = @view y[7Nz+1:8Nz]

    t_s = is_first ? t_start : 0.0

    # Inlet Dirichlet BCs
    c1[1] = c_in[1];  c2[1] = c_in[2];  c3[1] = c_in[3]
    Tg[1] = T_in;     Tw[1] = T_in
    # Outlet Neumann BCs
    c1[end] = c1[end-1];  c2[end] = c2[end-1];  c3[end] = c3[end-1]
    q1[end] = q1[end-1];  q2[end] = q2[end-1];  q3[end] = q3[end-1]
    Tg[end] = Tg[end-1];  Tw[end] = Tw[end-1]

    ρCp_eff = ε * th.ρ_f * th.Cp_f + (1-ε) * ρp * th.Cp_p
    k_eff   = ε * th.k_f + (1-ε) * th.k_p
    sink    = ρp * (1-ε) / ε

    @inbounds for i in 2:Nz-1
        c1[i] = max(c1[i], 1e-16)
        c2[i] = max(c2[i], 1e-16)
        c3[i] = max(c3[i], 1e-16)

        P1 = c1[i] * Rg * Tg[i] / 1000   # CO₂ partial pressure [kPa] (ideal gas: P=cRT)
        P2 = c2[i] * Rg * Tg[i] / 1000   # N₂  partial pressure [kPa]
        P3 = c3[i] * Rg * Tg[i] / 1000   # H₂O partial pressure [kPa]

        qs1, qs2, qs3 = equilibrium_loading_ads(Tg[i], P1, P2, P3, iso, qm_n2, b_n2)

        dq1 = K_co2(Tg[i])  * (qs1 - q1[i])
        dq2 = k_n2          * (qs2 - q2[i])
        dq3 = K_h2o(Tg[i])  * (qs3 - q3[i])

        # Finite-difference stencils
        d2c1 = (c1[i+1] - 2c1[i] + c1[i-1]) / dz^2
        dc1  = (c1[i] - c1[i-1]) / dz
        d2c2 = (c2[i+1] - 2c2[i] + c2[i-1]) / dz^2
        dc2  = (c2[i] - c2[i-1]) / dz
        d2c3 = (c3[i+1] - 2c3[i] + c3[i-1]) / dz^2
        dc3  = (c3[i] - c3[i-1]) / dz

        dydt[i]       = De[1]*d2c1/L^2 - u*dc1/(L*ε) - sink*dq1
        dydt[Nz+i]    = De[2]*d2c2/L^2 - u*dc2/(L*ε) - sink*dq2
        dydt[2Nz+i]   = De[3]*d2c3/L^2 - u*dc3/(L*ε) - sink*dq3
        dydt[3Nz+i]   = dq1
        dydt[4Nz+i]   = dq2
        dydt[5Nz+i]   = dq3

        # Energy: exponential ramp τ=500 s smooths heat source at cycle start
        d2Tg = (Tg[i+1] - 2Tg[i] + Tg[i-1]) / dz^2
        dTg  = (Tg[i] - Tg[i-1]) / dz
        # Exponential ramp τ=500 s smooths heat-source discontinuity at cycle start
        heat_src = (th.ΔH[1]*dq1 + th.ΔH[2]*dq2 + th.ΔH[2]*dq3) *
                   (1 - exp(-(t - t_s) / 500))   # 500 = ramp time constant τ [s]
        dydt[6Nz+i] = (k_eff*d2Tg/L^2 - th.ρ_f*th.Cp_f*u*dTg/(L*ε)
                        - sink*heat_src
                        - 4th.h_w/col.D_i*(Tg[i]-Tw[i])) / ρCp_eff

        d2Tw = (Tw[i+1] - 2Tw[i] + Tw[i-1]) / dz^2
        dydt[7Nz+i] = (th.K_w*d2Tw/L^2
                        + th.hg*(Tg[i]-Tw[i])/L
                        - th.U_out*(Tw[i]-T_in)/L) / (th.ρ_w*th.Cp_w)
    end

    # Hold boundary nodes constant
    for blk in 0:7
        dydt[blk*Nz+1] = 0.0
        dydt[(blk+1)*Nz] = 0.0
    end
end


"""
    desorption!(dydt, y, p, t)

Two-component (CO₂, N₂) desorption-step ODE.

State layout (6 Nz):  c₁ | c₂ | q₁ | q₂ | Tg | Tw
"""
function desorption!(dydt, y, p, t)
    col, th, grid, De, b_n2, qm_n2, k_n2, c_in, T_des, P_des, iso,
    T_amb, c_ads_in = p

    Nz = grid.Nz;  dz = grid.dz;  L = col.L
    ε = col.ε;  u = col.u;  ρp = col.ρ_p;  Rg = col.R

    c1 = @view y[1:Nz];       c2 = @view y[Nz+1:2Nz]
    q1 = @view y[2Nz+1:3Nz];  q2 = @view y[3Nz+1:4Nz]
    Tg = @view y[4Nz+1:5Nz];  Tw = @view y[5Nz+1:6Nz]

    c1[1] = c_in[1];  c2[1] = c_in[2]
    Tg[1] = T_des;    Tw[1] = T_des
    c1[end] = c1[end-1];  c2[end] = c2[end-1]
    q1[end] = q1[end-1];  q2[end] = q2[end-1]
    Tg[end] = Tg[end-1];  Tw[end] = Tw[end-1]

    ρCp_eff = ε * th.ρ_f * th.Cp_f + (1-ε) * ρp * th.Cp_p
    k_eff   = ε * th.k_f + (1-ε) * th.k_p
    sink    = ρp * (1-ε) / ε

    # Rescale adsorption feed to desorption pressure
    P10   = c_ads_in[1] * Rg * T_amb / 1000      # CO₂ partial pressure [kPa]
    P20   = c_ads_in[2] * Rg * T_amb / 1000      # N₂ partial pressure [kPa]
    Ptot0 = P10 + P20/0.78                        # 0.78 = N₂ mole fraction → total P [kPa]
    P1    = (P10/Ptot0) * P_des
    P2    = (P20/Ptot0) * P_des

    @inbounds for i in 2:Nz-1
        c1[i] = max(c1[i], 1e-16)
        c2[i] = max(c2[i], 1e-16)

        qs1, qs2 = equilibrium_loading_des(Tg[i], P1, P2, iso, qm_n2, b_n2)

        dq1 = K_co2(Tg[i]) * (qs1 - q1[i])
        dq2 = k_n2          * (qs2 - q2[i])

        d2c1 = (c1[i+1] - 2c1[i] + c1[i-1]) / dz^2
        dc1  = (c1[i] - c1[i-1]) / dz
        d2c2 = (c2[i+1] - 2c2[i] + c2[i-1]) / dz^2
        dc2  = (c2[i] - c2[i-1]) / dz

        dydt[i]      = De[1]*d2c1/L^2 - u*dc1/(L*ε) - sink*dq1
        dydt[Nz+i]   = De[2]*d2c2/L^2 - u*dc2/(L*ε) - sink*dq2
        dydt[2Nz+i]  = dq1
        dydt[3Nz+i]  = dq2

        d2Tg = (Tg[i+1] - 2Tg[i] + Tg[i-1]) / dz^2
        dTg  = (Tg[i] - Tg[i-1]) / dz
        dydt[4Nz+i] = (k_eff*d2Tg/L^2 - th.ρ_f*th.Cp_f*u*dTg/(L*ε)
                        - sink*(th.ΔH[1]*dq1 + th.ΔH[2]*dq2)
                        - 4th.h_w/col.D_i*(Tg[i]-Tw[i])) / ρCp_eff

        d2Tw = (Tw[i+1] - 2Tw[i] + Tw[i-1]) / dz^2
        dydt[5Nz+i] = (th.K_w*d2Tw/L^2
                        + th.hg*(Tg[i]-Tw[i])/L
                        - th.U_out*(Tw[i]-T_amb)/L) / (th.ρ_w*th.Cp_w)
    end

    for blk in 0:5
        dydt[blk*Nz+1] = 0.0
        dydt[(blk+1)*Nz] = 0.0
    end
end

# =============================================================================
# Section 8 — Load ERA5 Atmospheric Data
# =============================================================================

# co2_idx=(33,20) — ERA5 grid indices for Ottawa (lat,lon) in the CO₂ file
# air_idx=(98,60) — ERA5 grid indices for Ottawa (lat,lon) in the meteorology file
function load_era5_data(co2_path, air_path; co2_idx=(33,20), air_idx=(98,60))
    co2_file = NetCDF.open(co2_path)
    sc  = ncgetatt(co2_path, "tcco2", "scale_factor")
    off = ncgetatt(co2_path, "tcco2", "add_offset")
    # 1.1839 = air density [kg/m³], 44010 = CO₂ molar mass [mg/mol] → converts mass fraction to mol/m³
    co2 = (@. co2_file["tcco2"][co2_idx[1], co2_idx[2], :] * sc + off) * 1.1839 / 44010

    td = co2_file["time"][:]
    perm = sortperm(td)
    co2_sorted = co2[perm]

    af = NetCDF.open(air_path)
    s_t = ncgetatt(air_path, "t2m", "scale_factor")
    o_t = ncgetatt(air_path, "t2m", "add_offset")
    s_d = ncgetatt(air_path, "d2m", "scale_factor")
    o_d = ncgetatt(air_path, "d2m", "add_offset")
    s_p = ncgetatt(air_path, "sp",  "scale_factor")
    o_p = ncgetatt(air_path, "sp",  "add_offset")

    T   = @. af["t2m"][air_idx[1], air_idx[2], :] * s_t + o_t
    Td  = @. af["d2m"][air_idx[1], air_idx[2], :] * s_d + o_d
    P   = (@. af["sp"][air_idx[1], air_idx[2], :] * s_p + o_p) / 1000  # Pa → kPa

    return co2_sorted, T, Td, P
end

# =============================================================================
# Section 9 — State Structures
# =============================================================================

mutable struct CycleState
    step::StepType
    is_first_ads::Bool
    Δt::Int              # Integration window per iteration [s]
    t::Float64           # Cumulative elapsed time [s]
    ads_idx::Int         # Breakthrough index (-1 = not yet)
    des_idx::Int         # Desorption-complete index (-1 = not yet)
    t_bt::Float64        # Breakthrough time [s]
    t_dc::Float64        # Desorption-complete time [s]
    ads_limit::Float64   # c_out/c_in threshold for breakthrough [-]
    des_limit::Float64   # c_out/c_in threshold for desorption completion [-]
end

mutable struct SolutionArrays
    c1::Matrix{Float64}
    c2::Matrix{Float64}
    c3::Matrix{Float64}
    q1::Matrix{Float64}
    q2::Matrix{Float64}
    q3::Matrix{Float64}
    Tg::Matrix{Float64}
    Tw::Matrix{Float64}
end

SolutionArrays() = SolutionArrays(ntuple(_ -> Matrix{Float64}(undef,0,0), 8)...)

mutable struct EnergyAccumulator
    cycle::Float64
    n_mol::Float64
    step_time::Vector{Float64}
    P_amb::Vector{Float64}
    T_amb::Vector{Float64}
    CO2_amb::Vector{Float64}
    RH_amb::Vector{Float64}
    m_ads::Vector{Float64}      # CO₂ captured per cycle [kg]
    E_tot::Vector{Float64}
    E_fan_ads::Vector{Float64}
    E_P_dec::Vector{Float64}
    E_T_inc::Vector{Float64}
    E_fan_des::Vector{Float64}
    E_P_inc::Vector{Float64}
    E_T_dec::Vector{Float64}
end

EnergyAccumulator() = EnergyAccumulator(
    0.0,     # cycle  — cycle counter (incremented by 0.25 per step)
    0.0,     # n_mol  — moles of gas for pressure-work calc [mol]
    [0.0],   # step_time — cumulative timestamps at step boundaries [s]
    Float64[], Float64[], Float64[], Float64[],   # P_amb, T_amb, CO2_amb, RH_amb
    Float64[], Float64[], Float64[], Float64[],   # m_ads, E_tot, E_fan_ads, E_P_dec
    Float64[], Float64[], Float64[], Float64[]    # E_T_inc, E_fan_des, E_P_inc, E_T_dec
)

# =============================================================================
# Section 10 — Profile Snapshot Recorder
# =============================================================================

function record_profile!(df, t_s, step, cyc, z, c1, c2, c3, q1, q2, q3, Tg, Tw)
    t_hr = t_s / 3600.0
    for j in eachindex(z)
        push!(df, (t_s, t_hr, step, cyc, z[j],
                   c1[j], c2[j], c3[j], q1[j], q2[j], q3[j], Tg[j], Tw[j]))
    end
end

# =============================================================================
# Section 11 — Humidity and Feed-Concentration Helpers
# =============================================================================

"""
    magnus_vapour_pressure(T_K) → P [Pa]

Saturation (or actual) vapour pressure via the Magnus formula.
"""
# Magnus coefficients: a=611.2 Pa, b=17.67, c=243.5 °C (WMO standard)
magnus(T_K) = 611.2 * exp(17.67 * (T_K - 273.15) / (T_K + 243.5 - 273.15))

"""
    compute_feed(Pin, Tin, T_DP, co2_conc, Rg) → (cin_ads, RH)

Derive molar feed concentrations [mol/m³] and relative humidity [%] from
ambient pressure, temperature, dew point, and CO₂ concentration.
"""
function compute_feed(Pin, Tin, T_DP, co2_c, Rg)
    P_sat = magnus(Tin)
    P_act = magnus(T_DP)
    # Enhancement factor (Buck, 1981): f = 1.00062 + 3.14×10⁻⁵ P + 5.6×10⁻⁷ T²
    ef    = 1.00062 + 3.14e-5 * Pin + 5.6e-7 * (Tin - 273.15)^2
    RH    = P_act * 100 / (P_sat * ef)
    c_h2o = P_act / (Rg * Tin)
    c_n2  = 0.78 * (Pin*1000 - P_act) / (Rg * Tin)   # 0.78 = N₂ mole fraction in dry air
    return [co2_c, c_n2, c_h2o], RH
end

# =============================================================================
# Section 12 — Instantiate Parameters
# =============================================================================

const col = ColumnParams(
    2.5,      # L   — Column length [m]
    1.0,      # D_i — Inner diameter [m]
    1.1,      # D_o — Outer diameter [m]
    0.48,     # ε   — Bed void fraction [-]
    600.0,    # ρ_p — Particle density [kg/m³]
    8.314,    # R   — Gas constant [Pa·m³/(mol·K)]
    2.5       # u   — Superficial velocity [m/s]  (= 1 × L)
)

const Area        = π * col.D_i^2 / 4
const Volume      = Area * col.L
const free_volume = Volume * col.ε

const M_sorbent_base = 9.5e-3                   # Reference sorbent mass [kg] (Wilson et al.)
const Volume_base    = 1.353040759002137e-5      # Reference column volume [m³] (Wilson et al.)
const M_sorbent      = M_sorbent_base * Volume / Volume_base  # Scaled sorbent mass [kg]

const th = ThermalParams(
    1.1839,    # ρ_f   — Gas (air) density [kg/m³]
    1005.0,    # Cp_f  — Gas heat capacity [J/(kg·K)]
    892.5,     # Cp_p  — Particle heat capacity [J/(kg·K)]
    0.0257,    # k_f   — Gas thermal conductivity [W/(m·K)]
    0.0257,    # k_p   — Particle thermal conductivity [W/(m·K)]
    75.0,      # h_w   — Inner wall heat transfer coeff [W/(m²·K)]
    75.0,      # hg    — Gas–wall heat transfer coeff [W/(m²·K)]
    212.0,     # U_out — Outer-wall heat loss coeff [W/(m²·K)]
    2050.0,    # ρ_w   — Wall density [kg/m³]
    840.0,     # Cp_w  — Wall heat capacity [J/(kg·K)]
    1.6,       # K_w   — Wall thermal conductivity [W/(m·K)]
    [-40480.0, -21070.0, -66944.0],  # ΔH — Heats of adsorption [J/mol] (CO₂, N₂, H₂O)
    892.5,     # Cp_s   — Sorbent specific heat [J/(kg·K)]
    835.0      # Cp_CO2 — CO₂ specific heat [J/(kg·K)]
)

const Nz = 101                   # Number of axial grid points
const grid = GridParams(
    Nz,                          # Nz — number of grid points
    1.0/(Nz-1),                  # dz — normalised grid spacing (Δζ)
    range(0.0, 1.0, length=Nz)   # z  — normalised axial coordinate ζ ∈ [0,1]
)

const isotherm_type = "IAST"     # Options: "Langmuir", "Multicomponent_Langmuir", "IAST"

# Fan pressure drop [Pa] — linear correlation ΔP(u) = 0.7646·u + 0.0603
const deltapfan = 0.764622499999098 * col.u + 0.0602939841447356

# Adsorption-step kinetic/isotherm parameters for N₂
const k_N2   = 2e-2              # LDF mass transfer coefficient for N₂ [1/s]
const b0_n2  = 0.02703           # Langmuir affinity for N₂ (adsorption) [1/kPa]
const qm_n2  = 3.0               # Langmuir saturation capacity for N₂ (adsorption) [mol/kg]

# Desorption-step parameters for N₂
const bdes_n2  = 0.02703         # Langmuir affinity for N₂ (desorption) [1/kPa]
const qmdes_n2 = 3.0             # Langmuir saturation capacity for N₂ (desorption) [mol/kg]

# Effective axial dispersion coefficients [m²/s] — (CO₂, N₂, H₂O)
const De_ads   = [1e-5, 1e-5, 1e-5]       # Adsorption step
const De_des   = [1e-10, 1e-10, 1e-10]    # Desorption step (reduced)

# Initial / purge conditions
const cin_des  = [1e-7, 1e-7, 1e-7]       # Desorption purge inlet conc. [mol/m³]
const c0       = [1e-7, 1e-7, 1e-7]       # Clean-bed gas concentrations [mol/m³]
const q0       = [0.0, 0.0, 0.0]          # Clean-bed solid loadings [mol/kg]

# Step durations
const evac_time       = 3000     # Evacuation (heating) step duration [s]
const repressure_time = 900      # Repressurization (cooling) step duration [s]
const end_time        = 1 * 5 * 3600  # Total simulation time: 5 hours [s]

# ERA5 data-reading intervals
const read_temp = 3600           # Temperature/pressure update interval [s] (hourly)
const read_CO2  = 10800          # CO₂ concentration update interval [s] (3-hourly)

# =============================================================================
# Section 13 — Load ERA5 Data
# =============================================================================

const co2_path = "/path/file_name.nc"
const air_path = "/path/file_name.nc"

co2_data, A_T, A_dT, A_P = load_era5_data(co2_path, air_path)

# =============================================================================
# Section 14 — Output DataFrames
# =============================================================================

const z_phys = collect(range(0.0, col.L, length=Nz))

df = DataFrame(
    T_K=Union{Float64,Missing}[], P_kPa=Union{Float64,Missing}[],
    c_CO2_PPM=Union{Float64,Missing}[], RH=Union{Float64,Missing}[],
    cycle_time_hr=Union{Float64,Missing}[],
    ads_kg_iter=Union{Float64,Missing}[], ads_kg_cycle=Union{Float64,Missing}[],
    E_tot_iter_kJ=Union{Float64,Missing}[], E_tot_cycle_kJ=Union{Float64,Missing}[],
    E_fan_ads_iter_kJ=Union{Float64,Missing}[], E_fan_ads_step_kJ=Union{Float64,Missing}[],
    E_P_dec_kJ=Union{Float64,Missing}[], E_T_inc_kJ=Union{Float64,Missing}[],
    E_fan_des_kJ=Union{Float64,Missing}[], E_T_dec_kJ=Union{Float64,Missing}[],
    E_P_inc_kJ=Union{Float64,Missing}[], cycle_count=Union{Float64,Missing}[]
)

df_profile = DataFrame(
    time_s=Float64[], time_hr=Float64[], step_type=String[],
    cycle_number=Float64[], z_position_m=Float64[],
    c_CO2_mol_m3=Float64[], c_N2_mol_m3=Float64[], c_H2O_mol_m3=Float64[],
    q_CO2_mol_kg=Float64[], q_N2_mol_kg=Float64[], q_H2O_mol_kg=Float64[],
    Tg_K=Float64[], Tw_K=Float64[]
)

# =============================================================================
# Section 15 — Main TVSA Cycle Simulation
# =============================================================================

st  = CycleState(
    ADSORPTION,  # step      — Start with adsorption
    true,        # is_first  — First iteration flag
    900,         # Δt        — Integration window per iteration [s] (15 min)
    0.0,         # t         — Cumulative elapsed time [s]
    -1,          # ads_idx   — Breakthrough index (-1 = not yet)
    -1,          # des_idx   — Desorption-complete index (-1 = not yet)
    0.0,         # t_bt      — Breakthrough time [s]
    0.0,         # t_dc      — Desorption-complete time [s]
    0.99,        # ads_limit — 99% breakthrough criterion (c_out/c_in)
    0.05         # des_limit — 5% desorption completion criterion (c_out/c_in)
)
vs  = SolutionArrays()
eng = EnergyAccumulator()

# 44.01 = CO₂ molar mass [g/mol], /1000 converts g → kg
avg_loading(q_col) = mean(q_col) * 44.01 * M_sorbent / 1000   # → kg CO₂

@time begin
while st.t < end_time

    # ── Look up ambient conditions ────────────────────────────────────────
    i_co2 = Integer(div(st.t, read_CO2) + 1)
    i_tp  = Integer(div(st.t, read_temp) + 1)

    Pin  = A_P[i_tp]
    Tin  = A_T[i_tp]
    TDP  = A_dT[i_tp]
    cin_ads, RH = compute_feed(Pin, Tin, TDP, co2_data[i_co2], col.R)

    Pdes = 0.3 * Pin       # Desorption pressure = 30% of ambient [kPa]
    Tdes = 373.15          # Desorption temperature = 100 °C [K]

    println("═"^50)
    println("  t = $(round(st.t/3600; digits=3)) hr | step = $(st.step)")
    println("  P = $Pin kPa | T = $(round(Tin; digits=1)) K | RH = $(round(RH; digits=1)) %")
    println("  c_CO₂ = $(cin_ads[1]) mol/m³")
    println("═"^50)

    # ══════════════════════════════════════════════════════════════════════
    # STEP 1 — ADSORPTION
    # ══════════════════════════════════════════════════════════════════════
    if st.step == ADSORPTION

        IC = if st.is_first_ads
            vcat(fill(c0[1],Nz), fill(c0[2],Nz), fill(c0[3],Nz),
                 fill(q0[1],Nz), fill(q0[2],Nz), fill(q0[3],Nz),
                 fill(Tin,Nz), fill(Tin,Nz))
        else
            vcat(vs.c1[:,end], vs.c2[:,end], vs.c3[:,end],
                 vs.q1[:,end], vs.q2[:,end], vs.q3[:,end],
                 vs.Tg[:,end], vs.Tw[:,end])
        end

        params = (col, th, grid, De_ads, b0_n2, qm_n2, k_N2,
                  cin_ads, Tin, isotherm_type, st.t, st.is_first_ads)
        tspan  = (st.t, st.t + st.Δt)

        sol = solve(ODEProblem(adsorption!, IC, tspan, params),
                    QNDF(autodiff=false);
                    abstol=1e-6,   # absolute tolerance for ODE solver
                    reltol=1e-4,   # relative tolerance for ODE solver
                    maxiters=1e7,  # max internal solver iterations
                    dtmax=0.1,     # max time step [s]
                    saveat=range(tspan[1], tspan[2], length=st.Δt+1))

        vs.c1 = sol[1:Nz,:];       vs.c2 = sol[Nz+1:2Nz,:]
        vs.c3 = sol[2Nz+1:3Nz,:];  vs.q1 = sol[3Nz+1:4Nz,:]
        vs.q2 = sol[4Nz+1:5Nz,:];  vs.q3 = sol[5Nz+1:6Nz,:]
        vs.Tg = sol[6Nz+1:7Nz,:];  vs.Tw = sol[7Nz+1:8Nz,:]
        enforce_bc_ads!(vs, cin_ads, Tin)

        if st.is_first_ads
            record_profile!(df_profile, st.t, "Initial", eng.cycle,
                            z_phys, vs.c1[:,1], vs.c2[:,1], vs.c3[:,1],
                            vs.q1[:,1], vs.q2[:,1], vs.q3[:,1],
                            vs.Tg[:,1], vs.Tw[:,1])
        end
        st.is_first_ads = false

        # Breakthrough detection
        st.ads_idx = -1
        for k in 2:length(sol.t)
            if vs.c1[end-1,k] > st.ads_limit * cin_ads[1]
                st.t_bt    = sol.t[k]
                st.ads_idx = k
                break
            end
        end

        if st.ads_idx == -1
            # Not yet saturated
            st.t += st.Δt
            record_profile!(df_profile, st.t, "Adsorption", eng.cycle,
                            z_phys, vs.c1[:,end], vs.c2[:,end], vs.c3[:,end],
                            vs.q1[:,end], vs.q2[:,end], vs.q3[:,end],
                            vs.Tg[:,end], vs.Tw[:,end])

            E_fan = col.u * Area * deltapfan * (st.t - eng.step_time[end])  # Fan energy [J]
            push!(df, [Tin, Pin, cin_ads[1]*44010/1.1839, RH,  # *44010/1.1839 = mol/m³→ppm
                       st.t/3600, avg_loading(vs.q1[:,end]), missing,
                       E_fan, missing, E_fan, missing,
                       missing, missing, missing, missing, missing, missing],
                  promote=true)
        else
            # Saturated → transition to evacuation
            st.t    = st.t_bt
            st.step = EVACUATION
            k = st.ads_idx

            record_profile!(df_profile, st.t, "Adsorption_Saturated", eng.cycle,
                            z_phys, vs.c1[:,k], vs.c2[:,k], vs.c3[:,k],
                            vs.q1[:,k], vs.q2[:,k], vs.q3[:,k],
                            vs.Tg[:,k], vs.Tw[:,k])
            println("  → Breakthrough at t = $(round(st.t/3600;digits=3)) hr")

            T_avg = mean(vs.Tg[:,k])
            m_co2 = avg_loading(vs.q1[:,k])

            push!(eng.m_ads,  m_co2)
            push!(eng.T_amb,  Tin)
            push!(eng.P_amb,  Pin)
            push!(eng.RH_amb, RH)
            push!(eng.CO2_amb, cin_ads[1]*44010/1.1839)  # mol/m³ → ppm (×M_CO₂/ρ_air)
            push!(eng.E_T_inc, (m_co2*th.Cp_CO2 + M_sorbent*th.Cp_s) * (Tdes - T_avg) / 1000)  # /1000: J → kJ

            eng.n_mol = eng.P_amb[end]*1000 * free_volume / (T_avg * col.R)  # *1000: kPa→Pa; ideal gas n=PV/(RT)
            push!(eng.E_P_dec, eng.n_mol * col.R * T_avg * log(eng.P_amb[end] / Pdes) / 1000)   # /1000: J → kJ

            push!(eng.step_time, st.t)
            dt_ads = eng.step_time[end] - (length(eng.step_time)>2 ? eng.step_time[end-1] : 0.0)
            push!(eng.E_fan_ads, col.u * Area * deltapfan * dt_ads)
            eng.cycle += 0.25   # 4 steps per cycle → each step = 0.25 cycle

            push!(df, [Tin, Pin, cin_ads[1]*44010/1.1839, RH,
                       st.t/3600, m_co2, m_co2,
                       eng.E_fan_ads[end], missing,
                       eng.E_fan_ads[end], eng.E_fan_ads[end],
                       missing, missing, missing, missing, missing, 0.25],
                  promote=true)
        end

    # ══════════════════════════════════════════════════════════════════════
    # STEP 2 — EVACUATION (heat bed, no mass transfer)
    # ══════════════════════════════════════════════════════════════════════
    elseif st.step == EVACUATION

        IC     = vcat(vs.Tg[:,end], vs.Tw[:,end])
        params = (col, th, grid, Tdes)
        tspan  = (st.t, st.t + evac_time)

        sol = solve(ODEProblem(heat_transfer!, IC, tspan, params),
                    QNDF(autodiff=false);
                    abstol=1e-6, reltol=1e-4, maxiters=1e7, dtmax=0.1,
                    saveat=range(tspan[1], tspan[2], length=evac_time+1))

        vs.Tg = sol[1:Nz,:];  vs.Tw = sol[Nz+1:2Nz,:]
        enforce_bc_heat!(vs, Tdes)

        st.t   += evac_time
        st.step = DESORPTION
        st.ads_idx = -1
        push!(eng.step_time, st.t)
        eng.cycle += 0.25

        record_profile!(df_profile, st.t, "Evacuation", eng.cycle,
                        z_phys, vs.c1[:,end], vs.c2[:,end], vs.c3[:,end],
                        vs.q1[:,end], vs.q2[:,end], vs.q3[:,end],
                        vs.Tg[:,end], vs.Tw[:,end])

        E_cum = eng.E_fan_ads[end] + eng.E_P_dec[end] + eng.E_T_inc[end]
        push!(df, [eng.T_amb[end], eng.P_amb[end], eng.CO2_amb[end],
                   eng.RH_amb[end], st.t/3600, missing, missing,
                   E_cum, missing, missing, eng.E_fan_ads[end],
                   eng.E_P_dec[end], eng.E_T_inc[end],
                   missing, missing, missing, 0.25], promote=true)

    # ══════════════════════════════════════════════════════════════════════
    # STEP 3 — DESORPTION (release CO₂ under vacuum)
    # ══════════════════════════════════════════════════════════════════════
    elseif st.step == DESORPTION

        IC = vcat(vs.c1[:,end-2], vs.c2[:,end-2],
                  vs.q1[:,end-2], vs.q2[:,end-2],
                  vs.Tg[:,end-2], vs.Tw[:,end-2])

        params = (col, th, grid, De_des, bdes_n2, qmdes_n2, k_N2,
                  cin_des, Tdes, Pdes, isotherm_type, Tin, cin_ads)
        tspan  = (st.t, st.t + st.Δt)

        sol = solve(ODEProblem(desorption!, IC, tspan, params),
                    KenCarp4(autodiff=false);
                    abstol=1e-6, reltol=1e-4, maxiters=1e7, dtmax=0.1,
                    saveat=range(tspan[1], tspan[2], length=st.Δt+1))

        vs.c1 = sol[1:Nz,:];      vs.c2 = sol[Nz+1:2Nz,:]
        vs.q1 = sol[2Nz+1:3Nz,:]; vs.q2 = sol[3Nz+1:4Nz,:]
        vs.Tg = sol[4Nz+1:5Nz,:]; vs.Tw = sol[5Nz+1:6Nz,:]
        enforce_bc_des!(vs, cin_des, Tdes)

        # Completion detection
        st.des_idx = -1
        for k in 2:length(sol.t)
            if vs.c1[end-1,k] < st.des_limit * cin_ads[1]
                st.t_dc    = sol.t[k]
                st.des_idx = k
                break
            end
        end

        if st.des_idx == -1
            st.t += st.Δt
        else
            st.t    = st.t_dc
            st.step = REPRESSURIZE
            k = st.des_idx

            record_profile!(df_profile, st.t, "Desorption", eng.cycle,
                            z_phys, vs.c1[:,k], vs.c2[:,k], fill(0.0,Nz),
                            vs.q1[:,k], vs.q2[:,k], fill(0.0,Nz),
                            vs.Tg[:,k], vs.Tw[:,k])
            println("  → Desorption complete at t = $(round(st.t/3600;digits=3)) hr")

            T_avg = mean(vs.Tg[:,k])
            push!(eng.E_T_dec, M_sorbent * th.Cp_s * (T_avg - Tin) / 1000)  # /1000: J → kJ
            eng.n_mol = eng.P_amb[end] * free_volume / (Tin * col.R)  # P already in kPa (×1000 omitted, see units)
            push!(eng.E_P_inc, eng.n_mol * col.R * Tin * log(eng.P_amb[end] / Pdes) / 1000)  # /1000: J → kJ
            push!(eng.step_time, st.t)
            dt_des = eng.step_time[end] - eng.step_time[end-1]
            push!(eng.E_fan_des, col.u * Area * deltapfan * dt_des)
            eng.cycle += 0.25
        end

        E_cum = eng.E_fan_ads[end] + eng.E_P_dec[end] + eng.E_T_inc[end] +
                (isempty(eng.E_fan_des) ? 0.0 : eng.E_fan_des[end])
        push!(df, [eng.T_amb[end], eng.P_amb[end], eng.CO2_amb[end],
                   eng.RH_amb[end], st.t/3600, missing, missing,
                   E_cum, missing, missing, eng.E_fan_ads[end],
                   eng.E_P_dec[end], eng.E_T_inc[end],
                   isempty(eng.E_fan_des) ? missing : eng.E_fan_des[end],
                   missing, missing, 0.25], promote=true)

    # ══════════════════════════════════════════════════════════════════════
    # STEP 4 — REPRESSURIZE (cool bed, restore pressure)
    # ══════════════════════════════════════════════════════════════════════
    elseif st.step == REPRESSURIZE

        IC     = vcat(vs.Tg[:,st.des_idx], vs.Tw[:,st.des_idx])
        params = (col, th, grid, Tin)
        tspan  = (st.t, st.t + evac_time)

        sol = solve(ODEProblem(heat_transfer!, IC, tspan, params),
                    QNDF(autodiff=false);
                    abstol=1e-6, reltol=1e-4, maxiters=1e7, dtmax=0.1,
                    saveat=range(tspan[1], tspan[2], length=evac_time+1))

        vs.Tg = sol[1:Nz,:];  vs.Tw = sol[Nz+1:2Nz,:]
        vs.Tg[1,:] .= Tin;  vs.Tw[1,:] .= Tin
        vs.Tg[end,:] .= vs.Tg[end-1,:];  vs.Tw[end,:] .= vs.Tw[end-1,:]

        # Total energy for the completed cycle
        E_total = eng.E_fan_ads[end] + eng.E_fan_des[end] +
                  eng.E_P_dec[end] + eng.E_T_inc[end] +
                  eng.E_P_inc[end] + eng.E_T_dec[end]
        push!(eng.E_tot, E_total)

        st.t   += repressure_time
        st.step = ADSORPTION
        st.des_idx = -1
        push!(eng.step_time, st.t)
        eng.cycle += 0.25

        record_profile!(df_profile, st.t, "Repressurize", eng.cycle,
                        z_phys, vs.c1[:,end], vs.c2[:,end], vs.c3[:,end],
                        vs.q1[:,end], vs.q2[:,end], vs.q3[:,end],
                        vs.Tg[:,end], vs.Tw[:,end])

        push!(df, [eng.T_amb[end], eng.P_amb[end], eng.CO2_amb[end],
                   eng.RH_amb[end], st.t/3600, missing, missing,
                   E_total, E_total, missing, eng.E_fan_ads[end],
                   eng.E_P_dec[end], eng.E_T_inc[end], eng.E_fan_des[end],
                   eng.E_T_dec[end], eng.E_P_inc[end], 0.25], promote=true)

        st.is_first_ads = true
    end

end  # while
end  # @time

# =============================================================================
# Section 16 — Export Results
# =============================================================================

XLSX.writetable("output_performance.xlsx",
                collect(eachcol(df)), names(df); overwrite=true)

println("\nWriting column profile data ($(nrow(df_profile)) rows)...")
XLSX.writetable("output_performance.xlsx",
                collect(eachcol(df_profile)), names(df_profile); overwrite=true)
println("Column profiles saved to output_column_profiles.xlsx")
