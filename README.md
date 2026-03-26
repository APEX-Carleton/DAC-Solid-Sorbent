# Dynamic Modelling of Temperature-Vacuum Swing Adsorption (TVSA) for Direct Air CO₂ Capture

One-dimensional, non-isothermal, dynamic packed-bed models for simulating the performance of a four-step Temperature-Vacuum Swing Adsorption (TVSA) cycle applied to Direct Air Capture (DAC) of CO₂ using zeolite sorbents.

Two independent mass-transfer formulations are implemented:

| Feature | LDF Model (Julia) | LE Model (Python) |
|---|---|---|
| **Mass transfer** | Linear Driving Force (LDF) | Local Equilibrium (LE) with kinetic correction |
| **Gas species** | CO₂, N₂, H₂O (3-component) | CO₂, N₂ (2-component) |
| **Isotherm** | Langmuir / Multi-component Langmuir / IAST | Sips |
| **Sorbent** | Na-X (zeolite 13X) | Li-X, Na-X |
| **ODE solver** | DifferentialEquations.jl (QNDF, KenCarp4) | scipy.integrate.odeint (LSODA) |
| **Language** | Julia | Python |

---

## TVSA Cycle

Both models simulate a cyclic four-step process:

1. **Adsorption** — Ambient air is fed through the packed bed at atmospheric pressure and temperature. CO₂ (and H₂O in the LDF model) is selectively captured by the zeolite sorbent until breakthrough is detected at the column outlet.

2. **Evacuation** — The bed is heated to the desorption temperature while the column pressure is reduced. No mass transfer occurs during this step.

3. **Desorption** — Captured CO₂ is released under vacuum at elevated temperature (100 °C for LDF; 200 °C for LE) and collected as the product stream.

4. **Repressurisation** — The bed is cooled back to ambient temperature and the column pressure is restored to atmospheric, preparing the system for the next adsorption cycle.

---

## Governing Equations

The spatial domain is normalised to ζ = z/L ∈ \[0, 1\] and discretised using the method of lines:

- **Gas-phase mass balance** — axial dispersion (central 2nd-order FD) + convective transport (backward 1st-order FD) + source/sink from adsorption.
- **Solid-phase kinetics:**
  - *LDF model:* dq/dt = K(T) · (q\* − q), where q\* is the equilibrium loading and K(T) is a temperature-dependent mass-transfer coefficient.
  - *LE model:* dq/dt = (∂q\*/∂c) · dc/dt × α, where the equilibrium derivative is obtained by chain-rule differentiation of the Sips isotherm and α is an empirical kinetic correction factor.
- **Energy balances** — coupled gas-phase and column-wall temperature PDEs including conduction, convection, heat of adsorption, gas–wall exchange, and external heat loss.

---

## Weather-Driven Simulation

Both models accept hourly (or sub-hourly) meteorological forcing data from **ERA5 reanalysis** (ECMWF) provided as NetCDF files:

| Variable | Source Field | Update Interval |
|---|---|---|
| Ambient temperature | `t2m` (2 m air temperature) | 1 hour |
| Dew-point temperature | `d2m` (LDF model only) | 1 hour |
| Surface pressure | `sp` | 1 hour |
| CO₂ concentration | `tcco2` (total column CO₂) | 3 hours |

The models can be pointed at any geographic location by changing the grid indices in the ERA5 data-loading function.

---

## Model Outputs

Each simulation produces:

- **CO₂ captured per cycle** \[kg\] and cumulative capture over the simulation period.
- **Cycle timing** — duration of each adsorption and desorption step.
- **Energy consumption breakdown** \[kJ\]:
  - Fan energy (gas flow through the bed)
  - Thermal energy (heating for desorption)
  - Pressure-change work (evacuation and repressurisation)
- **Axial profiles** of gas-phase concentrations (CO₂, N₂, H₂O), solid-phase loadings, gas temperature, and wall temperature at key cycle transition points.

All results are exported to Excel (.xlsx) files.

---

## Requirements

### Julia (LDF Model)

- Julia 1.9+
- Packages: `DifferentialEquations`, `Plots`, `XLSX`, `DataFrames`, `Statistics`, `NetCDF`, `NCDatasets`

Install Julia packages from the REPL:
```julia
using Pkg
Pkg.add(["DifferentialEquations", "Plots", "XLSX", "DataFrames", "Statistics", "NetCDF", "NCDatasets"])
```

### Python (LE Model)

- Python 3.9+
- Packages: `numpy`, `scipy`, `netCDF4`, `openpyxl`

Install Python packages via pip:
```bash
pip install numpy scipy netCDF4 openpyxl
```

### Weather Data

ERA5 reanalysis NetCDF files are required. 
For air data: [Copernicus Climate Data Store (CDS)](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels?tab=overview):
For CO₂ data: [Copernicus Climate Data Store (CDS)](https://ads.atmosphere.copernicus.eu/datasets/cams-global-ghg-reanalysis-egg4?tab=overview):
- **CO₂ field:** `tcco2` (total column carbon dioxide) — dataset: *CAMS global greenhouse gas reanalysis (EGG4)*
- **Meteorological fields:** `t2m`, `d2m`, `sp` — dataset: *ERA5 hourly data on single levels*

---

## Usage

### LDF Model (Julia)

```bash
julia "main code LDF.jl"
```

### LE Model (Python)

```bash
python "Main code LE.py"
```

Before running, update the NetCDF file paths and grid indices in the data-loading section of each script to match your local ERA5 data files and target location.

---

## Adapting to Other Locations or Sorbents

1. **Location:** Change the ERA5 grid indices in `load_era5_data()` (Python) or the `co2_idx` / `air_idx` keyword arguments (Julia) to the latitude/longitude of your target site.

2. **Sorbent:** Update the isotherm parameters (tabulated q_max, β, and K_LDF values for LDF; Sips Q_s, β, and n for LE) and the sorbent density to match the new material.

3. **Cycle configuration:** Step durations (evacuation time, repressurisation time), desorption temperature, and vacuum pressure are all defined as named constants near the top of each script and can be adjusted independently.

---

## Assumptions and Limitations

- Ideal gas behaviour is assumed throughout.
- Sorbent degradation over time is not modelled; the sorbent capacity remains constant across all cycles.
- The evacuation and repressurisation steps are treated as instantaneous transitions in the LE model (time delays only, no PDE solve); the LDF model solves an energy-only PDE during these steps.
- Radial gradients are neglected (1-D axial model).
- The LE model introduces mass-transfer resistance through empirical kinetic correction factors rather than explicit rate equations.

---

## Sorbents

| Sorbent | Model | Notes |
|---|---|---|
| **Na-X** (zeolite 13X) | LDF, LE | Three-component (CO₂ + N₂ + H₂O) in LDF; two-component in LE |
| **Li-X** (zeolite X) | LE | Two-component (CO₂ + N₂) |

---

## Citation

If you use this code in your research, please cite:

> Shakouri Kalfati, Milad, and Ahmed Abdulla. "An open-source dynamic model for direct air capture of carbon dioxide using solid sorbents." Carbon Capture Science & Technology (2025): 100516.

---

## License

This project is released for academic and research use. Please contact the author for commercial licensing inquiries. (CC BY-NC-SA)
