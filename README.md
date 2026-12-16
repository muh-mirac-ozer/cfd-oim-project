# SDM-QOIM: Quantized Oscillator Ising Machine for Discrete Fluid Topology Optimization

Open-source companion software and experimental dataset for coupled Brinkman-adjoint computational fluid dynamics (CFD) topology optimization using Sparse Dual-Modulated Quantized Oscillator Ising Machines (`SDM-QOIM` / `SDM-QOIM-Prox`), alongside exact MILP, simulated annealing, RAMP-SIMP, 3D solid-wall CFD cross-validation, spectral quantization bounds, transistor-level SPICE simulation, and embedded fixed-point benchmarking.

## Repository Structure

```text
cfd-oim-project/
├── cfd_openfoam/
│   ├── custom_solver/brinkmanAdjointFoam/  # OpenFOAM v2506 Brinkman primal + adjoint solver
│   ├── pipe_bend_2d/                       # 2D 90-deg pipe-bend OpenFOAM case template
│   └── double_pipe_2d/                     # 2D dual-port pipe OpenFOAM case template
├── solver_c/
│   ├── sdm_qoim.c                          # OpenMP RK4 + SHIL quantized OIM solver & Makefile
│   └── oim_smoke_test.c                    # Minimal 16-spin Lyapunov energy test kernel
├── scripts_py/
│   ├── openfoam_io.py                      # Parameterized OpenFOAM runner
│   ├── baselines.py                        # HiGHS MILP, SA-Dense, SA-Sparse, RAMP-SIMP OC
│   ├── verify_adjoint_fd.py                # Central finite-difference adjoint parity check
│   ├── run_cfd_benchmarks.py               # Subproblem, closed-loop TO & proximal ablation runners
│   ├── analyze_cfd_results.py              # Wilcoxon-Holm tests, Fig. 1-5 & hardware patch export
│   ├── run_mesh_independence.py            # 1x / 2x / 3x 2D spatial grid convergence study
│   ├── export_3d_channels.py               # Watertight 3D STL CAD export & 3D solid-wall OpenFOAM
│   ├── plot_fig9_validation.py             # Mesh-independence and 3D validation Fig. 9
│   ├── run_ltspice_8spin.py                # LTspice 100 kHz 2N3904 LC oscillator driver & Fig. 8
│   ├── build_proteus_package.py            # SPICE3 / Proteus E24/E96 netlist & BOM generator
│   ├── generate_mcu_header.py              # Fixed-point Q4.11/Q8.7 C header generator
│   ├── capture_mcu_serial.py               # Checksummed UART capture for 8-bit embedded MCU
│   └── build_manuscript_tables.py          # Automated LaTeX booktabs table generator from CSVs
├── analysis_matlab/
│   └── run_lyapunov_quantization.m         # MATLAB R2021a ode45 Lyapunov, SHIL & bound scripts
├── hardware_proteus/
│   ├── ltspice/                            # 100 kHz 2N3904 8-spin SPICE netlists (4b & 6b)
│   └── proteus/                            # SPICE3 subcircuit, E24/E96 BOM & pin connection tables
├── firmware_embedded/
│   └── oim_fixedpoint_profiler/            # Portable C99 Q4.11/Q8.7 profiler (8-bit RISC MCU)
├── exchange/                               # Extracted Ising patch matrices, truth JSONs & trace logs
├── results/
│   ├── cad_3d/                             # Watertight multi-solid 3D channel STLs (H = 0.25 m)
│   ├── figures/                            # 300 DPI publication figures (fig1..fig9)
│   └── *.csv                               # Verified raw datasets across CFD, circuit & MCU runs
└── manuscript/
    ├── main.tex                            # Complete LaTeX manuscript
    ├── manuscript_sdm_qoim_final.docx      # Word manuscript copy
    ├── figures/                            # Synchronized 300 DPI figures
    └── tables/                             # Auto-generated LaTeX tables from raw CSVs
```

## Dataset Summary (`results/` and `exchange/`)

| File | Description |
|---|---|
| `results/adjoint_fd_verification.csv` | Continuous adjoint vs. central finite-difference ($\delta\alpha=1.0$) check ($Re=20, 100$) |
| `results/exp1a_subproblem_raw.csv`, `exp1a_subproblem_stats.csv` | 30-seed subproblem optimality gap vs. HiGHS MILP and volume feasibility across 12 CFD fields |
| `results/exp1b_coupled_cfd.csv`, `exp1b_convergence_traces.csv` | Closed-loop Brinkman-OpenFOAM runs (`RAMP-SIMP`, `SA-Sparse`, `SDM-QOIM`) |
| `results/exp1c_proximal_ablation.csv`, `exp1c_proximal_traces.csv` | Closed-loop proximal damping + EMA ablation (`SDM-QOIM-Prox`, 160 OpenFOAM runs) |
| `results/subproblem_stat_tests.csv`, `results/exp1c_stat_tests.csv` | Friedman and Holm-Bonferroni corrected paired Wilcoxon signed-rank tests |
| `results/mesh_independence.csv` | 2D Brinkman-OpenFOAM $1\times \to 2\times \to 3\times$ spatial grid convergence (27 runs) |
| `results/validation_3d_openfoam.csv` | Brinkman-free 3D solid-wall (`noSlip`, $H=0.25\text{ m}$) OpenFOAM `simpleFoam` results |
| `results/validation_3d_simscale.csv` | Independent 3D SimScale laminar validation and solver cross-comparison |
| `results/spectral_quantization_bounds.csv`, `shil_hessian_stability.csv`, `analog_mismatch_mc.csv` | MATLAB spectral-gap bounds, `ode45` Lyapunov verification, SHIL eigenvalues & 200-run mismatch MC |
| `results/ltspice_8spin_summary.csv`, `exchange/ltspice_8spin_metrics.csv` | 100 kHz `2N3904` 8-spin LC OIM LTspice nominal & component-tolerance Monte Carlo |
| `results/embedded_mcu_summary.csv`, `exchange/embedded_mcu_profiler_results.csv` | Fixed-point runtime & energy profiling on an 8-bit embedded RISC microcontroller (16 MHz, 32 KB Flash, 2 KB SRAM) |

## Software Requirements

- **CFD & Meshing:** OpenFOAM v2506 (`simpleFoam`, `blockMesh`, `gmshToFoam`, `checkMesh`, `surfaceCheck`), Gmsh $\ge 4.15$
- **C Solver:** GCC with OpenMP support (`gcc -O3 -fopenmp -lm`)
- **Python ($\ge 3.11$):** `numpy`, `scipy`, `pandas`, `matplotlib`, `networkx`, `contourpy`, `highspy`, `dwave-neal`, `pyserial`
- **Analytical & Circuit Tools (optional):** MATLAB R2021a, LTspice 26.x, standard C99 embedded toolchain

## Build & Reproduction

### 1. Build Native Solvers
```bash
# C + OpenMP quantized OIM solver
make -C solver_c

# Custom OpenFOAM Brinkman primal + continuous adjoint solver (within OpenFOAM shell)
(cd cfd_openfoam/custom_solver/brinkmanAdjointFoam && wmake)

# Python environment
python3 -m venv .venv
source .venv/bin/activate
pip install numpy scipy pandas matplotlib networkx contourpy highspy dwave-neal pyserial
```

### 2. Run CFD Benchmarks, Mesh Independence & 3D Validation
```bash
python scripts_py/verify_adjoint_fd.py
python scripts_py/run_cfd_benchmarks.py --exp all --workers 6
python scripts_py/analyze_cfd_results.py
python scripts_py/analyze_cfd_results.py --exp1c
python scripts_py/run_mesh_independence.py
python scripts_py/export_3d_channels.py
python scripts_py/plot_fig9_validation.py
python scripts_py/build_manuscript_tables.py
```

### 3. Run MATLAB, LTspice & Embedded C Profiler
```matlab
% In MATLAB R2021a
addpath('analysis_matlab');
run_lyapunov_quantization();
```

```bash
# LTspice transistor-level circuit Monte Carlo & Proteus netlist package
python scripts_py/run_ltspice_8spin.py
python scripts_py/build_proteus_package.py

# Fixed-point 8-bit embedded RISC microcontroller (16 MHz, 32 KB Flash, 2 KB SRAM) profiler
python scripts_py/generate_mcu_header.py
gcc -std=c99 -O2 -Wall -Wextra -fsyntax-only firmware_embedded/oim_fixedpoint_profiler/oim_fixedpoint_profiler.c
python scripts_py/capture_mcu_serial.py --port COM3 --flash-bytes 5862 --flash-pct 18.17 --sram-bytes 262 --sram-pct 12.79
```

## License

This project is released under the MIT License; see [LICENSE](LICENSE) for full terms.
