# Parallel Workstreams

PhaseBench avoids linear, waterfall-style phases. All development is organized into **five decoupled tracks** that advance in parallel against two frozen v1.0 contracts:

- **Configuration contract**: `schemas/experiment.schema.json`
- **Python interface contract**: `src/phasebench/core/contracts.py`

Any contributor or maintainer can pick up work on an open track without blocking on others.

## Track A — Core Engine & Schema (`core/`, `schemas/`) — Complete (v0.1.0)

**Goal**: Provide a minimal, rock-solid execution, provenance, and closed-loop iteration substrate.

- [x] Core protocols (`Solver`, `Observable`, `FigureRecipe`, `ExperimentRunner`)
- [x] Canonical `experiment.schema.json` (v1.0)
- [x] `DefaultExperimentRunner` (`run_single`, parallel `run_sweep`, `data.npz` + `metadata.json` + `ledger.jsonl` persistence)
- [x] Closed-loop `iterate_step` driver (audit-gated keep/discard with diff log)
- [x] CLI entry points (`phasebench list`, `validate`, `run`, `plot`)
- [ ] Optional native HDF5 backend (currently compressed NumPy `.npz` archives)

## Track B — Physics Domain Plugins (`domains/`) — Complete (v0.1.0)

**Goal**: Deliver audited, benchmarked numerical solvers across three parallel sub-tracks (9 solvers and 10 observables in v0.1.0).

- **Sub-track B1: Quantum (`domains/quantum/`)**
  - [x] 1D Split-Step FFT time-dependent Schrödinger solver (`quantum.tdse_1d_split_step`) with CAP absorbing boundaries & `quantum.transmission_coeff`
  - [x] 2D Split-Step FFT TDSE (`quantum.tdse_2d_split_step`) with double-slit diffraction & `quantum.transmission_2d`
  - [x] Open quantum systems Lindblad RK4 master equation (`quantum.lindblad_rk4`) with `quantum.excited_population` & `quantum.purity`
  - [ ] Small spin-chain exact diagonalization (v0.2.0)
- **Sub-track B2: Statistical Physics (`domains/statphys/`)**
  - [x] 2D Ising Metropolis Monte Carlo (`statphys.ising_2d_mc`) with Onsager $T_c$ benchmark & `statphys.magnetization`
  - [x] 2D Ising single-cluster Wolff Monte Carlo (`statphys.ising_2d_wolff`) with `statphys.binder_cumulant`
  - [x] 2D XY model (`statphys.xy_2d_mc`) with `statphys.helicity_modulus` and BKT transition benchmark
  - [ ] 3D Ising / Potts cluster updates (v0.2.0)
- **Sub-track B3: Thermodynamics (`domains/thermo/`)**
  - [x] 1D overdamped Langevin + Jarzynski equality (`thermo.langevin_jarzynski_1d`) with `thermo.jarzynski_free_energy`
  - [x] Crooks fluctuation theorem bidirectional BAR estimator (`thermo.crooks_bar`) with `thermo.crooks_free_energy`
  - [x] 1D underdamped Langevin BAOAB integrator (`thermo.langevin_baoab_1d`) with equipartition audit & `thermo.kinetic_temperature`
  - [ ] Kramers double-well escape rate & steady-state entropy production (v0.2.0)

## Track C — Publication Figures & Visual QC (`viz/`) — Complete (v0.1.0)

**Goal**: Turn audited `RunArtifact` outputs directly into journal-ready vector plates with zero manual touch-ups.

- [x] 1:1 physical print presets (`aps_prl_single`, `aps_prl_double`, `nature_single`, `nature_double`)
- [x] 9 built-in `FigureRecipe` classes covering every solver (`tunneling_1d_multipanel`, `tdse_2d_probability_map`, `lindblad_qubit_decoherence`, `ising_2d_order_parameter`, `ising_2d_binder_crossing`, `xy_2d_helicity_modulus`, `jarzynski_work_distribution`, `crooks_work_overlap`, `baoab_equipartition_convergence`)
- [x] Automated LaTeX numerical macro export (`macros.py`)
- [x] Post-render visual QC inspection (`qc.py`)
- [x] CLI figure pipeline (`phasebench plot`)
- [ ] Additional journal styles (`ieee_single`) and complex amplitude-phase dual-encoding primitives

## Track D — Interactive Web Probe (`web/`) — Active

**Goal**: Provide a zero-backend, 60 fps browser sandbox for fast parameter intuition that exports directly to `experiment.yaml`.

- [x] 2D Schrödinger real-time canvas (`web/index.html`) with freehand potential drawing, 3 presets, and YAML export
- [x] Interactive 2D Ising live-temperature probe (`web/ising.html`) with Binder cumulant readout
- [ ] Live GitHub Pages deployment
- [ ] WebGL2 / WebGPU solver option for `512x512` lattices

## Track E — Agentic Loop & Paper Reproductions (`agent/`, `reproductions/`) — Active

**Goal**: Enable human-in-the-loop and autonomous agent workflows for parameter discovery and reproducible papers.

- [x] Zero-dependency JSON-RPC 2.0 MCP server (`phasebench-mcp`) exposing `phasebench_list`, `phasebench_validate`, `phasebench_run_single`, `phasebench_run_sweep`, and `phasebench_iterate_step`
- [x] Cross-host `SKILL.md` and `program.md` execution contracts
- [x] 9 reference reproductions under `reproductions/` (paired 1-to-1 with all 9 solvers and 9 `FigureRecipe`s)
- [x] Zero-friction GitHub Codespaces environment (`.devcontainer/devcontainer.json`)
- [ ] Community Reproduction Gallery with arXiv DOI links and automated audit badges
