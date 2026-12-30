# Parallel Workstreams

PhaseBench avoids linear, waterfall-style phases. All development is organized into **five decoupled tracks** that advance in parallel against two frozen v1.0 contracts:

- **Configuration contract**: `schemas/experiment.schema.json`
- **Python interface contract**: `src/phasebench/core/contracts.py`

Any contributor or maintainer can pick up work on an open track without blocking on others.

## Track A — Core Engine & Schema (`core/`, `schemas/`) — Complete (v0.4.0)

**Goal**: Provide a minimal, rock-solid execution, provenance, and closed-loop iteration substrate.

- [x] Core protocols (`Solver`, `Observable`, `FigureRecipe`, `ExperimentRunner`)
- [x] Canonical `experiment.schema.json` (v1.0)
- [x] `DefaultExperimentRunner` (`run_single`, parallel `run_sweep`, `data.npz` + `metadata.json` + `ledger.jsonl` persistence)
- [x] Closed-loop `iterate_step` driver (audit-gated keep/discard with diff log)
- [x] CLI entry points (`phasebench list`, `validate`, `run`, `plot`)
- [ ] Optional native HDF5 backend (currently compressed NumPy `.npz` archives)

## Track B — Physics Domain Plugins (`domains/`) — Complete (v0.4.0)

**Goal**: Deliver audited, benchmarked numerical solvers across three parallel sub-tracks (21 solvers and 39 observables in v0.4.0).

- **Sub-track B1: Quantum (`domains/quantum/`)**
  - [x] 1D Split-Step FFT time-dependent Schrödinger solver (`quantum.tdse_1d_split_step`) with CAP absorbing boundaries & `quantum.transmission_coeff`
  - [x] 2D Split-Step FFT TDSE (`quantum.tdse_2d_split_step`) with double-slit diffraction & `quantum.transmission_2d`
  - [x] Open quantum systems Lindblad RK4 master equation (`quantum.lindblad_rk4`) with `quantum.excited_population` & `quantum.purity`
  - [x] 1D TFIM / XXZ Heisenberg spin-chain exact diagonalization (`quantum.spin_chain_ed`) with `quantum.ground_state_energy_per_site`, `quantum.spectral_gap`, and `quantum.entanglement_entropy`
  - [x] 1D Gross–Pitaevskii equation BEC soliton solver (`quantum.gpe_1d_split_step`) with `quantum.gpe_soliton_fidelity` & `quantum.gpe_energy`
  - [x] 1D Floquet periodically driven tight-binding chain (`quantum.floquet_1d`) with `quantum.floquet_bandwidth`, `quantum.floquet_return_prob`, and `quantum.floquet_mean_ipr`
  - [x] 2D Gross–Pitaevskii equation quantized vortex solver (`quantum.gpe_2d_vortex`) with `quantum.gpe_2d_angular_momentum`, `quantum.gpe_2d_vortex_charge`, and `quantum.gpe_2d_vortex_precession`
  - [ ] Floquet–Lindblad driven-dissipative steady states & non-Hermitian skin-effect chains (v0.5.0)
- **Sub-track B2: Statistical Physics (`domains/statphys/`)**
  - [x] 2D Ising Metropolis Monte Carlo (`statphys.ising_2d_mc`) with Onsager $T_c$ benchmark & `statphys.magnetization`
  - [x] 2D Ising single-cluster Wolff Monte Carlo (`statphys.ising_2d_wolff`) with `statphys.binder_cumulant`
  - [x] 2D XY model (`statphys.xy_2d_mc`) with `statphys.helicity_modulus` and BKT transition benchmark
  - [x] 2D $q$-state Potts Wolff cluster updates (`statphys.potts_2d_wolff`) with `statphys.potts_order_parameter` & `statphys.potts_specific_heat`
  - [x] 3D Ising Wolff cluster Monte Carlo (`statphys.ising_3d_wolff`) with `statphys.binder_cumulant` & `statphys.magnetic_susceptibility`
  - [x] 2D square-lattice site percolation (`statphys.percolation_2d`) with `statphys.percolation_spanning_prob`, `statphys.percolation_strength`, and `statphys.percolation_mean_cluster_size`
  - [x] 2D Swendsen–Wang multi-cluster Monte Carlo (`statphys.swendsen_wang_2d`) with `statphys.sw_autocorr_time`, `statphys.sw_fk_susceptibility`, and `statphys.sw_largest_cluster_frac`
  - [ ] Spin-glass parallel tempering & Wang–Landau density-of-states sampling (v0.5.0)
- **Sub-track B3: Thermodynamics (`domains/thermo/`)**
  - [x] 1D overdamped Langevin + Jarzynski equality (`thermo.langevin_jarzynski_1d`) with `thermo.jarzynski_free_energy`
  - [x] Crooks fluctuation theorem bidirectional BAR estimator (`thermo.crooks_bar`) with `thermo.crooks_free_energy`
  - [x] 1D underdamped Langevin BAOAB integrator (`thermo.langevin_baoab_1d`) with equipartition audit & `thermo.kinetic_temperature`
  - [x] 1D double-well Kramers escape-rate solver (`thermo.kramers_escape_1d`) with `thermo.kramers_escape_rate`
  - [x] 1D flashing Brownian ratchet solver (`thermo.flashing_ratchet_1d`) with `thermo.ratchet_drift_velocity` & `thermo.ratchet_stokes_efficiency`
  - [x] 1D Brownian stochastic heat engine solver (`thermo.brownian_heat_engine_1d`) with `thermo.heat_engine_power`, `thermo.heat_engine_efficiency`, and `thermo.heat_engine_entropy_production`
  - [x] 1D tilted periodic ring TUR & Reimann giant diffusion solver (`thermo.tur_ring_1d`) with `thermo.tur_product`, `thermo.tur_effective_diffusivity`, and `thermo.tur_entropy_production`
  - [ ] Active Brownian particle MIPS & stochastic resetting first-passage benchmarks (v0.5.0)

## Track C — Publication Figures & Visual QC (`viz/`) — Complete (v0.4.0)

**Goal**: Turn audited `RunArtifact` outputs directly into journal-ready vector plates with zero manual touch-ups.

- [x] 1:1 physical print presets (`aps_prl_single`, `aps_prl_double`, `nature_single`, `nature_double`)
- [x] 21 built-in `FigureRecipe` classes covering every solver (`tunneling_1d_multipanel`, `tdse_2d_probability_map`, `lindblad_qubit_decoherence`, `spin_chain_qpt_scaling`, `gpe_1d_soliton_dynamics`, `floquet_1d_localization`, `gpe_2d_vortex_dynamics`, `ising_2d_order_parameter`, `ising_2d_binder_crossing`, `xy_2d_helicity_modulus`, `potts_2d_phase_transition`, `ising_3d_binder_susceptibility`, `percolation_2d_critical`, `swendsen_wang_2d_cluster_dynamics`, `jarzynski_work_distribution`, `crooks_work_overlap`, `baoab_equipartition_convergence`, `kramers_escape_arrhenius`, `flashing_ratchet_transport`, `brownian_heat_engine_tradeoff`, `tur_ring_1d_precision_bound`)
- [x] Automated LaTeX numerical macro export (`macros.py`)
- [x] Post-render visual QC inspection (`qc.py`)
- [x] CLI figure pipeline (`phasebench plot`)
- [ ] Additional journal styles (`ieee_single`) and complex amplitude-phase dual-encoding primitives

## Track D — Interactive Web Probes (`web/`) — Complete (v0.4.0)

**Goal**: Provide zero-backend, 60 fps browser sandboxes across all three domains for fast parameter intuition that export directly to `experiment.yaml`.

- [x] 2D Schrödinger real-time canvas (`web/index.html`) with freehand potential drawing, 3 presets, and YAML export
- [x] Interactive 2D Ising live-temperature probe (`web/ising.html`) with YAML export
- [x] Interactive 2D Swendsen–Wang FK multi-cluster & Metropolis comparison probe (`web/swendsen_wang.html`) with live Onsager & $\hat{\tau}_{\text{int}}$ telemetry
- [x] Interactive 1D TUR & Reimann giant diffusion probe (`web/tur_ring.html`) with browser-native Reimann quadrature and live Langevin ensemble
- [ ] Live GitHub Pages deployment
- [ ] WebGL2 / WebGPU solver option for `512x512` lattices

## Track E — Agentic Loop & Paper Reproductions (`agent/`, `reproductions/`) — Active

**Goal**: Enable human-in-the-loop and autonomous agent workflows for parameter discovery and reproducible papers.

- [x] Zero-dependency JSON-RPC 2.0 MCP server (`phasebench-mcp`) exposing `phasebench_list`, `phasebench_validate`, `phasebench_run_single`, `phasebench_run_sweep`, and `phasebench_iterate_step`
- [x] Cross-host `SKILL.md` and `program.md` execution contracts
- [x] 21 reference reproductions under `reproductions/` (paired 1-to-1 with all 21 solvers and 21 `FigureRecipe`s)
- [x] Zero-friction GitHub Codespaces environment (`.devcontainer/devcontainer.json`)
- [ ] Community Reproduction Gallery with arXiv DOI links and automated audit badges
