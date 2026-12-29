# Parallel Workstreams

PhaseBench avoids linear, waterfall-style phases. All development is organized into **five decoupled tracks** that advance in parallel against two frozen v1.0 contracts:

- **Configuration contract**: `schemas/experiment.schema.json`
- **Python interface contract**: `src/phasebench/core/contracts.py`

Any contributor or maintainer can pick up work on an open track without blocking on others.

## Track A — Core Engine & Schema (`core/`, `schemas/`) — Complete (v1.0)

**Goal**: Provide a minimal, rock-solid execution, provenance, and closed-loop iteration substrate.

- [x] Core protocols (`Solver`, `Observable`, `FigureRecipe`, `ExperimentRunner`)
- [x] Canonical `experiment.schema.json` (v1.0)
- [x] `DefaultExperimentRunner` (`run_single`, parallel `run_sweep`, `data.npz` + `metadata.json` + `ledger.jsonl` persistence)
- [x] Closed-loop `iterate_step` driver (audit-gated keep/discard with diff log)
- [x] CLI entry points (`phasebench list`, `validate`, `run`, `plot`)
- [ ] Optional native HDF5 backend (currently compressed NumPy `.npz` archives)

## Track B — Physics Domain Plugins (`domains/`) — Active

**Goal**: Deliver audited, benchmarked numerical solvers across three parallel sub-tracks.

- **Sub-track B1: Quantum (`domains/quantum/`)**
  - [x] 1D Split-Step FFT time-dependent Schrödinger solver (`quantum.tdse_1d_split_step`) with CAP absorbing boundaries
  - [x] Analytical transmission/norm/energy audit tests
  - [ ] 2D Split-Step FFT TDSE (`quantum.tdse_2d_split_step`)
  - [ ] Open quantum systems (Lindblad master equation) & small spin-chain ED
- **Sub-track B2: Statistical Physics (`domains/statphys/`)**
  - [x] 2D Ising Metropolis Monte Carlo (`statphys.ising_2d_mc`) with Onsager $T_c$ benchmark
  - [x] 2D XY model (`statphys.xy_2d_mc`) with helicity modulus and BKT benchmark
  - [x] Bootstrap error-bar observables (`statphys.magnetization`, `statphys.helicity_modulus`)
  - [ ] Wolff cluster updates near $T_c$ for critical slowing-down mitigation
- **Sub-track B3: Thermodynamics (`domains/thermo/`)**
  - [x] 1D overdamped Langevin + Jarzynski equality (`thermo.langevin_jarzynski_1d`)
  - [x] Bootstrap Jarzynski free-energy estimator (`thermo.jarzynski_free_energy`)
  - [ ] Crooks fluctuation theorem bidirectional estimator (`thermo.crooks_bar`)
  - [ ] Underdamped Langevin / BAOAB integrator with equipartition audit

## Track C — Publication Figures & Visual QC (`viz/`) — Complete (v1.0)

**Goal**: Turn audited `RunArtifact` outputs directly into journal-ready vector plates with zero manual touch-ups.

- [x] 1:1 physical print presets (`aps_prl_single`, `aps_prl_double`, `nature_single`, `nature_double`)
- [x] Built-in `FigureRecipe` library (`tunneling_1d_multipanel`, `ising_2d_order_parameter`, `jarzynski_work_distribution`)
- [x] Automated LaTeX numerical macro export (`macros.py`)
- [x] Post-render visual QC inspection (`qc.py`)
- [x] CLI figure pipeline (`phasebench plot`)
- [ ] Additional journal styles (`ieee_single`) and complex amplitude-phase dual-encoding primitives

## Track D — Interactive Web Probe (`web/`) — Active

**Goal**: Provide a zero-backend, 60 fps browser sandbox for fast parameter intuition that exports directly to `experiment.yaml`.

- [x] 2D Schrödinger real-time canvas (`web/index.html`) with freehand potential drawing
- [x] Built-in presets (`double_slit`, `tunneling_barrier`, `harmonic_trap`) and YAML export
- [x] Interactive 2D Ising spin-lattice probe (`web/ising.html`) with live $|M|$, $\langle |M| \rangle$, $E/N$ telemetry and YAML export
- [ ] Live GitHub Pages deployment
- [ ] WebGL2 / WebGPU solver option for `512x512` lattices

## Track E — Agentic Loop & Paper Reproductions (`agent/`, `reproductions/`) — Active

**Goal**: Enable human-in-the-loop and autonomous agent workflows for parameter discovery and reproducible papers.

- [x] Zero-dependency JSON-RPC 2.0 MCP server (`phasebench-mcp`) exposing `phasebench_list`, `phasebench_validate`, `phasebench_run_single`, `phasebench_run_sweep`, and `phasebench_iterate_step`
- [x] Cross-host `SKILL.md` and `program.md` execution contracts
- [x] Reference reproductions under `reproductions/` (`quantum_tunneling_1d`, `ising_2d_phase_transition`, `jarzynski_1d_work`, `xy_2d_bkt_transition`)
- [ ] Community Reproduction Gallery with arXiv DOI links and automated audit badges
