# PhaseBench Roadmap

PhaseBench is organized around **four parallel capability pillars** rather than serial phases. Contributors can pick up any pillar independently as long as changes honor `schemas/experiment.schema.json` and `src/phasebench/core/contracts.py`.

## Pillar 1: Audited Physics Solvers & Analytical Benchmarks (`domains/`)

Every solver ships with physical invariant audits (`AuditReport`) and analytical test baselines. All nine v0.1.0 baseline solvers across the 3 × 3 domain matrix are complete and verified by 61 passing tests.

- **Quantum Mechanics**
  - [x] 1D Time-Dependent Schrödinger Equation (`quantum.tdse_1d_split_step`)
  - [x] 2D Split-Step FFT TDSE (`quantum.tdse_2d_split_step`) with double-slit potential and absorbing CAP boundaries
  - [x] Open quantum systems: Lindblad master equation (`quantum.lindblad_rk4`) with trace, Hermiticity, and positivity audits
  - [ ] Exact diagonalization for small 1D Heisenberg / transverse-field Ising spin chains (v0.2.0)
- **Statistical Physics**
  - [x] 2D Ising Metropolis Monte Carlo (`statphys.ising_2d_mc`)
  - [x] 2D Ising single-cluster Wolff Monte Carlo (`statphys.ising_2d_wolff`) with fourth-order Binder cumulant (`statphys.binder_cumulant`)
  - [x] 2D XY model (`statphys.xy_2d_mc`) with helicity modulus and BKT transition benchmark
  - [ ] 3D Ising / $q$-state Potts universality benchmarks with Swendsen–Wang updates (v0.2.0)
- **Thermodynamics & Stochastic Dynamics**
  - [x] 1D Overdamped Langevin + Jarzynski equality (`thermo.langevin_jarzynski_1d`)
  - [x] Crooks fluctuation theorem bidirectional BAR estimator (`thermo.crooks_bar`)
  - [x] Underdamped Langevin BAOAB integrator (`thermo.langevin_baoab_1d`) with kinetic/potential equipartition audit (`thermo.kinetic_temperature`)
  - [ ] Double-well Kramers escape-rate benchmark and nonequilibrium steady-state entropy production (v0.2.0)

## Pillar 2: 1:1 Publication Figure Gallery (`viz/`)

Goal: zero post-processing in Illustrator or Inkscape between simulation output and manuscript submission.

- [x] Journal-exact physical sizing (`aps_prl_single`, `aps_prl_double`, `nature_single`, `nature_double`)
- [x] Automated post-render layout QC (`qc.py`) and LaTeX numerical macro export (`macros.py`)
- [x] Built-in 1:1 `FigureRecipe` library covering all 9 solvers (`tunneling_1d_multipanel`, `tdse_2d_probability_map`, `lindblad_qubit_decoherence`, `ising_2d_order_parameter`, `ising_2d_binder_crossing`, `xy_2d_helicity_modulus`, `jarzynski_work_distribution`, `crooks_work_overlap`, `baoab_equipartition_convergence`)
- [x] Multi-lattice $L$ finite-size scaling Binder crossing plot (`ising_2d_binder_crossing`)
- [x] CLI figure pipeline (`phasebench plot <run_dir> --recipe <name> --style aps_prl_single`)
- [ ] Additional presets (`ieee_single`) and complex amplitude-phase dual-encoding primitives

## Pillar 3: Browser-Native Interactive Probe (`web/`)

Goal: instant physical intuition with zero install, exporting schema-valid `experiment.yaml` directly to Python.

- [x] 60 fps 2D quantum wavepacket sandbox (`web/index.html`) with 3 presets and YAML export
- [x] Interactive 2D Ising live-temperature probe (`web/ising.html`) with Binder cumulant readout
- [ ] Live GitHub Pages deployment for zero-friction web access
- [ ] WebGL2 / WebGPU solver option for high-resolution 2D lattices (`512x512`)

## Pillar 4: Closed-Loop Agent Protocol & Paper Reproductions (`agent/`, `reproductions/`)

Goal: reproducible, audit-gated autonomous parameter exploration and community-contributed paper reproductions.

- [x] `SKILL.md` and `program.md` closed-loop execution contracts
- [x] Reference reproductions across all 9 solvers (`quantum_tunneling_1d`, `quantum_tdse_2d_double_slit`, `quantum_lindblad_qubit`, `ising_2d_phase_transition`, `ising_2d_wolff_critical`, `xy_2d_bkt_transition`, `jarzynski_1d_work`, `crooks_1d_bar`, `thermo_baoab_equipartition`)
- [x] Lightweight zero-dependency MCP server (`phasebench-mcp`) exposing `phasebench_list`, `phasebench_validate`, `phasebench_run_single`, `phasebench_run_sweep`, and `phasebench_iterate_step`
- [x] Zero-friction GitHub Codespaces onboarding (`.devcontainer/devcontainer.json`)
- [ ] Community Reproduction Gallery: 1-command reproduction PRs linked to arXiv DOIs with automated audit badges
