# PhaseBench Roadmap

PhaseBench is organized around **four parallel capability pillars** rather than serial phases. Contributors can pick up any pillar independently as long as changes honor `schemas/experiment.schema.json` and `src/phasebench/core/contracts.py`.

## Pillar 1: Audited Physics Solvers & Analytical Benchmarks (`domains/`)

Every solver ships with physical invariant audits (`AuditReport`) and analytical test baselines.

- **Quantum Mechanics**
  - [x] 1D Time-Dependent Schrödinger Equation (`quantum.tdse_1d_split_step`)
  - [ ] 2D Split-Step FFT TDSE (`quantum.tdse_2d_split_step`) with absorbing CAP boundaries
  - [ ] Open quantum systems: Lindblad master equation (`quantum.lindblad_rk4`) with trace and positivity audits
- **Statistical Physics**
  - [x] 2D Ising Metropolis Monte Carlo (`statphys.ising_2d_mc`)
  - [ ] Wolff cluster updates near $T_c$ for critical slowing-down mitigation
  - [ ] 2D XY model (`statphys.xy_2d_mc`) with helicity modulus and BKT transition benchmark
- **Thermodynamics & Stochastic Dynamics**
  - [x] 1D Overdamped Langevin + Jarzynski equality (`thermo.langevin_jarzynski_1d`)
  - [ ] Crooks fluctuation theorem bidirectional estimator (`thermo.crooks_bar`)
  - [ ] Underdamped Langevin / BAOAB integrator with equipartition audit

## Pillar 2: 1:1 Publication Figure Gallery (`viz/`)

Goal: zero post-processing in Illustrator/Inkscape between simulation output and manuscript submission.

- [x] Journal-exact physical sizing (`nature_single`, `nature_double`, `aps_prl_single`, `ieee_single`)
- [x] Automated post-render layout QC (`qc.py`) and LaTeX numerical macro export (`macros.py`)
- [ ] Built-in `FigureRecipe` library for tunneling multi-panels, Ising finite-size scaling, and Jarzynski/Crooks work distributions
- [ ] CLI figure pipeline (`phasebench plot <run_dir> --style aps_prl_single`)

## Pillar 3: Browser-Native Interactive Probe (`web/`)

Goal: instant physical intuition with zero install, exporting schema-valid `experiment.yaml` directly to Python.

- [x] 60 fps 2D quantum wavepacket sandbox (`web/index.html`) with 3 presets and YAML export
- [ ] Live GitHub Pages deployment for zero-friction web access
- [ ] WebGL2 / WebGPU solver option for high-resolution 2D lattices (`512x512`)
- [ ] Interactive 2D Ising live-temperature probe with Binder cumulant readout

## Pillar 4: Closed-Loop Agent Protocol & Paper Reproductions (`agent/`, `reproductions/`)

Goal: reproducible, audit-gated autonomous parameter exploration and community-contributed paper reproductions.

- [x] `SKILL.md` and `program.md` closed-loop execution contracts
- [x] Reference reproductions across all 3 domains (`quantum_tunneling_1d`, `ising_2d_phase_transition`, `jarzynski_1d_work`)
- [ ] Lightweight MCP server exposing `validate`, `run_single`, `run_sweep`, and `iterate_step`
- [ ] Community Reproduction Gallery: 1-command reproduction PRs linked to arXiv DOIs with automated audit badges
