# Parallel Workstreams

PhaseBench avoids linear, waterfall-style phases. All development is organized into **five decoupled tracks** that advance in parallel against two frozen v1.0 contracts:

- **Configuration contract**: `schemas/experiment.schema.json`
- **Python interface contract**: `src/phasebench/core/contracts.py`

Any contributor or maintainer can pick up work on any track without blocking on others.

## Track A — Core Engine & Schema (`core/`, `schemas/`)

**Goal**: Provide a minimal, rock-solid execution, provenance, and closed-loop iteration substrate.

- [x] Core protocols (`Solver`, `Observable`, `FigureRecipe`, `ExperimentRunner`)
- [x] Plugin registry (`PluginRegistry`)
- [x] Canonical `experiment.schema.json` (v1.0)
- [x] `DefaultExperimentRunner` (single run, parallel sweeps, NPZ/JSONL ledger)
- [x] Closed-loop `iterate_step` driver (audit-gated keep/discard with diff log)
- [ ] Optional HDF5 backend & CLI entry point (`phasebench run`)

## Track B — Physics Domain Plugins (`domains/`)

**Goal**: Deliver audited, benchmarked numerical solvers across three parallel sub-tracks.

- **Sub-track B1: Quantum (`domains/quantum/`)**
  - [x] 1D Split-Step FFT time-dependent Schrödinger solver (`tdse_1d.py`) with CAP absorbing boundaries
  - [x] Analytical benchmarks: free Gaussian wavepacket dispersion, barrier transmission, CAP damping
  - [ ] 2D Split-Step FFT & open quantum systems (Lindblad master equation)
- **Sub-track B2: Statistical Physics (`domains/statphys/`)**
  - [x] 2D Ising model (`ising_2d.py`, vectorized checkerboard Metropolis MC) with bootstrap magnetization observable
  - [x] Analytical benchmarks: ferromagnetic/paramagnetic phases, deterministic seeding, thermalization audit
  - [ ] Wolff cluster MC, 2D XY model, and finite-size scaling (FSS) extractor
- **Sub-track B3: Thermodynamics (`domains/thermo/`)**
  - [x] 1D overdamped Langevin dynamics (`jarzynski_1d.py`) with moving/stiffening harmonic trap
  - [x] Jarzynski equality audit check and bootstrap free-energy observable
  - [ ] Crooks fluctuation theorem & heat-engine cycle efficiency sweeps

## Track C — Publication Figures & Visual QC (`viz/`)

**Goal**: Turn audited `RunArtifact` outputs directly into journal-ready vector plates with zero manual touch-ups.

- [x] 1:1 physical print presets (`aps_prl_single`, `aps_prl_double`, `nature_single`, `nature_double`)
- [x] Automated LaTeX numerical macro export (`export_tex_macros`)
- [x] Post-render visual QC inspector (`inspect_figure`: text overlap, clipping, legend occlusion)
- [ ] Domain figure recipes (`tunneling_1d_multipanel`, `ising_fss_plate`, `jarzynski_work_plate`)

## Track D — Interactive Web Probe (`web/`)

**Goal**: Provide a zero-backend, 60 fps browser sandbox for fast parameter intuition that exports directly to `experiment.yaml`.

- [x] 2D Schrödinger real-time HTML5 Canvas solver (`web/index.html`) with freehand potential drawing
- [x] Built-in presets (`Double-Slit`, `Tunneling Barrier`, `Harmonic Trap`) and projective measurement collapse
- [x] Schema-valid `experiment.yaml` exporter (`web_preview` + `paper_grade` profiles)
- [ ] WebGPU/WebGL2 high-resolution backend & URL hash state sharing

## Track E — Agentic Loop & Paper Reproductions (`agent/`, `reproductions/`)

**Goal**: Enable human-in-the-loop and autonomous agent workflows for parameter discovery and reproducible papers.

- [x] Cross-host `SKILL.md` and `program.md` templates for Claude Code, Codex, Cursor, and Gemini CLI
- [x] First verified reproduction (`reproductions/quantum_tunneling_1d/`) passing `DefaultExperimentRunner` audit
- [ ] MCP server exposing `run_experiment`, `inspect_audit`, `render_figure`, and `compare_runs`
- [ ] Next two community reproductions (2D Ising FSS & Jarzynski optical-trap work distribution)
