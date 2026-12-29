# Parallel Workstreams

PhaseBench avoids linear, waterfall-style phases. All development is organized into **five decoupled tracks** that advance in parallel against two frozen v1.0 contracts:

- **Configuration contract**: `schemas/experiment.schema.json`
- **Python interface contract**: `src/phasebench/core/contracts.py`

Any contributor or maintainer can pick up work on an open track without blocking on others.

---

## Track A — Core Engine & Schema (`core/`, `schemas/`)

**Goal**: Provide a minimal, rock-solid execution, provenance, and closed-loop iteration substrate.

- [x] Core protocols (`Solver`, `Observable`, `FigureRecipe`, `ExperimentRunner`)
- [x] Plugin registry (`PluginRegistry`)
- [x] Canonical `experiment.schema.json` (v1.0)
- [ ] `ExperimentRunner` implementation (single run, parallel sweeps, HDF5/JSONL ledger)
- [ ] Closed-loop `iterate_step` driver (audit-gated keep/discard with diff log)

## Track B — Physics Domain Plugins (`domains/`)

**Goal**: Deliver audited, benchmarked numerical solvers across three parallel sub-tracks.

- **Sub-track B1: Quantum (`domains/quantum/`)**
  - [ ] 1D/2D Split-Step FFT time-dependent Schrödinger solver with CAP absorbing boundaries
  - [ ] Analytical benchmarks: harmonic oscillator eigenstates, free Gaussian wavepacket spreading
  - [ ] Open quantum systems (Lindblad master equation) & small spin-chain ED
- **Sub-track B2: Statistical Physics (`domains/statphys/`)**
  - [ ] 2D Ising & XY models (Metropolis / Wolff cluster Monte Carlo)
  - [ ] Analytical benchmarks: Onsager critical temperature $T_c$ and finite-size scaling (FSS)
  - [ ] Autocorrelation time $\tau_{\text{int}}$ and bootstrap error-bar observables
- **Sub-track B3: Thermodynamics (`domains/thermo/`)**
  - [ ] Langevin / Fokker-Planck stochastic dynamics
  - [ ] Jarzynski equality and Crooks fluctuation theorem audit checks
  - [ ] Classical and quantum heat-engine cycle efficiency sweeps

## Track C — Publication Figures & Visual QC (`viz/`)

**Goal**: Turn audited `RunArtifact` outputs directly into journal-ready vector plates with zero manual touch-ups.

- [ ] 1:1 physical print presets (`aps_prl_single`, `aps_prl_double`, `nature_single`, `nature_double`)
- [ ] Physics plotting primitives: complex amplitude-phase dual encoding, phase diagrams with error-bar scaling insets
- [ ] Automated LaTeX numerical macro export (`\newcommand{\TcValue}{...}`)
- [ ] Post-render visual QC script (detect clipping, text overlap, legend occlusion — target `0 FIX / 0 WARN`)

## Track D — Interactive Web Probe (`web/`)

**Goal**: Provide a zero-backend, 60 fps browser sandbox for fast parameter intuition that exports directly to `experiment.yaml`.

- [ ] 2D Schrödinger real-time WebGL2/WebGPU canvas with freehand potential drawing
- [ ] Built-in presets (double-slit with detector toggle, tunneling barrier, harmonic coherent state)
- [ ] Lossless `experiment.yaml` exporter (`web_preview` + `paper_grade` profiles) and URL state sharing

## Track E — Agentic Loop & Paper Reproductions (`agent/`, `reproductions/`)

**Goal**: Enable human-in-the-loop and autonomous agent workflows for parameter discovery and reproducible papers.

- [ ] MCP server exposing `run_experiment`, `inspect_audit`, `render_figure`, and `compare_runs`
- [ ] Cross-host `SKILL.md` and `program.md` templates for Claude Code, Codex, Cursor, and Gemini CLI
- [ ] First 3 community paper reproductions under `reproductions/`
