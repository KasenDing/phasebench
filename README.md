<div align="center">

# PhaseBench

**Closed-loop computational physics workbench**<br>
Quantum mechanics · Statistical physics · Thermodynamics

[![License: MIT](https://img.shields.io/badge/License-MIT-162D4C.svg)](LICENSE)
[![Release: v0.1.0](https://img.shields.io/badge/Release-v0.1.0-0F766E.svg)](CHANGELOG.md)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-162D4C.svg)](pyproject.toml)
[![Schema v1.0](https://img.shields.io/badge/Schema-v1.0-0F766E.svg)](schemas/experiment.schema.json)
[![Tests: 61 Passing](https://img.shields.io/badge/Tests-61_Passing-0F766E.svg)](tests/)

[Workstreams](WORKSTREAMS.md) · [Roadmap](docs/ROADMAP.md) · [Changelog](CHANGELOG.md) · [Web Probe](web/index.html) · [Architecture](#architecture) · [Quick Start](#quick-start) · [Contributing](CONTRIBUTING.md) · [Agent Rules](AGENTS.md)

</div>

<p align="center">
  <img src="docs/assets/hero_plate.svg" alt="PhaseBench Closed-Loop Physics Plate" width="100%"/>
</p>

PhaseBench unifies interactive parameter intuition, physics-audited numerical solvers, reproducible experiment ledgers, and 1:1 publication-grade vector figures behind a single schema-first contract.

## v0.1.0 Milestone Snapshot

- **9 audited physics solvers** across a symmetric 3 × 3 domain matrix (3 quantum, 3 statistical physics, 3 thermodynamics)
- **10 typed observables** with bootstrap uncertainty quantification and LaTeX macro bindings
- **9 built-in 1:1 `FigureRecipe` classes** paired one-to-one with every solver and verified by automated layout QC
- **9 reference reproductions**, **2 zero-backend browser probes**, CLI (`phasebench`), stdio MCP server (`phasebench-mcp`), and **61 passing analytical and unit tests**

## Parallel Workstreams

Development is organized into **five decoupled tracks** anchored on `schemas/experiment.schema.json` and `src/phasebench/core/contracts.py`. Contributors can work on any open track independently without blocking on others.

| Track | Path | Status | Focus & Current State |
| :--- | :--- | :--- | :--- |
| **Core & Schema** | `core/`, `schemas/` | Complete (v0.1.0) | `DefaultExperimentRunner`, `run_single`/`run_sweep`/`iterate_step`, `data.npz` + `ledger.jsonl` ledger |
| **Physics Domains** | `domains/` | Complete (v0.1.0) | 9 audited solvers & 10 observables: 1D/2D TDSE, Lindblad RK4, 2D Ising (Metropolis & Wolff), 2D XY, Jarzynski, Crooks BAR, BAOAB Langevin |
| **Publication Figures** | `viz/` | Complete (v0.1.0) | 1:1 APS/Nature styles, 9 built-in `FigureRecipe` classes, LaTeX numerical macros, automated layout QC |
| **Interactive Probe** | `web/` | Active | Zero-backend `web/index.html` (2D wavepacket) & `web/ising.html` (2D Ising) probes with YAML export |
| **Agent Loop & Papers** | `agent/`, `reproductions/` | Active | `phasebench-mcp` JSON-RPC 2.0 server, `SKILL.md`/`program.md`, 9 reference reproductions, Codespaces `.devcontainer` |

See [WORKSTREAMS.md](WORKSTREAMS.md) for per-track checklists, [docs/ROADMAP.md](docs/ROADMAP.md) for milestone planning, and [CHANGELOG.md](CHANGELOG.md) for v0.1.0 release notes.

## Quick Start

```bash
git clone https://github.com/KasenDing/phasebench.git
cd phasebench
uv sync --extra dev --extra quantum --extra viz
uv run pytest
```

Or launch a ready-to-run cloud workspace directly in **GitHub Codespaces** via `.devcontainer/devcontainer.json`.

### Core CLI & MCP Entry Points

```bash
# Inspect registered solvers, observables, figure recipes, and reproductions
phasebench list

# Validate an experiment specification against schemas/experiment.schema.json
phasebench validate reproductions/quantum_tunneling_1d/experiment.yaml

# Run a single experiment (default profile: web_preview) or a parameter sweep
phasebench run reproductions/quantum_tunneling_1d/experiment.yaml --profile web_preview
phasebench run reproductions/ising_2d_wolff_critical/experiment.yaml --sweep --max-workers 4

# Render a 1:1 journal-width PDF/SVG/PNG plate and LaTeX numerical macros
phasebench plot runs/<run_id> --recipe ising_2d_binder_crossing --style nature_single

# Start the zero-dependency JSON-RPC 2.0 MCP server over stdio
phasebench-mcp
```

`phasebench-mcp` exposes `phasebench_list`, `phasebench_validate`, `phasebench_run_single`, `phasebench_run_sweep`, and `phasebench_iterate_step` for autonomous audit-gated loops.

## Reproductions

Self-contained reference experiments driven strictly by `experiment.yaml`, each paired with a dedicated 1:1 `FigureRecipe`:

- **Quantum Mechanics**
  - `reproductions/quantum_tunneling_1d/` — 1D split-step FFT wavepacket barrier tunneling (`quantum.tdse_1d_split_step`, `tunneling_1d_multipanel`).
  - `reproductions/quantum_tdse_2d_double_slit/` — 2D split-step FFT double-slit diffraction with complex absorbing boundaries (`quantum.tdse_2d_split_step`, `tdse_2d_probability_map`).
  - `reproductions/quantum_lindblad_qubit/` — Open two-level qubit amplitude damping & pure dephasing under RK4 GKSL evolution (`quantum.lindblad_rk4`, `lindblad_qubit_decoherence`).
- **Statistical Physics**
  - `reproductions/ising_2d_phase_transition/` — 2D Ising Metropolis temperature sweep against the Onsager exact curve (`statphys.ising_2d_mc`, `ising_2d_order_parameter`).
  - `reproductions/ising_2d_wolff_critical/` — 2D Ising single-cluster Wolff updates with fourth-order Binder cumulant crossing (`statphys.ising_2d_wolff`, `ising_2d_binder_crossing`).
  - `reproductions/xy_2d_bkt_transition/` — 2D XY model helicity-modulus sweep targeting the Berezinskii–Kosterlitz–Thouless (BKT) transition (`statphys.xy_2d_mc`, `xy_2d_helicity_modulus`).
- **Thermodynamics & Stochastic Dynamics**
  - `reproductions/jarzynski_1d_work/` — 1D overdamped Langevin work distribution and Jarzynski free-energy estimator (`thermo.langevin_jarzynski_1d`, `jarzynski_work_distribution`).
  - `reproductions/crooks_1d_bar/` — Bidirectional Langevin forward/reverse work overlap and Bennett Acceptance Ratio (BAR) free-energy estimation (`thermo.crooks_bar`, `crooks_work_overlap`).
  - `reproductions/thermo_baoab_equipartition/` — 1D underdamped Langevin BAOAB integrator audited against kinetic and potential equipartition (`thermo.langevin_baoab_1d`, `baoab_equipartition_convergence`).

## Architecture

PhaseBench enforces a **thin core, wide plugins** boundary:

- **`schemas/`** — Canonical JSON Schema (`experiment.schema.json`) shared by Python and Web clients, separating physics definitions from compute profiles (`web_preview` vs. `paper_grade`).
- **`src/phasebench/core/`** — Typed protocols (`Solver`, `Observable`, `FigureRecipe`, `ExperimentRunner`), `AuditReport`, and `DefaultExperimentRunner` with schema validation and JSONL provenance logging (`data.npz` + `metadata.json` + `ledger.jsonl`).
- **`src/phasebench/domains/`** — Self-contained domain plugins (`quantum`, `statphys`, `thermo`) providing 9 audited solvers, 10 observables, and analytical benchmark test suites.
- **`src/phasebench/viz/`** — 1:1 physical-width journal styles (`aps_prl_single`, `aps_prl_double`, `nature_single`, `nature_double`), 9 built-in `FigureRecipe` classes, LaTeX macro export (`macros.py`), and post-render layout QC (`qc.py`).
- **`web/`** — Browser-native interactive probes ([`web/index.html`](web/index.html), [`web/ising.html`](web/ising.html)) with zero install and schema-valid YAML export.
- **`src/phasebench/agent/`** — Lightweight MCP server (`mcp_server.py`), `SKILL.md`, and `program.md` closed-loop execution contracts.

## Contributing & Governance

- **External contributors**: Read [CONTRIBUTING.md](CONTRIBUTING.md) and pick any open track in [WORKSTREAMS.md](WORKSTREAMS.md).
- **Maintainers & AI agents**: Follow [AGENTS.md](AGENTS.md) for engineering constraints, visual quality standards, and periodic repository self-audits.
- **Citation**: Use GitHub's **Cite this repository** button or [CITATION.cff](CITATION.cff).

## License

Released under the [MIT License](LICENSE).
