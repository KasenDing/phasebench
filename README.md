<div align="center">

# PhaseBench

**Closed-loop computational physics workbench**<br>
Quantum mechanics · Statistical physics · Thermodynamics

[![License: MIT](https://img.shields.io/badge/License-MIT-162D4C.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-162D4C.svg)](pyproject.toml)
[![Schema v1.0](https://img.shields.io/badge/Schema-v1.0-0F766E.svg)](schemas/experiment.schema.json)
[![Workstreams](https://img.shields.io/badge/Workstreams-5_Parallel_Tracks-9E2A2B.svg)](WORKSTREAMS.md)

[Workstreams](WORKSTREAMS.md) · [Architecture](#architecture) · [Quick Start](#quick-start) · [Contributing](CONTRIBUTING.md) · [Agent Rules](AGENTS.md)

</div>

<p align="center">
  <img src="docs/assets/hero_plate.svg" alt="PhaseBench Multi-Panel Physics Showcase Plate" width="100%"/>
</p>

PhaseBench unifies interactive parameter intuition, physics-audited numerical solvers, reproducible experiment ledgers, and 1:1 publication-grade vector figures behind a single schema-first contract.

## Parallel Workstreams

Instead of serial phases, PhaseBench is organized into **five decoupled tracks** anchored on `schemas/experiment.schema.json` and `src/phasebench/core/contracts.py`. External contributors can advance any track independently without blocking on others.

| Track | Path | Status | Focus & Entry Points |
| :--- | :--- | :--- | :--- |
| **Core & Schema** | `core/` | Active | `DefaultExperimentRunner`, NPZ/JSONL ledger, `iterate_step` |
| **Physics Domains** | `domains/` | Active | `tdse_1d`, `ising_2d`, `jarzynski_1d` + analytical benchmarks |
| **Publication Figures** | `viz/` | Active | 1:1 APS/Nature styles, visual QC (`0 FIX`), LaTeX macros |
| **Interactive Probe** | `web/` | Active | 60 fps 2D quantum wavepacket canvas + `experiment.yaml` export |
| **Agent Loop & Papers** | `agent/` | Active | Cross-host `SKILL.md`, `program.md`, `reproductions/quantum_tunneling_1d/` |

See [WORKSTREAMS.md](WORKSTREAMS.md) for per-track contract dependencies, acceptance gates, and open checklists.

## Quick Start

```bash
git clone https://github.com/KasenDing/phasebench.git
cd phasebench
uv sync --extra dev
uv run pytest
```

## Architecture

PhaseBench enforces a **thin core, wide plugins** boundary:

- **`schemas/`** — Canonical JSON Schema (`experiment.schema.json`) shared by Python and Web clients, separating resolution-independent physics definitions from compute profiles (`web_preview` vs. `paper_grade`).
- **`src/phasebench/core/`** — Minimal typed protocols (`Solver`, `Observable`, `FigureRecipe`, `ExperimentRunner`), physical audit structures (`AuditReport`), plugin registry, and `DefaultExperimentRunner`.
- **`src/phasebench/domains/`** — Self-contained domain plugins (`quantum`, `statphys`, `thermo`). Every solver ships with conservation/convergence audits and analytical benchmark tests.
- **`src/phasebench/viz/`** — 1:1 journal-width vector figure presets (APS PRL, Nature), LaTeX numerical macro export, and automated post-render layout inspection (`inspect_figure`).
- **`web/`** — Zero-backend, 60 fps 2D Schrödinger sandbox exporting schema-valid `experiment.yaml`.
- **`reproductions/`** — Self-contained paper reproductions driven strictly by `experiment.yaml`.

## Contributing & Governance

- **External contributors**: Read [CONTRIBUTING.md](CONTRIBUTING.md) and pick any open item in [WORKSTREAMS.md](WORKSTREAMS.md).
- **Maintainers & AI agents**: Follow [AGENTS.md](AGENTS.md) for engineering constraints, visual quality standards, and periodic repository self-audits.
- **Citation**: Use GitHub's **Cite this repository** button or [CITATION.cff](CITATION.cff).

## License

Released under the [MIT License](LICENSE).
