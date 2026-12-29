<div align="center">

# PhaseBench

**Closed-loop computational physics workbench for quantum mechanics, statistical physics, and thermodynamics.**

[![License: MIT](https://img.shields.io/badge/License-MIT-162D4C.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-162D4C.svg)](pyproject.toml)
[![Schema v1.0](https://img.shields.io/badge/Schema-v1.0-0F766E.svg)](schemas/experiment.schema.json)
[![Workstreams](https://img.shields.io/badge/Workstreams-5_Parallel_Tracks-9E2A2B.svg)](WORKSTREAMS.md)

[Workstreams](WORKSTREAMS.md) · [Architecture](#architecture) · [Quick Start](#quick-start) · [Contributing](CONTRIBUTING.md) · [Agent Rules](AGENTS.md)

</div>

PhaseBench unifies interactive parameter intuition, physics-audited numerical solvers, reproducible experiment ledgers, and 1:1 publication-grade vector figures behind a single schema-first contract.

<p align="center">
  <img src="docs/assets/architecture.svg" alt="PhaseBench Closed-Loop Architecture" width="100%"/>
</p>

## Parallel Workstreams

Instead of serial phases, PhaseBench is organized into **five decoupled workstreams** anchored on `schemas/experiment.schema.json` and `src/phasebench/core/contracts.py`. External contributors can work on any open track independently without waiting on other tracks.

| Track | Scope | Status | Depends On | Open Entry Points |
| :--- | :--- | :--- | :--- | :--- |
| **Core & Schema** | `core/`, `schemas/` | Active | — | `ExperimentRunner`, HDF5/JSONL ledger, sweep scheduler |
| **Physics Domains** | `domains/{quantum,statphys,thermo}/` | Open for PRs | `contracts.py` | 1D/2D TDSE, Lindblad, Ising/XY MC, Jarzynski/Crooks solvers |
| **Publication Figures** | `viz/` | Open for PRs | `RunArtifact` | APS/Nature 1:1 styles, multi-panel recipes, post-render visual QC |
| **Interactive Web Probe** | `web/` | Open for PRs | `experiment.schema.json` | 60 fps WebGL/WebGPU sandbox, freehand potentials, YAML export |
| **Agent Loop & Papers** | `agent/`, `reproductions/` | Open for PRs | `ExperimentRunner` | MCP server, `SKILL.md`, paper figure reproductions |

See [WORKSTREAMS.md](WORKSTREAMS.md) for per-track acceptance gates and parallel issue scopes.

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
- **`src/phasebench/core/`** — Minimal typed protocols (`Solver`, `Observable`, `FigureRecipe`, `ExperimentRunner`), physical audit structures (`AuditReport`), and plugin registry.
- **`src/phasebench/domains/`** — Self-contained domain plugins. Every solver ships with conservation/convergence audits and analytical benchmark tests.
- **`src/phasebench/viz/`** — 1:1 journal-width vector figure recipes (APS, Nature, Science), LaTeX numerical macro export, and automated post-render layout inspection (`0 FIX / 0 WARN`).
- **`reproductions/`** — Self-contained paper reproductions driven strictly by `experiment.yaml`.

## Contributing & Governance

- **External contributors**: Read [CONTRIBUTING.md](CONTRIBUTING.md) and pick any open track in [WORKSTREAMS.md](WORKSTREAMS.md).
- **Maintainers & AI agents**: Follow [AGENTS.md](AGENTS.md) for engineering constraints, visual quality standards, and periodic repository self-audits.
- **Citation**: Use GitHub's **Cite this repository** button or [CITATION.cff](CITATION.cff).

## License

Released under the [MIT License](LICENSE).
