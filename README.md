# PhaseBench

[![License: MIT](https://img.shields.io/badge/License-MIT-162D4C.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-162D4C.svg)](pyproject.toml)
[![CI](https://github.com/KasenDing/phasebench/actions/workflows/ci.yml/badge.svg)](https://github.com/KasenDing/phasebench/actions/workflows/ci.yml)

**A closed-loop computational physics workbench for quantum mechanics, statistical physics, and thermodynamics.**

PhaseBench connects fast parameter intuition, physics-audited numerical solvers, reproducible experiment ledgers, and publication-grade vector figure generation under a single schema-first contract.

![PhaseBench Architecture](docs/assets/architecture.svg)

## Core Capabilities

| Layer | Purpose | Key Guarantee |
| :--- | :--- | :--- |
| **Verified Solvers (`domains/`)** | Modular solvers for quantum dynamics, Monte Carlo phase transitions, and non-equilibrium thermodynamics | Built-in conservation and convergence audits (`AuditReport`) |
| **Experiment Loop (`core/`)** | Declarative `experiment.yaml` specs, parameter sweeps, HDF5/JSONL ledgers, and iterative optimization | Full Git SHA, seed, and residual provenance per run |
| **Publication Figures (`viz/`)** | 1:1 journal-width vector recipes (APS, Nature, Science) with automated LaTeX numerical macros | Post-render layout quality checks for overlap and clipping |
| **Interactive Probe (`web/`)** | Zero-backend browser sandbox for rapid parameter intuition before high-resolution runs | Lossless export to `experiment.yaml` (`web_preview` / `paper_grade`) |

## Quick Start

```bash
# Clone the repository
git clone https://github.com/KasenDing/phasebench.git
cd phasebench

# Sync development environment with uv
uv sync --extra dev

# Run repository contract and unit tests
uv run pytest
```

## Architecture Overview

PhaseBench enforces a **thin core, wide plugins** boundary:

- `schemas/` — Single source of truth (`experiment.schema.json`) shared by Python and Web clients.
- `src/phasebench/core/` — Stable contracts (`Solver`, `Observable`, `FigureRecipe`, `ExperimentRunner`), audit types, and plugin registry.
- `src/phasebench/domains/` — Independent domain plugins (`quantum`, `statphys`, `thermo`).
- `src/phasebench/viz/` — 1:1 journal styles, physics visualization primitives, and visual QC scripts.
- `reproductions/` — Reproducible benchmarks and paper case studies defined via `experiment.yaml`.

## Roadmap

- **Phase 1 — Foundation & Quantum Loop**: Core contracts, schema validation, 1D/2D time-dependent Schrödinger solver with absorbing boundaries, APS/Nature vector figure recipes, and browser intuition sandbox.
- **Phase 2 — Statistical & Thermal Domains**: Ising/XY cluster Monte Carlo with finite-size scaling (`statphys`) and stochastic/quantum thermodynamics with fluctuation theorem audits (`thermo`).
- **Phase 3 — Agentic Research & Paper Reproductions**: MCP server and Agent Skills for automated parameter sweeps, protocol optimization, and community paper reproduction library.

## Contributing

Contributions are welcome across four well-scoped entry points:

1. **Domain Solvers & Observables** — Add a solver with analytical benchmark tests and conservation audits.
2. **Publication Figure Recipes** — Contribute journal presets or multi-panel physics plotting recipes.
3. **Paper Reproductions** — Submit self-contained `experiment.yaml` case studies under `reproductions/`.
4. **Interactive Presets & Docs** — Share browser exploration presets and documentation improvements.

Read [CONTRIBUTING.md](CONTRIBUTING.md) for external contributor guidelines and [AGENTS.md](AGENTS.md) for engineering standards and AI-assisted development rules.

## Citation

If PhaseBench supports your research, please cite it using GitHub's **Cite this repository** button or [CITATION.cff](CITATION.cff).

## License

Released under the [MIT License](LICENSE).
