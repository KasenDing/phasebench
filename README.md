<div align="center">

# PhaseBench

**Closed-loop computational physics workbench**<br>
Quantum mechanics · Statistical physics · Thermodynamics

[![License: MIT](https://img.shields.io/badge/License-MIT-162D4C.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-162D4C.svg)](pyproject.toml)
[![Schema v1.0](https://img.shields.io/badge/Schema-v1.0-0F766E.svg)](schemas/experiment.schema.json)
[![Workstreams](https://img.shields.io/badge/Workstreams-5_Parallel_Tracks-9E2A2B.svg)](WORKSTREAMS.md)

[Workstreams](WORKSTREAMS.md) · [Roadmap](docs/ROADMAP.md) · [Web Probes](web/index.html) · [Architecture](#architecture) · [Quick Start](#quick-start) · [Contributing](CONTRIBUTING.md) · [Agent Rules](AGENTS.md)

</div>

<p align="center">
  <img src="docs/assets/hero_plate.svg" alt="PhaseBench Closed-Loop Physics Plate" width="100%"/>
</p>

PhaseBench unifies interactive parameter intuition, physics-audited numerical solvers, reproducible experiment ledgers, and 1:1 publication-grade vector figures behind a single schema-first contract.

## Parallel Workstreams

Development is organized into **five decoupled tracks** anchored on `schemas/experiment.schema.json` and `src/phasebench/core/contracts.py`. Contributors can work on any open track independently without blocking on others.

| Track | Path | Status | Focus & Current State |
| :--- | :--- | :--- | :--- |
| **Core & Schema** | `core/`, `schemas/` | Complete (v1.0) | `DefaultExperimentRunner`, `run_single`/`run_sweep`/`iterate_step`, `data.npz` + `ledger.jsonl` ledger |
| **Physics Domains** | `domains/` | Active | `tdse_1d_split_step`, `ising_2d_mc`, `xy_2d_mc`, `langevin_jarzynski_1d` (next: 2D TDSE, Lindblad, Wolff, Crooks) |
| **Publication Figures** | `viz/` | Complete (v1.0) | 1:1 APS/Nature styles, 3 built-in `FigureRecipe` classes, LaTeX macros, automated QC |
| **Interactive Probe** | `web/` | Active | Zero-backend sandboxes (`web/index.html` 2D wavepacket, `web/ising.html` 2D Ising) with YAML export |
| **Agent Loop & Papers** | `agent/`, `reproductions/` | Active | `phasebench-mcp` JSON-RPC 2.0 server, `SKILL.md`/`program.md`, 4 reference reproductions |

See [WORKSTREAMS.md](WORKSTREAMS.md) for per-track checklists and [docs/ROADMAP.md](docs/ROADMAP.md) for milestone status.

## Quick Start

```bash
git clone https://github.com/KasenDing/phasebench.git
cd phasebench
uv sync --extra dev --extra quantum --extra viz
uv run pytest
```

### Core CLI & MCP Entry Points

```bash
# Inspect registered solvers, observables, figure recipes, and reproductions
phasebench list

# Validate an experiment specification against schemas/experiment.schema.json
phasebench validate reproductions/quantum_tunneling_1d/experiment.yaml

# Run a single experiment (default profile: web_preview) or a parameter sweep
phasebench run reproductions/quantum_tunneling_1d/experiment.yaml --profile web_preview
phasebench run reproductions/ising_2d_phase_transition/experiment.yaml --sweep --max-workers 4

# Render a 1:1 journal-width PDF/SVG/PNG plate and LaTeX numerical macros
phasebench plot runs/<run_id> --recipe tunneling_1d_multipanel --style aps_prl_single

# Start the zero-dependency JSON-RPC 2.0 MCP server over stdio
phasebench-mcp
```

`phasebench-mcp` exposes `phasebench_list`, `phasebench_validate`, `phasebench_run_single`, `phasebench_run_sweep`, and `phasebench_iterate_step` for autonomous audit-gated loops.

## Reproductions

Self-contained reference experiments driven strictly by `experiment.yaml`:

- **`reproductions/quantum_tunneling_1d/`** — 1D split-step FFT wavepacket barrier tunneling (`quantum.tdse_1d_split_step`, `tunneling_1d_multipanel`).
- **`reproductions/ising_2d_phase_transition/`** — 2D Ising Metropolis temperature sweep against the Onsager exact curve (`statphys.ising_2d_mc`, `ising_2d_order_parameter`).
- **`reproductions/jarzynski_1d_work/`** — 1D overdamped Langevin work distribution and Jarzynski free-energy estimator (`thermo.langevin_jarzynski_1d`, `jarzynski_work_distribution`).
- **`reproductions/xy_2d_bkt_transition/`** — 2D XY model helicity-modulus sweep across the Berezinskii–Kosterlitz–Thouless (BKT) transition (`statphys.xy_2d_mc`).

## Architecture

PhaseBench enforces a **thin core, wide plugins** boundary:

- **`schemas/`** — Canonical JSON Schema (`experiment.schema.json`) shared by Python and Web clients, separating physics definitions from compute profiles (`web_preview` vs. `paper_grade`).
- **`src/phasebench/core/`** — Typed protocols (`Solver`, `Observable`, `FigureRecipe`, `ExperimentRunner`), `AuditReport`, and `DefaultExperimentRunner` with schema validation and JSONL provenance logging (`data.npz` + `metadata.json` + `ledger.jsonl`).
- **`src/phasebench/domains/`** — Self-contained domain plugins (`quantum`, `statphys`, `thermo`) with analytical benchmark tests and conservation audits.
- **`src/phasebench/viz/`** — 1:1 physical-width journal styles (`aps_prl_single`, `aps_prl_double`, `nature_single`, `nature_double`), `FigureRecipe` library, LaTeX macro export (`macros.py`), and post-render layout QC (`qc.py`).
- **`web/`** — Browser-native interactive probes ([`web/index.html`](web/index.html), [`web/ising.html`](web/ising.html)) with zero install and schema-valid YAML export.
- **`src/phasebench/agent/`** — Lightweight MCP server (`mcp_server.py`), `SKILL.md`, and `program.md` closed-loop execution contracts.

## Contributing & Governance

- **External contributors**: Read [CONTRIBUTING.md](CONTRIBUTING.md) and pick any open track in [WORKSTREAMS.md](WORKSTREAMS.md).
- **Maintainers & AI agents**: Follow [AGENTS.md](AGENTS.md) for engineering constraints, visual quality standards, and periodic repository self-audits.
- **Citation**: Use GitHub's **Cite this repository** button or [CITATION.cff](CITATION.cff).

## License

Released under the [MIT License](LICENSE).
