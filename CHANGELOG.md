# Changelog

All notable changes to PhaseBench are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-29

Initial milestone release delivering a complete 3 × 3 audited physics matrix, 1:1 publication figure pipeline, zero-backend browser probes, CLI, and stdio MCP server.

### Added

- **Core Engine & Schema (`schemas/`, `src/phasebench/core/`)**
  - Canonical `schemas/experiment.schema.json` (v1.0) separating physics parameters from compute profiles (`web_preview`, `paper_grade`).
  - Typed protocol contracts (`Solver`, `Observable`, `FigureRecipe`, `ExperimentRunner`) and structured `AuditReport`.
  - `DefaultExperimentRunner` supporting `run_single`, parallel `run_sweep`, audit-gated `iterate_step`, and provenance logging (`data.npz`, `metadata.json`, `ledger.jsonl`).
- **Physics Domains (`src/phasebench/domains/`) — 9 Solvers & 10 Observables**
  - *Quantum*: `quantum.tdse_1d_split_step` (`quantum.transmission_coeff`), `quantum.tdse_2d_split_step` with CAP absorbing boundaries (`quantum.transmission_2d`), and `quantum.lindblad_rk4` (`quantum.excited_population`, `quantum.purity`).
  - *Statistical Physics*: `statphys.ising_2d_mc` (`statphys.magnetization`), `statphys.ising_2d_wolff` single-cluster Monte Carlo (`statphys.binder_cumulant`), and `statphys.xy_2d_mc` (`statphys.helicity_modulus`).
  - *Thermodynamics*: `thermo.langevin_jarzynski_1d` (`thermo.jarzynski_free_energy`), `thermo.crooks_bar` (`thermo.crooks_free_energy`), and `thermo.langevin_baoab_1d` underdamped BAOAB integrator (`thermo.kinetic_temperature`).
- **1:1 Publication Figure Pipeline (`src/phasebench/viz/`) — 9 Built-in Recipes**
  - Journal presets (`aps_prl_single`, `aps_prl_double`, `nature_single`, `nature_double`), Oxford Navy / Muted Teal / Burgundy Crimson palette, LaTeX numerical macro export (`macros.py`), and automated layout QC (`qc.py`).
  - Nine 1:1 `FigureRecipe` classes mapped one-to-one across all solvers: `tunneling_1d_multipanel`, `tdse_2d_probability_map`, `lindblad_qubit_decoherence`, `ising_2d_order_parameter`, `ising_2d_binder_crossing`, `xy_2d_helicity_modulus`, `jarzynski_work_distribution`, `crooks_work_overlap`, and `baoab_equipartition_convergence`.
- **Interactive Web Probes, CLI, MCP & Reproductions**
  - Zero-backend browser probes in `web/index.html` (2D quantum wavepacket) and `web/ising.html` (2D Ising live-temperature probe) with schema-valid YAML export.
  - CLI (`phasebench list|validate|run|plot`) and zero-dependency JSON-RPC 2.0 MCP server (`phasebench-mcp`).
  - Nine reference reproductions under `reproductions/` and Codespaces `.devcontainer/devcontainer.json`.
  - Full automated test suite (**61 passing tests** across 11 analytical and unit test modules).
