<div align="center">

# PhaseBench

**Closed-loop computational physics workbench**<br>
Quantum mechanics · Statistical physics · Thermodynamics

[![License: MIT](https://img.shields.io/badge/License-MIT-162D4C.svg)](LICENSE)
[![Release: v0.8.0](https://img.shields.io/badge/Release-v0.8.0-0F766E.svg)](CHANGELOG.md)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-162D4C.svg)](pyproject.toml)
[![Schema v1.1](https://img.shields.io/badge/Schema-v1.1-0F766E.svg)](schemas/experiment.schema.json)
[![Tests: 360 Passing](https://img.shields.io/badge/Tests-360_Passing-0F766E.svg)](tests/)

[Guide](docs/GUIDE.md) · [Workstreams](WORKSTREAMS.md) · [Roadmap](docs/ROADMAP.md) · [Gallery](docs/GALLERY.md) · [Changelog](CHANGELOG.md) · [Web Probes](web/hub.html) · [Architecture](#architecture) · [Quick Start](#quick-start) · [Contributing](CONTRIBUTING.md) · [Agent Rules](AGENTS.md)

</div>

<p align="center">
  <img src="docs/assets/hero_plate.svg" alt="PhaseBench Closed-Loop Physics Plate" width="100%"/>
</p>

PhaseBench unifies interactive parameter intuition, physics-audited numerical solvers, reproducible experiment ledgers, and 1:1 publication-grade vector figures behind a single schema-first contract.

## v0.8.0 Milestone Snapshot

- **33 audited physics solvers** forming a symmetric **11 × 3** matrix across three domains (11 quantum, 11 statistical physics, 11 thermodynamics)
- **75 typed observables** with uncertainty quantification and LaTeX macro bindings
- **33 built-in 1:1 `FigureRecipe` classes** paired one-to-one with every solver (unified on `load_run_data` for `.npz` and native `.h5` runs, zero Matplotlib layout warnings), 6 journal presets (`aps_prl`, `nature`, `ieee`), unified finite-size scaling collapse (`viz/fss.py`), complex amplitude-phase dual encoding (`viz/complex_field.py`), and automated layout QC
- **Schema v1.1 multi-seed ensembles (`seeds: [...]`)**, **multi-run comparison & diff engine** (`phasebench compare` / `core/compare.py`), and **opt-in Numba/JAX JIT inner-loop acceleration** (`core/accel.py`, preserving pure NumPy/SciPy as the default zero-compilation path)
- **33 reference reproductions** indexed in [`docs/GALLERY.md`](docs/GALLERY.md) with 33/33 verified `arxiv_doi` provenance badges, **18 zero-backend browser probes** (6 quantum, 6 statistical physics, 6 thermodynamics) linked from [`web/hub.html`](web/hub.html), CLI (`phasebench`), 9-tool stdio MCP server (`phasebench-mcp`), optional native HDF5 storage backend, and **360 analytical and unit tests**

## Parallel Workstreams

Development is organized into **five decoupled tracks** anchored on `schemas/experiment.schema.json` and `src/phasebench/core/contracts.py`. Contributors can work on any open track independently without blocking on others.

| Track | Path | Status | Focus & Current State |
| :--- | :--- | :--- | :--- |
| **Core & Schema** | `core/`, `schemas/` | Complete (v0.8.0) | `DefaultExperimentRunner`, Schema v1.1 multi-seed ensembles (`seeds`), `run_single`/resumable `run_sweep`/`iterate_step`, multi-run comparison (`core/compare.py`), opt-in Numba/JAX hooks (`core/accel.py`), optional native HDF5 (`.h5`), `arxiv_doi` provenance, `ledger.jsonl` |
| **Physics Domains** | `domains/` | Complete (v0.8.0) | 33 audited solvers & 75 observables (11 × 3 matrix): 1D/2D TDSE, Lindblad RK4, Spin-Chain ED, 1D GPE Solitons, 1D Floquet Chain, 1D Floquet–Lindblad NESS, 2D GPE Quantized Vortices, 1D Non-Hermitian Skin Effect, 2D QWZ Chern Insulator, 1D Anderson/MBL Localization, 2D/3D Ising & 2D $q$-Potts Wolff, 2D XY, 2D Site Percolation, 2D Swendsen–Wang FK Clusters, 2D Ising Wang–Landau DOS, 2D EA Spin Glass Parallel Tempering, 1D Open-Boundary TASEP, 1D KPZ Interface Growth, Jarzynski, Crooks BAR, BAOAB Langevin, Kramers Escape, Flashing Ratchet, Brownian Heat Engine, 1D TUR Ring, 1D Stochastic Resetting, 2D Active Brownian Particles (MIPS), 1D Brownian Maxwell's Demon, 1D Stochastic Kuramoto Synchronization |
| **Publication Figures** | `viz/` | Complete (v0.8.0) | 1:1 APS/Nature/IEEE styles, 33 built-in `FigureRecipe` classes supporting `.npz` & `.h5` with zero Matplotlib warnings, FSS collapse & bootstrap bands (`viz/fss.py`), complex amplitude-phase dual encoding (`plot_complex_field`), LaTeX numerical macros, automated layout QC |
| **Interactive Probes** | `web/` | Complete (v0.8.0) | Unified [`web/hub.html`](web/hub.html) linking all 18 zero-backend probes (6 × 3 symmetric matrix) with live domain filtering, search, CLI copy, and schema-valid YAML export |
| **Agent Loop & Papers** | `agent/`, `reproductions/` | Active | 9-tool `phasebench-mcp` JSON-RPC 2.0 server, `SKILL.md`/`program.md`, 33 reference reproductions indexed in [`docs/GALLERY.md`](docs/GALLERY.md) with 33/33 `arxiv_doi` audit badges, Codespaces `.devcontainer` |

See [WORKSTREAMS.md](WORKSTREAMS.md) for per-track checklists, [docs/ROADMAP.md](docs/ROADMAP.md) for milestone planning, and [CHANGELOG.md](CHANGELOG.md) for v0.8.0 release notes.

## Quick Start

```bash
git clone https://github.com/KasenDing/phasebench.git
cd phasebench
uv sync --extra dev --extra quantum --extra viz
uv run pytest
```

Optional acceleration extras (`pip install 'phasebench[numba]'`, `'phasebench[jax]'`, or `'phasebench[accel]'`) unlock opt-in JIT inner loops via `compute_profiles.<profile>.accel` or `PHASEBENCH_ACCEL=auto` while keeping pure NumPy/SciPy as the default zero-compilation path. Or launch a ready-to-run cloud workspace directly in **GitHub Codespaces** via `.devcontainer/devcontainer.json`.

### Core CLI & MCP Entry Points

```bash
# Inspect registered solvers, observables, figure recipes, and reproductions
phasebench list

# Validate an experiment specification against schemas/experiment.schema.json
phasebench validate reproductions/quantum_anderson_mbl_1d/experiment.yaml

# Run a single experiment (default profile: web_preview) or a parameter sweep
phasebench run reproductions/statphys_kpz_1d_growth/experiment.yaml --profile web_preview
phasebench run reproductions/thermo_kuramoto_noise_1d/experiment.yaml --sweep --max-workers 4

# Compare two runs side-by-side (observable deltas, z-scores, and optional 1:1 diff plate)
phasebench compare runs/<run_a> runs/<run_b>

# Render a 1:1 journal-width PDF/SVG/PNG plate and LaTeX numerical macros
phasebench plot runs/<run_id> --recipe anderson_mbl_1d_statistics --style nature_double

# Regenerate the Community Reproduction Gallery & arxiv_doi audit badges
phasebench gallery --output docs/GALLERY.md

# Start the zero-dependency JSON-RPC 2.0 MCP server over stdio
phasebench-mcp
```

`phasebench-mcp` exposes 9 tools (`phasebench_list`, `phasebench_validate`, `phasebench_run_single`, `phasebench_run_sweep`, `phasebench_iterate_step`, `phasebench_plot`, `phasebench_inspect_ledger`, `phasebench_gallery`, and `phasebench_compare_runs`) for autonomous audit-gated loops.

## Reproductions

Self-contained reference experiments driven strictly by `experiment.yaml`, each paired one-to-one with a dedicated 1:1 `FigureRecipe`:

- **Quantum Mechanics (11)**
  - `reproductions/quantum_tunneling_1d/` — 1D split-step FFT wavepacket barrier tunneling (`quantum.tdse_1d_split_step`, `tunneling_1d_multipanel`).
  - `reproductions/quantum_tdse_2d_double_slit/` — 2D split-step FFT double-slit diffraction with complex absorbing boundaries (`quantum.tdse_2d_split_step`, `tdse_2d_probability_map`).
  - `reproductions/quantum_lindblad_qubit/` — Open two-level qubit amplitude damping & pure dephasing under RK4 GKSL evolution (`quantum.lindblad_rk4`, `lindblad_qubit_decoherence`).
  - `reproductions/quantum_tfim_spin_chain/` — 1D transverse-field Ising / XXZ Heisenberg spin-chain exact diagonalization & quantum phase transition scaling (`quantum.spin_chain_ed`, `spin_chain_qpt_scaling`).
  - `reproductions/quantum_gpe_soliton/` — 1D Gross–Pitaevskii equation BEC bright/dark soliton dynamics via Strang split-step FFT (`quantum.gpe_1d_split_step`, `gpe_1d_soliton_dynamics`).
  - `reproductions/quantum_floquet_driven_1d/` — 1D AC-driven Floquet tight-binding chain quasienergy bandwidth collapse & Dunlap–Kenkre dynamical localization (`quantum.floquet_1d`, `floquet_1d_localization`).
  - `reproductions/quantum_gpe_2d_vortex/` — 2D Gross–Pitaevskii BEC quantized vortex precession, phase-winding plaquette detection & angular-momentum conservation (`quantum.gpe_2d_vortex`, `gpe_2d_vortex_dynamics`).
  - `reproductions/quantum_non_hermitian_skin_1d/` — 1D Non-Hermitian Hatano–Nelson / SSH skin-effect chain PBC complex spectral winding, OBC real-spectrum collapse & GBZ $\beta = \sqrt{t_R/t_L}$ localization (`quantum.non_hermitian_skin_1d`, `non_hermitian_skin_1d_spectrum`).
  - `reproductions/quantum_chern_insulator_2d/` — 2D Qi–Wu–Zhang (QWZ) Chern insulator Fukui–Hatsugai–Suzuki discrete Berry curvature, quantized Chern number $C \in \{-1, 0, +1\}$, and ribbon chiral edge-state dispersion (`quantum.chern_insulator_2d`, `chern_insulator_2d_topology`).
  - `reproductions/quantum_floquet_lindblad_1d/` — 1D driven-dissipative Floquet–Lindblad CPTP superoperator NESS, Bessel CDT current suppression, and Floquet Liouvillian gap (`quantum.floquet_lindblad_1d`, `floquet_lindblad_1d_ness`).
  - `reproductions/quantum_anderson_mbl_1d/` — 1D disordered spin-chain Many-Body / Anderson Localization auditing Poisson-to-GOE adjacent level-spacing ratio $\langle r \rangle$, Néel imbalance $\overline{\mathcal{I}}_\infty$, and logarithmic entanglement growth $S(t) \sim \ln t$ (`quantum.anderson_mbl_1d`, `anderson_mbl_1d_statistics`, DOI `10.1103/PhysRevB.82.174411`).
- **Statistical Physics (11)**
  - `reproductions/ising_2d_phase_transition/` — 2D Ising Metropolis temperature sweep against the Onsager exact curve (`statphys.ising_2d_mc`, `ising_2d_order_parameter`).
  - `reproductions/ising_2d_wolff_critical/` — 2D Ising single-cluster Wolff updates with fourth-order Binder cumulant crossing (`statphys.ising_2d_wolff`, `ising_2d_binder_crossing`).
  - `reproductions/xy_2d_bkt_transition/` — 2D XY model helicity-modulus sweep targeting the Berezinskii–Kosterlitz–Thouless (BKT) transition (`statphys.xy_2d_mc`, `xy_2d_helicity_modulus`).
  - `reproductions/statphys_potts_2d_wolff/` — 2D $q$-state Potts Wolff cluster sweep contrasting continuous ($q \le 4$) and first-order ($q > 4$) transitions (`statphys.potts_2d_wolff`, `potts_2d_phase_transition`).
  - `reproductions/ising_3d_wolff_critical/` — 3D Ising Wolff cluster finite-size Binder cumulant crossing & susceptibility peak (`statphys.ising_3d_wolff`, `ising_3d_binder_susceptibility`).
  - `reproductions/statphys_percolation_2d/` — 2D square-lattice site percolation spanning probability, Cardy crossing benchmark, and critical fractal cluster statistics (`statphys.percolation_2d`, `percolation_2d_critical`).
  - `reproductions/statphys_swendsen_wang_2d/` — 2D Swendsen–Wang multi-cluster Monte Carlo critical autocorrelation decay, FK susceptibility & cluster distribution audit (`statphys.swendsen_wang_2d`, `swendsen_wang_2d_cluster_dynamics`).
  - `reproductions/statphys_wang_landau_ising_2d/` — 2D Ising Wang–Landau microcanonical density of states $\ln g(E)$ benchmarked against exact Beale DOS & Kaufman canonical specific heat $C_v(T)$ (`statphys.wang_landau_ising_2d`, `wang_landau_2d_dos`).
  - `reproductions/statphys_spin_glass_2d_pt/` — 2D $\pm J$ Edwards–Anderson spin glass parallel tempering with replica overlap distribution $P(q)$, spin-glass susceptibility $\chi_{\text{SG}}$, and Mattis zero-frustration gauge audit (`statphys.spin_glass_2d_pt`, `spin_glass_2d_pt_overlap`).
  - `reproductions/statphys_tasep_1d/` — 1D open-boundary Totally Asymmetric Simple Exclusion Process (TASEP) audited against exact finite-$L$ DEHP Matrix Product Ansatz currents and density profiles across LD, HD, MC, and shock coexistence regimes (`statphys.tasep_1d`, `tasep_1d_phase_diagram`, DOI `10.1088/0305-4470/26/7/011`).
  - `reproductions/statphys_kpz_1d_growth/` — 1D Kardar–Parisi–Zhang (KPZ) RSOS / Random Deposition interface growth auditing Family–Vicsek dynamic scaling ($\beta = 1/3$, $\alpha = 1/2$, $z = 3/2$) and Tracy–Widom GOE height-fluctuation statistics (`statphys.kpz_1d_growth`, `kpz_1d_family_vicsek`, DOI `10.1103/PhysRevLett.56.889`).
- **Thermodynamics & Stochastic Dynamics (11)**
  - `reproductions/jarzynski_1d_work/` — 1D overdamped Langevin work distribution and Jarzynski free-energy estimator (`thermo.langevin_jarzynski_1d`, `jarzynski_work_distribution`).
  - `reproductions/crooks_1d_bar/` — Bidirectional Langevin forward/reverse work overlap and Bennett Acceptance Ratio (BAR) free-energy estimation (`thermo.crooks_bar`, `crooks_work_overlap`).
  - `reproductions/thermo_baoab_equipartition/` — 1D underdamped Langevin BAOAB integrator audited against kinetic and potential equipartition (`thermo.langevin_baoab_1d`, `baoab_equipartition_convergence`).
  - `reproductions/thermo_kramers_escape/` — 1D double-well overdamped Kramers escape-rate survival decay & Arrhenius barrier scaling (`thermo.kramers_escape_1d`, `kramers_escape_arrhenius`).
  - `reproductions/thermo_flashing_ratchet/` — 1D flashing Brownian ratchet nonequilibrium drift velocity & Stokes transport efficiency (`thermo.flashing_ratchet_1d`, `flashing_ratchet_transport`).
  - `reproductions/thermo_brownian_heat_engine/` — 1D Brownian stochastic heat engine power–efficiency trade-off against Curzon–Ahlborn & Carnot bounds with entropy-production audit (`thermo.brownian_heat_engine_1d`, `brownian_heat_engine_tradeoff`).
  - `reproductions/thermo_tur_ring_1d/` — 1D tilted periodic ring Barato–Seifert TUR precision bound ($\mathcal{Q} \ge 2$) & Reimann giant diffusion enhancement (`thermo.tur_ring_1d`, `tur_ring_1d_precision_bound`).
  - `reproductions/thermo_stochastic_resetting_1d/` — 1D Brownian diffusion with Poisson resetting benchmarking Evans–Majumdar optimal MFPT $\langle T(r^*) \rangle$, Pal–Reuveni universal $\mathrm{CV}(r^*) = 1$, and Laplace cusp NESS (`thermo.stochastic_resetting_1d`, `stochastic_resetting_1d_mfpt`).
  - `reproductions/thermo_abp_mips_2d/` — 2D Active Brownian Particles (WCA steric repulsion) motility-induced phase separation local packing bimodality $\Delta\phi$, swim pressure suppression $P_{\text{swim}} < P_{\text{swim}}^{(0)}$, and giant number fluctuation scaling $\Delta N \propto \langle N \rangle^\alpha$ (`thermo.abp_mips_2d`, `abp_mips_2d_phase`).
  - `reproductions/thermo_maxwell_demon_1d/` — 1D feedback-controlled Brownian Maxwell's demon benchmarking the Sagawa–Ueda generalized second law $\langle W_{\text{ext}} \rangle \le k_B T \langle I \rangle$, generalized Jarzynski equality $\langle e^{-\beta W - I} \rangle = 1$, feedback efficacy $\gamma > 1$, and Murashita–Funo–Ueda absolute irreversibility at $\varepsilon = 0$ (`thermo.maxwell_demon_1d`, `maxwell_demon_1d_info_engine`, DOI `10.1103/PhysRevLett.104.090602`).
  - `reproductions/thermo_kuramoto_noise_1d/` — 1D Stochastic Kuramoto oscillator synchronization auditing exact Sakaguchi–Kuramoto critical coupling $K_c = 2(\gamma + D)$, synchronization order parameter $R(K)$, and nonequilibrium phase-slip entropy production (`thermo.kuramoto_noise_1d`, `kuramoto_noise_synchronization`, DOI `10.1103/RevModPhys.77.137`).

## Architecture

PhaseBench enforces a **thin core, wide plugins** boundary:

- **`schemas/`** — Canonical JSON Schema (`experiment.schema.json`, v1.1) shared by Python and Web clients, separating physics definitions from compute profiles (`web_preview` vs. `paper_grade`) with backward-compatible multi-seed ensembles (`seeds: [...]`).
- **`src/phasebench/core/`** — Typed protocols (`Solver`, `Observable`, `FigureRecipe`, `ExperimentRunner`), `AuditReport`, `DefaultExperimentRunner` with schema validation and JSONL provenance logging (`data.npz` or optional native `data.h5` + `metadata.json` + `ledger.jsonl`), multi-run comparison (`compare.py`), and opt-in Numba/JAX acceleration hooks (`accel.py`).
- **`src/phasebench/domains/`** — Self-contained domain plugins (`quantum`, `statphys`, `thermo`) providing 33 audited solvers, 75 observables, and analytical benchmark test suites.
- **`src/phasebench/viz/`** — 1:1 physical-width journal styles (`aps_prl_single`, `aps_prl_double`, `nature_single`, `nature_double`, `ieee_single`, `ieee_double`), 33 built-in `FigureRecipe` classes with zero Matplotlib layout warnings, unified finite-size scaling collapse & bootstrap bands (`fss.py`), complex amplitude-phase dual encoding (`complex_field.py`), LaTeX macro export (`macros.py`), and post-render layout QC (`qc.py`).
- **`web/`** — Unified browser probe hub ([`web/hub.html`](web/hub.html)) linking all 18 zero-backend interactive probes (6 × 3 symmetric matrix) with zero install and schema-valid YAML export.
- **`src/phasebench/agent/`** — Lightweight 9-tool MCP server (`mcp_server.py`), `SKILL.md`, and `program.md` closed-loop execution contracts.

## Contributing & Governance

- **External contributors**: Read [CONTRIBUTING.md](CONTRIBUTING.md) and pick any open track in [WORKSTREAMS.md](WORKSTREAMS.md).
- **Maintainers & AI agents**: Follow [AGENTS.md](AGENTS.md) for engineering constraints, visual quality standards, and periodic repository self-audits.
- **Citation**: Use GitHub's **Cite this repository** button or [CITATION.cff](CITATION.cff).

## License

Released under the [MIT License](LICENSE).
