# Parallel Workstreams

PhaseBench avoids linear, waterfall-style phases. All development is organized into **five decoupled tracks** that advance in parallel against two frozen v1.0 contracts:

- **Configuration contract**: `schemas/experiment.schema.json`
- **Python interface contract**: `src/phasebench/core/contracts.py`

Any contributor or maintainer can pick up work on an open track without blocking on others.

## Track A — Core Engine & Schema (`core/`, `schemas/`) — Complete (v0.6.0) · v0.6.x Open

**Goal**: Provide a minimal, rock-solid execution, provenance, and closed-loop iteration substrate.

- [x] Core protocols (`Solver`, `Observable`, `FigureRecipe`, `ExperimentRunner`)
- [x] Canonical `experiment.schema.json` (v1.0)
- [x] `DefaultExperimentRunner` (`run_single`, parallel `run_sweep`, `data.npz` + `metadata.json` + `ledger.jsonl` persistence)
- [x] Closed-loop `iterate_step` driver (audit-gated keep/discard with diff log)
- [x] CLI entry points (`phasebench list`, `validate`, `run`, `plot`)
- [x] Content-addressed `run_sweep` resume and parameter-point caching backed by `ledger.jsonl` (`compute_spec_hash`, thread-safe ledger appends, CLI `--no-resume`, MCP `cache_stats`)
- [x] **(v0.6.x / v0.7.0)** Optional native HDF5 storage backend (`src/phasebench/core/storage.py`, `DefaultExperimentRunner(storage_backend="hdf5")`, CLI `--storage hdf5`, and backend-isolated `ledger.jsonl` cache) alongside default compressed NumPy `.npz` archives
- [x] Optional `arxiv_doi` provenance metadata support in `experiment.schema.json`, `DefaultExperimentRunner` (`metadata.json` + `ledger.jsonl`, excluded from `compute_spec_hash`), CLI `validate`, and MCP `phasebench_inspect_ledger`

## Track B — Physics Domain Plugins (`domains/`) — Complete (v0.7.0, 30 Solvers, 10 × 3 Matrix)

**Goal**: Deliver audited, benchmarked numerical solvers across three parallel sub-tracks (**30 solvers** and **66 observables**).

- **Sub-track B1: Quantum (`domains/quantum/`)**
  - [x] 1D Split-Step FFT time-dependent Schrödinger solver (`quantum.tdse_1d_split_step`) with CAP absorbing boundaries & `quantum.transmission_coeff`
  - [x] 2D Split-Step FFT TDSE (`quantum.tdse_2d_split_step`) with double-slit diffraction & `quantum.transmission_2d`
  - [x] Open quantum systems Lindblad RK4 master equation (`quantum.lindblad_rk4`) with `quantum.excited_population` & `quantum.purity`
  - [x] 1D TFIM / XXZ Heisenberg spin-chain exact diagonalization (`quantum.spin_chain_ed`) with `quantum.ground_state_energy_per_site`, `quantum.spectral_gap`, and `quantum.entanglement_entropy`
  - [x] 1D Gross–Pitaevskii equation BEC soliton solver (`quantum.gpe_1d_split_step`) with `quantum.gpe_soliton_fidelity` & `quantum.gpe_energy`
  - [x] 1D Floquet periodically driven tight-binding chain (`quantum.floquet_1d`) with `quantum.floquet_bandwidth`, `quantum.floquet_return_prob`, and `quantum.floquet_mean_ipr`
  - [x] 2D Gross–Pitaevskii equation quantized vortex solver (`quantum.gpe_2d_vortex`) with `quantum.gpe_2d_angular_momentum`, `quantum.gpe_2d_vortex_charge`, and `quantum.gpe_2d_vortex_precession`
  - [x] 1D Non-Hermitian Hatano–Nelson / SSH skin-effect chain (`quantum.non_hermitian_skin_1d`) with `quantum.skin_spectral_winding`, `quantum.skin_gbz_beta`, and `quantum.skin_mean_ipr`
  - [x] 2D QWZ Chern insulator (`quantum.chern_insulator_2d`) with Fukui–Hatsugai–Suzuki quantized Chern number audit and ribbon chiral edge dispersion (`quantum.chern_number`, `quantum.bulk_gap`, `quantum.edge_localization_weight`)
  - [x] **(v0.7.0)** Driven-dissipative Floquet–Lindblad steady-state solver (`quantum.floquet_lindblad_1d`) with `quantum.floquet_ness_current`, `quantum.floquet_liouvillian_gap`, and `quantum.floquet_ness_purity`
- **Sub-track B2: Statistical Physics (`domains/statphys/`)**
  - [x] 2D Ising Metropolis Monte Carlo (`statphys.ising_2d_mc`) with Onsager $T_c$ benchmark & `statphys.magnetization`
  - [x] 2D Ising single-cluster Wolff Monte Carlo (`statphys.ising_2d_wolff`) with `statphys.binder_cumulant`
  - [x] 2D XY model (`statphys.xy_2d_mc`) with `statphys.helicity_modulus` and BKT transition benchmark
  - [x] 2D $q$-state Potts Wolff cluster updates (`statphys.potts_2d_wolff`) with `statphys.potts_order_parameter` & `statphys.potts_specific_heat`
  - [x] 3D Ising Wolff cluster Monte Carlo (`statphys.ising_3d_wolff`) with `statphys.binder_cumulant` & `statphys.magnetic_susceptibility`
  - [x] 2D square-lattice site percolation (`statphys.percolation_2d`) with `statphys.percolation_spanning_prob`, `statphys.percolation_strength`, and `statphys.percolation_mean_cluster_size`
  - [x] 2D Swendsen–Wang multi-cluster Monte Carlo (`statphys.swendsen_wang_2d`) with `statphys.sw_autocorr_time`, `statphys.sw_fk_susceptibility`, and `statphys.sw_largest_cluster_frac`
  - [x] 2D Ising Wang–Landau density-of-states sampler (`statphys.wang_landau_ising_2d`) with `statphys.wl_dos_entropy_span`, `statphys.wl_cv_peak`, and `statphys.wl_t_peak`
  - [x] 2D $\pm J$ Edwards–Anderson spin glass with parallel tempering (`statphys.spin_glass_2d_pt`) benchmarked against Mattis zero-frustration Onsager limit (`statphys.ea_order_parameter`, `statphys.sg_susceptibility`, `statphys.pt_swap_acceptance`)
  - [x] **(v0.7.0)** 1D open-boundary TASEP (`statphys.tasep_1d`) with exact finite-$L$ DEHP Matrix Product Ansatz benchmarks (`statphys.tasep_current`, `statphys.tasep_bulk_density`, `statphys.tasep_density_gradient`)
- **Sub-track B3: Thermodynamics (`domains/thermo/`)**
  - [x] 1D overdamped Langevin + Jarzynski equality (`thermo.langevin_jarzynski_1d`) with `thermo.jarzynski_free_energy`
  - [x] Crooks fluctuation theorem bidirectional BAR estimator (`thermo.crooks_bar`) with `thermo.crooks_free_energy`
  - [x] 1D underdamped Langevin BAOAB integrator (`thermo.langevin_baoab_1d`) with equipartition audit & `thermo.kinetic_temperature`
  - [x] 1D double-well Kramers escape-rate solver (`thermo.kramers_escape_1d`) with `thermo.kramers_escape_rate`
  - [x] 1D flashing Brownian ratchet solver (`thermo.flashing_ratchet_1d`) with `thermo.ratchet_drift_velocity` & `thermo.ratchet_stokes_efficiency`
  - [x] 1D Brownian stochastic heat engine solver (`thermo.brownian_heat_engine_1d`) with `thermo.heat_engine_power`, `thermo.heat_engine_efficiency`, and `thermo.heat_engine_entropy_production`
  - [x] 1D tilted periodic ring TUR & Reimann giant diffusion solver (`thermo.tur_ring_1d`) with `thermo.tur_product`, `thermo.tur_effective_diffusivity`, and `thermo.tur_entropy_production`
  - [x] 1D Brownian diffusion with Poisson stochastic resetting (`thermo.stochastic_resetting_1d`) with `thermo.resetting_mfpt`, `thermo.resetting_cv`, and `thermo.resetting_ness_variance`
  - [x] 2D Active Brownian Particles & Motility-Induced Phase Separation (`thermo.abp_mips_2d`) with WCA steric repulsion and dilute-limit ABP MSD audit (`thermo.mips_density_bimodality`, `thermo.swim_pressure`, `thermo.giant_number_fluct_exp`)
  - [x] **(v0.7.0)** 1D feedback-controlled Brownian Maxwell's demon (`thermo.maxwell_demon_1d`) with Sagawa–Ueda GJE & generalized second law benchmarks (`thermo.demon_extracted_work`, `thermo.demon_mutual_info`, `thermo.demon_info_efficiency`)

## Track C — Publication Figures & Visual QC (`viz/`) — Complete (v0.6.0) · v0.6.x Open

**Goal**: Turn audited `RunArtifact` outputs directly into journal-ready vector plates with zero manual touch-ups.

- [x] 1:1 physical print presets (`aps_prl_single`, `aps_prl_double`, `nature_single`, `nature_double`, `ieee_single`, `ieee_double`)
- [x] 30 built-in `FigureRecipe` classes covering every solver (`floquet_lindblad_1d_ness`, `tasep_1d_phase_diagram`, `maxwell_demon_1d_info_engine`, `tunneling_1d_multipanel`, `tdse_2d_probability_map`, `lindblad_qubit_decoherence`, `spin_chain_qpt_scaling`, `gpe_1d_soliton_dynamics`, `floquet_1d_localization`, `gpe_2d_vortex_dynamics`, `non_hermitian_skin_1d_spectrum`, `chern_insulator_2d_topology`, `ising_2d_order_parameter`, `ising_2d_binder_crossing`, `xy_2d_helicity_modulus`, `potts_2d_phase_transition`, `ising_3d_binder_susceptibility`, `percolation_2d_critical`, `swendsen_wang_2d_cluster_dynamics`, `wang_landau_2d_dos`, `spin_glass_2d_pt_overlap`, `jarzynski_work_distribution`, `crooks_work_overlap`, `baoab_equipartition_convergence`, `kramers_escape_arrhenius`, `flashing_ratchet_transport`, `brownian_heat_engine_tradeoff`, `tur_ring_1d_precision_bound`, `stochastic_resetting_1d_mfpt`, `abp_mips_2d_phase`)
- [x] Unified finite-size scaling (FSS) data-collapse & bootstrap band helper (`viz/fss.py`)
- [x] Automated LaTeX numerical macro export (`macros.py`)
- [x] Post-render visual QC inspection (`qc.py`)
- [x] CLI figure pipeline (`phasebench plot`)
- [x] Shared complex amplitude-phase dual-encoding primitive (`viz/complex_field.py`: `plot_complex_field`, `complex_to_rgb`, `add_complex_colorwheel`)

## Track D — Interactive Web Probes (`web/`) — Complete (v0.6.0) · v0.6.x Open

**Goal**: Provide zero-backend, 60 fps browser sandboxes across all three domains for fast parameter intuition that export directly to `experiment.yaml`.

- [x] 2D Schrödinger real-time canvas (`web/index.html`) with freehand potential drawing, 3 presets, and YAML export
- [x] Interactive 2D GPE quantized vortex probe (`web/gpe_vortex.html`) with dual density/phase view and click-to-imprint vortices
- [x] Interactive 1D Non-Hermitian skin-effect probe (`web/non_hermitian_skin.html`) with PBC winding $w(E_B)$, GBZ circle, and live bulk pulse
- [x] Interactive 2D QWZ Chern insulator probe (`web/chern_insulator.html`) with Berry curvature map, ribbon chiral edge dispersion, and YAML export
- [x] Interactive 2D Ising live-temperature probe (`web/ising.html`) with YAML export
- [x] Interactive 2D Swendsen–Wang FK multi-cluster & Metropolis comparison probe (`web/swendsen_wang.html`) with live Onsager & $\hat{\tau}_{\text{int}}$ telemetry
- [x] Interactive 2D Ising Wang–Landau density-of-states probe (`web/wang_landau.html`) with Beale $L=4$ & Kaufman $C_v(T)$ benchmarks
- [x] Interactive 2D Edwards–Anderson spin glass parallel tempering probe (`web/spin_glass_pt.html`) with dual-copy A/B overlap $P(q)$ and PT walker trajectory
- [x] Interactive 1D TUR & Reimann giant diffusion probe (`web/tur_ring.html`) with browser-native Reimann quadrature and live Langevin ensemble
- [x] Interactive 1D Stochastic Resetting probe (`web/stochastic_resetting.html`) with Evans–Majumdar MFPT & Laplace cusp NESS
- [x] Interactive 2D Active Brownian Particles (MIPS) probe (`web/abp_mips.html`) with Otsu $P(\phi_{\text{loc}})$ bimodality, swim-pressure ratio, and GNF scaling
- [x] **(v0.7.0)** Interactive 1D Brownian Maxwell's demon probe (`web/maxwell_demon.html`) with live feedback trap, `P(W_ext)` histogram, Sagawa–Ueda GJE vs. efficacy, and YAML export
- [x] **(v0.7.0)** Interactive 1D Floquet–Lindblad NESS probe (`web/floquet_lindblad.html`) with exact CPTP superoperator spectrum, NESS density matrix `ρ_ss`, Bessel CDT suppression, stroboscopic relaxation, and YAML export
- [x] **(v0.7.0)** Interactive 1D open-boundary TASEP probe (`web/tasep.html`) with live exclusion hopping, kymograph, clickable `(α, β)` phase diagram, exact finite-`L` DEHP density profile, and YAML export
- [x] **(v0.7.0)** Interactive 1D Brownian heat engine probe (`web/brownian_heat_engine.html`) with live breathing optical trap, `(κ, ⟨x²⟩)` work loop, Carnot/Stirling `P(τ)`–`η(τ)` trade-off, and YAML export (completing 5 × 3 = 15 probe hub)
- [x] Unified three-domain probe hub (`web/hub.html`) with live domain filtering, instant search, and CLI copy
- [ ] **(v0.6.x)** Enable live GitHub Pages deployment (`.github/workflows/pages.yml`, requires `workflow` scope)
- [ ] **(v0.7.0+)** WebGL2 / WebGPU solver option for `512x512` lattices and large active-matter swarms

## Track E — Agentic Loop & Paper Reproductions (`agent/`, `reproductions/`) — Active

**Goal**: Enable human-in-the-loop and autonomous agent workflows for parameter discovery and reproducible papers.

- [x] Zero-dependency JSON-RPC 2.0 MCP server (`phasebench-mcp`) exposing 7 tools (`phasebench_list`, `phasebench_validate`, `phasebench_run_single`, `phasebench_run_sweep`, `phasebench_iterate_step`, `phasebench_plot`, and `phasebench_inspect_ledger`)
- [x] Cross-host `SKILL.md` and `program.md` execution contracts
- [x] 30 reference reproductions under `reproductions/` (paired 1-to-1 with all 30 solvers and 30 `FigureRecipe`s)
- [x] Zero-friction GitHub Codespaces environment (`.devcontainer/devcontainer.json`)
- [x] **(v0.7.0)** Community Reproduction Gallery (`docs/GALLERY.md`) with `arxiv_doi` links and automated SVG/Markdown audit badge generator (`phasebench gallery`)
