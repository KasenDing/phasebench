# Changelog

All notable changes to PhaseBench are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.8.0] - 2027-01-01

Expanded PhaseBench to a symmetric **11 × 3 audited physics matrix** (**33 solvers**, **75 typed observables**, **33 built-in 1:1 `FigureRecipe` classes**, **33 reference reproductions** with 33/33 verified `arxiv_doi` provenance badges, **18 zero-backend browser probes** forming a symmetric **6 × 3** hub, **Schema v1.1 multi-seed ensembles**, **multi-run comparison & diff engine**, **opt-in Numba/JAX JIT acceleration hooks**, a **9-tool MCP server**, zero Matplotlib layout warnings, and **360 passing tests**).

### Added

- **Physics Domains (`src/phasebench/domains/`) — +3 Solvers & +9 Observables (33 Solvers / 75 Observables Total)**
  - *Quantum*:
    - `quantum.anderson_mbl_1d` — 1D disordered spin-chain Many-Body / Anderson Localization solver auditing Poisson-to-GOE adjacent level-spacing ratio $\langle r \rangle \in [0.386, 0.531]$, long-time Néel imbalance $\overline{\mathcal{I}}_\infty$, and logarithmic entanglement growth $S(t) \sim \ln t$ (`quantum.mbl_level_spacing_ratio`, `quantum.mbl_neel_imbalance`, `quantum.mbl_entanglement_entropy`).
  - *Statistical Physics*:
    - `statphys.kpz_1d_growth` — 1D Kardar–Parisi–Zhang (KPZ) interface growth solver (RSOS / Random Deposition) auditing Family–Vicsek dynamic scaling ($\beta = 1/3$, $\alpha = 1/2$, $z = 3/2$) and Tracy–Widom GOE height-fluctuation skewness & kurtosis (`statphys.kpz_growth_exponent`, `statphys.kpz_saturation_width`, `statphys.kpz_height_skewness`).
  - *Thermodynamics*:
    - `thermo.kuramoto_noise_1d` — 1D stochastic Kuramoto oscillator synchronization solver auditing exact Sakaguchi–Kuramoto critical coupling $K_c = 2(\gamma + D)$, synchronization order parameter $R(K)$, and nonequilibrium phase-slip entropy production (`thermo.kuramoto_order_parameter`, `thermo.kuramoto_critical_coupling`, `thermo.kuramoto_entropy_production`).
- **1:1 Publication Figure Pipeline (`src/phasebench/viz/`) — +3 Modular Recipes (33 Total) & Zero Layout Warnings**
  - `anderson_mbl_1d_statistics` (`src/phasebench/viz/anderson_mbl_1d_recipe.py`), `kpz_1d_family_vicsek` (`src/phasebench/viz/kpz_1d_growth_recipe.py`), and `kuramoto_noise_synchronization` (`src/phasebench/viz/kuramoto_noise_1d_recipe.py`).
  - Migrated `floquet_lindblad_1d_recipe.py`, `maxwell_demon_1d_recipe.py`, and `tasep_1d_recipe.py` to explicit `subplots_adjust` margins, achieving zero Matplotlib `tight_layout` warnings across the entire test suite.
- **Zero-Backend Interactive Browser Probes (`web/`) — +3 New Probes (18 Total, Symmetric 6 × 3 Matrix)**
  - `web/anderson_mbl.html`, `web/kpz_growth.html`, and `web/kuramoto_sync.html` integrated into `web/hub.html` (6 Quantum, 6 Statistical Physics, 6 Thermodynamics) with schema-valid YAML export.
- **Core Engine, Schema v1.1, Multi-Run Comparison & Opt-In JIT Acceleration**
  - Backward-compatible Schema v1.1 multi-seed ensemble aggregation (`seeds: [...]`) in `DefaultExperimentRunner` with automatic standard error and deterministic bootstrap 95% confidence intervals in `metadata.json` and `ledger.jsonl`.
  - Multi-run comparison & diff engine (`src/phasebench/core/compare.py`, CLI `phasebench compare <run_a> <run_b>`) producing observable delta/z-score summaries and optional 1:1 comparison plates.
  - Opt-in Numba/JAX JIT inner-loop acceleration hooks (`src/phasebench/core/accel.py`, `numba`/`jax`/`accel` extras in `pyproject.toml`) wired into `statphys.ising_2d_mc` and `thermo.langevin_baoab_1d` while preserving pure NumPy/SciPy as the default zero-compilation path.
  - Expanded `phasebench-mcp` from 7 to 9 tools by adding `phasebench_gallery` and `phasebench_compare_runs`.
- **Reference Reproductions, Visual Overview & Verification**
  - Added `reproductions/quantum_anderson_mbl_1d/`, `reproductions/statphys_kpz_1d_growth/`, and `reproductions/thermo_kuramoto_noise_1d/` with verified `arxiv_doi` provenance (33/33 in `docs/GALLERY.md`).
  - Upgraded `docs/assets/hero_plate.svg` (and `scripts/build_compact_hero_svg.py`) to the symmetric 11 × 3 v0.8.0 matrix, 18 probes, 9-tool MCP server, and 360 passing tests.
  - Expanded automated test suite from 329 to **360 passing tests** with strict zero-warning enforcement for Matplotlib and PhaseBench.

### Changed

- Bumped package version (`pyproject.toml`, `phasebench.__version__`, `phasebench-mcp` `SERVER_INFO`, and `CITATION.cff`) to `0.8.0`.

## [0.7.0] - 2026-12-31

Expanded PhaseBench to a symmetric **10 × 3 audited physics matrix** (**30 solvers**, **66 typed observables**, **30 built-in 1:1 `FigureRecipe` classes**, **30 reference reproductions** with 30/30 verified `arxiv_doi` provenance badges, **15 zero-backend browser probes** forming a symmetric **5 × 3** hub, optional native **HDF5 (`.h5`)** storage, and **329 passing tests**).

### Added

- **Physics Domains (`src/phasebench/domains/`) — +3 Solvers & +9 Observables (30 Solvers / 66 Observables Total)**
  - *Quantum*:
    - `quantum.floquet_lindblad_1d` — 1D driven-dissipative Floquet–Lindblad CPTP superoperator non-equilibrium steady-state (NESS) solver with Bessel coherent destruction of tunneling (CDT) current suppression and Floquet Liouvillian spectral gap audits (`quantum.floquet_ness_current`, `quantum.floquet_liouvillian_gap`, `quantum.floquet_ness_purity`).
  - *Statistical Physics*:
    - `statphys.tasep_1d` — 1D open-boundary Totally Asymmetric Simple Exclusion Process (TASEP) solver audited against exact finite-$L$ Derrida–Evans–Hakim–Pasquier (DEHP) Matrix Product Ansatz currents and density profiles across low-density (LD), high-density (HD), maximal-current (MC), and shock coexistence regimes (`statphys.tasep_current`, `statphys.tasep_bulk_density`, `statphys.tasep_density_gradient`).
  - *Thermodynamics*:
    - `thermo.maxwell_demon_1d` — 1D feedback-controlled Brownian Maxwell's demon solver benchmarking the Sagawa–Ueda generalized second law $\langle W_{\text{ext}} \rangle \le k_B T \langle I \rangle$, generalized Jarzynski equality $\langle e^{-\beta W - I} \rangle = 1$, feedback efficacy $\gamma > 1$, and Murashita–Funo–Ueda absolute irreversibility at $\varepsilon = 0$ (`thermo.demon_extracted_work`, `thermo.demon_mutual_info`, `thermo.demon_info_efficiency`).
- **1:1 Publication Figure Pipeline (`src/phasebench/viz/`) — +3 Modular Recipes (30 Total) & Unified `.npz`/`.h5` Loading**
  - `floquet_lindblad_1d_ness` (`src/phasebench/viz/floquet_lindblad_1d_recipe.py`) — NESS density matrix $|\rho_{\text{ss}}|$, Floquet superoperator eigenvalue spectrum inside the unit disk, and Bessel CDT current suppression curve.
  - `tasep_1d_phase_diagram` (`src/phasebench/viz/tasep_1d_recipe.py`) — $(\alpha, \beta)$ phase diagram (LD/HD/MC/shock), exact finite-$L$ DEHP vs. Monte Carlo density profile $\rho_i$, and steady-state current $J(\alpha, \beta)$.
  - `maxwell_demon_1d_info_engine` (`src/phasebench/viz/maxwell_demon_1d_recipe.py`) — Extracted work distribution $P(W_{\text{ext}})$, Sagawa–Ueda mutual information bound & efficiency $\eta_{\text{info}}$, and generalized Jarzynski equality vs. feedback efficacy $\gamma$.
  - Shared complex amplitude-phase dual-encoding primitive (`src/phasebench/viz/complex_field.py`: `plot_complex_field`, `complex_to_rgb`, `add_complex_colorwheel`).
  - Unified all 30 built-in `FigureRecipe` classes onto `load_run_data` so every recipe renders directly from both `.npz` and native `.h5` run artifacts.
- **Optional Native HDF5 Storage Backend (`src/phasebench/core/storage.py`)**
  - Added parallel native HDF5 persistence (`save_run_data`, `load_run_data`, `infer_storage_backend`, `is_hdf5_available`) compatible with the default compressed `.npz` archive format.
  - Added `DefaultExperimentRunner(storage_backend="hdf5")`, CLI `--storage {npz,hdf5}`, MCP `storage_backend` parameter, backend-isolated `ledger.jsonl` caching, and the `hdf5` optional dependency extra in `pyproject.toml`.
- **Zero-Backend Interactive Browser Probes (`web/`) — +4 New Probes (15 Total, Symmetric 5 × 3 Matrix)**
  - `web/floquet_lindblad.html` — Live 1D Floquet–Lindblad CPTP superoperator sandbox visualizing NESS density matrix $\rho_{\text{ss}}$, Floquet spectrum, Bessel CDT current suppression, stroboscopic relaxation, and schema-valid YAML export.
  - `web/tasep.html` — Live 1D open-boundary TASEP sandbox visualizing particle exclusion hopping, spacetime kymograph, clickable $(\alpha, \beta)$ phase diagram, exact finite-$L$ DEHP density profile, and schema-valid YAML export.
  - `web/maxwell_demon.html` — Live 1D Brownian Maxwell's demon sandbox with interactive feedback trap, $P(W_{\text{ext}})$ histogram, Sagawa–Ueda GJE vs. efficacy telemetry, and schema-valid YAML export.
  - `web/brownian_heat_engine.html` — Live 1D Brownian stochastic heat engine sandbox with breathing optical trap, $(\kappa, \langle x^2 \rangle)$ work loop, Carnot/Stirling $P(\tau)$–$\eta(\tau)$ trade-off, and schema-valid YAML export.
  - Integrated all 15 probes (5 Quantum, 5 Statistical Physics, 5 Thermodynamics) into `web/hub.html`.
- **Automated Community Reproduction Gallery & Provenance Badges**
  - Added optional `arxiv_doi` provenance metadata to `schemas/experiment.schema.json`, `DefaultExperimentRunner`, CLI `validate`, and MCP `phasebench_inspect_ledger`.
  - Added `src/phasebench/core/gallery.py` and `phasebench gallery` CLI subcommand to audit every `reproductions/*/experiment.yaml` and generate `docs/GALLERY.md` with Shields.io audit and arXiv/DOI provenance badges.
  - Verified and populated canonical `arxiv_doi` identifiers across all **30/30** reference reproductions.
- **Documentation, Visual Overview & Verification**
  - Added beginner-friendly English guide `docs/GUIDE.md` explaining PhaseBench architecture, terminology, CLI commands, storage backends, and extension workflows.
  - Added three new reference reproductions under `reproductions/`: `quantum_floquet_lindblad_1d/`, `statphys_tasep_1d/`, and `thermo_maxwell_demon_1d/`.
  - Upgraded `docs/assets/hero_plate.svg` (via `scripts/build_compact_hero_svg.py`) to showcase the symmetric 10 × 3 v0.7.0 audited physics matrix, 15 browser probes, `.npz`/`.h5` ledger, and 329 passing tests.
  - Expanded automated test suite from 240 to **329 passing tests**, covering all 30 solvers, 30 figure recipes (`.npz` and `.h5`), 15 cross-linked browser probes, 30/30 gallery provenance checks, and repository contract checks.

### Changed

- Refactored core modules (`src/phasebench/core/contracts.py`, `registry.py`, `storage.py`, `gallery.py`, `runner.py`, and `src/phasebench/cli.py`) for readability, explicit naming, and comprehensive docstrings without altering public interfaces.
- Restored top-level `PluginRegistry` re-export in `src/phasebench/__init__.py`.
- Bumped package version (`pyproject.toml`, `phasebench.__version__`, `phasebench-mcp` `SERVER_INFO`, and `CITATION.cff`) to `0.7.0`.

## [0.6.0] - 2026-12-30

Expanded PhaseBench to a symmetric **9 × 3 audited physics matrix** (**27 solvers**, **57 typed observables**, **27 built-in 1:1 `FigureRecipe` classes**, **27 reference reproductions**, **11 zero-backend browser probes**, and **240 passing tests**).

### Added

- **Physics Domains (`src/phasebench/domains/`) — +3 Solvers & +9 Observables (27 Solvers / 57 Observables Total)**
  - *Quantum*:
    - `quantum.chern_insulator_2d` — 2D Qi–Wu–Zhang (QWZ) Chern insulator solver with Fukui–Hatsugai–Suzuki gauge-invariant discrete Berry curvature, quantized Chern number $C \in \{-1, 0, +1\}$ audit, ribbon chiral edge-state dispersion, and boundary localization weight (`quantum.chern_number`, `quantum.bulk_gap`, `quantum.edge_localization_weight`).
  - *Statistical Physics*:
    - `statphys.spin_glass_2d_pt` — 2D $\pm J$ Edwards–Anderson spin glass parallel tempering solver with dual-copy replica overlap distribution $P(q)$, spin-glass susceptibility $\chi_{\text{SG}}$, exact Mattis zero-frustration gauge benchmark, and adjacent-temperature swap acceptance audit (`statphys.ea_order_parameter`, `statphys.sg_susceptibility`, `statphys.pt_swap_acceptance`).
  - *Thermodynamics*:
    - `thermo.abp_mips_2d` — 2D Active Brownian Particles (WCA steric repulsion) motility-induced phase separation solver with dilute-limit exact ABP MSD & Newton third-law audits, Otsu local packing-fraction bimodality $\Delta\phi$, swim pressure suppression $P_{\text{swim}} / P_{\text{swim}}^{(0)}$, and giant number fluctuation scaling exponent $\alpha$ (`thermo.mips_density_bimodality`, `thermo.swim_pressure`, `thermo.giant_number_fluct_exp`).
- **1:1 Publication Figure Pipeline (`src/phasebench/viz/`) — +3 Modular Recipes (27 Total)**
  - `chern_insulator_2d_topology` (`src/phasebench/viz/chern_insulator_2d_recipe.py`) — Brillouin-zone Berry curvature heatmap $\Omega(\mathbf{k})$, cylindrical-ribbon chiral edge dispersion colored by boundary localization, and quantized topological phase diagram $C(m)$ with bulk gap $\Delta(m)$.
  - `spin_glass_2d_pt_overlap` (`src/phasebench/viz/spin_glass_2d_pt_recipe.py`) — Replica overlap distribution $P(q)$ across temperatures, frustrated plaquette & site-overlap $q_i = s_i^{(A)} s_i^{(B)}$ lattice map, and parallel-tempering walker temperature trajectory with adjacent swap acceptance diagnostics.
  - `abp_mips_2d_phase` (`src/phasebench/viz/abp_mips_2d_recipe.py`) — 2D periodic active-particle phase-separated snapshot with coarse-grained packing field, Otsu bimodal local density distribution $P(\phi_{\text{loc}})$, and swim-pressure suppression alongside log–log giant number fluctuation scaling.
- **Zero-Backend Interactive Browser Probes (`web/`) — +3 New Probes (11 Total)**
  - `web/chern_insulator.html` — Live 2D QWZ Chern insulator sandbox with Brillouin-zone Berry curvature map, interactive mass-parameter $m$ topological transitions ($C = \pm 1, 0$), ribbon chiral edge bands with opposite-edge color coding, real-space boundary mode profile, and schema-valid YAML export.
  - `web/spin_glass_pt.html` — Live 2D Edwards–Anderson parallel tempering sandbox with dual-copy A/B geometric $T$-ladder, `bimodal`/`mattis`/`gaussian` disorder presets, checkerboard Metropolis + exact $\mathbb{Z}_2$ flip at $T_{\max}$ + alternating even/odd replica exchanges, overlap/frustration lattice canvas, live $P(q)$ histogram, PT walker trajectory, and schema-valid YAML export.
  - `web/abp_mips.html` — Live 2D WCA Active Brownian Particle MIPS sandbox with cell-list overdamped dynamics, toggleable coarse-grained density field & propulsion quivers, live Otsu $P(\phi_{\text{loc}})$ bimodality, rolling $P_{\text{swim}} / P_{\text{swim}}^{(0)}$ & log–log giant number fluctuation telemetry, click-to-stir perturbation, and schema-valid YAML export.
- **Reference Reproductions, Visual Overview & Verification**
  - Three new `experiment.yaml` reproductions under `reproductions/`: `quantum_chern_insulator_2d/`, `statphys_spin_glass_2d_pt/`, and `thermo_abp_mips_2d/`.
  - Upgraded `docs/assets/hero_plate.svg` (via `scripts/build_compact_hero_svg.py`) to showcase the symmetric 9 × 3 v0.6.0 audited physics matrix, 11 browser probes, and 240 passing tests.
  - Expanded automated test suite from 206 to **240 passing tests**, covering all 27 solvers, 27 figure recipes, and all 11 cross-linked browser probes.

### Changed

- Bumped package version (`pyproject.toml`, `phasebench.__version__`, `phasebench-mcp` `SERVER_INFO`, and `CITATION.cff`) to `0.6.0`.

## [0.5.0] - 2026-12-30

Expanded PhaseBench to a symmetric **8 × 3 audited physics matrix** (**24 solvers**, **48 typed observables**, **24 built-in 1:1 `FigureRecipe` classes**, **24 reference reproductions**, **8 zero-backend browser probes**, and **206 passing tests**).

### Added

- **Physics Domains (`src/phasebench/domains/`) — +3 Solvers & +9 Observables (24 Solvers / 48 Observables Total)**
  - *Quantum*:
    - `quantum.non_hermitian_skin_1d` — 1D Non-Hermitian Hatano–Nelson / asymmetric SSH skin-effect chain benchmarking PBC complex spectral winding, OBC real-spectrum collapse under similarity transformation, generalized Brillouin zone $\beta = \sqrt{t_R/t_L}$, and boundary-localized inverse participation ratio (`quantum.skin_spectral_winding`, `quantum.skin_gbz_beta`, `quantum.skin_mean_ipr`).
  - *Statistical Physics*:
    - `statphys.wang_landau_ising_2d` — 2D Ising Wang–Landau microcanonical density-of-states sampler with flat-histogram convergence audit, exact Beale $\ln g(E)$ benchmark, and all-temperature canonical reweighting against Kaufman exact $C_v(T)$ (`statphys.wl_dos_entropy_span`, `statphys.wl_cv_peak`, `statphys.wl_t_peak`).
  - *Thermodynamics*:
    - `thermo.stochastic_resetting_1d` — 1D overdamped Brownian diffusion with Poisson stochastic resetting benchmarking Evans–Majumdar optimal MFPT $\langle T(r^*) \rangle$, Pal–Reuveni universal $\mathrm{CV}(r^*) = 1$, and Laplace cusp NESS variance $2D/r$ (`thermo.resetting_mfpt`, `thermo.resetting_cv`, `thermo.resetting_ness_variance`).
- **1:1 Publication Figure Pipeline (`src/phasebench/viz/`) — +3 Modular Recipes (24 Total)**
  - `non_hermitian_skin_1d_spectrum` (`src/phasebench/viz/non_hermitian_skin_1d_recipe.py`) — PBC complex energy loop vs. OBC real collapse, opposite-edge left/right eigenstate skin pileup, and IPR / GBZ $\beta$ scaling.
  - `wang_landau_2d_dos` (`src/phasebench/viz/wang_landau_2d_recipe.py`) — Microcanonical $\ln g(E)/N$ vs. exact Beale DOS, flat-histogram convergence diagnostics, and all-temperature reweighted specific heat $C_v(T)$ against Kaufman exact curves.
  - `stochastic_resetting_1d_mfpt` (`src/phasebench/viz/stochastic_resetting_1d_recipe.py`) — Evans–Majumdar U-shaped $\langle T(r) \rangle$ with $r^*$ optimum, Pal–Reuveni $\mathrm{CV}(r^*) = 1$ crossing, and Laplace cusp NESS vs. variance-matched Gaussian.
- **Zero-Backend Interactive Browser Probes (`web/`) — +4 New Probes (8 Total)**
  - `web/gpe_vortex.html` — Live 2D GPE quantized vortex evolution sandbox via browser-native 2D radix-2 FFT Strang split-step, dual density $|\psi|^2$ / cyclic phase $\arg\psi$ stage, click-to-imprint vortices, live $\langle L_z \rangle$ & winding telemetry, and schema-valid YAML export.
  - `web/non_hermitian_skin.html` — Live 1D Hatano–Nelson / asymmetric SSH non-Hermitian skin-effect sandbox comparing PBC complex spectral winding loops against OBC real-spectrum collapse, opposite-edge left/right eigenstate pileup, GBZ $\beta = \sqrt{t_R/t_L}$ & IPR telemetry, and schema-valid YAML export.
  - `web/wang_landau.html` — Live 2D Ising Wang–Landau flat-histogram density-of-states sandbox ($L \in \{4, 6, 8, 10\}$) with exact Beale $L=4$ $\ln g(E)$ overlay, finite-size Kaufman (1949) $C_v(T)$ benchmark, clickable all-temperature log-sum-exp reweighting $P_T(E)$, live spin lattice & $\log_{10}(\ln f)$ decay chart, and schema-valid YAML export.
  - `web/stochastic_resetting.html` — Live 1D stochastic resetting absorbing FPT & free-space NESS ensemble sandbox with Brownian-bridge absorption correction, Laplace cusp vs. Gaussian histogram, Evans–Majumdar / Pal–Reuveni exact curves, and schema-valid YAML export.
- **Reference Reproductions, Visual Overview & Verification**
  - Three new `experiment.yaml` reproductions under `reproductions/`: `quantum_non_hermitian_skin_1d/`, `statphys_wang_landau_ising_2d/`, and `thermo_stochastic_resetting_1d/`.
  - Redesigned `docs/assets/hero_plate.svg` (via `scripts/build_compact_hero_svg.py`) to showcase the symmetric 8 × 3 v0.5.0 audited physics matrix, 8 browser probes, and closed-loop workflow.
  - Expanded automated test suite from 176 to **206 passing tests**, covering all 24 solvers, 24 figure recipes, and all 8 cross-linked browser probes.

### Changed

- Bumped package version (`pyproject.toml`, `phasebench.__version__`, `phasebench-mcp` `SERVER_INFO`, and `CITATION.cff`) to `0.5.0`.

## [0.4.0] - 2026-12-29

Expanded PhaseBench to a symmetric **7 × 3 audited physics matrix** (**21 solvers**, **39 typed observables**, **21 built-in 1:1 `FigureRecipe` classes**, **21 reference reproductions**, **4 zero-backend browser probes** spanning all three domains, and **176 passing tests**).

### Added

- **Physics Domains (`src/phasebench/domains/`) — +3 Solvers & +9 Observables (21 Solvers / 39 Observables Total)**
  - *Quantum*:
    - `quantum.gpe_2d_vortex` — 2D Gross–Pitaevskii equation (GPE) quantized vortex dynamics solver via Strang split-step Fourier evolution, imaginary-time BEC ground-state preparation, Padé vortex imprinting (`single_vortex`, `vortex_pair`, `vortex_dipole`), and gauge-invariant plaquette phase-winding detection (`quantum.gpe_2d_angular_momentum`, `quantum.gpe_2d_vortex_charge`, `quantum.gpe_2d_vortex_precession`).
  - *Statistical Physics*:
    - `statphys.swendsen_wang_2d` — 2D Swendsen–Wang multi-cluster Monte Carlo solver with Fortuin–Kasteleyn (FK) bond percolation decomposition, Madras–Sokal integrated autocorrelation time $\tau_{\text{int}}$, Onsager exact baselines, and FK partition & susceptibility identity audits (`statphys.sw_autocorr_time`, `statphys.sw_fk_susceptibility`, `statphys.sw_largest_cluster_frac`).
  - *Thermodynamics*:
    - `thermo.tur_ring_1d` — 1D tilted periodic ring overdamped Langevin solver benchmarking the Barato–Seifert Thermodynamic Uncertainty Relation ($\mathcal{Q} \ge 2$) and Reimann giant diffusion enhancement near critical depinning $F_c = \pi U_0 / L$ against exact Stratonovich–Reimann quadrature (`thermo.tur_product`, `thermo.tur_effective_diffusivity`, `thermo.tur_entropy_production`).
- **1:1 Publication Figure Pipeline (`src/phasebench/viz/`) — +3 Modular Recipes (21 Total)**
  - `gpe_2d_vortex_dynamics` (`src/phasebench/viz/gpe_2d_vortex_recipe.py`) — 2D condensate density $|\psi|^2$ with Thomas–Fermi radius & tracked vortex orbit, cyclic phase-winding map $\arg\psi \in [-\pi, \pi]$, and dual-axis precession angular velocity $\Omega(d)$ & conserved angular momentum $\langle L_z\rangle/(\hbar N)$.
  - `swendsen_wang_2d_cluster_dynamics` (`src/phasebench/viz/swendsen_wang_2d_recipe.py`) — Critical autocorrelation decay contrasting Swendsen–Wang against single-spin slowing down, FK susceptibility & largest-cluster fraction curves, and critical FK multi-cluster lattice snapshot.
  - `tur_ring_1d_precision_bound` (`src/phasebench/viz/tur_ring_1d_recipe.py`) — Barato–Seifert TUR precision bound $\mathcal{Q}(F) \ge 2$, Reimann giant diffusion enhancement peak $D_{\text{eff}}(F)/D_0$, and displacement variance scaling.
- **Zero-Backend Interactive Browser Probes (`web/`) — +2 New Probes (4 Total Across All 3 Domains)**
  - `web/swendsen_wang.html` — Live 2D Swendsen–Wang FK cluster & Metropolis comparison sandbox with ranked FK cluster coloring, 160-sweep $|M|(t)$ / $f_{\max}(t)$ trace, Onsager baseline, $\hat{\tau}_{\text{int}}$ telemetry, and schema-valid YAML export.
  - `web/tur_ring.html` — Live 1D tilted-washboard Langevin ensemble sandbox with browser-native 64-point closed trapezoidal Reimann quadrature, dual-axis $D_{\text{eff}}/D_0$ & $\mathcal{Q}(F)$ curves, and schema-valid YAML export.
- **Reference Reproductions, Visual Overview & Verification**
  - Three new `experiment.yaml` reproductions under `reproductions/`: `quantum_gpe_2d_vortex/`, `statphys_swendsen_wang_2d/`, and `thermo_tur_ring_1d/`.
  - Redesigned `docs/assets/hero_plate.svg` (via `scripts/build_compact_hero_svg.py`) to showcase the symmetric 7 × 3 v0.4.0 audited physics matrix, 4 browser probes, and closed-loop workflow.
  - Expanded automated test suite from 147 to **176 passing tests**, including `tests/unit/test_web_probes.py` validating cross-linked browser probes and runnable YAML exports.

### Changed

- Bumped package version (`pyproject.toml`, `phasebench.__version__`, `phasebench-mcp` `SERVER_INFO`, and `CITATION.cff`) to `0.4.0`.

## [0.3.0] - 2026-12-29

Expanded PhaseBench to a symmetric **6 × 3 audited physics matrix** (**18 solvers**, **30 typed observables**, **18 built-in 1:1 `FigureRecipe` classes**, **18 reference reproductions**, and **147 passing tests**).

### Added

- **Physics Domains (`src/phasebench/domains/`) — +3 Solvers & +9 Observables (18 Solvers / 30 Observables Total)**
  - *Quantum*:
    - `quantum.floquet_1d` — 1D AC-driven tight-binding Floquet quantum solver (Dunlap–Kenkre dynamical localization via Strang split-step Floquet operator) with quasienergy bandwidth collapse at Bessel zeros $\alpha_1, \alpha_2$, return probability, and stroboscopic IPR (`quantum.floquet_bandwidth`, `quantum.floquet_return_prob`, `quantum.floquet_mean_ipr`).
  - *Statistical Physics*:
    - `statphys.percolation_2d` — 2D square-lattice site percolation union-find cluster solver benchmarking the critical threshold $p_c \approx 0.5927$, Cardy crossing probability, finite-cluster susceptibility peak, and critical fractal cluster statistics (`statphys.percolation_spanning_prob`, `statphys.percolation_strength`, `statphys.percolation_mean_cluster_size`).
  - *Thermodynamics*:
    - `thermo.brownian_heat_engine_1d` — 1D overdamped Brownian stochastic heat engine solver with power-efficiency trade-off, Carnot and Curzon–Ahlborn endoreversible benchmarks, and second-law entropy production rate audit (`thermo.heat_engine_power`, `thermo.heat_engine_efficiency`, `thermo.heat_engine_entropy_production`).
- **1:1 Publication Figure Pipeline (`src/phasebench/viz/`) — +3 Modular Recipes (18 Total)**
  - `floquet_1d_localization` (`src/phasebench/viz/floquet_1d_recipe.py`) — Quasienergy bandwidth $|J_0(A/\omega)|$ collapse curve, dynamical-localization return probability & IPR peaks, and critical stroboscopic spatiotemporal density map.
  - `percolation_2d_critical` (`src/phasebench/viz/percolation_2d_recipe.py`) — Spanning probability $P_{\text{span}}(p)$ & order parameter $P_\infty(p)$ transition curves, finite-cluster mean-size susceptibility peak, and critical lattice fractal cluster map.
  - `brownian_heat_engine_tradeoff` — Output power vs. thermal efficiency trade-off with Curzon–Ahlborn $\eta_{\text{CA}}$ and Carnot $\eta_C$ references alongside entropy production rate audit.
- **Reference Reproductions, Visual Overview & Verification**
  - Three new `experiment.yaml` reproductions under `reproductions/`: `quantum_floquet_driven_1d/`, `statphys_percolation_2d/`, and `thermo_brownian_heat_engine/`.
  - Redesigned `docs/assets/hero_plate.svg` (via `scripts/build_compact_hero_svg.py`) to showcase the symmetric 6 × 3 v0.3.0 audited physics matrix and closed-loop workflow.
  - Expanded automated test suite from 120 to **147 passing tests** across 20 analytical and unit test modules, including full 18-recipe visual QC checks.

### Changed

- Bumped package version (`pyproject.toml`, `phasebench.__version__`, `phasebench-mcp` `SERVER_INFO`, and `CITATION.cff`) to `0.3.0`.

## [0.2.0] - 2026-12-29

Expanded PhaseBench to a symmetric **5 × 3 audited physics matrix** (**15 solvers**, **21 typed observables**, **15 built-in 1:1 `FigureRecipe` classes**, **15 reference reproductions**, and **120 passing tests**).

### Added

- **Physics Domains (`src/phasebench/domains/`) — +6 Solvers & +11 Observables (15 Solvers / 21 Observables Total)**
  - *Quantum*:
    - `quantum.spin_chain_ed` — Exact diagonalization for 1D transverse-field Ising and XXZ Heisenberg spin chains (`quantum.ground_state_energy_per_site`, `quantum.spectral_gap`, `quantum.entanglement_entropy`).
    - `quantum.gpe_1d_split_step` — 1D Gross–Pitaevskii equation Strang split-step FFT solver for BEC bright solitons, soliton collisions, and periodic dark-soliton pairs (`quantum.gpe_soliton_fidelity`, `quantum.gpe_energy`).
  - *Statistical Physics*:
    - `statphys.potts_2d_wolff` — 2D $q$-state Potts model Wolff cluster solver covering continuous ($q \le 4$) and first-order ($q > 4$) transitions (`statphys.potts_order_parameter`, `statphys.potts_specific_heat`).
    - `statphys.ising_3d_wolff` — 3D cubic-lattice Ising single-cluster Wolff solver for finite-size scaling near $T_c \approx 4.5115$ (`statphys.magnetic_susceptibility`, paired with `statphys.binder_cumulant`).
  - *Thermodynamics*:
    - `thermo.kramers_escape_1d` — 1D overdamped Langevin double-well Kramers escape-rate solver with survival probability decay and Arrhenius scaling (`thermo.kramers_escape_rate`).
    - `thermo.flashing_ratchet_1d` — 1D asymmetric flashing Brownian ratchet nonequilibrium transport solver (`thermo.ratchet_drift_velocity`, `thermo.ratchet_stokes_efficiency`).
- **1:1 Publication Figure Pipeline (`src/phasebench/viz/recipes.py`) — +6 Built-in Recipes (15 Total)**
  - `spin_chain_qpt_scaling` — Ground-state energy, spectral gap, and entanglement entropy scaling across the 1D TFIM quantum critical point.
  - `gpe_1d_soliton_dynamics` — Spatiotemporal BEC density heatmap $|\psi(x, t)|^2$ and initial/numerical/analytical soliton profile comparison with adaptive bright/dark contrast.
  - `potts_2d_phase_transition` — Multi-$q$ order parameter and specific-heat curves contrasting continuous and first-order Potts transitions.
  - `ising_3d_binder_susceptibility` — Multi-size 3D Ising Binder cumulant crossing and susceptibility critical peak.
  - `kramers_escape_arrhenius` — Double-well survival-probability decay and Arrhenius log-rate scaling against Kramers theory.
  - `flashing_ratchet_transport` — Nonequilibrium ratchet drift velocity and Stokes efficiency versus flashing period.
- **Reference Reproductions & Verification**
  - Six new `experiment.yaml` reproductions under `reproductions/`: `quantum_tfim_spin_chain/`, `quantum_gpe_soliton/`, `statphys_potts_2d_wolff/`, `ising_3d_wolff_critical/`, `thermo_kramers_escape/`, and `thermo_flashing_ratchet/`.
  - Expanded automated test suite from 61 to **120 passing tests** across 17 analytical and unit test modules, including full 15-recipe visual QC checks.

### Changed

- Bumped package version (`pyproject.toml`, `phasebench.__version__`, `phasebench-mcp` `SERVER_INFO`, and `CITATION.cff`) to `0.2.0`.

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
