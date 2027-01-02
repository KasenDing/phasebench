# PhaseBench Roadmap

PhaseBench is organized around **four parallel capability pillars** rather than serial phases. Contributors can pick up any pillar independently as long as changes honor `schemas/experiment.schema.json` and `src/phasebench/core/contracts.py`.

## Pillar 1: Audited Physics Solvers & Analytical Benchmarks (`domains/`)

Every solver ships with physical invariant audits (`AuditReport`) and analytical test baselines. The **v0.8.0** symmetric **11 × 3** matrix is complete (**33 solvers**, **75 typed observables**, **33 recipes**, **33 reference reproductions** with 33/33 verified `arxiv_doi` provenance badges, **18 zero-backend browser probes** in a 6 × 3 symmetric hub, Schema v1.1 multi-seed ensembles, multi-run comparison, opt-in Numba/JAX JIT hooks, 9-tool MCP server, optional native **HDF5 (`.h5`)** storage, and **360 passing tests** with zero Matplotlib layout warnings).

- **Quantum Mechanics (12 complete)**
  - [x] 1D Time-Dependent Schrödinger Equation (`quantum.tdse_1d_split_step`)
  - [x] 2D Split-Step FFT TDSE (`quantum.tdse_2d_split_step`) with double-slit potential and absorbing CAP boundaries
  - [x] Open quantum systems: Lindblad master equation (`quantum.lindblad_rk4`) with trace, Hermiticity, and positivity audits
  - [x] Exact diagonalization for 1D transverse-field Ising / XXZ Heisenberg spin chains (`quantum.spin_chain_ed`) with ground-state energy, spectral gap, and bipartite entanglement entropy
  - [x] 1D Gross–Pitaevskii equation (`quantum.gpe_1d_split_step`) for BEC bright/dark solitons and collisions via Strang split-step FFT
  - [x] 1D Floquet periodically driven tight-binding chain (`quantum.floquet_1d`) with Bessel quasienergy bandwidth collapse and Dunlap–Kenkre dynamical localization
  - [x] 2D Gross–Pitaevskii equation quantized vortices (`quantum.gpe_2d_vortex`) with imaginary-time ground state, Padé imprinting, plaquette winding detection, and co-rotating precession
  - [x] 1D Non-Hermitian Hatano–Nelson / SSH skin-effect chain (`quantum.non_hermitian_skin_1d`) with OBC vs. PBC spectral winding, generalized Brillouin zone $\beta = \sqrt{t_R/t_L}$ similarity audit, and boundary localization IPR
  - [x] 2D QWZ Chern insulator (`quantum.chern_insulator_2d`) with Fukui–Hatsugai–Suzuki discrete Berry curvature, quantized Chern number $C \in \{-1, 0, +1\}$ audit, and ribbon chiral edge dispersion (`quantum.chern_number`, `quantum.bulk_gap`, `quantum.edge_localization_weight`)
  - [x] **(v0.7.0)** Driven-dissipative Floquet–Lindblad steady-state solver (`quantum.floquet_lindblad_1d`) with exact CPTP Strang-split superoperator, Bessel CDT current suppression, Floquet Liouvillian gap, and NESS purity (`quantum.floquet_ness_current`, `quantum.floquet_liouvillian_gap`, `quantum.floquet_ness_purity`)
  - [x] **(v0.8.0)** 1D Disordered Spin-Chain Many-Body / Anderson Localization (`quantum.anderson_mbl_1d`) auditing Poisson-to-GOE adjacent level-spacing ratio $\langle r \rangle \in [0.386, 0.531]$, long-time Néel imbalance $\overline{\mathcal{I}}_\infty$, and logarithmic entanglement growth $S(t) \sim \ln t$ (`quantum.mbl_level_spacing_ratio`, `quantum.mbl_neel_imbalance`, `quantum.mbl_entanglement_entropy`)
  - [x] **(v0.9.0-dev)** 1D Kitaev $p$-wave Topological Superconductor Chain (`quantum.kitaev_chain_1d`) auditing exact BDI winding / $\mathbb{Z}_2$ invariant $\nu \in \{0, 1\}$, particle-hole symmetry, exponential Majorana zero-mode splitting $E_0(L) \sim e^{-L/\xi}$, and opposite-end Majorana edge weight (`quantum.kitaev_z2_invariant`, `quantum.kitaev_majorana_splitting`, `quantum.kitaev_edge_weight`)
- **Statistical Physics (12 complete)**
  - [x] 2D Ising Metropolis Monte Carlo (`statphys.ising_2d_mc`)
  - [x] 2D Ising single-cluster Wolff Monte Carlo (`statphys.ising_2d_wolff`) with fourth-order Binder cumulant (`statphys.binder_cumulant`)
  - [x] 2D XY model (`statphys.xy_2d_mc`) with helicity modulus and BKT transition benchmark
  - [x] 2D $q$-state Potts model Wolff cluster updates (`statphys.potts_2d_wolff`) contrasting continuous ($q \le 4$) and first-order ($q > 4$) transitions
  - [x] 3D Ising Wolff cluster Monte Carlo (`statphys.ising_3d_wolff`) with Binder cumulant crossing and susceptibility peak
  - [x] 2D square-lattice site percolation (`statphys.percolation_2d`) with Cardy spanning benchmark, finite-cluster susceptibility peak, and critical fractal statistics
  - [x] 2D Swendsen–Wang multi-cluster Monte Carlo (`statphys.swendsen_wang_2d`) with Fortuin–Kasteleyn cluster decomposition, Madras–Sokal $\tau_{\text{int}}$, and FK susceptibility identity audit
  - [x] 2D Ising Wang–Landau density-of-states sampler (`statphys.wang_landau_ising_2d`) with histogram flatness audit, exact Beale microcanonical $\ln g(E)$ benchmark, and all-temperature canonical reweighting $C_v(T)$
  - [x] 2D $\pm J$ Edwards–Anderson spin glass with parallel tempering (`statphys.spin_glass_2d_pt`) benchmarked against the zero-frustration Mattis gauge exact Onsager limit, replica overlap distribution $P(q)$, and replica-exchange acceptance audit (`statphys.ea_order_parameter`, `statphys.sg_susceptibility`, `statphys.pt_swap_acceptance`)
  - [x] **(v0.7.0)** 1D open-boundary Totally Asymmetric Simple Exclusion Process (`statphys.tasep_1d`) audited against exact finite-$L$ DEHP Matrix Product Ansatz currents and density profiles (`statphys.tasep_current`, `statphys.tasep_bulk_density`, `statphys.tasep_density_gradient`)
  - [x] **(v0.8.0)** 1D Kardar–Parisi–Zhang (KPZ) Interface Growth (`statphys.kpz_1d_growth`) via RSOS / Random Deposition auditing Family–Vicsek dynamic scaling ($\beta = 1/3$, $\alpha = 1/2$, $z = 3/2$) and Tracy–Widom GOE height-fluctuation skewness & kurtosis (`statphys.kpz_growth_exponent`, `statphys.kpz_saturation_width`, `statphys.kpz_height_skewness`)
  - [x] **(v0.9.0-dev)** 1+1D Directed Percolation Absorbing-State Transition (`statphys.directed_percolation_1d`) via Domany–Kinzel bond/site automaton auditing absorbing-state irreversibility, survival monotonicity, mean-field bound, and critical decay $\rho(t) \sim t^{-\delta}$ ($\delta \approx 0.1595$) (`statphys.dp_stationary_density`, `statphys.dp_decay_exponent`, `statphys.dp_survival_prob`)
- **Thermodynamics & Stochastic Dynamics (12 complete)**
  - [x] 1D Overdamped Langevin + Jarzynski equality (`thermo.langevin_jarzynski_1d`)
  - [x] Crooks fluctuation theorem bidirectional BAR estimator (`thermo.crooks_bar`)
  - [x] Underdamped Langevin BAOAB integrator (`thermo.langevin_baoab_1d`) with kinetic/potential equipartition audit (`thermo.kinetic_temperature`)
  - [x] Double-well Kramers escape-rate benchmark (`thermo.kramers_escape_1d`) with survival decay and Arrhenius scaling
  - [x] 1D Flashing Brownian ratchet (`thermo.flashing_ratchet_1d`) with nonequilibrium drift velocity and Stokes efficiency
  - [x] 1D Brownian stochastic heat engine (`thermo.brownian_heat_engine_1d`) with power–efficiency trade-off, Curzon–Ahlborn/Carnot bounds, and entropy-production audit
  - [x] 1D Tilted periodic ring Thermodynamic Uncertainty Relation (`thermo.tur_ring_1d`) benchmarking Barato–Seifert $\mathcal{Q} \ge 2$ and Reimann giant diffusion enhancement
  - [x] 1D Brownian diffusion with Poisson stochastic resetting (`thermo.stochastic_resetting_1d`) benchmarking Evans–Majumdar optimal MFPT $\langle T(r^*) \rangle$, Pal–Reuveni universal $\mathrm{CV}(r^*) = 1$, and Laplace cusp NESS variance $2D/r$
  - [x] 2D Active Brownian Particles & Motility-Induced Phase Separation (`thermo.abp_mips_2d`) with WCA steric repulsion, dilute-limit exact ABP mean-squared displacement & passive-fluid equilibrium audits, local density bimodality, swim pressure, and giant number fluctuations (`thermo.mips_density_bimodality`, `thermo.swim_pressure`, `thermo.giant_number_fluct_exp`)
  - [x] **(v0.7.0)** 1D feedback-controlled Brownian Maxwell's demon (`thermo.maxwell_demon_1d`) benchmarking Sagawa–Ueda generalized second law, generalized Jarzynski equality $\langle e^{-\beta W - I} \rangle = 1$, feedback efficacy $\gamma$, and $\varepsilon = 0$ absolute irreversibility (`thermo.demon_extracted_work`, `thermo.demon_mutual_info`, `thermo.demon_info_efficiency`)
  - [x] **(v0.8.0)** Stochastic Kuramoto Oscillator Synchronization (`thermo.kuramoto_noise_1d`) auditing exact Sakaguchi–Kuramoto critical coupling $K_c = 2(\gamma + D)$, synchronization order parameter $R(K)$, and nonequilibrium phase-slip entropy production (`thermo.kuramoto_order_parameter`, `thermo.kuramoto_critical_coupling`, `thermo.kuramoto_entropy_production`)
  - [x] **(v0.9.0-dev)** 1D Finite-Time Double-Well Landauer Bit Erasure (`thermo.landauer_erasure_1d`) auditing discrete First Law conservation, generalized Landauer bound $\langle W \rangle \ge k_B T [\ln 2 - H(p_R)]$, and finite-time $O(1/\tau)$ excess dissipation (`thermo.landauer_mean_work`, `thermo.landauer_erasure_fidelity`, `thermo.landauer_excess_dissipation`)

## Pillar 2: 1:1 Publication Figure Gallery (`viz/`)

Goal: zero post-processing in Illustrator or Inkscape between simulation output and manuscript submission.

- [x] Journal-exact physical sizing (`aps_prl_single`, `aps_prl_double`, `nature_single`, `nature_double`, `ieee_single` at 3.5 in, `ieee_double` at 7.16 in)
- [x] Automated post-render layout QC (`qc.py`) and LaTeX numerical macro export (`macros.py`)
- [x] Built-in 1:1 `FigureRecipe` library covering all 30 solvers (`floquet_lindblad_1d_ness`, `tasep_1d_phase_diagram`, `maxwell_demon_1d_info_engine`, `tunneling_1d_multipanel`, `tdse_2d_probability_map`, `lindblad_qubit_decoherence`, `spin_chain_qpt_scaling`, `gpe_1d_soliton_dynamics`, `floquet_1d_localization`, `gpe_2d_vortex_dynamics`, `non_hermitian_skin_1d_spectrum`, `chern_insulator_2d_topology`, `ising_2d_order_parameter`, `ising_2d_binder_crossing`, `xy_2d_helicity_modulus`, `potts_2d_phase_transition`, `ising_3d_binder_susceptibility`, `percolation_2d_critical`, `swendsen_wang_2d_cluster_dynamics`, `wang_landau_2d_dos`, `spin_glass_2d_pt_overlap`, `jarzynski_work_distribution`, `crooks_work_overlap`, `baoab_equipartition_convergence`, `kramers_escape_arrhenius`, `flashing_ratchet_transport`, `brownian_heat_engine_tradeoff`, `tur_ring_1d_precision_bound`, `stochastic_resetting_1d_mfpt`, `abp_mips_2d_phase`)
- [x] Multi-lattice $L$ finite-size scaling Binder crossing plots (`ising_2d_binder_crossing`, `ising_3d_binder_susceptibility`)
- [x] Unified finite-size scaling (FSS) data-collapse & bootstrap confidence-band helper (`viz/fss.py`)
- [x] CLI figure pipeline (`phasebench plot <run_dir> --recipe <name> --style aps_prl_single`)
- [x] Shared complex amplitude-phase dual-encoding primitive (`viz/complex_field.py`: `plot_complex_field`, `complex_to_rgb`, `add_complex_colorwheel` with cyclic phase hue, magnitude luminance, and color-wheel inset)
- [x] **(v0.7.0)** Unified `load_run_data` loading across all 30 `FigureRecipe` classes so every recipe renders directly from both `.npz` and native `.h5` run artifacts
- [x] **(v0.8.0)** 1:1 `FigureRecipe` for 1D MBL / Anderson localization (`anderson_mbl_1d_statistics`)
- [x] **(v0.8.0)** 1:1 `FigureRecipe` for 1D KPZ interface growth & Family–Vicsek scaling (`kpz_1d_family_vicsek`)
- [x] **(v0.8.0)** 1:1 `FigureRecipe` for stochastic Kuramoto synchronization & dissipation (`kuramoto_noise_synchronization`) — completing the 11 × 3 = 33 paired recipe matrix
- [x] **(v0.9.0-dev)** 1:1 `FigureRecipe` for 1D Kitaev topological superconductor chain & Majorana zero modes (`kitaev_chain_1d_majorana`)
- [x] **(v0.9.0-dev)** 1:1 `FigureRecipe` for 1+1D Directed Percolation absorbing-state transition & cluster scaling (`directed_percolation_1d_scaling`)
- [x] **(v0.9.0-dev)** 1:1 `FigureRecipe` for 1D finite-time Landauer bit erasure (`landauer_erasure_1d_bound`) — completing the 12 × 3 = 36 paired recipe matrix
- [x] **(v0.8.0)** Eliminate remaining Matplotlib `tight_layout` warnings on colorbar/inset/square-aspect figures (`floquet_lindblad_1d_recipe.py`, `maxwell_demon_1d_recipe.py`, `tasep_1d_recipe.py` migrated to explicit `subplots_adjust` margins; zero Matplotlib warnings across full pytest suite)
- [x] **(v0.8.0)** Multi-run comparison and diff plotter (`phasebench compare <run_a> <run_b>` / `core/compare.py`) generating side-by-side observable delta/z-score tables and 1:1 comparison plates

## Pillar 3: Browser-Native Interactive Probes (`web/`)

Goal: instant physical intuition with zero install, exporting schema-valid `experiment.yaml` directly to Python.

- [x] 60 fps 2D quantum wavepacket sandbox (`web/index.html`) with 3 presets and YAML export
- [x] Interactive 2D GPE quantized vortex evolution probe (`web/gpe_vortex.html`) with dual density/phase view, click-to-imprint vortices, and live $\langle L_z \rangle$ / winding telemetry
- [x] Interactive 1D Non-Hermitian skin-effect probe (`web/non_hermitian_skin.html`) with Hatano–Nelson / SSH switching, click-to-probe PBC spectral winding $w(E_B)$, GBZ $|\beta|$ circle, opposite-edge skin pileup, live bulk wavepacket pulse, and schema-valid YAML export
- [x] Interactive 2D QWZ Chern insulator probe (`web/chern_insulator.html`) with Brillouin-zone Berry curvature heatmap, ribbon chiral edge bands, real-space boundary mode profile, and schema-valid YAML export
- [x] Interactive 2D Ising live-temperature probe (`web/ising.html`) with YAML export
- [x] Interactive 2D Swendsen–Wang FK multi-cluster & Metropolis comparison probe (`web/swendsen_wang.html`) with live Onsager & $\hat{\tau}_{\text{int}}$ telemetry
- [x] Interactive 2D Ising Wang–Landau density-of-states probe (`web/wang_landau.html`) with live flat-histogram $\ln g(E)$ convergence, exact Beale $L=4$ & finite-size Kaufman $C_v(T)$ benchmarks, clickable canonical reweighting $P_T(E)$, and schema-valid YAML export
- [x] Interactive 2D Edwards–Anderson spin glass parallel tempering probe (`web/spin_glass_pt.html`) with dual-copy A/B geometric $T$-ladder, `bimodal`/`mattis`/`gaussian` disorder presets, live $P(q)$ histogram, PT walker trajectory, and schema-valid YAML export
- [x] Interactive 1D TUR & Reimann giant diffusion probe (`web/tur_ring.html`) with browser-native Reimann quadrature and live Langevin ensemble
- [x] Interactive 1D Stochastic Resetting (Evans–Majumdar MFPT & Laplace NESS) browser probe (`web/stochastic_resetting.html`) with live absorbing ensemble, Laplace cusp NESS vs. Gaussian, and schema-valid YAML export
- [x] Interactive 2D Active Brownian Particles (MIPS) probe (`web/abp_mips.html`) with live WCA dynamics, Otsu $P(\phi_{\text{loc}})$ bimodality, rolling swim-pressure ratio & GNF scaling, click-to-stir perturbation, and schema-valid YAML export
- [x] **(v0.7.0)** Interactive 1D Brownian Maxwell's demon probe (`web/maxwell_demon.html`) with live feedback harmonic trap, stacked `P(W_ext)` PDF, Sagawa–Ueda GJE vs. efficacy `γ`, and schema-valid YAML export
- [x] **(v0.7.0)** Interactive 1D Floquet–Lindblad NESS probe (`web/floquet_lindblad.html`) with exact CPTP superoperator unit-disk spectrum, complex density matrix `ρ_ss`, clickable Bessel CDT suppression curve, stroboscopic relaxation, and schema-valid YAML export
- [x] **(v0.7.0)** Interactive 1D open-boundary TASEP probe (`web/tasep.html`) with live exclusion hopping track, space-time kymograph, clickable `(α, β)` LD/HD/MC phase diagram, exact finite-`L` DEHP shock density profiles, and schema-valid YAML export
- [x] **(v0.7.0)** Interactive 1D Brownian stochastic heat engine probe (`web/brownian_heat_engine.html`) with live breathing harmonic trap, `(κ, ⟨x²⟩)` work indicator loop, interactive Carnot/Stirling `P(τ)`–`η(τ)` trade-off vs. Carnot & Curzon–Ahlborn bounds, completing the 5 × 3 = 15 symmetric probe hub
- [x] Unified three-domain probe hub (`web/hub.html`) with live domain filtering, instant search, and CLI copy
- [x] **(v0.8.0)** 3 new zero-backend probes (`web/anderson_mbl.html`, `web/kpz_growth.html`, `web/kuramoto_sync.html`) expanding `web/hub.html` to a symmetric **6 × 3 = 18** matrix
- [x] **(v0.9.0-dev)** 3 new zero-backend probes (`web/kitaev_chain.html`, `web/directed_percolation.html`, `web/landauer_erasure.html`) expanding `web/hub.html` to a symmetric **7 × 3 = 21** matrix
- [ ] **(v0.8.0)** Automated GitHub Pages deployment (`.github/workflows/pages.yml`, requires `workflow` scope) to host `web/hub.html` live
- [ ] **(v0.8.0+)** Optional WebGL2 / WebGPU compute path for high-resolution 2D lattices (`512x512`) and large active-matter swarms

## Pillar 4: Core Engine, Closed-Loop Agent Protocol & Paper Reproductions (`core/`, `agent/`, `reproductions/`)

Goal: resilient high-throughput sweeps, reproducible audit-gated autonomous parameter exploration, and community-contributed paper reproductions.

- [x] `SKILL.md` and `program.md` closed-loop execution contracts
- [x] Reference reproductions across all 30 solvers (`quantum_floquet_lindblad_1d`, `statphys_tasep_1d`, `thermo_maxwell_demon_1d`, `quantum_tunneling_1d`, `quantum_tdse_2d_double_slit`, `quantum_lindblad_qubit`, `quantum_tfim_spin_chain`, `quantum_gpe_soliton`, `quantum_floquet_driven_1d`, `quantum_gpe_2d_vortex`, `quantum_non_hermitian_skin_1d`, `quantum_chern_insulator_2d`, `ising_2d_phase_transition`, `ising_2d_wolff_critical`, `xy_2d_bkt_transition`, `statphys_potts_2d_wolff`, `ising_3d_wolff_critical`, `statphys_percolation_2d`, `statphys_swendsen_wang_2d`, `statphys_wang_landau_ising_2d`, `statphys_spin_glass_2d_pt`, `jarzynski_1d_work`, `crooks_1d_bar`, `thermo_baoab_equipartition`, `thermo_kramers_escape`, `thermo_flashing_ratchet`, `thermo_brownian_heat_engine`, `thermo_tur_ring_1d`, `thermo_stochastic_resetting_1d`, `thermo_abp_mips_2d`)
- [x] Lightweight zero-dependency MCP server (`phasebench-mcp`) exposing 9 tools (`phasebench_list`, `phasebench_validate`, `phasebench_run_single`, `phasebench_run_sweep`, `phasebench_iterate_step`, `phasebench_plot`, `phasebench_inspect_ledger`, `phasebench_gallery`, and `phasebench_compare_runs`)
- [x] Zero-friction GitHub Codespaces onboarding (`.devcontainer/devcontainer.json`)
- [x] Content-addressed `run_sweep` resume & caching in `DefaultExperimentRunner` backed by `ledger.jsonl` (`compute_spec_hash`, `--no-resume` CLI flag, MCP `cache_stats`)
- [x] **(v0.7.0)** Optional native HDF5 storage backend (`data.h5` via `h5py`, `storage_backend="hdf5"`, CLI `--storage`, and isolated `ledger.jsonl` resume cache) alongside default `.npz`
- [x] Optional `arxiv_doi` provenance metadata in `schemas/experiment.schema.json`, `metadata.json`/`ledger.jsonl` (excluded from `compute_spec_hash`), CLI `validate`, and MCP `phasebench_inspect_ledger` filtering
- [x] **(v0.7.0)** Community Reproduction Gallery (`docs/GALLERY.md`) with **30/30** verified `arxiv_doi` provenance links and automated SVG/Markdown audit badge generator (`phasebench gallery` / `core/gallery.py`)
- [x] **(v0.7.0)** Beginner-friendly user & maintainer guide (`docs/GUIDE.md`) and core readability/docstring refactor across `core/` and `cli.py`
- [x] **(v0.8.0)** Backward-compatible Schema v1.1 multi-seed ensemble aggregation (`seeds: [...]`) in `DefaultExperimentRunner` with automatic standard-error and deterministic bootstrap 95% CI reporting in `metadata.json` and `ledger.jsonl`
- [x] **(v0.8.0)** Opt-in JIT acceleration hooks (`core/accel.py`, `numba` / `jax` extras in `pyproject.toml`, wired into `statphys.ising_2d_mc` and `thermo.langevin_baoab_1d`) while preserving pure NumPy/SciPy as the default zero-compilation path
- [x] **(v0.8.0)** Expand `phasebench-mcp` from 7 to 9 tools by adding `phasebench_gallery` and `phasebench_compare_runs`
- [ ] **(v0.8.0)** CI benchmark & gallery freshness workflow running `pytest`, `ruff`, and `phasebench gallery --check` on every pull request

## v0.8.0 Delivery Summary

- [x] **11 × 3 Symmetric Physics Matrix**: Landed `quantum.anderson_mbl_1d`, `statphys.kpz_1d_growth`, and `thermo.kuramoto_noise_1d`, each paired with analytical benchmarks, `arxiv_doi` provenance, 1:1 `FigureRecipe`s, and zero-backend browser probes (33 solvers, 75 observables, 33 recipes, 33/33 `arxiv_doi`, 18 probes in a 6 × 3 hub).
- [x] **Multi-Seed Ensembles, Run Comparison & 9-Tool MCP**: Added Schema v1.1 `seeds: [...]` aggregation, `phasebench compare` (`core/compare.py`), and `phasebench_gallery` / `phasebench_compare_runs` in `phasebench-mcp`.
- [x] **Warning-Free Figures & Opt-In JIT Acceleration**: Eliminated all Matplotlib `tight_layout` warnings across `viz/`, added opt-in Numba/JAX inner-loop hooks (`core/accel.py`) preserving pure NumPy as default, upgraded `docs/assets/hero_plate.svg` to the 11 × 3 matrix, and verified **360/360 passing tests**.

## v0.7.0 Delivery Summary

- [x] **10 × 3 Symmetric Physics Matrix**: Landed `quantum.floquet_lindblad_1d`, `statphys.tasep_1d`, and `thermo.maxwell_demon_1d`, each paired with analytical benchmarks, `arxiv_doi` provenance, and 1:1 `FigureRecipe`s (30 solvers, 66 observables, 30 recipes).
- [x] **Native HDF5 Backend & Unified Viz Loading**: Added `core/storage.py` (`data.h5` alongside `.npz`) and migrated all 30 `FigureRecipe` classes to `load_run_data`.
- [x] **5 × 3 Browser Probe Hub & 30/30 Community Gallery**: Completed `web/floquet_lindblad.html`, `web/tasep.html`, `web/maxwell_demon.html`, and `web/brownian_heat_engine.html` (15 probes in `web/hub.html`) plus `docs/GALLERY.md` with 30/30 verified `arxiv_doi` badges.
- [x] **Readability, Guide & Release Polish**: Refactored `core/` and `cli.py` for clarity, added `docs/GUIDE.md`, upgraded `docs/assets/hero_plate.svg` to the 10 × 3 matrix, and verified **329/329 passing tests**.

## v0.8.0 Next-Phase Priorities

1. **11 × 3 Audited Physics Expansion**: Ship `quantum.anderson_mbl_1d` (localization & level-spacing statistics), `statphys.kpz_1d_growth` (Family–Vicsek & Tracy–Widom interface growth), and `thermo.kuramoto_noise_1d` (stochastic synchronization & entropy production), each with paired 1:1 recipes, `arxiv_doi` reproductions, and browser probes (`6 × 3 = 18` hub).
2. **Multi-Seed Ensembles & Run Comparison**: Add Schema v1.1 `seeds` aggregation in `DefaultExperimentRunner`, `phasebench compare`, and matching MCP tools (`phasebench_compare_runs`, `phasebench_gallery`).
3. **Warning-Free Figures & Optional Acceleration**: Resolve remaining Matplotlib `tight_layout` warnings in `viz/`, add opt-in `numba`/`jax` inner-loop acceleration, and automate live GitHub Pages + PR CI checks.
