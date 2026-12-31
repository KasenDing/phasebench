# PhaseBench Roadmap

PhaseBench is organized around **four parallel capability pillars** rather than serial phases. Contributors can pick up any pillar independently as long as changes honor `schemas/experiment.schema.json` and `src/phasebench/core/contracts.py`.

## Pillar 1: Audited Physics Solvers & Analytical Benchmarks (`domains/`)

Every solver ships with physical invariant audits (`AuditReport`) and analytical test baselines. The **v0.7.0** symmetric **10 × 3** matrix is complete (**30 solvers**, **66 typed observables**, **30 recipes**, **30 reference reproductions**, **15 zero-backend browser probes** (5 × 3 symmetric hub), and **326 tests**).

- **Quantum Mechanics (10 complete)**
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
- **Statistical Physics (10 complete)**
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
- **Thermodynamics & Stochastic Dynamics (10 complete)**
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

## Pillar 2: 1:1 Publication Figure Gallery (`viz/`)

Goal: zero post-processing in Illustrator or Inkscape between simulation output and manuscript submission.

- [x] Journal-exact physical sizing (`aps_prl_single`, `aps_prl_double`, `nature_single`, `nature_double`, `ieee_single` at 3.5 in, `ieee_double` at 7.16 in)
- [x] Automated post-render layout QC (`qc.py`) and LaTeX numerical macro export (`macros.py`)
- [x] Built-in 1:1 `FigureRecipe` library covering all 30 solvers (`floquet_lindblad_1d_ness`, `tasep_1d_phase_diagram`, `maxwell_demon_1d_info_engine`, `tunneling_1d_multipanel`, `tdse_2d_probability_map`, `lindblad_qubit_decoherence`, `spin_chain_qpt_scaling`, `gpe_1d_soliton_dynamics`, `floquet_1d_localization`, `gpe_2d_vortex_dynamics`, `non_hermitian_skin_1d_spectrum`, `chern_insulator_2d_topology`, `ising_2d_order_parameter`, `ising_2d_binder_crossing`, `xy_2d_helicity_modulus`, `potts_2d_phase_transition`, `ising_3d_binder_susceptibility`, `percolation_2d_critical`, `swendsen_wang_2d_cluster_dynamics`, `wang_landau_2d_dos`, `spin_glass_2d_pt_overlap`, `jarzynski_work_distribution`, `crooks_work_overlap`, `baoab_equipartition_convergence`, `kramers_escape_arrhenius`, `flashing_ratchet_transport`, `brownian_heat_engine_tradeoff`, `tur_ring_1d_precision_bound`, `stochastic_resetting_1d_mfpt`, `abp_mips_2d_phase`)
- [x] Multi-lattice $L$ finite-size scaling Binder crossing plots (`ising_2d_binder_crossing`, `ising_3d_binder_susceptibility`)
- [x] Unified finite-size scaling (FSS) data-collapse & bootstrap confidence-band helper (`viz/fss.py`)
- [x] CLI figure pipeline (`phasebench plot <run_dir> --recipe <name> --style aps_prl_single`)
- [x] Shared complex amplitude-phase dual-encoding primitive (`viz/complex_field.py`: `plot_complex_field`, `complex_to_rgb`, `add_complex_colorwheel` with cyclic phase hue, magnitude luminance, and color-wheel inset)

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
- [ ] **(v0.6.x)** Enable automated GitHub Pages deployment (`.github/workflows/pages.yml`, requires `workflow` scope)
- [ ] **(v0.7.0+)** Optional WebGL2 / WebGPU solver path for high-resolution 2D lattices (`512x512`) and large active-matter swarms

## Pillar 4: Core Engine, Closed-Loop Agent Protocol & Paper Reproductions (`core/`, `agent/`, `reproductions/`)

Goal: resilient high-throughput sweeps, reproducible audit-gated autonomous parameter exploration, and community-contributed paper reproductions.

- [x] `SKILL.md` and `program.md` closed-loop execution contracts
- [x] Reference reproductions across all 30 solvers (`quantum_floquet_lindblad_1d`, `statphys_tasep_1d`, `thermo_maxwell_demon_1d`, `quantum_tunneling_1d`, `quantum_tdse_2d_double_slit`, `quantum_lindblad_qubit`, `quantum_tfim_spin_chain`, `quantum_gpe_soliton`, `quantum_floquet_driven_1d`, `quantum_gpe_2d_vortex`, `quantum_non_hermitian_skin_1d`, `quantum_chern_insulator_2d`, `ising_2d_phase_transition`, `ising_2d_wolff_critical`, `xy_2d_bkt_transition`, `statphys_potts_2d_wolff`, `ising_3d_wolff_critical`, `statphys_percolation_2d`, `statphys_swendsen_wang_2d`, `statphys_wang_landau_ising_2d`, `statphys_spin_glass_2d_pt`, `jarzynski_1d_work`, `crooks_1d_bar`, `thermo_baoab_equipartition`, `thermo_kramers_escape`, `thermo_flashing_ratchet`, `thermo_brownian_heat_engine`, `thermo_tur_ring_1d`, `thermo_stochastic_resetting_1d`, `thermo_abp_mips_2d`)
- [x] Lightweight zero-dependency MCP server (`phasebench-mcp`) exposing 7 tools (`phasebench_list`, `phasebench_validate`, `phasebench_run_single`, `phasebench_run_sweep`, `phasebench_iterate_step`, `phasebench_plot`, and `phasebench_inspect_ledger`)
- [x] Zero-friction GitHub Codespaces onboarding (`.devcontainer/devcontainer.json`)
- [x] Content-addressed `run_sweep` resume & caching in `DefaultExperimentRunner` backed by `ledger.jsonl` (`compute_spec_hash`, `--no-resume` CLI flag, MCP `cache_stats`)
- [x] **(v0.6.x / v0.7.0)** Optional native HDF5 storage backend (`data.h5` via `h5py`, `storage_backend="hdf5"`, CLI `--storage`, and isolated `ledger.jsonl` resume cache) alongside default `.npz`
- [x] Optional `arxiv_doi` provenance metadata in `schemas/experiment.schema.json`, `metadata.json`/`ledger.jsonl` (excluded from `compute_spec_hash`), CLI `validate`, and MCP `phasebench_inspect_ledger` filtering
- [x] **(v0.7.0)** Community Reproduction Gallery (`docs/GALLERY.md`) with automated `arxiv_doi` provenance & SVG/Markdown audit badge generator (`phasebench gallery` / `core/gallery.py`)

## v0.6.0 Delivery Summary & Next Engineering Wave

- [x] **9 × 3 Physics Core**: Landed `quantum.chern_insulator_2d`, `statphys.spin_glass_2d_pt`, and `thermo.abp_mips_2d` with analytical tests, reference reproductions, and 1:1 `FigureRecipe`s.
- [x] **Interactive Probes, IEEE Presets, FSS Helper & 7-Tool MCP**: Landed `web/chern_insulator.html`, `web/spin_glass_pt.html`, `web/abp_mips.html`, unified `web/hub.html`, `ieee_single`/`ieee_double` presets, `viz/fss.py`, and `phasebench_plot` / `phasebench_inspect_ledger` MCP tools, plus `docs/assets/hero_plate.svg` 9 × 3 matrix upgrade.
- [x] **v0.7.0 10 × 3 Symmetric Physics Matrix**: Completed with `quantum.floquet_lindblad_1d`, `statphys.tasep_1d`, and `thermo.maxwell_demon_1d`, each paired with analytical benchmarks, `arxiv_doi` provenance, and 1:1 `FigureRecipe`s.
- [x] **v0.7.0 Community Reproduction Gallery & 5 × 3 Probe Hub**: Landed `docs/GALLERY.md`, `phasebench gallery` (`core/gallery.py`), and `web/brownian_heat_engine.html`.
- [ ] **Next Wave (v0.7.0 Release)**: Refresh `docs/assets/hero_plate.svg` (10 × 3 matrix), finalize `CHANGELOG.md` / `pyproject.toml` v0.7.0 release notes, and enable GitHub Pages.
