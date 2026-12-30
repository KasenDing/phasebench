# PhaseBench Roadmap

PhaseBench is organized around **four parallel capability pillars** rather than serial phases. Contributors can pick up any pillar independently as long as changes honor `schemas/experiment.schema.json` and `src/phasebench/core/contracts.py`.

## Pillar 1: Audited Physics Solvers & Analytical Benchmarks (`domains/`)

Every solver ships with physical invariant audits (`AuditReport`) and analytical test baselines. The v0.4.0 symmetric **7 × 3** matrix (21 solvers) is complete; **v0.5.0** expands PhaseBench toward a symmetric **8 × 3** matrix (24 solvers), with all three v0.5.0 solvers (`thermo.stochastic_resetting_1d`, `quantum.non_hermitian_skin_1d`, and `statphys.wang_landau_ising_2d`) now complete (24 solvers total, 48 observables, 24 recipes, 204 passing tests).

- **Quantum Mechanics**
  - [x] 1D Time-Dependent Schrödinger Equation (`quantum.tdse_1d_split_step`)
  - [x] 2D Split-Step FFT TDSE (`quantum.tdse_2d_split_step`) with double-slit potential and absorbing CAP boundaries
  - [x] Open quantum systems: Lindblad master equation (`quantum.lindblad_rk4`) with trace, Hermiticity, and positivity audits
  - [x] Exact diagonalization for 1D transverse-field Ising / XXZ Heisenberg spin chains (`quantum.spin_chain_ed`) with ground-state energy, spectral gap, and bipartite entanglement entropy
  - [x] 1D Gross–Pitaevskii equation (`quantum.gpe_1d_split_step`) for BEC bright/dark solitons and collisions via Strang split-step FFT
  - [x] 1D Floquet periodically driven tight-binding chain (`quantum.floquet_1d`) with Bessel quasienergy bandwidth collapse and Dunlap–Kenkre dynamical localization
  - [x] 2D Gross–Pitaevskii equation quantized vortices (`quantum.gpe_2d_vortex`) with imaginary-time ground state, Padé imprinting, plaquette winding detection, and co-rotating precession
  - [x] **v0.5.0**: 1D Non-Hermitian Hatano–Nelson / SSH skin-effect chain (`quantum.non_hermitian_skin_1d`) with OBC vs. PBC spectral winding, generalized Brillouin zone $\beta = \sqrt{t_R/t_L}$ similarity audit, and boundary localization IPR
- **Statistical Physics**
  - [x] 2D Ising Metropolis Monte Carlo (`statphys.ising_2d_mc`)
  - [x] 2D Ising single-cluster Wolff Monte Carlo (`statphys.ising_2d_wolff`) with fourth-order Binder cumulant (`statphys.binder_cumulant`)
  - [x] 2D XY model (`statphys.xy_2d_mc`) with helicity modulus and BKT transition benchmark
  - [x] 2D $q$-state Potts model Wolff cluster updates (`statphys.potts_2d_wolff`) contrasting continuous ($q \le 4$) and first-order ($q > 4$) transitions
  - [x] 3D Ising Wolff cluster Monte Carlo (`statphys.ising_3d_wolff`) with Binder cumulant crossing and susceptibility peak
  - [x] 2D square-lattice site percolation (`statphys.percolation_2d`) with Cardy spanning benchmark, finite-cluster susceptibility peak, and critical fractal statistics
  - [x] 2D Swendsen–Wang multi-cluster Monte Carlo (`statphys.swendsen_wang_2d`) with Fortuin–Kasteleyn cluster decomposition, Madras–Sokal $\tau_{\text{int}}$, and FK susceptibility identity audit
  - [x] **v0.5.0**: 2D Ising Wang–Landau density-of-states sampler (`statphys.wang_landau_ising_2d`) with histogram flatness audit, exact Beale microcanonical $\ln g(E)$ benchmark, and all-temperature canonical reweighting $C_v(T)$
- **Thermodynamics & Stochastic Dynamics**
  - [x] 1D Overdamped Langevin + Jarzynski equality (`thermo.langevin_jarzynski_1d`)
  - [x] Crooks fluctuation theorem bidirectional BAR estimator (`thermo.crooks_bar`)
  - [x] Underdamped Langevin BAOAB integrator (`thermo.langevin_baoab_1d`) with kinetic/potential equipartition audit (`thermo.kinetic_temperature`)
  - [x] Double-well Kramers escape-rate benchmark (`thermo.kramers_escape_1d`) with survival decay and Arrhenius scaling
  - [x] 1D Flashing Brownian ratchet (`thermo.flashing_ratchet_1d`) with nonequilibrium drift velocity and Stokes efficiency
  - [x] 1D Brownian stochastic heat engine (`thermo.brownian_heat_engine_1d`) with power–efficiency trade-off, Curzon–Ahlborn/Carnot bounds, and entropy-production audit
  - [x] 1D Tilted periodic ring Thermodynamic Uncertainty Relation (`thermo.tur_ring_1d`) benchmarking Barato–Seifert $\mathcal{Q} \ge 2$ and Reimann giant diffusion enhancement
  - [x] **v0.5.0**: 1D Brownian diffusion with Poisson stochastic resetting (`thermo.stochastic_resetting_1d`) benchmarking Evans–Majumdar optimal MFPT $\langle T(r^*) \rangle$, Pal–Reuveni universal $\mathrm{CV}(r^*) = 1$, and Laplace cusp NESS variance $2D/r$

## Pillar 2: 1:1 Publication Figure Gallery (`viz/`)

Goal: zero post-processing in Illustrator or Inkscape between simulation output and manuscript submission.

- [x] Journal-exact physical sizing (`aps_prl_single`, `aps_prl_double`, `nature_single`, `nature_double`)
- [x] Automated post-render layout QC (`qc.py`) and LaTeX numerical macro export (`macros.py`)
- [x] Built-in 1:1 `FigureRecipe` library covering all 21 v0.4.0 solvers (`tunneling_1d_multipanel`, `tdse_2d_probability_map`, `lindblad_qubit_decoherence`, `spin_chain_qpt_scaling`, `gpe_1d_soliton_dynamics`, `floquet_1d_localization`, `gpe_2d_vortex_dynamics`, `ising_2d_order_parameter`, `ising_2d_binder_crossing`, `xy_2d_helicity_modulus`, `potts_2d_phase_transition`, `ising_3d_binder_susceptibility`, `percolation_2d_critical`, `swendsen_wang_2d_cluster_dynamics`, `jarzynski_work_distribution`, `crooks_work_overlap`, `baoab_equipartition_convergence`, `kramers_escape_arrhenius`, `flashing_ratchet_transport`, `brownian_heat_engine_tradeoff`, `tur_ring_1d_precision_bound`)
- [x] Multi-lattice $L$ finite-size scaling Binder crossing plots (`ising_2d_binder_crossing`, `ising_3d_binder_susceptibility`)
- [x] CLI figure pipeline (`phasebench plot <run_dir> --recipe <name> --style aps_prl_single`)
- [x] **v0.5.0**: 1D Stochastic Resetting `FigureRecipe` (`stochastic_resetting_1d_mfpt`) with Evans–Majumdar U-shaped MFPT, Pal–Reuveni $\mathrm{CV}(r^*) = 1$ crossing, and Laplace cusp NESS vs. matched Gaussian
- [x] **v0.5.0**: 1D Non-Hermitian Skin Effect `FigureRecipe` (`non_hermitian_skin_1d_spectrum`) with PBC complex loop vs. OBC real collapse, opposite-edge skin pileup, and IPR/GBZ $\beta$ scaling
- [x] **v0.5.0**: 2D Ising Wang–Landau `FigureRecipe` (`wang_landau_2d_dos`) with microcanonical $\ln g(E)/N$ vs. Beale exact DOS, flat-histogram convergence, and Kaufman $C_v(T)$ reweighting (completing all 24 recipes across the 8 × 3 matrix)
- [ ] Additional presets (`ieee_single`) and complex amplitude-phase dual-encoding primitives

## Pillar 3: Browser-Native Interactive Probes (`web/`)

Goal: instant physical intuition with zero install, exporting schema-valid `experiment.yaml` directly to Python.

- [x] 60 fps 2D quantum wavepacket sandbox (`web/index.html`) with 3 presets and YAML export
- [x] Interactive 2D GPE quantized vortex evolution probe (`web/gpe_vortex.html`) with dual density/phase view, click-to-imprint vortices, and live $\langle L_z \rangle$ / winding telemetry
- [x] Interactive 2D Ising live-temperature probe (`web/ising.html`) with YAML export
- [x] Interactive 2D Swendsen–Wang FK multi-cluster & Metropolis comparison probe (`web/swendsen_wang.html`) with live Onsager & $\hat{\tau}_{\text{int}}$ telemetry
- [x] Interactive 1D TUR & Reimann giant diffusion probe (`web/tur_ring.html`) with browser-native Reimann quadrature and live Langevin ensemble
- [x] **v0.5.0**: Interactive 1D Stochastic Resetting (Evans–Majumdar MFPT & Laplace NESS) browser probe (`web/stochastic_resetting.html`) with live absorbing ensemble, Laplace cusp NESS vs. Gaussian, and schema-valid YAML export
- [ ] Live GitHub Pages deployment for zero-friction web access
- [ ] WebGL2 / WebGPU solver option for high-resolution 2D lattices (`512x512`)

## Pillar 4: Closed-Loop Agent Protocol & Paper Reproductions (`agent/`, `reproductions/`)

Goal: reproducible, audit-gated autonomous parameter exploration and community-contributed paper reproductions.

- [x] `SKILL.md` and `program.md` closed-loop execution contracts
- [x] Reference reproductions across all 24 solvers (`quantum_tunneling_1d`, `quantum_tdse_2d_double_slit`, `quantum_lindblad_qubit`, `quantum_tfim_spin_chain`, `quantum_gpe_soliton`, `quantum_floquet_driven_1d`, `quantum_gpe_2d_vortex`, `quantum_non_hermitian_skin_1d`, `ising_2d_phase_transition`, `ising_2d_wolff_critical`, `xy_2d_bkt_transition`, `statphys_potts_2d_wolff`, `ising_3d_wolff_critical`, `statphys_percolation_2d`, `statphys_swendsen_wang_2d`, `statphys_wang_landau_ising_2d`, `jarzynski_1d_work`, `crooks_1d_bar`, `thermo_baoab_equipartition`, `thermo_kramers_escape`, `thermo_flashing_ratchet`, `thermo_brownian_heat_engine`, `thermo_tur_ring_1d`, `thermo_stochastic_resetting_1d`)
- [x] Lightweight zero-dependency MCP server (`phasebench-mcp`) exposing `phasebench_list`, `phasebench_validate`, `phasebench_run_single`, `phasebench_run_sweep`, and `phasebench_iterate_step`
- [x] Zero-friction GitHub Codespaces onboarding (`.devcontainer/devcontainer.json`)
- [ ] Community Reproduction Gallery: 1-command reproduction PRs linked to arXiv DOIs with automated audit badges
