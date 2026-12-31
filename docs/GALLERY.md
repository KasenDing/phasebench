# PhaseBench Community Reproduction Gallery

![Reproductions: 30/30 Valid](https://img.shields.io/badge/Reproductions-30%2F30%20Valid-0F766E.svg) ![Provenance: 11/30 arxiv_doi](https://img.shields.io/badge/Provenance-11%2F30%20arxiv__doi-162D4C.svg) [![Browser Probes: 15 Live](https://img.shields.io/badge/Browser%20Probes-15%20Live-0F766E.svg)](../web/hub.html)

Every reference benchmark below is driven strictly by a schema-validated `experiment.yaml` (v1.0), paired 1-to-1 with an audited solver and publication `FigureRecipe`. Provenance badges link directly to canonical DOI or arXiv records when `arxiv_doi` is declared.

> Regenerate this gallery (and optional offline SVG audit badges from a live `runs/ledger.jsonl`) via:
>
> ```bash
> phasebench gallery --output docs/GALLERY.md
> phasebench gallery --runs-dir runs --output docs/GALLERY.md --badges-dir runs/badges
> ```

## Quantum Mechanics (10)

| Benchmark | Solver & 1:1 Recipe | Browser Probe | Reference (`arxiv_doi`) | Audit Badge |
| :--- | :--- | :--- | :--- | :--- |
| [`quantum_chern_insulator_2d`](../reproductions/quantum_chern_insulator_2d/experiment.yaml) | `quantum.chern_insulator_2d`<br>`chern_insulator_2d_topology` | [`chern_insulator.html`](../web/chern_insulator.html) | [![DOI: 10.1103/PhysRevB.74.085308](https://img.shields.io/badge/DOI-10.1103%2FPhysRevB.74.085308-162D4C.svg)](https://doi.org/10.1103/PhysRevB.74.085308) | ![Audit: VERIFIED](https://img.shields.io/badge/Audit-VERIFIED-162D4C.svg) |
| [`quantum_floquet_driven_1d`](../reproductions/quantum_floquet_driven_1d/experiment.yaml) | `quantum.floquet_1d`<br>`floquet_1d_localization` | — | — | ![Audit: VERIFIED](https://img.shields.io/badge/Audit-VERIFIED-162D4C.svg) |
| [`quantum_floquet_lindblad_1d`](../reproductions/quantum_floquet_lindblad_1d/experiment.yaml) | `quantum.floquet_lindblad_1d`<br>`floquet_lindblad_1d_ness` | [`floquet_lindblad.html`](../web/floquet_lindblad.html) | [![DOI: 10.1103/PhysRevLett.67.516](https://img.shields.io/badge/DOI-10.1103%2FPhysRevLett.67.516-162D4C.svg)](https://doi.org/10.1103/PhysRevLett.67.516) | ![Audit: VERIFIED](https://img.shields.io/badge/Audit-VERIFIED-162D4C.svg) |
| [`quantum_gpe_2d_vortex`](../reproductions/quantum_gpe_2d_vortex/experiment.yaml) | `quantum.gpe_2d_vortex`<br>`gpe_2d_vortex_dynamics` | [`gpe_vortex.html`](../web/gpe_vortex.html) | — | ![Audit: VERIFIED](https://img.shields.io/badge/Audit-VERIFIED-162D4C.svg) |
| [`quantum_gpe_soliton`](../reproductions/quantum_gpe_soliton/experiment.yaml) | `quantum.gpe_1d_split_step`<br>`gpe_1d_soliton_dynamics` | — | — | ![Audit: VERIFIED](https://img.shields.io/badge/Audit-VERIFIED-162D4C.svg) |
| [`quantum_lindblad_qubit`](../reproductions/quantum_lindblad_qubit/experiment.yaml) | `quantum.lindblad_rk4`<br>`lindblad_qubit_decoherence` | — | — | ![Audit: VERIFIED](https://img.shields.io/badge/Audit-VERIFIED-162D4C.svg) |
| [`quantum_non_hermitian_skin_1d`](../reproductions/quantum_non_hermitian_skin_1d/experiment.yaml) | `quantum.non_hermitian_skin_1d`<br>`non_hermitian_skin_1d_spectrum` | [`non_hermitian_skin.html`](../web/non_hermitian_skin.html) | — | ![Audit: VERIFIED](https://img.shields.io/badge/Audit-VERIFIED-162D4C.svg) |
| [`quantum_tdse_2d_double_slit`](../reproductions/quantum_tdse_2d_double_slit/experiment.yaml) | `quantum.tdse_2d_split_step`<br>`tdse_2d_probability_map` | [`index.html`](../web/index.html) | — | ![Audit: VERIFIED](https://img.shields.io/badge/Audit-VERIFIED-162D4C.svg) |
| [`quantum_tfim_spin_chain`](../reproductions/quantum_tfim_spin_chain/experiment.yaml) | `quantum.spin_chain_ed`<br>`spin_chain_qpt_scaling` | — | — | ![Audit: VERIFIED](https://img.shields.io/badge/Audit-VERIFIED-162D4C.svg) |
| [`quantum_tunneling_1d`](../reproductions/quantum_tunneling_1d/experiment.yaml) | `quantum.tdse_1d_split_step`<br>`tunneling_1d_multipanel` | — | — | ![Audit: VERIFIED](https://img.shields.io/badge/Audit-VERIFIED-162D4C.svg) |

## Statistical Physics (10)

| Benchmark | Solver & 1:1 Recipe | Browser Probe | Reference (`arxiv_doi`) | Audit Badge |
| :--- | :--- | :--- | :--- | :--- |
| [`ising_2d_phase_transition`](../reproductions/ising_2d_phase_transition/experiment.yaml) | `statphys.ising_2d_mc`<br>`ising_2d_order_parameter` | [`ising.html`](../web/ising.html) | — | ![Audit: VERIFIED](https://img.shields.io/badge/Audit-VERIFIED-162D4C.svg) |
| [`ising_2d_wolff_critical`](../reproductions/ising_2d_wolff_critical/experiment.yaml) | `statphys.ising_2d_wolff`<br>`ising_2d_binder_crossing` | — | — | ![Audit: VERIFIED](https://img.shields.io/badge/Audit-VERIFIED-162D4C.svg) |
| [`ising_3d_wolff_critical`](../reproductions/ising_3d_wolff_critical/experiment.yaml) | `statphys.ising_3d_wolff`<br>`ising_3d_binder_susceptibility` | — | — | ![Audit: VERIFIED](https://img.shields.io/badge/Audit-VERIFIED-162D4C.svg) |
| [`statphys_percolation_2d`](../reproductions/statphys_percolation_2d/experiment.yaml) | `statphys.percolation_2d`<br>`percolation_2d_critical` | — | — | ![Audit: VERIFIED](https://img.shields.io/badge/Audit-VERIFIED-162D4C.svg) |
| [`statphys_potts_2d_wolff`](../reproductions/statphys_potts_2d_wolff/experiment.yaml) | `statphys.potts_2d_wolff`<br>`potts_2d_phase_transition` | — | — | ![Audit: VERIFIED](https://img.shields.io/badge/Audit-VERIFIED-162D4C.svg) |
| [`statphys_spin_glass_2d_pt`](../reproductions/statphys_spin_glass_2d_pt/experiment.yaml) | `statphys.spin_glass_2d_pt`<br>`spin_glass_2d_pt_overlap` | [`spin_glass_pt.html`](../web/spin_glass_pt.html) | [![DOI: 10.1143/JPSJ.65.1604](https://img.shields.io/badge/DOI-10.1143%2FJPSJ.65.1604-162D4C.svg)](https://doi.org/10.1143/JPSJ.65.1604) | ![Audit: VERIFIED](https://img.shields.io/badge/Audit-VERIFIED-162D4C.svg) |
| [`statphys_swendsen_wang_2d`](../reproductions/statphys_swendsen_wang_2d/experiment.yaml) | `statphys.swendsen_wang_2d`<br>`swendsen_wang_2d_cluster_dynamics` | [`swendsen_wang.html`](../web/swendsen_wang.html) | [![DOI: 10.1103/PhysRevLett.58.86](https://img.shields.io/badge/DOI-10.1103%2FPhysRevLett.58.86-162D4C.svg)](https://doi.org/10.1103/PhysRevLett.58.86) | ![Audit: VERIFIED](https://img.shields.io/badge/Audit-VERIFIED-162D4C.svg) |
| [`statphys_tasep_1d`](../reproductions/statphys_tasep_1d/experiment.yaml) | `statphys.tasep_1d`<br>`tasep_1d_phase_diagram` | [`tasep.html`](../web/tasep.html) | [![DOI: 10.1088/0305-4470/26/7/011](https://img.shields.io/badge/DOI-10.1088%2F0305--4470%2F26%2F7%2F011-162D4C.svg)](https://doi.org/10.1088/0305-4470/26/7/011) | ![Audit: VERIFIED](https://img.shields.io/badge/Audit-VERIFIED-162D4C.svg) |
| [`statphys_wang_landau_ising_2d`](../reproductions/statphys_wang_landau_ising_2d/experiment.yaml) | `statphys.wang_landau_ising_2d`<br>`wang_landau_2d_dos` | [`wang_landau.html`](../web/wang_landau.html) | [![DOI: 10.1103/PhysRevLett.86.2050](https://img.shields.io/badge/DOI-10.1103%2FPhysRevLett.86.2050-162D4C.svg)](https://doi.org/10.1103/PhysRevLett.86.2050) | ![Audit: VERIFIED](https://img.shields.io/badge/Audit-VERIFIED-162D4C.svg) |
| [`xy_2d_bkt_transition`](../reproductions/xy_2d_bkt_transition/experiment.yaml) | `statphys.xy_2d_mc`<br>`xy_2d_helicity_modulus` | — | — | ![Audit: VERIFIED](https://img.shields.io/badge/Audit-VERIFIED-162D4C.svg) |

## Thermodynamics & Stochastic Dynamics (10)

| Benchmark | Solver & 1:1 Recipe | Browser Probe | Reference (`arxiv_doi`) | Audit Badge |
| :--- | :--- | :--- | :--- | :--- |
| [`crooks_1d_bar`](../reproductions/crooks_1d_bar/experiment.yaml) | `thermo.crooks_bar`<br>`crooks_work_overlap` | — | — | ![Audit: VERIFIED](https://img.shields.io/badge/Audit-VERIFIED-162D4C.svg) |
| [`jarzynski_1d_work`](../reproductions/jarzynski_1d_work/experiment.yaml) | `thermo.langevin_jarzynski_1d`<br>`jarzynski_work_distribution` | — | — | ![Audit: VERIFIED](https://img.shields.io/badge/Audit-VERIFIED-162D4C.svg) |
| [`thermo_abp_mips_2d`](../reproductions/thermo_abp_mips_2d/experiment.yaml) | `thermo.abp_mips_2d`<br>`abp_mips_2d_phase` | [`abp_mips.html`](../web/abp_mips.html) | [![DOI: 10.1146/annurev-conmatphys-031214-014710](https://img.shields.io/badge/DOI-10.1146%2Fannurev--conmatphys--031214--014710-162D4C.svg)](https://doi.org/10.1146/annurev-conmatphys-031214-014710) | ![Audit: VERIFIED](https://img.shields.io/badge/Audit-VERIFIED-162D4C.svg) |
| [`thermo_baoab_equipartition`](../reproductions/thermo_baoab_equipartition/experiment.yaml) | `thermo.langevin_baoab_1d`<br>`baoab_equipartition_convergence` | — | — | ![Audit: VERIFIED](https://img.shields.io/badge/Audit-VERIFIED-162D4C.svg) |
| [`thermo_brownian_heat_engine`](../reproductions/thermo_brownian_heat_engine/experiment.yaml) | `thermo.brownian_heat_engine_1d`<br>`brownian_heat_engine_tradeoff` | [`brownian_heat_engine.html`](../web/brownian_heat_engine.html) | [![DOI: 10.1209/0295-5075/81/20003](https://img.shields.io/badge/DOI-10.1209%2F0295--5075%2F81%2F20003-162D4C.svg)](https://doi.org/10.1209/0295-5075/81/20003) | ![Audit: VERIFIED](https://img.shields.io/badge/Audit-VERIFIED-162D4C.svg) |
| [`thermo_flashing_ratchet`](../reproductions/thermo_flashing_ratchet/experiment.yaml) | `thermo.flashing_ratchet_1d`<br>`flashing_ratchet_transport` | — | — | ![Audit: VERIFIED](https://img.shields.io/badge/Audit-VERIFIED-162D4C.svg) |
| [`thermo_kramers_escape`](../reproductions/thermo_kramers_escape/experiment.yaml) | `thermo.kramers_escape_1d`<br>`kramers_escape_arrhenius` | — | — | ![Audit: VERIFIED](https://img.shields.io/badge/Audit-VERIFIED-162D4C.svg) |
| [`thermo_maxwell_demon_1d`](../reproductions/thermo_maxwell_demon_1d/experiment.yaml) | `thermo.maxwell_demon_1d`<br>`maxwell_demon_1d_info_engine` | [`maxwell_demon.html`](../web/maxwell_demon.html) | [![DOI: 10.1103/PhysRevLett.104.090602](https://img.shields.io/badge/DOI-10.1103%2FPhysRevLett.104.090602-162D4C.svg)](https://doi.org/10.1103/PhysRevLett.104.090602) | ![Audit: VERIFIED](https://img.shields.io/badge/Audit-VERIFIED-162D4C.svg) |
| [`thermo_stochastic_resetting_1d`](../reproductions/thermo_stochastic_resetting_1d/experiment.yaml) | `thermo.stochastic_resetting_1d`<br>`stochastic_resetting_1d_mfpt` | [`stochastic_resetting.html`](../web/stochastic_resetting.html) | [![DOI: 10.1103/PhysRevLett.106.160601](https://img.shields.io/badge/DOI-10.1103%2FPhysRevLett.106.160601-162D4C.svg)](https://doi.org/10.1103/PhysRevLett.106.160601) | ![Audit: VERIFIED](https://img.shields.io/badge/Audit-VERIFIED-162D4C.svg) |
| [`thermo_tur_ring_1d`](../reproductions/thermo_tur_ring_1d/experiment.yaml) | `thermo.tur_ring_1d`<br>`tur_ring_1d_precision_bound` | [`tur_ring.html`](../web/tur_ring.html) | [![DOI: 10.1103/PhysRevLett.114.158101](https://img.shields.io/badge/DOI-10.1103%2FPhysRevLett.114.158101-162D4C.svg)](https://doi.org/10.1103/PhysRevLett.114.158101) | ![Audit: VERIFIED](https://img.shields.io/badge/Audit-VERIFIED-162D4C.svg) |

## Contributing a Paper Reproduction

1. Create `reproductions/<experiment_id>/experiment.yaml` conforming to `schemas/experiment.schema.json` (include `arxiv_doi` with a canonical DOI such as `10.1103/...` or `arXiv:YYMM.NNNNN`).
2. Validate and run your benchmark:
   ```bash
   phasebench validate reproductions/<experiment_id>/experiment.yaml
   phasebench run reproductions/<experiment_id>/experiment.yaml --profile web_preview
   ```
3. Refresh the gallery and verify audit status:
   ```bash
   phasebench gallery --runs-dir runs --output docs/GALLERY.md
   ```
