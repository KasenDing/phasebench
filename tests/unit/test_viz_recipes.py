"""Unit tests for all 24 1:1 FigureRecipes and phasebench plot CLI."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from phasebench.cli import main
from phasebench.core.runner import DefaultExperimentRunner
from phasebench.viz.recipes import RECIPES, get_recipe, resolve_style

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_all_twenty_four_domain_recipes_render_and_pass_qc(tmp_path: Path) -> None:
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    cases = [
        ("quantum_tunneling_1d", "tunneling_1d_multipanel", "aps_prl_single"),
        ("quantum_tdse_2d_double_slit", "tdse_2d_probability_map", "aps_prl_single"),
        ("quantum_lindblad_qubit", "lindblad_qubit_decoherence", "aps_prl_single"),
        ("quantum_tfim_spin_chain", "spin_chain_qpt_scaling", "aps_prl_single"),
        ("quantum_gpe_soliton", "gpe_1d_soliton_dynamics", "aps_prl_single"),
        ("quantum_floquet_driven_1d", "floquet_1d_localization", "nature_double"),
        ("quantum_gpe_2d_vortex", "gpe_2d_vortex_dynamics", "nature_double"),
        ("quantum_non_hermitian_skin_1d", "non_hermitian_skin_1d_spectrum", "nature_double"),
        ("quantum_chern_insulator_2d", "chern_insulator_2d_topology", "nature_double"),
        ("quantum_floquet_lindblad_1d", "floquet_lindblad_1d_ness", "nature_double"),
        ("quantum_anderson_mbl_1d", "anderson_mbl_1d_statistics", "nature_double"),
        ("quantum_kitaev_chain_1d", "kitaev_chain_1d_majorana", "nature_double"),
        ("ising_2d_phase_transition", "ising_2d_order_parameter", "nature_single"),
        ("ising_2d_wolff_critical", "ising_2d_binder_crossing", "nature_single"),
        ("ising_3d_wolff_critical", "ising_3d_binder_susceptibility", "nature_single"),
        ("statphys_potts_2d_wolff", "potts_2d_phase_transition", "nature_single"),
        ("xy_2d_bkt_transition", "xy_2d_helicity_modulus", "nature_single"),
        ("statphys_percolation_2d", "percolation_2d_critical", "nature_double"),
        ("statphys_swendsen_wang_2d", "swendsen_wang_2d_cluster_dynamics", "nature_double"),
        ("statphys_wang_landau_ising_2d", "wang_landau_2d_dos", "nature_double"),
        ("statphys_spin_glass_2d_pt", "spin_glass_2d_pt_overlap", "nature_double"),
        ("statphys_tasep_1d", "tasep_1d_phase_diagram", "nature_double"),
        ("statphys_kpz_1d_growth", "kpz_1d_family_vicsek", "nature_double"),
        ("statphys_directed_percolation_1d", "directed_percolation_1d_scaling", "nature_double"),
        ("jarzynski_1d_work", "jarzynski_work_distribution", "nature_single"),
        ("crooks_1d_bar", "crooks_work_overlap", "nature_single"),
        ("thermo_baoab_equipartition", "baoab_equipartition_convergence", "nature_single"),
        ("thermo_kramers_escape", "kramers_escape_arrhenius", "nature_single"),
        ("thermo_flashing_ratchet", "flashing_ratchet_transport", "nature_single"),
        ("thermo_brownian_heat_engine", "brownian_heat_engine_tradeoff", "nature_single"),
        ("thermo_tur_ring_1d", "tur_ring_1d_precision_bound", "nature_double"),
        ("thermo_stochastic_resetting_1d", "stochastic_resetting_1d_mfpt", "nature_double"),
        ("thermo_abp_mips_2d", "abp_mips_2d_phase", "nature_double"),
        ("thermo_maxwell_demon_1d", "maxwell_demon_1d_info_engine", "nature_double"),
        ("thermo_kuramoto_noise_1d", "kuramoto_noise_synchronization", "nature_double"),
        ("thermo_landauer_erasure_1d", "landauer_erasure_1d_bound", "nature_double"),
    ]
    assert set(RECIPES.keys()) == {c[1] for c in cases}

    for repro_name, recipe_name, style_name in cases:
        spec = REPO_ROOT / "reproductions" / repro_name / "experiment.yaml"
        run = runner.run_single(spec, profile="web_preview")
        assert run.audit.passed

        recipe = get_recipe(recipe_name)
        fig_art = recipe.render(
            [run],
            style=resolve_style(style_name),
            out_dir=tmp_path / "figs" / repro_name,
        )
        assert fig_art.pdf_path.exists()
        assert fig_art.svg_path.exists()
        assert fig_art.preview_png.exists()
        assert fig_art.tex_macros_path is not None and fig_art.tex_macros_path.exists()
        assert fig_art.qc_passed, f"{recipe_name} QC issues: {fig_art.qc_issues}"




def test_ising_3d_critical_recipe_multi_lattice_sweep(tmp_path: Path) -> None:
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    base_spec_path = REPO_ROOT / "reproductions" / "ising_3d_wolff_critical" / "experiment.yaml"
    base_spec = yaml.safe_load(base_spec_path.read_text(encoding="utf-8"))

    runs = []
    for lattice_size in (6, 8, 10):
        for idx, temp in enumerate((4.1, 4.35, 4.511523, 4.7, 5.0)):
            spec_copy = dict(base_spec)
            spec_copy["physics"] = {**base_spec["physics"], "temperature": temp}
            spec_copy["compute_profiles"] = {
                **base_spec["compute_profiles"],
                "web_preview": {
                    **base_spec["compute_profiles"]["web_preview"],
                    "L": lattice_size,
                    "n_therm": 80,
                    "n_clusters": 240,
                },
            }
            spec_path = tmp_path / f"ising3d_L{lattice_size}_t{idx}.yaml"
            spec_path.write_text(yaml.safe_dump(spec_copy, sort_keys=False), encoding="utf-8")
            runs.append(runner.run_single(spec_path, profile="web_preview"))

    recipe = get_recipe("ising_3d_binder_susceptibility")
    fig_art = recipe.render(
        runs,
        style=resolve_style("nature_single"),
        out_dir=tmp_path / "figs" / "ising_3d_multi_L",
    )
    assert fig_art.pdf_path.exists()
    assert fig_art.svg_path.exists()
    assert fig_art.preview_png.exists()
    assert fig_art.qc_passed, f"ising_3d_binder_susceptibility QC issues: {fig_art.qc_issues}"


def test_potts_2d_transition_recipe_continuous_vs_first_order(tmp_path: Path) -> None:
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    base_spec_path = REPO_ROOT / "reproductions" / "statphys_potts_2d_wolff" / "experiment.yaml"
    base_spec = yaml.safe_load(base_spec_path.read_text(encoding="utf-8"))

    runs = []
    for q_val, tc_val in ((3, 0.994973), (8, 0.744899)):
        for idx, ratio in enumerate((0.82, 0.95, 1.00, 1.06, 1.22)):
            spec_copy = dict(base_spec)
            spec_copy["physics"] = {
                **base_spec["physics"],
                "q": q_val,
                "temperature": float(tc_val * ratio),
            }
            spec_copy["compute_profiles"] = {
                **base_spec["compute_profiles"],
                "web_preview": {
                    **base_spec["compute_profiles"]["web_preview"],
                    "L": 12,
                    "n_therm": 120,
                    "n_clusters": 320,
                },
            }
            spec_path = tmp_path / f"potts_q{q_val}_r{idx}.yaml"
            spec_path.write_text(yaml.safe_dump(spec_copy, sort_keys=False), encoding="utf-8")
            runs.append(runner.run_single(spec_path, profile="web_preview"))

    recipe = get_recipe("potts_2d_phase_transition")
    fig_art = recipe.render(
        runs,
        style=resolve_style("nature_single"),
        out_dir=tmp_path / "figs" / "potts_q3_vs_q8",
    )
    assert fig_art.pdf_path.exists()
    assert fig_art.svg_path.exists()
    assert fig_art.preview_png.exists()
    assert fig_art.qc_passed, f"potts_2d_phase_transition QC issues: {fig_art.qc_issues}"


def test_kramers_escape_recipe_multi_barrier_sweep(tmp_path: Path) -> None:
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    base_spec_path = REPO_ROOT / "reproductions" / "thermo_kramers_escape" / "experiment.yaml"
    base_spec = yaml.safe_load(base_spec_path.read_text(encoding="utf-8"))

    runs = []
    for idx, du in enumerate((1.8, 2.5, 3.2)):
        spec_copy = dict(base_spec)
        spec_copy["physics"] = {**base_spec["physics"], "barrier_height": du}
        spec_copy["compute_profiles"] = {
            **base_spec["compute_profiles"],
            "web_preview": {
                **base_spec["compute_profiles"]["web_preview"],
                "n_trajectories": 250,
            },
        }
        spec_path = tmp_path / f"kramers_du{idx}.yaml"
        spec_path.write_text(yaml.safe_dump(spec_copy, sort_keys=False), encoding="utf-8")
        runs.append(runner.run_single(spec_path, profile="web_preview"))

    recipe = get_recipe("kramers_escape_arrhenius")
    fig_art = recipe.render(
        runs,
        style=resolve_style("nature_single"),
        out_dir=tmp_path / "figs" / "kramers_multi",
    )
    assert fig_art.pdf_path.exists()
    assert fig_art.svg_path.exists()
    assert fig_art.preview_png.exists()
    assert fig_art.qc_passed, f"kramers_escape_arrhenius multi-barrier QC issues: {fig_art.qc_issues}"


def test_spin_chain_qpt_scaling_multi_field_and_size_sweep(tmp_path: Path) -> None:
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    base_spec_path = REPO_ROOT / "reproductions" / "quantum_tfim_spin_chain" / "experiment.yaml"
    base_spec = yaml.safe_load(base_spec_path.read_text(encoding="utf-8"))

    runs = []
    for n_sites in (6, 8, 10):
        for idx, h_x in enumerate((0.3, 0.7, 1.0, 1.3, 1.8)):
            spec_copy = dict(base_spec)
            spec_copy["physics"] = {**base_spec["physics"], "h_x": h_x}
            spec_copy["compute_profiles"] = {
                **base_spec["compute_profiles"],
                "web_preview": {
                    **base_spec["compute_profiles"]["web_preview"],
                    "N": n_sites,
                    "n_eigs": 4,
                },
            }
            spec_path = tmp_path / f"tfim_N{n_sites}_h{idx}.yaml"
            spec_path.write_text(yaml.safe_dump(spec_copy, sort_keys=False), encoding="utf-8")
            runs.append(runner.run_single(spec_path, profile="web_preview"))

    recipe = get_recipe("spin_chain_qpt_scaling")
    fig_art = recipe.render(
        runs,
        style=resolve_style("aps_prl_single"),
        out_dir=tmp_path / "figs" / "spin_chain_qpt_multi",
    )
    assert fig_art.pdf_path.exists()
    assert fig_art.svg_path.exists()
    assert fig_art.preview_png.exists()
    assert fig_art.qc_passed, f"spin_chain_qpt_scaling multi-N QC issues: {fig_art.qc_issues}"


def test_ising_2d_binder_crossing_multi_lattice_sweep(tmp_path: Path) -> None:
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    base_spec_path = REPO_ROOT / "reproductions" / "ising_2d_wolff_critical" / "experiment.yaml"
    base_spec = yaml.safe_load(base_spec_path.read_text(encoding="utf-8"))

    runs = []
    for lattice_size in (8, 12, 16):
        for t_idx, temp in enumerate((1.95, 2.15, 2.269185, 2.40, 2.65)):
            spec_copy = dict(base_spec)
            spec_copy["physics"] = {**base_spec["physics"], "temperature": temp}
            spec_copy["compute_profiles"] = {
                **base_spec["compute_profiles"],
                "web_preview": {
                    **base_spec["compute_profiles"]["web_preview"],
                    "L": lattice_size,
                    "n_therm": 120,
                    "n_clusters": 300,
                },
            }
            spec_path = tmp_path / f"wolff_L{lattice_size}_t{t_idx}.yaml"
            spec_path.write_text(yaml.safe_dump(spec_copy, sort_keys=False), encoding="utf-8")
            runs.append(runner.run_single(spec_path, profile="web_preview"))

    recipe = get_recipe("ising_2d_binder_crossing")
    fig_art = recipe.render(
        runs,
        style=resolve_style("nature_single"),
        out_dir=tmp_path / "figs" / "binder_multi_L",
    )
    assert fig_art.pdf_path.exists()
    assert fig_art.svg_path.exists()
    assert fig_art.preview_png.exists()
    assert fig_art.qc_passed, f"ising_2d_binder_crossing multi-L QC issues: {fig_art.qc_issues}"


def test_xy_2d_helicity_recipe_multi_temperature_runs(tmp_path: Path) -> None:
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    base_spec_path = REPO_ROOT / "reproductions" / "xy_2d_bkt_transition" / "experiment.yaml"
    base_spec = yaml.safe_load(base_spec_path.read_text(encoding="utf-8"))

    runs = []
    for idx, temp in enumerate([0.4, 0.893, 1.3]):
        spec_copy = dict(base_spec)
        spec_copy["physics"] = {**base_spec["physics"], "temperature": temp}
        t_spec = tmp_path / f"xy_t{idx}.yaml"
        t_spec.write_text(yaml.safe_dump(spec_copy, sort_keys=False), encoding="utf-8")
        runs.append(runner.run_single(t_spec, profile="web_preview"))

    recipe = get_recipe("xy_2d_helicity_modulus")
    fig_art = recipe.render(
        runs,
        style=resolve_style("nature_single"),
        out_dir=tmp_path / "figs" / "xy_multi",
    )
    assert fig_art.pdf_path.exists()
    assert fig_art.preview_png.exists()
    assert fig_art.qc_passed, f"xy_2d_helicity_modulus multi-run QC issues: {fig_art.qc_issues}"




def test_flashing_ratchet_transport_recipe_multi_period(tmp_path: Path) -> None:
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    base_spec_path = REPO_ROOT / "reproductions" / "thermo_flashing_ratchet" / "experiment.yaml"
    base_spec = yaml.safe_load(base_spec_path.read_text(encoding="utf-8"))

    runs = []
    for idx, t_flash in enumerate([0.05, 0.2, 0.4, 1.5, 6.0]):
        spec_copy = dict(base_spec)
        spec_copy["physics"] = {**base_spec["physics"], "flash_period": t_flash}
        spec_copy["compute_profiles"] = {
            **base_spec["compute_profiles"],
            "web_preview": {
                "dt": 0.0015,
                "warmup_time": 1.0,
                "measure_time": 6.0,
                "n_trajectories": 250,
                "record_every": 100,
            }
        }
        t_spec = tmp_path / f"ratchet_p{idx}.yaml"
        t_spec.write_text(yaml.safe_dump(spec_copy, sort_keys=False), encoding="utf-8")
        runs.append(runner.run_single(t_spec, profile="web_preview"))

    recipe = get_recipe("flashing_ratchet_transport")
    fig_art = recipe.render(
        runs,
        style=resolve_style("nature_single"),
        out_dir=tmp_path / "figs" / "ratchet_multi",
    )
    assert fig_art.pdf_path.exists()
    assert fig_art.preview_png.exists()
    assert fig_art.qc_passed, f"flashing_ratchet_transport QC issues: {fig_art.qc_issues}"
    assert fig_art.tex_macros_path is not None and fig_art.tex_macros_path.exists()
    macros_tex = fig_art.tex_macros_path.read_text(encoding="utf-8")
    assert r"\RatchetVelocity" in macros_tex
    assert r"\RatchetStokesEff" in macros_tex




def test_gpe_1d_soliton_recipe_dark_soliton_pair_and_macros(tmp_path: Path) -> None:
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    base_spec_path = REPO_ROOT / "reproductions" / "quantum_gpe_soliton" / "experiment.yaml"
    base_spec = yaml.safe_load(base_spec_path.read_text(encoding="utf-8"))

    dark_spec = dict(base_spec)
    dark_spec["physics"] = {
        "hbar": 1.0,
        "mass": 1.0,
        "g": 1.5,
        "initial_state": "dark_soliton_pair",
        "potential_type": "free",
        "background_density": 1.0,
        "x_sep": 18.0,
        "soliton_velocity": 0.4,
    }
    dark_path = tmp_path / "gpe_dark.yaml"
    dark_path.write_text(yaml.safe_dump(dark_spec, sort_keys=False), encoding="utf-8")
    run = runner.run_single(dark_path, profile="web_preview")
    assert run.audit.passed

    recipe = get_recipe("gpe_1d_soliton_dynamics")
    fig_art = recipe.render(
        [run],
        style=resolve_style("aps_prl_single"),
        out_dir=tmp_path / "figs" / "gpe_dark",
    )
    assert fig_art.pdf_path.exists()
    assert fig_art.preview_png.exists()
    assert fig_art.qc_passed, f"gpe_1d_soliton_dynamics dark QC issues: {fig_art.qc_issues}"
    assert fig_art.tex_macros_path is not None and fig_art.tex_macros_path.exists()
    macros_tex = fig_art.tex_macros_path.read_text(encoding="utf-8")
    assert r"\SolitonFidelity" in macros_tex
    assert r"\GPEEnergy" in macros_tex


def test_brownian_heat_engine_tradeoff_recipe_multi_period(tmp_path: Path) -> None:
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    base_spec_path = REPO_ROOT / "reproductions" / "thermo_brownian_heat_engine" / "experiment.yaml"
    base_spec = yaml.safe_load(base_spec_path.read_text(encoding="utf-8"))

    runs = []
    for idx, tau in enumerate([1.8, 2.5, 3.2, 5.5, 11.0]):
        spec = dict(base_spec)
        spec["experiment_id"] = f"bhe_tau_{idx}"
        spec["physics"] = dict(base_spec["physics"], cycle_period=tau)
        spec_file = tmp_path / f"bhe_{idx}.yaml"
        spec_file.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
        run = runner.run_single(spec_file, profile="web_preview")
        assert run.audit.passed
        runs.append(run)

    recipe = get_recipe("brownian_heat_engine_tradeoff")
    fig_art = recipe.render(
        runs,
        style=resolve_style("nature_single"),
        out_dir=tmp_path / "figs" / "bhe_sweep",
    )
    assert fig_art.pdf_path.exists()
    assert fig_art.svg_path.exists()
    assert fig_art.preview_png.exists()
    assert fig_art.tex_macros_path is not None and fig_art.tex_macros_path.exists()
    assert fig_art.qc_passed, f"brownian_heat_engine_tradeoff QC issues: {fig_art.qc_issues}"


def test_percolation_2d_critical_recipe_sweep(tmp_path: Path) -> None:
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    base_spec_path = REPO_ROOT / "reproductions" / "statphys_percolation_2d" / "experiment.yaml"
    base_spec = yaml.safe_load(base_spec_path.read_text(encoding="utf-8"))

    runs = []
    for idx, p_val in enumerate([0.40, 0.50, 0.55, 0.59274605079210, 0.63, 0.70, 0.80]):
        spec = dict(base_spec)
        spec["experiment_id"] = f"perc_p_{idx}"
        spec["physics"] = dict(base_spec["physics"], p=p_val)
        spec_file = tmp_path / f"perc_{idx}.yaml"
        spec_file.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
        run = runner.run_single(spec_file, profile="web_preview")
        assert run.audit.passed
        runs.append(run)

    recipe = get_recipe("percolation_2d_critical")
    fig_double = recipe.render(
        runs,
        style=resolve_style("nature_double"),
        out_dir=tmp_path / "figs" / "perc_double",
    )
    assert fig_double.pdf_path.exists()
    assert fig_double.svg_path.exists()
    assert fig_double.preview_png.exists()
    assert fig_double.tex_macros_path is not None and fig_double.tex_macros_path.exists()
    macros_tex = fig_double.tex_macros_path.read_text(encoding="utf-8")
    assert r"\PercStrength" in macros_tex
    assert r"\PercSpanProb" in macros_tex
    assert r"\PercMeanCluster" in macros_tex
    assert fig_double.qc_passed, f"percolation_2d_critical double QC issues: {fig_double.qc_issues}"

    fig_single = recipe.render(
        runs,
        style=resolve_style("aps_prl_single"),
        out_dir=tmp_path / "figs" / "perc_single",
    )
    assert fig_single.pdf_path.exists()
    assert fig_single.qc_passed, f"percolation_2d_critical single QC issues: {fig_single.qc_issues}"


def test_floquet_1d_localization_recipe_sweep(tmp_path: Path) -> None:
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    base_spec_path = REPO_ROOT / "reproductions" / "quantum_floquet_driven_1d" / "experiment.yaml"
    base_spec = yaml.safe_load(base_spec_path.read_text(encoding="utf-8"))

    runs = []
    for idx, f0_val in enumerate([0.0, 8.0, 14.0, 19.23860446156618, 25.0, 32.0, 44.16062488229048]):
        spec = dict(base_spec)
        spec["experiment_id"] = f"floquet_f0_{idx}"
        spec["physics"] = dict(base_spec["physics"], F0=f0_val)
        spec_file = tmp_path / f"floquet_{idx}.yaml"
        spec_file.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
        run = runner.run_single(spec_file, profile="web_preview")
        assert run.audit.passed
        runs.append(run)

    recipe = get_recipe("floquet_1d_localization")
    fig_double = recipe.render(
        runs,
        style=resolve_style("nature_double"),
        out_dir=tmp_path / "figs" / "floquet_double",
    )
    assert fig_double.pdf_path.exists()
    assert fig_double.svg_path.exists()
    assert fig_double.preview_png.exists()
    assert fig_double.tex_macros_path is not None and fig_double.tex_macros_path.exists()
    macros_tex = fig_double.tex_macros_path.read_text(encoding="utf-8")
    assert r"\FloquetBandwidth" in macros_tex
    assert r"\FloquetReturnProb" in macros_tex
    assert r"\FloquetIPR" in macros_tex
    assert fig_double.qc_passed, f"floquet_1d_localization double QC issues: {fig_double.qc_issues}"

    fig_single = recipe.render(
        runs,
        style=resolve_style("aps_prl_single"),
        out_dir=tmp_path / "figs" / "floquet_single",
    )
    assert fig_single.pdf_path.exists()
    assert fig_single.qc_passed, f"floquet_1d_localization single QC issues: {fig_single.qc_issues}"


@pytest.mark.parametrize(
    "recipe_name",
    [
        "gpe_1d_soliton_dynamics",
        "flashing_ratchet_transport",
        "brownian_heat_engine_tradeoff",
        "percolation_2d_critical",
        "swendsen_wang_2d_cluster_dynamics",
        "floquet_1d_localization",
        "gpe_2d_vortex_dynamics",
        "ising_3d_binder_susceptibility",
        "potts_2d_phase_transition",
        "kramers_escape_arrhenius",
        "spin_chain_qpt_scaling",
        "ising_2d_binder_crossing",
        "xy_2d_helicity_modulus",
        "crooks_work_overlap",
        "lindblad_qubit_decoherence",
        "tdse_2d_probability_map",
        "baoab_equipartition_convergence",
        "stochastic_resetting_1d_mfpt",
        "non_hermitian_skin_1d_spectrum",
        "chern_insulator_2d_topology",
        "wang_landau_2d_dos",
        "abp_mips_2d_phase",
        "spin_glass_2d_pt_overlap",
    ],
)
def test_new_recipes_reject_empty_runs(tmp_path: Path, recipe_name: str) -> None:
    recipe = get_recipe(recipe_name)
    with pytest.raises(ValueError, match="at least one RunArtifact"):
        recipe.render([], style=resolve_style("nature_single"), out_dir=tmp_path)


@pytest.mark.parametrize(
    ("repro_name", "expected_pdf"),
    [
        ("jarzynski_1d_work", "jarzynski_work_distribution.pdf"),
        ("thermo_kramers_escape", "kramers_escape_arrhenius.pdf"),
        ("thermo_flashing_ratchet", "flashing_ratchet_transport.pdf"),
        ("thermo_brownian_heat_engine", "brownian_heat_engine_tradeoff.pdf"),
        ("thermo_tur_ring_1d", "tur_ring_1d_precision_bound.pdf"),
        ("thermo_stochastic_resetting_1d", "stochastic_resetting_1d_mfpt.pdf"),
        ("thermo_abp_mips_2d", "abp_mips_2d_phase.pdf"),
        ("statphys_percolation_2d", "percolation_2d_critical.pdf"),
        ("statphys_swendsen_wang_2d", "swendsen_wang_2d_cluster_dynamics.pdf"),
        ("statphys_wang_landau_ising_2d", "wang_landau_2d_dos.pdf"),
        ("statphys_spin_glass_2d_pt", "spin_glass_2d_pt_overlap.pdf"),
        ("quantum_tfim_spin_chain", "spin_chain_qpt_scaling.pdf"),
        ("quantum_gpe_soliton", "gpe_1d_soliton_dynamics.pdf"),
        ("quantum_floquet_driven_1d", "floquet_1d_localization.pdf"),
        ("quantum_gpe_2d_vortex", "gpe_2d_vortex_dynamics.pdf"),
        ("quantum_non_hermitian_skin_1d", "non_hermitian_skin_1d_spectrum.pdf"),
        ("quantum_chern_insulator_2d", "chern_insulator_2d_topology.pdf"),
        ("ising_2d_wolff_critical", "ising_2d_binder_crossing.pdf"),
        ("ising_3d_wolff_critical", "ising_3d_binder_susceptibility.pdf"),
        ("statphys_potts_2d_wolff", "potts_2d_phase_transition.pdf"),
        ("xy_2d_bkt_transition", "xy_2d_helicity_modulus.pdf"),
        ("crooks_1d_bar", "crooks_work_overlap.pdf"),
        ("quantum_lindblad_qubit", "lindblad_qubit_decoherence.pdf"),
        ("quantum_tdse_2d_double_slit", "tdse_2d_probability_map.pdf"),
        ("thermo_baoab_equipartition", "baoab_equipartition_convergence.pdf"),
    ],
)
def test_cli_plot_subcommand(
    tmp_path: Path, capsys, repro_name: str, expected_pdf: str
) -> None:
    runs_dir = tmp_path / "runs"
    runner = DefaultExperimentRunner(runs_dir=runs_dir)
    spec = REPO_ROOT / "reproductions" / repro_name / "experiment.yaml"
    run = runner.run_single(spec, profile="web_preview")

    out_dir = tmp_path / "cli_figs" / repro_name
    rc = main(["plot", str(runs_dir / run.run_id), "--out-dir", str(out_dir)])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "[QC PASS]" in out
    assert (out_dir / expected_pdf).exists()


def test_tur_ring_1d_precision_bound_recipe_double_and_single(tmp_path: Path) -> None:
    """TURRing1DPrecisionBoundRecipe renders sweep cleanly at both double and single widths."""
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec_path = REPO_ROOT / "reproductions" / "thermo_tur_ring_1d" / "experiment.yaml"
    import yaml

    base = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    runs = []
    for idx, f_val in enumerate([5.0, 10.0, 12.56637, 16.5, 28.0]):
        pt = dict(base)
        pt.pop("sweep", None)
        pt["experiment_id"] = f"tur_viz_s{idx}"
        pt["physics"] = dict(base["physics"], force=f_val)
        pt_path = tmp_path / f"pt_{idx}.yaml"
        pt_path.write_text(yaml.safe_dump(pt, sort_keys=False), encoding="utf-8")
        runs.append(runner.run_single(pt_path, profile="web_preview"))

    recipe = get_recipe("tur_ring_1d_precision_bound")
    for style_name in ("nature_double", "nature_single"):
        out_dir = tmp_path / f"figs_{style_name}"
        fig_art = recipe.render(runs, resolve_style(style_name), out_dir)
        assert fig_art.qc_passed, f"{style_name} QC failed: {fig_art.qc_issues}"
        assert fig_art.pdf_path.exists()
        assert fig_art.preview_png.exists()


def test_swendsen_wang_2d_cluster_recipe_double_and_single(tmp_path: Path) -> None:
    """SwendsenWang2DClusterRecipe renders temperature sweep cleanly at double and single widths."""
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec_path = REPO_ROOT / "reproductions" / "statphys_swendsen_wang_2d" / "experiment.yaml"
    base = yaml.safe_load(spec_path.read_text(encoding="utf-8"))

    runs = []
    for idx, temp in enumerate([1.80, 2.05, 2.18, 2.269185, 2.38, 2.55, 2.85]):
        pt = dict(base)
        pt.pop("sweep", None)
        pt["experiment_id"] = f"sw2d_viz_s{idx}"
        pt["physics"] = dict(base["physics"], temperature=temp)
        pt_path = tmp_path / f"sw_pt_{idx}.yaml"
        pt_path.write_text(yaml.safe_dump(pt, sort_keys=False), encoding="utf-8")
        runs.append(runner.run_single(pt_path, profile="web_preview"))

    recipe = get_recipe("swendsen_wang_2d_cluster_dynamics")
    for style_name in ("nature_double", "nature_single"):
        out_dir = tmp_path / f"figs_{style_name}"
        fig_art = recipe.render(runs, resolve_style(style_name), out_dir)
        assert fig_art.qc_passed, f"{style_name} QC failed: {fig_art.qc_issues}"
        assert fig_art.pdf_path.exists()
        assert fig_art.svg_path.exists()
        assert fig_art.preview_png.exists()
        assert fig_art.tex_macros_path is not None and fig_art.tex_macros_path.exists()
        macros_tex = fig_art.tex_macros_path.read_text(encoding="utf-8")
        assert r"\SWAutocorrTime" in macros_tex
        assert r"\SWFKSusceptibility" in macros_tex
        assert r"\SWLargestCluster" in macros_tex


def test_gpe_2d_vortex_recipe_double_and_single(tmp_path: Path) -> None:
    """GPE2DVortexRecipe renders vortex separation sweep cleanly at double and single widths."""
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec_path = REPO_ROOT / "reproductions" / "quantum_gpe_2d_vortex" / "experiment.yaml"
    base = yaml.safe_load(spec_path.read_text(encoding="utf-8"))

    runs = []
    for idx, sep in enumerate([1.6, 2.0, 2.4, 2.8, 3.2]):
        pt = dict(base)
        pt.pop("sweep", None)
        pt["experiment_id"] = f"gpe2d_viz_s{idx}"
        pt["physics"] = dict(base["physics"], vortex_sep=sep)
        pt_path = tmp_path / f"gpe2d_pt_{idx}.yaml"
        pt_path.write_text(yaml.safe_dump(pt, sort_keys=False), encoding="utf-8")
        runs.append(runner.run_single(pt_path, profile="web_preview"))

    recipe = get_recipe("gpe_2d_vortex_dynamics")
    for style_name in ("nature_double", "nature_single"):
        out_dir = tmp_path / f"figs_{style_name}"
        fig_art = recipe.render(runs, resolve_style(style_name), out_dir)
        assert fig_art.qc_passed, f"{style_name} QC failed: {fig_art.qc_issues}"
        assert fig_art.pdf_path.exists()
        assert fig_art.svg_path.exists()
        assert fig_art.preview_png.exists()
        assert fig_art.tex_macros_path is not None and fig_art.tex_macros_path.exists()
        macros_tex = fig_art.tex_macros_path.read_text(encoding="utf-8")
        assert r"\GPEAngularMomentum" in macros_tex
        assert r"\GPEVortexCharge" in macros_tex
        assert r"\GPEVortexPrecession" in macros_tex


def test_stochastic_resetting_1d_mfpt_recipe_double_and_single(tmp_path: Path) -> None:
    """StochasticResetting1DMFPTRecipe renders rate sweep cleanly at double and single widths."""
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec_path = REPO_ROOT / "reproductions" / "thermo_stochastic_resetting_1d" / "experiment.yaml"
    base = yaml.safe_load(spec_path.read_text(encoding="utf-8"))

    runs = []
    for idx, rate in enumerate([0.35, 0.80, 1.50, 2.539638, 4.50, 8.00, 12.00]):
        pt = dict(base)
        pt.pop("sweep", None)
        pt["experiment_id"] = f"reset1d_viz_s{idx}"
        pt["physics"] = dict(base["physics"], r=rate)
        pt_path = tmp_path / f"reset_pt_{idx}.yaml"
        pt_path.write_text(yaml.safe_dump(pt, sort_keys=False), encoding="utf-8")
        runs.append(runner.run_single(pt_path, profile="web_preview"))

    recipe = get_recipe("stochastic_resetting_1d_mfpt")
    for style_name in ("nature_double", "nature_single"):
        out_dir = tmp_path / f"figs_{style_name}"
        fig_art = recipe.render(runs, resolve_style(style_name), out_dir)
        assert fig_art.qc_passed, f"{style_name} QC failed: {fig_art.qc_issues}"
        assert fig_art.pdf_path.exists()
        assert fig_art.svg_path.exists()
        assert fig_art.preview_png.exists()
        assert fig_art.tex_macros_path is not None and fig_art.tex_macros_path.exists()
        macros_tex = fig_art.tex_macros_path.read_text(encoding="utf-8")
        assert r"\ResettingMFPT" in macros_tex
        assert r"\ResettingCV" in macros_tex
        assert r"\ResettingNESSVar" in macros_tex


def test_non_hermitian_skin_1d_spectrum_recipe_double_and_single(tmp_path: Path) -> None:
    """NonHermitianSkin1DSpectrumRecipe renders gamma sweep cleanly at double and single widths."""
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec_path = REPO_ROOT / "reproductions" / "quantum_non_hermitian_skin_1d" / "experiment.yaml"
    base = yaml.safe_load(spec_path.read_text(encoding="utf-8"))

    runs = []
    for idx, gamma in enumerate([0.0, 0.15, 0.30, 0.45, 0.60, 0.75]):
        pt = dict(base)
        pt.pop("sweep", None)
        pt["experiment_id"] = f"nhskin_viz_s{idx}"
        pt["physics"] = dict(base["physics"], gamma=gamma)
        pt_path = tmp_path / f"nhskin_pt_{idx}.yaml"
        pt_path.write_text(yaml.safe_dump(pt, sort_keys=False), encoding="utf-8")
        runs.append(runner.run_single(pt_path, profile="web_preview"))

    recipe = get_recipe("non_hermitian_skin_1d_spectrum")
    for style_name in ("nature_double", "nature_single"):
        out_dir = tmp_path / f"figs_{style_name}"
        fig_art = recipe.render(runs, resolve_style(style_name), out_dir)
        assert fig_art.qc_passed, f"{style_name} QC failed: {fig_art.qc_issues}"
        assert fig_art.pdf_path.exists()
        assert fig_art.svg_path.exists()
        assert fig_art.preview_png.exists()
        assert fig_art.tex_macros_path is not None and fig_art.tex_macros_path.exists()
        macros_tex = fig_art.tex_macros_path.read_text(encoding="utf-8")
        assert r"\SkinMeanIPR" in macros_tex
        assert r"\SkinGBZBeta" in macros_tex
        assert r"\SkinWinding" in macros_tex


def test_wang_landau_2d_dos_recipe_double_and_single(tmp_path: Path) -> None:
    """WangLandau2DDOSRecipe renders L sweep cleanly at double and single widths."""
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec_path = REPO_ROOT / "reproductions" / "statphys_wang_landau_ising_2d" / "experiment.yaml"
    base = yaml.safe_load(spec_path.read_text(encoding="utf-8"))

    runs = []
    for idx, L_val in enumerate([4, 6, 8]):
        pt = dict(base)
        pt.pop("sweep", None)
        pt["experiment_id"] = f"wl2d_viz_s{idx}"
        profiles = dict(base["compute_profiles"])
        wp = dict(profiles["web_preview"], L=L_val)
        if L_val == 4:
            wp.update({"ln_f_min": 1.0e-6, "flatness_target": 0.90, "check_interval_sweeps": 400})
        profiles["web_preview"] = wp
        pt["compute_profiles"] = profiles
        pt_path = tmp_path / f"wl2d_pt_{idx}.yaml"
        pt_path.write_text(yaml.safe_dump(pt, sort_keys=False), encoding="utf-8")
        runs.append(runner.run_single(pt_path, profile="web_preview"))

    recipe = get_recipe("wang_landau_2d_dos")
    for style_name in ("nature_double", "nature_single"):
        out_dir = tmp_path / f"figs_{style_name}"
        fig_art = recipe.render(runs, resolve_style(style_name), out_dir)
        assert fig_art.qc_passed, f"{style_name} QC failed: {fig_art.qc_issues}"
        assert fig_art.pdf_path.exists()
        assert fig_art.svg_path.exists()
        assert fig_art.preview_png.exists()
        assert fig_art.tex_macros_path is not None and fig_art.tex_macros_path.exists()
        macros_tex = fig_art.tex_macros_path.read_text(encoding="utf-8")
        assert r"\WLCvPeak" in macros_tex
        assert r"\WLTPeak" in macros_tex
        assert r"\WLEntropySpan" in macros_tex


def test_chern_insulator_2d_topology_recipe_double_and_single(tmp_path: Path) -> None:
    """ChernInsulator2DTopologyRecipe renders m sweep cleanly at double and single widths."""
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec_path = REPO_ROOT / "reproductions" / "quantum_chern_insulator_2d" / "experiment.yaml"
    base = yaml.safe_load(spec_path.read_text(encoding="utf-8"))

    runs = []
    for idx, m_val in enumerate([-2.6, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.6]):
        pt = dict(base)
        pt.pop("sweep", None)
        pt["experiment_id"] = f"chern2d_viz_s{idx}"
        pt["physics"] = dict(base["physics"], m=m_val)
        pt_path = tmp_path / f"chern2d_pt_{idx}.yaml"
        pt_path.write_text(yaml.safe_dump(pt, sort_keys=False), encoding="utf-8")
        runs.append(runner.run_single(pt_path, profile="web_preview"))

    recipe = get_recipe("chern_insulator_2d_topology")
    for style_name in ("nature_double", "nature_single"):
        out_dir = tmp_path / f"figs_{style_name}"
        fig_art = recipe.render(runs, resolve_style(style_name), out_dir)
        assert fig_art.qc_passed, f"{style_name} QC failed: {fig_art.qc_issues}"
        assert fig_art.pdf_path.exists()
        assert fig_art.svg_path.exists()
        assert fig_art.preview_png.exists()
        assert fig_art.tex_macros_path is not None and fig_art.tex_macros_path.exists()
        macros_tex = fig_art.tex_macros_path.read_text(encoding="utf-8")
        assert r"\ChernNumber" in macros_tex
        assert r"\ChernBulkGap" in macros_tex
        assert r"\ChernEdgeWeight" in macros_tex
def test_abp_mips_2d_phase_recipe_double_and_single(tmp_path: Path) -> None:
    """ABPMIPS2DPhaseRecipe renders Pe sweep cleanly at double and single widths."""
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec_path = REPO_ROOT / "reproductions" / "thermo_abp_mips_2d" / "experiment.yaml"
    base = yaml.safe_load(spec_path.read_text(encoding="utf-8"))

    runs = []
    for idx, v0_val in enumerate([0.0, 10.0, 20.0]):
        pt = dict(base)
        pt.pop("sweep", None)
        pt["experiment_id"] = f"abp_mips_viz_s{idx}"
        pt["physics"] = dict(base["physics"], v0=v0_val)
        profiles = dict(base["compute_profiles"])
        profiles["web_preview"] = dict(profiles["web_preview"], N=80, n_steps=1600)
        pt["compute_profiles"] = profiles
        pt_path = tmp_path / f"abp_mips_pt_{idx}.yaml"
        pt_path.write_text(yaml.safe_dump(pt, sort_keys=False), encoding="utf-8")
        runs.append(runner.run_single(pt_path, profile="web_preview"))

    recipe = get_recipe("abp_mips_2d_phase")
    for style_name in ("nature_double", "nature_single"):
        out_dir = tmp_path / f"figs_{style_name}"
        fig_art = recipe.render(runs, resolve_style(style_name), out_dir)
        assert fig_art.qc_passed, f"{style_name} QC failed: {fig_art.qc_issues}"
        assert fig_art.pdf_path.exists()
        assert fig_art.svg_path.exists()
        assert fig_art.preview_png.exists()
        assert fig_art.tex_macros_path is not None and fig_art.tex_macros_path.exists()
        macros_tex = fig_art.tex_macros_path.read_text(encoding="utf-8")
        assert r"\MIPSBimodality" in macros_tex
        assert r"\ABPSwimPressure" in macros_tex
        assert r"\ABPGNFExp" in macros_tex


def test_spin_glass_2d_pt_overlap_recipe_double_and_single(tmp_path: Path) -> None:
    """SpinGlass2DPTOverlapRecipe renders overlap/frustration, P(q), and PT trace cleanly."""
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec_path = REPO_ROOT / "reproductions" / "statphys_spin_glass_2d_pt" / "experiment.yaml"
    run = runner.run_single(spec_path, profile="web_preview")

    recipe = get_recipe("spin_glass_2d_pt_overlap")
    for style_name in ("nature_double", "nature_single"):
        out_dir = tmp_path / f"figs_{style_name}"
        fig_art = recipe.render([run], resolve_style(style_name), out_dir)
        assert fig_art.qc_passed, f"{style_name} QC failed: {fig_art.qc_issues}"
        assert fig_art.pdf_path.exists()
        assert fig_art.svg_path.exists()
        assert fig_art.preview_png.exists()
        assert fig_art.tex_macros_path is not None and fig_art.tex_macros_path.exists()
        macros_tex = fig_art.tex_macros_path.read_text(encoding="utf-8")
        assert r"\SpinGlassQEA" in macros_tex
        assert r"\SpinGlassChiSG" in macros_tex
        assert r"\SpinGlassPTSwap" in macros_tex


def test_floquet_lindblad_1d_ness_recipe_styles_and_macros(tmp_path: Path) -> None:
    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec = REPO_ROOT / "reproductions" / "quantum_floquet_lindblad_1d" / "experiment.yaml"
    run = runner.run_single(spec, profile="web_preview")
    assert run.audit.passed

    recipe = get_recipe("floquet_lindblad_1d_ness")
    for style_name in ("nature_double", "aps_prl_single", "ieee_double"):
        fig_art = recipe.render(
            [run],
            style=resolve_style(style_name),
            out_dir=tmp_path / "figs" / style_name,
        )
        assert fig_art.pdf_path.exists()
        assert fig_art.svg_path.exists()
        assert fig_art.preview_png.exists()
        assert fig_art.tex_macros_path is not None and fig_art.tex_macros_path.exists()
        tex_content = fig_art.tex_macros_path.read_text(encoding="utf-8")
        assert r"\FloquetNESSCurrent" in tex_content
        assert r"\FloquetLiouvillianGap" in tex_content
        assert r"\FloquetNESSPurity" in tex_content
        assert fig_art.qc_passed, f"floquet_lindblad_1d_ness ({style_name}) QC issues: {fig_art.qc_issues}"
