"""Unit tests for PhaseBench zero-backend interactive browser probes."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from phasebench.core.runner import DefaultExperimentRunner
from phasebench.viz import get_recipe


REPO_ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = REPO_ROOT / "web"


def _extract_js_yaml_template(
    html: str, func_name: str, replacements: dict[str, str]
) -> str:
    match = re.search(
        rf"function {func_name}\(\)\s*\{{.*?return\s*\[(.*?)\]\.join\('\\n'\)\s*\+\s*'\\n';",
        html,
        re.S,
    )
    assert match is not None, f"Could not locate {func_name}() in HTML probe"
    lines: list[str] = []
    for raw_line in match.group(1).splitlines():
        item = raw_line.strip().rstrip(",")
        if not item:
            continue
        if (item.startswith("'") and item.endswith("'")) or (
            item.startswith("`") and item.endswith("`")
        ):
            inner = item[1:-1]
            for key, val in replacements.items():
                inner = inner.replace(f"${{{key}}}", val)
            lines.append(inner)
    return "\n".join(lines) + "\n"


def test_all_browser_probes_present_and_cross_linked() -> None:
    expected = [
        "index.html",
        "gpe_vortex.html",
        "non_hermitian_skin.html",
        "chern_insulator.html",
        "floquet_lindblad.html",
        "anderson_mbl.html",
        "kitaev_chain.html",
        "ising.html",
        "swendsen_wang.html",
        "wang_landau.html",
        "spin_glass_pt.html",
        "tasep.html",
        "kpz_growth.html",
        "directed_percolation.html",
        "tur_ring.html",
        "stochastic_resetting.html",
        "abp_mips.html",
        "maxwell_demon.html",
        "brownian_heat_engine.html",
        "kuramoto_sync.html",
        "landauer_erasure.html",
    ]
    for name in expected:
        path = WEB_DIR / name
        assert path.exists(), f"Missing browser probe: {path}"
        text = path.read_text(encoding="utf-8")
        assert "<!DOCTYPE html>" in text
        assert "</html>" in text
        assert 'schema_version: "1.0"' in text

    gpe_html = (WEB_DIR / "gpe_vortex.html").read_text(encoding="utf-8")
    skin_html = (WEB_DIR / "non_hermitian_skin.html").read_text(encoding="utf-8")
    chern_html = (WEB_DIR / "chern_insulator.html").read_text(encoding="utf-8")
    ising_html = (WEB_DIR / "ising.html").read_text(encoding="utf-8")
    sw_html = (WEB_DIR / "swendsen_wang.html").read_text(encoding="utf-8")
    wl_html = (WEB_DIR / "wang_landau.html").read_text(encoding="utf-8")
    sg_html = (WEB_DIR / "spin_glass_pt.html").read_text(encoding="utf-8")
    tur_html = (WEB_DIR / "tur_ring.html").read_text(encoding="utf-8")
    reset_html = (WEB_DIR / "stochastic_resetting.html").read_text(encoding="utf-8")
    abp_html = (WEB_DIR / "abp_mips.html").read_text(encoding="utf-8")
    demon_html = (WEB_DIR / "maxwell_demon.html").read_text(encoding="utf-8")
    floquet_html = (WEB_DIR / "floquet_lindblad.html").read_text(encoding="utf-8")
    tasep_html = (WEB_DIR / "tasep.html").read_text(encoding="utf-8")
    engine_html = (WEB_DIR / "brownian_heat_engine.html").read_text(encoding="utf-8")
    mbl_html = (WEB_DIR / "anderson_mbl.html").read_text(encoding="utf-8")
    kpz_html = (WEB_DIR / "kpz_growth.html").read_text(encoding="utf-8")
    kuramoto_html = (WEB_DIR / "kuramoto_sync.html").read_text(encoding="utf-8")
    kitaev_html = (WEB_DIR / "kitaev_chain.html").read_text(encoding="utf-8")
    dp_html = (WEB_DIR / "directed_percolation.html").read_text(encoding="utf-8")
    landauer_html = (WEB_DIR / "landauer_erasure.html").read_text(encoding="utf-8")

    for html in (
        gpe_html,
        skin_html,
        chern_html,
        ising_html,
        sw_html,
        wl_html,
        sg_html,
        tur_html,
        reset_html,
        abp_html,
        demon_html,
        floquet_html,
        tasep_html,
        engine_html,
        mbl_html,
        kpz_html,
        kuramoto_html,
        kitaev_html,
        dp_html,
        landauer_html,
    ):
        assert 'href="index.html"' in html
        assert 'href="gpe_vortex.html"' in html
        assert 'href="non_hermitian_skin.html"' in html
        assert 'href="chern_insulator.html"' in html
        assert 'href="ising.html"' in html
        assert 'href="swendsen_wang.html"' in html
        assert 'href="wang_landau.html"' in html
        assert 'href="spin_glass_pt.html"' in html
        assert 'href="tur_ring.html"' in html
        assert 'href="stochastic_resetting.html"' in html
        assert 'href="abp_mips.html"' in html
    assert 'href="hub.html"' in demon_html
    assert 'href="maxwell_demon.html"' in demon_html
    assert 'href="hub.html"' in floquet_html
    assert 'href="floquet_lindblad.html"' in floquet_html
    assert 'href="hub.html"' in tasep_html
    assert 'href="tasep.html"' in tasep_html
    assert not re.search(r'<script[^>]+src="https?://', tasep_html)
    assert not re.search(r'<link[^>]+href="https?://', tasep_html)
    assert 'href="hub.html"' in engine_html
    assert 'href="brownian_heat_engine.html"' in engine_html
    assert not re.search(r'<script[^>]+src="https?://', engine_html)
    assert not re.search(r'<link[^>]+href="https?://', engine_html)
    assert not re.search(r'<script[^>]+src="https?://', floquet_html)
    assert not re.search(r'<link[^>]+href="https?://', floquet_html)

    assert "quantum.gpe_2d_vortex" in gpe_html
    assert "gpe_2d_vortex_dynamics" in gpe_html
    assert "quantum.non_hermitian_skin_1d" in skin_html
    assert "non_hermitian_skin_1d_spectrum" in skin_html
    assert "quantum.chern_insulator_2d" in chern_html
    assert "chern_insulator_2d_topology" in chern_html
    assert "statphys.swendsen_wang_2d" in sw_html
    assert "swendsen_wang_2d_cluster_dynamics" in sw_html
    assert "statphys.wang_landau_ising_2d" in wl_html
    assert "wang_landau_2d_dos" in wl_html
    assert "statphys.spin_glass_2d_pt" in sg_html
    assert "spin_glass_2d_pt_overlap" in sg_html
    assert "thermo.tur_ring_1d" in tur_html
    assert "tur_ring_1d_precision_bound" in tur_html
    assert "thermo.stochastic_resetting_1d" in reset_html
    assert "stochastic_resetting_1d_mfpt" in reset_html
    assert "thermo.abp_mips_2d" in abp_html
    assert "abp_mips_2d_phase" in abp_html
    assert "thermo.maxwell_demon_1d" in demon_html
    assert "maxwell_demon_1d_info_engine" in demon_html
    assert "quantum.floquet_lindblad_1d" in floquet_html
    assert "floquet_lindblad_1d_ness" in floquet_html
    assert "statphys.tasep_1d" in tasep_html
    assert "tasep_1d_phase_diagram" in tasep_html
    assert "thermo.brownian_heat_engine_1d" in engine_html
    assert "brownian_heat_engine_tradeoff" in engine_html


def test_swendsen_wang_probe_exported_yaml_is_schema_valid_and_runnable(
    tmp_path: Path,
) -> None:
    sw_html = (WEB_DIR / "swendsen_wang.html").read_text(encoding="utf-8")
    yaml_text = _extract_js_yaml_template(
        sw_html,
        "buildSWExperimentYAML",
        {"tStr": "2.269185", "previewL": "24", "paperL": "48"},
    )
    spec_path = tmp_path / "swendsen_wang_2d_experiment.yaml"
    spec_path.write_text(yaml_text, encoding="utf-8")

    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec = runner._load_and_validate(spec_path)
    assert spec["solver"] == "statphys.swendsen_wang_2d"
    assert spec["domain"] == "statphys"
    assert spec["figures"][0]["recipe"] == "swendsen_wang_2d_cluster_dynamics"
    recipe = get_recipe(spec["figures"][0]["recipe"])
    assert recipe.name == "swendsen_wang_2d_cluster_dynamics"

    fast_spec = dict(spec)
    fast_spec["compute_profiles"] = {
        "web_preview": {"L": 12, "n_therm": 20, "n_sweeps": 60, "init_mode": "random"},
        "paper_grade": spec["compute_profiles"]["paper_grade"],
    }
    fast_path = tmp_path / "fast_sw.yaml"
    fast_path.write_text(yaml.safe_dump(fast_spec, sort_keys=False), encoding="utf-8")
    artifact = runner.run_single(fast_path, profile="web_preview")
    assert artifact.audit.passed
    assert "statphys.sw_largest_cluster_frac" in artifact.observables
    assert "statphys.sw_fk_susceptibility" in artifact.observables
    assert "statphys.sw_autocorr_time" in artifact.observables


def test_tur_ring_probe_exported_yaml_is_schema_valid_and_runnable(
    tmp_path: Path,
) -> None:
    tur_html = (WEB_DIR / "tur_ring.html").read_text(encoding="utf-8")
    yaml_text = _extract_js_yaml_template(
        tur_html,
        "buildTURExperimentYAML",
        {
            "uStr": "4.00",
            "fStr": "12.56637",
            "tStr": "1.00",
            "previewN": "400",
            "paperN": "2000",
        },
    )
    spec_path = tmp_path / "tur_ring_1d_experiment.yaml"
    spec_path.write_text(yaml_text, encoding="utf-8")

    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec = runner._load_and_validate(spec_path)
    assert spec["solver"] == "thermo.tur_ring_1d"
    assert spec["domain"] == "thermo"
    assert spec["figures"][0]["recipe"] == "tur_ring_1d_precision_bound"
    recipe = get_recipe(spec["figures"][0]["recipe"])
    assert recipe.name == "tur_ring_1d_precision_bound"

    fast_spec = dict(spec)
    fast_spec["compute_profiles"] = {
        "web_preview": {
            "dt": 0.002,
            "warmup_steps": 100,
            "measure_steps": 400,
            "n_trajectories": 300,
        },
        "paper_grade": spec["compute_profiles"]["paper_grade"],
    }
    fast_path = tmp_path / "fast_tur.yaml"
    fast_path.write_text(yaml.safe_dump(fast_spec, sort_keys=False), encoding="utf-8")
    artifact = runner.run_single(fast_path, profile="web_preview")
    assert artifact.audit.passed
    assert "thermo.tur_product" in artifact.observables
    assert "thermo.tur_effective_diffusivity" in artifact.observables
    assert "thermo.tur_entropy_production" in artifact.observables


def test_gpe_vortex_probe_exported_yaml_is_schema_valid_and_runnable(
    tmp_path: Path,
) -> None:
    gpe_html = (WEB_DIR / "gpe_vortex.html").read_text(encoding="utf-8")
    yaml_text = _extract_js_yaml_template(
        gpe_html,
        "buildGPEVortexExperimentYAML",
        {
            "gStr": "120.0",
            "omegaStr": "1.00",
            "vortexConfig": "vortex_pair",
            "sepStr": "2.20",
            "previewN": "64",
            "paperN": "128",
        },
    )
    spec_path = tmp_path / "gpe_2d_vortex_experiment.yaml"
    spec_path.write_text(yaml_text, encoding="utf-8")

    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec = runner._load_and_validate(spec_path)
    assert spec["solver"] == "quantum.gpe_2d_vortex"
    assert spec["domain"] == "quantum"
    assert spec["figures"][0]["recipe"] == "gpe_2d_vortex_dynamics"
    recipe = get_recipe(spec["figures"][0]["recipe"])
    assert recipe.name == "gpe_2d_vortex_dynamics"

    fast_spec = dict(spec)
    fast_spec["compute_profiles"] = {
        "web_preview": {
            "n_grid": 48,
            "box_half": 7.0,
            "dt": 0.008,
            "n_steps": 40,
            "n_imag_steps": 25,
            "record_every": 10,
        },
        "paper_grade": spec["compute_profiles"]["paper_grade"],
    }
    fast_path = tmp_path / "fast_gpe.yaml"
    fast_path.write_text(yaml.safe_dump(fast_spec, sort_keys=False), encoding="utf-8")
    artifact = runner.run_single(fast_path, profile="web_preview")
    assert artifact.audit.passed
    assert "quantum.gpe_2d_angular_momentum" in artifact.observables
    assert "quantum.gpe_2d_vortex_charge" in artifact.observables
    assert "quantum.gpe_2d_vortex_precession" in artifact.observables


def test_stochastic_resetting_probe_exported_yaml_is_schema_valid_and_runnable(
    tmp_path: Path,
) -> None:
    reset_html = (WEB_DIR / "stochastic_resetting.html").read_text(encoding="utf-8")
    yaml_text = _extract_js_yaml_template(
        reset_html,
        "buildResettingExperimentYAML",
        {
            "dStr": "1.00",
            "x0Str": "1.00",
            "rStr": "2.5396",
            "previewN": "800",
            "paperN": "4000",
        },
    )
    spec_path = tmp_path / "stochastic_resetting_1d_experiment.yaml"
    spec_path.write_text(yaml_text, encoding="utf-8")

    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec = runner._load_and_validate(spec_path)
    assert spec["solver"] == "thermo.stochastic_resetting_1d"
    assert spec["domain"] == "thermo"
    assert spec["figures"][0]["recipe"] == "stochastic_resetting_1d_mfpt"
    recipe = get_recipe(spec["figures"][0]["recipe"])
    assert recipe.name == "stochastic_resetting_1d_mfpt"

    fast_spec = dict(spec)
    fast_spec["compute_profiles"] = {
        "web_preview": {
            "dt": 0.005,
            "n_fpt_trajectories": 1200,
            "n_ness_trajectories": 1200,
            "ness_steps": 800,
            "max_fpt_time": 40.0,
        },
        "paper_grade": spec["compute_profiles"]["paper_grade"],
    }
    fast_path = tmp_path / "fast_resetting.yaml"
    fast_path.write_text(yaml.safe_dump(fast_spec, sort_keys=False), encoding="utf-8")
    artifact = runner.run_single(fast_path, profile="web_preview")
    assert artifact.audit.passed
    assert "thermo.resetting_mfpt" in artifact.observables
    assert "thermo.resetting_cv" in artifact.observables
    assert "thermo.resetting_ness_variance" in artifact.observables


def test_non_hermitian_skin_probe_exported_yaml_is_schema_valid_and_runnable(
    tmp_path: Path,
) -> None:
    skin_html = (WEB_DIR / "non_hermitian_skin.html").read_text(encoding="utf-8")
    yaml_text = _extract_js_yaml_template(
        skin_html,
        "buildNonHermitianSkinExperimentYAML",
        {
            "model": "hatano_nelson",
            "tStr": "1.00",
            "gStr": "0.400",
            "dStr": "0.00",
            "ebStr": "0.000",
            "previewN": "24",
            "paperN": "40",
        },
    )
    spec_path = tmp_path / "non_hermitian_skin_1d_experiment.yaml"
    spec_path.write_text(yaml_text, encoding="utf-8")

    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec = runner._load_and_validate(spec_path)
    assert spec["solver"] == "quantum.non_hermitian_skin_1d"
    assert spec["domain"] == "quantum"
    assert spec["figures"][0]["recipe"] == "non_hermitian_skin_1d_spectrum"
    recipe = get_recipe(spec["figures"][0]["recipe"])
    assert recipe.name == "non_hermitian_skin_1d_spectrum"

    artifact = runner.run_single(spec_path, profile="web_preview")
    assert artifact.audit.passed
    assert "quantum.skin_mean_ipr" in artifact.observables
    assert "quantum.skin_gbz_beta" in artifact.observables
    assert "quantum.skin_spectral_winding" in artifact.observables


def test_wang_landau_probe_exported_yaml_is_schema_valid_and_runnable(
    tmp_path: Path,
) -> None:
    wl_html = (WEB_DIR / "wang_landau.html").read_text(encoding="utf-8")
    yaml_text = _extract_js_yaml_template(
        wl_html,
        "buildWangLandauExperimentYAML",
        {
            "previewL": "6",
            "paperL": "8",
            "flatStr": "0.80",
        },
    )
    spec_path = tmp_path / "wang_landau_ising_2d_experiment.yaml"
    spec_path.write_text(yaml_text, encoding="utf-8")

    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec = runner._load_and_validate(spec_path)
    assert spec["solver"] == "statphys.wang_landau_ising_2d"
    assert spec["domain"] == "statphys"
    assert spec["figures"][0]["recipe"] == "wang_landau_2d_dos"
    recipe = get_recipe(spec["figures"][0]["recipe"])
    assert recipe.name == "wang_landau_2d_dos"

    fast_spec = dict(spec)
    fast_spec["compute_profiles"] = {
        "web_preview": {
            "L": 4,
            "ln_f_min": 1.0e-4,
            "flatness_target": 0.75,
            "check_interval_sweeps": 40,
            "max_sweeps_per_stage": 20000,
            "n_temps": 80,
        },
        "paper_grade": spec["compute_profiles"]["paper_grade"],
    }
    fast_path = tmp_path / "fast_wl.yaml"
    fast_path.write_text(yaml.safe_dump(fast_spec, sort_keys=False), encoding="utf-8")
    artifact = runner.run_single(fast_path, profile="web_preview")
    assert artifact.audit.passed
    assert "statphys.wl_cv_peak" in artifact.observables
    assert "statphys.wl_t_peak" in artifact.observables
    assert "statphys.wl_dos_entropy_span" in artifact.observables


def test_chern_insulator_probe_exported_yaml_is_schema_valid_and_runnable(
    tmp_path: Path,
) -> None:
    chern_html = (WEB_DIR / "chern_insulator.html").read_text(encoding="utf-8")
    yaml_text = _extract_js_yaml_template(
        chern_html,
        "buildChernInsulatorExperimentYAML",
        {
            "tStr": "1.00",
            "mStr": "-1.00",
            "previewNk": "24",
            "paperNk": "48",
            "previewLy": "16",
            "paperLy": "28",
        },
    )
    spec_path = tmp_path / "chern_insulator_2d_experiment.yaml"
    spec_path.write_text(yaml_text, encoding="utf-8")

    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec = runner._load_and_validate(spec_path)
    assert spec["solver"] == "quantum.chern_insulator_2d"
    assert spec["domain"] == "quantum"
    assert spec["figures"][0]["recipe"] == "chern_insulator_2d_topology"
    recipe = get_recipe(spec["figures"][0]["recipe"])
    assert recipe.name == "chern_insulator_2d_topology"

    artifact = runner.run_single(spec_path, profile="web_preview")
    assert artifact.audit.passed
    assert "quantum.chern_number" in artifact.observables
    assert "quantum.bulk_gap" in artifact.observables
    assert "quantum.edge_localization_weight" in artifact.observables
    assert artifact.observables["quantum.chern_number"].value == 1.0


def test_abp_mips_probe_exported_yaml_is_schema_valid_and_runnable(
    tmp_path: Path,
) -> None:
    abp_html = (WEB_DIR / "abp_mips.html").read_text(encoding="utf-8")
    yaml_text = _extract_js_yaml_template(
        abp_html,
        "buildABPMIPSExperimentYAML",
        {
            "phiStr": "0.45",
            "v0Str": "20.0",
            "drStr": "0.20",
            "previewN": "120",
            "paperN": "225",
        },
    )
    spec_path = tmp_path / "abp_mips_2d_experiment.yaml"
    spec_path.write_text(yaml_text, encoding="utf-8")

    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec = runner._load_and_validate(spec_path)
    assert spec["solver"] == "thermo.abp_mips_2d"
    assert spec["domain"] == "thermo"
    assert spec["figures"][0]["recipe"] == "abp_mips_2d_phase"
    recipe = get_recipe(spec["figures"][0]["recipe"])
    assert recipe.name == "abp_mips_2d_phase"

    fast_spec = dict(spec)
    fast_spec["compute_profiles"] = {
        "web_preview": {
            "N": 64,
            "dt": 5.0e-4,
            "n_steps": 1000,
            "warmup_frac": 0.55,
            "sample_every": 25,
            "field_grid": 16,
        },
        "paper_grade": spec["compute_profiles"]["paper_grade"],
    }
    fast_path = tmp_path / "fast_abp_mips.yaml"
    fast_path.write_text(yaml.safe_dump(fast_spec, sort_keys=False), encoding="utf-8")
    artifact = runner.run_single(fast_path, profile="web_preview")
    assert artifact.audit.passed
    assert "thermo.mips_density_bimodality" in artifact.observables
    assert "thermo.swim_pressure" in artifact.observables
    assert "thermo.giant_number_fluct_exp" in artifact.observables


def test_spin_glass_pt_probe_exported_yaml_is_schema_valid_and_runnable(
    tmp_path: Path,
) -> None:
    sg_html = (WEB_DIR / "spin_glass_pt.html").read_text(encoding="utf-8")
    yaml_text = _extract_js_yaml_template(
        sg_html,
        "buildSpinGlassExperimentYAML",
        {
            "bondMode": "bimodal",
            "pAfmStr": "0.50",
            "tMinStr": "0.50",
            "tMaxStr": "3.20",
            "previewL": "6",
            "paperL": "8",
            "previewM": "12",
            "paperM": "16",
        },
    )
    spec_path = tmp_path / "statphys_spin_glass_2d_pt_experiment.yaml"
    spec_path.write_text(yaml_text, encoding="utf-8")

    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec = runner._load_and_validate(spec_path)
    assert spec["solver"] == "statphys.spin_glass_2d_pt"
    assert spec["domain"] == "statphys"
    assert spec["figures"][0]["recipe"] == "spin_glass_2d_pt_overlap"
    recipe = get_recipe(spec["figures"][0]["recipe"])
    assert recipe.name == "spin_glass_2d_pt_overlap"

    fast_spec = dict(spec)
    fast_spec["compute_profiles"] = {
        "web_preview": {
            "L": 6,
            "n_temps": 10,
            "n_disorder": 4,
            "n_therm": 120,
            "n_measure": 240,
            "swap_interval": 2,
            "measure_interval": 2,
        },
        "paper_grade": spec["compute_profiles"]["paper_grade"],
    }
    fast_path = tmp_path / "fast_spin_glass.yaml"
    fast_path.write_text(yaml.safe_dump(fast_spec, sort_keys=False), encoding="utf-8")
    artifact = runner.run_single(fast_path, profile="web_preview")
    assert artifact.audit.passed
    assert "statphys.ea_order_parameter" in artifact.observables
    assert "statphys.sg_susceptibility" in artifact.observables
    assert "statphys.pt_swap_acceptance" in artifact.observables


def test_maxwell_demon_probe_exported_yaml_is_schema_valid_and_runnable(
    tmp_path: Path,
) -> None:
    demon_html = (WEB_DIR / "maxwell_demon.html").read_text(encoding="utf-8")
    yaml_text = _extract_js_yaml_template(
        demon_html,
        "buildMaxwellDemonExperimentYAML",
        {
            "kStr": "1.00",
            "tStr": "1.00",
            "dlStr": "0.72",
            "epsStr": "0.08",
            "previewN": "12000",
            "paperN": "60000",
        },
    )
    spec_path = tmp_path / "thermo_maxwell_demon_1d_experiment.yaml"
    spec_path.write_text(yaml_text, encoding="utf-8")

    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec = runner._load_and_validate(spec_path)
    assert spec["solver"] == "thermo.maxwell_demon_1d"
    assert spec["domain"] == "thermo"
    assert spec["arxiv_doi"] == "10.1103/PhysRevLett.104.090602"
    assert spec["figures"][0]["recipe"] == "maxwell_demon_1d_info_engine"
    recipe = get_recipe(spec["figures"][0]["recipe"])
    assert recipe.name == "maxwell_demon_1d_info_engine"

    artifact = runner.run_single(spec_path, profile="web_preview")
    assert artifact.audit.passed
    assert "thermo.demon_extracted_work" in artifact.observables
    assert "thermo.demon_mutual_info" in artifact.observables
    assert "thermo.demon_info_efficiency" in artifact.observables


def test_floquet_lindblad_probe_exported_yaml_is_schema_valid_and_runnable(
    tmp_path: Path,
) -> None:
    floquet_html = (WEB_DIR / "floquet_lindblad.html").read_text(encoding="utf-8")
    yaml_text = _extract_js_yaml_template(
        floquet_html,
        "buildFloquetLindbladExperimentYAML",
        {
            "f0Str": "19.2386",
            "omegaStr": "8.00",
            "gPhiStr": "0.20",
            "gLStr": "0.40",
            "previewN": "4",
            "paperN": "6",
        },
    )
    spec_path = tmp_path / "quantum_floquet_lindblad_1d_experiment.yaml"
    spec_path.write_text(yaml_text, encoding="utf-8")

    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec = runner._load_and_validate(spec_path)
    assert spec["solver"] == "quantum.floquet_lindblad_1d"
    assert spec["domain"] == "quantum"
    assert spec["figures"][0]["recipe"] == "floquet_lindblad_1d_ness"
    recipe = get_recipe(spec["figures"][0]["recipe"])
    assert recipe.name == "floquet_lindblad_1d_ness"

    artifact = runner.run_single(spec_path, profile="web_preview")
    assert artifact.audit.passed
    assert "quantum.floquet_ness_current" in artifact.observables
    assert "quantum.floquet_liouvillian_gap" in artifact.observables
    assert "quantum.floquet_ness_purity" in artifact.observables


def test_tasep_probe_exported_yaml_is_schema_valid_and_runnable(
    tmp_path: Path,
) -> None:
    tasep_html = (WEB_DIR / "tasep.html").read_text(encoding="utf-8")
    yaml_text = _extract_js_yaml_template(
        tasep_html,
        "buildTASEPExperimentYAML",
        {
            "aStr": "0.25",
            "bStr": "0.25",
            "previewL": "28",
            "paperL": "48",
        },
    )
    spec_path = tmp_path / "statphys_tasep_1d_experiment.yaml"
    spec_path.write_text(yaml_text, encoding="utf-8")

    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec = runner._load_and_validate(spec_path)
    assert spec["solver"] == "statphys.tasep_1d"
    assert spec["domain"] == "statphys"
    assert spec["arxiv_doi"] == "10.1088/0305-4470/26/7/011"
    assert spec["figures"][0]["recipe"] == "tasep_1d_phase_diagram"
    recipe = get_recipe(spec["figures"][0]["recipe"])
    assert recipe.name == "tasep_1d_phase_diagram"

    fast_spec = dict(spec)
    fast_spec["compute_profiles"] = {
        "web_preview": {
            "L": 20,
            "n_replicas": 24,
            "n_burn": 250,
            "n_measure": 400,
            "kymograph_steps": 60,
        },
        "paper_grade": spec["compute_profiles"]["paper_grade"],
    }
    fast_path = tmp_path / "fast_tasep.yaml"
    fast_path.write_text(yaml.safe_dump(fast_spec, sort_keys=False), encoding="utf-8")
    artifact = runner.run_single(fast_path, profile="web_preview")
    assert artifact.audit.passed
    assert "statphys.tasep_current" in artifact.observables
    assert "statphys.tasep_bulk_density" in artifact.observables
    assert "statphys.tasep_density_gradient" in artifact.observables


def test_brownian_heat_engine_probe_exported_yaml_is_schema_valid_and_runnable(
    tmp_path: Path,
) -> None:
    engine_html = (WEB_DIR / "brownian_heat_engine.html").read_text(encoding="utf-8")
    yaml_text = _extract_js_yaml_template(
        engine_html,
        "buildBrownianHeatEngineExperimentYAML",
        {
            "thStr": "3.00",
            "tcStr": "1.00",
            "kmaxStr": "6.00",
            "kminStr": "2.00",
            "tauStr": "2.00",
            "protoStr": "carnot",
            "previewSteps": "80",
            "paperSteps": "200",
        },
    )
    spec_path = tmp_path / "thermo_brownian_heat_engine_experiment.yaml"
    spec_path.write_text(yaml_text, encoding="utf-8")

    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec = runner._load_and_validate(spec_path)
    assert spec["solver"] == "thermo.brownian_heat_engine_1d"
    assert spec["domain"] == "thermo"
    assert spec["arxiv_doi"] == "10.1209/0295-5075/81/20003"
    assert spec["figures"][0]["recipe"] == "brownian_heat_engine_tradeoff"
    recipe = get_recipe(spec["figures"][0]["recipe"])
    assert recipe.name == "brownian_heat_engine_tradeoff"

    fast_spec = dict(spec)
    fast_spec["compute_profiles"] = {
        "web_preview": {
            "steps_per_stroke": 60,
            "warmup_cycles": 3,
            "measure_cycles": 14,
            "n_trajectories": 300,
        },
        "paper_grade": spec["compute_profiles"]["paper_grade"],
    }
    fast_path = tmp_path / "fast_brownian_engine.yaml"
    fast_path.write_text(yaml.safe_dump(fast_spec, sort_keys=False), encoding="utf-8")
    artifact = runner.run_single(fast_path, profile="web_preview")
    assert artifact.audit.passed
    assert "thermo.heat_engine_power" in artifact.observables
    assert "thermo.heat_engine_efficiency" in artifact.observables
    assert "thermo.heat_engine_entropy_production" in artifact.observables



def test_anderson_mbl_probe_exported_yaml_is_schema_valid_and_runnable(
    tmp_path: Path,
) -> None:
    mbl_html = (WEB_DIR / "anderson_mbl.html").read_text(encoding="utf-8")
    assert not re.search(r'<script[^>]+src="https?://', mbl_html)
    assert not re.search(r'<link[^>]+href="https?://', mbl_html)
    assert 'href="hub.html"' in mbl_html
    assert 'href="anderson_mbl.html"' in mbl_html

    yaml_text = _extract_js_yaml_template(
        mbl_html,
        "buildAndersonMBLExperimentYAML",
        {
            "jStr": "1.00",
            "deltaStr": "1.00",
            "wStr": "6.00",
            "previewL": "6",
            "paperL": "8",
        },
    )
    spec_path = tmp_path / "quantum_anderson_mbl_1d_experiment.yaml"
    spec_path.write_text(yaml_text, encoding="utf-8")

    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec = runner._load_and_validate(spec_path)
    assert spec["solver"] == "quantum.anderson_mbl_1d"
    assert spec["domain"] == "quantum"
    assert spec["arxiv_doi"] == "10.1103/PhysRevB.82.174411"
    assert spec["figures"][0]["recipe"] == "anderson_mbl_1d_statistics"
    assert get_recipe(spec["figures"][0]["recipe"]).name == "anderson_mbl_1d_statistics"

    fast_spec = dict(spec)
    fast_spec["compute_profiles"] = {
        "web_preview": {
            "L": 6,
            "n_realizations": 6,
            "n_times": 14,
            "t_min": 0.1,
            "t_max": 30.0,
            "mid_fraction": 0.5,
        },
        "paper_grade": spec["compute_profiles"]["paper_grade"],
    }
    fast_path = tmp_path / "fast_mbl.yaml"
    fast_path.write_text(yaml.safe_dump(fast_spec, sort_keys=False), encoding="utf-8")
    artifact = runner.run_single(fast_path, profile="web_preview")
    assert artifact.audit.passed
    assert "quantum.mbl_level_spacing_ratio" in artifact.observables
    assert "quantum.mbl_neel_imbalance" in artifact.observables
    assert "quantum.mbl_entanglement_entropy" in artifact.observables


def test_kpz_growth_probe_exported_yaml_is_schema_valid_and_runnable(
    tmp_path: Path,
) -> None:
    kpz_html = (WEB_DIR / "kpz_growth.html").read_text(encoding="utf-8")
    assert not re.search(r'<script[^>]+src="https?://', kpz_html)
    assert not re.search(r'<link[^>]+href="https?://', kpz_html)
    assert 'href="hub.html"' in kpz_html
    assert 'href="kpz_growth.html"' in kpz_html

    yaml_text = _extract_js_yaml_template(
        kpz_html,
        "buildKPZExperimentYAML",
        {
            "modelStr": "rsos",
            "maxSlopeStr": "1",
            "pDepStr": "0.50",
            "previewL": "64",
            "paperL": "128",
        },
    )
    spec_path = tmp_path / "statphys_kpz_1d_growth_experiment.yaml"
    spec_path.write_text(yaml_text, encoding="utf-8")

    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec = runner._load_and_validate(spec_path)
    assert spec["solver"] == "statphys.kpz_1d_growth"
    assert spec["domain"] == "statphys"
    assert spec["arxiv_doi"] == "10.1103/PhysRevLett.56.889"
    assert spec["figures"][0]["recipe"] == "kpz_1d_family_vicsek"
    assert get_recipe(spec["figures"][0]["recipe"]).name == "kpz_1d_family_vicsek"

    fast_spec = dict(spec)
    fast_spec["compute_profiles"] = {
        "web_preview": {
            "L": 48,
            "n_realizations": 16,
            "n_sweeps": 120,
        },
        "paper_grade": spec["compute_profiles"]["paper_grade"],
    }
    fast_path = tmp_path / "fast_kpz.yaml"
    fast_path.write_text(yaml.safe_dump(fast_spec, sort_keys=False), encoding="utf-8")
    artifact = runner.run_single(fast_path, profile="web_preview")
    assert artifact.audit.passed
    assert "statphys.kpz_growth_exponent" in artifact.observables
    assert "statphys.kpz_saturation_width" in artifact.observables
    assert "statphys.kpz_height_skewness" in artifact.observables


def test_kuramoto_sync_probe_exported_yaml_is_schema_valid_and_runnable(
    tmp_path: Path,
) -> None:
    kuramoto_html = (WEB_DIR / "kuramoto_sync.html").read_text(encoding="utf-8")
    assert not re.search(r'<script[^>]+src="https?://', kuramoto_html)
    assert not re.search(r'<link[^>]+href="https?://', kuramoto_html)
    assert 'href="hub.html"' in kuramoto_html
    assert 'href="kuramoto_sync.html"' in kuramoto_html

    yaml_text = _extract_js_yaml_template(
        kuramoto_html,
        "buildKuramotoExperimentYAML",
        {
            "kStr": "3.00",
            "dStr": "0.30",
            "wStr": "0.50",
            "distStr": "lorentzian",
            "previewN": "400",
            "paperN": "1600",
        },
    )
    spec_path = tmp_path / "thermo_kuramoto_noise_1d_experiment.yaml"
    spec_path.write_text(yaml_text, encoding="utf-8")

    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec = runner._load_and_validate(spec_path)
    assert spec["solver"] == "thermo.kuramoto_noise_1d"
    assert spec["domain"] == "thermo"
    assert spec["arxiv_doi"] == "10.1103/RevModPhys.77.137"
    assert spec["figures"][0]["recipe"] == "kuramoto_noise_synchronization"
    assert get_recipe(spec["figures"][0]["recipe"]).name == "kuramoto_noise_synchronization"

    fast_spec = dict(spec)
    fast_spec["compute_profiles"] = {
        "web_preview": {
            "n_oscillators": 160,
            "dt": 0.025,
            "n_steps": 450,
            "burn_in_frac": 0.4,
        },
        "paper_grade": spec["compute_profiles"]["paper_grade"],
    }
    fast_path = tmp_path / "fast_kuramoto.yaml"
    fast_path.write_text(yaml.safe_dump(fast_spec, sort_keys=False), encoding="utf-8")
    artifact = runner.run_single(fast_path, profile="web_preview")
    assert artifact.audit.passed
    assert "thermo.kuramoto_order_parameter" in artifact.observables
    assert "thermo.kuramoto_critical_coupling" in artifact.observables
    assert "thermo.kuramoto_entropy_production" in artifact.observables




def test_kitaev_chain_probe_exported_yaml_is_schema_valid_and_runnable(
    tmp_path: Path,
) -> None:
    kitaev_html = (WEB_DIR / "kitaev_chain.html").read_text(encoding="utf-8")
    assert not re.search(r'<script[^>]+src="https?://', kitaev_html)
    assert not re.search(r'<link[^>]+href="https?://', kitaev_html)
    assert 'href="hub.html"' in kitaev_html
    assert 'href="kitaev_chain.html"' in kitaev_html

    yaml_text = _extract_js_yaml_template(
        kitaev_html,
        "buildKitaevChainExperimentYAML",
        {
            "tStr": "1.00",
            "deltaStr": "1.00",
            "muStr": "0.50",
            "previewL": "24",
            "paperL": "64",
        },
    )
    spec_path = tmp_path / "quantum_kitaev_chain_1d_experiment.yaml"
    spec_path.write_text(yaml_text, encoding="utf-8")

    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec = runner._load_and_validate(spec_path)
    assert spec["solver"] == "quantum.kitaev_chain_1d"
    assert spec["domain"] == "quantum"
    assert spec["arxiv_doi"] == "10.1070/1063-7869/44/10S/S29"
    assert spec["figures"][0]["recipe"] == "kitaev_chain_1d_majorana"
    assert get_recipe(spec["figures"][0]["recipe"]).name == "kitaev_chain_1d_majorana"

    artifact = runner.run_single(spec_path, profile="web_preview")
    assert artifact.audit.passed
    assert "quantum.kitaev_z2_invariant" in artifact.observables
    assert "quantum.kitaev_majorana_splitting" in artifact.observables
    assert "quantum.kitaev_edge_weight" in artifact.observables


def test_directed_percolation_probe_exported_yaml_is_schema_valid_and_runnable(
    tmp_path: Path,
) -> None:
    dp_html = (WEB_DIR / "directed_percolation.html").read_text(encoding="utf-8")
    assert not re.search(r'<script[^>]+src="https?://', dp_html)
    assert not re.search(r'<link[^>]+href="https?://', dp_html)
    assert 'href="hub.html"' in dp_html
    assert 'href="directed_percolation.html"' in dp_html

    yaml_text = _extract_js_yaml_template(
        dp_html,
        "buildDirectedPercolationExperimentYAML",
        {
            "modeStr": "bond",
            "pStr": "0.6447",
            "previewL": "128",
            "paperL": "512",
        },
    )
    spec_path = tmp_path / "statphys_directed_percolation_1d_experiment.yaml"
    spec_path.write_text(yaml_text, encoding="utf-8")

    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec = runner._load_and_validate(spec_path)
    assert spec["solver"] == "statphys.directed_percolation_1d"
    assert spec["domain"] == "statphys"
    assert spec["arxiv_doi"] == "10.1080/00018730050198152"
    assert spec["figures"][0]["recipe"] == "directed_percolation_1d_scaling"
    assert get_recipe(spec["figures"][0]["recipe"]).name == "directed_percolation_1d_scaling"

    fast_spec = dict(spec)
    fast_spec["compute_profiles"] = {
        "web_preview": {
            "L": 64,
            "n_steps": 80,
            "n_runs": 12,
            "n_seed_runs": 24,
            "fit_t_min": 10,
            "fit_t_max": 80,
        },
        "paper_grade": spec["compute_profiles"]["paper_grade"],
    }
    fast_path = tmp_path / "fast_dp.yaml"
    fast_path.write_text(yaml.safe_dump(fast_spec, sort_keys=False), encoding="utf-8")
    artifact = runner.run_single(fast_path, profile="web_preview")
    assert artifact.audit.passed
    assert "statphys.dp_stationary_density" in artifact.observables
    assert "statphys.dp_decay_exponent" in artifact.observables
    assert "statphys.dp_survival_prob" in artifact.observables


def test_landauer_erasure_probe_exported_yaml_is_schema_valid_and_runnable(
    tmp_path: Path,
) -> None:
    landauer_html = (WEB_DIR / "landauer_erasure.html").read_text(encoding="utf-8")
    assert not re.search(r'<script[^>]+src="https?://', landauer_html)
    assert not re.search(r'<link[^>]+href="https?://', landauer_html)
    assert 'href="hub.html"' in landauer_html
    assert 'href="landauer_erasure.html"' in landauer_html

    yaml_text = _extract_js_yaml_template(
        landauer_html,
        "buildLandauerErasureExperimentYAML",
        {
            "ebStr": "6.0",
            "atStr": "4.0",
            "ktStr": "1.00",
            "tauStr": "12.0",
        },
    )
    spec_path = tmp_path / "thermo_landauer_erasure_1d_experiment.yaml"
    spec_path.write_text(yaml_text, encoding="utf-8")

    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec = runner._load_and_validate(spec_path)
    assert spec["solver"] == "thermo.landauer_erasure_1d"
    assert spec["domain"] == "thermo"
    assert spec["arxiv_doi"] == "10.1103/PhysRevLett.125.100602"
    assert spec["figures"][0]["recipe"] == "landauer_erasure_1d_bound"
    assert get_recipe(spec["figures"][0]["recipe"]).name == "landauer_erasure_1d_bound"

    fast_spec = dict(spec)
    fast_spec["compute_profiles"] = {
        "web_preview": {
            "n_steps": 240,
            "n_trajectories": 400,
        },
        "paper_grade": spec["compute_profiles"]["paper_grade"],
    }
    fast_path = tmp_path / "fast_landauer.yaml"
    fast_path.write_text(yaml.safe_dump(fast_spec, sort_keys=False), encoding="utf-8")
    artifact = runner.run_single(fast_path, profile="web_preview")
    assert artifact.audit.passed
    assert "thermo.landauer_mean_work" in artifact.observables
    assert "thermo.landauer_erasure_fidelity" in artifact.observables
    assert "thermo.landauer_excess_dissipation" in artifact.observables


def test_probe_hub_covers_all_twenty_one_probes_and_metadata() -> None:
    registered_solvers = set(DefaultExperimentRunner()._solvers.keys())

    hub_path = WEB_DIR / "hub.html"
    assert hub_path.exists(), f"Missing probe hub: {hub_path}"
    html = hub_path.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html
    assert "</html>" in html

    # Ensure zero external CDN dependencies (offline-ready)
    assert not re.search(r'<script[^>]+src="https?://', html)
    assert not re.search(r'<link[^>]+href="https?://', html)

    expected_probes = [
        ("index.html", "quantum.tdse_2d_split_step", "tdse_2d_probability_map"),
        ("gpe_vortex.html", "quantum.gpe_2d_vortex", "gpe_2d_vortex_dynamics"),
        ("non_hermitian_skin.html", "quantum.non_hermitian_skin_1d", "non_hermitian_skin_1d_spectrum"),
        ("chern_insulator.html", "quantum.chern_insulator_2d", "chern_insulator_2d_topology"),
        ("floquet_lindblad.html", "quantum.floquet_lindblad_1d", "floquet_lindblad_1d_ness"),
        ("anderson_mbl.html", "quantum.anderson_mbl_1d", "anderson_mbl_1d_statistics"),
        ("kitaev_chain.html", "quantum.kitaev_chain_1d", "kitaev_chain_1d_majorana"),
        ("ising.html", "statphys.ising_2d_mc", "ising_2d_order_parameter"),
        ("swendsen_wang.html", "statphys.swendsen_wang_2d", "swendsen_wang_2d_cluster_dynamics"),
        ("wang_landau.html", "statphys.wang_landau_ising_2d", "wang_landau_2d_dos"),
        ("spin_glass_pt.html", "statphys.spin_glass_2d_pt", "spin_glass_2d_pt_overlap"),
        ("tasep.html", "statphys.tasep_1d", "tasep_1d_phase_diagram"),
        ("kpz_growth.html", "statphys.kpz_1d_growth", "kpz_1d_family_vicsek"),
        ("directed_percolation.html", "statphys.directed_percolation_1d", "directed_percolation_1d_scaling"),
        ("tur_ring.html", "thermo.tur_ring_1d", "tur_ring_1d_precision_bound"),
        ("stochastic_resetting.html", "thermo.stochastic_resetting_1d", "stochastic_resetting_1d_mfpt"),
        ("abp_mips.html", "thermo.abp_mips_2d", "abp_mips_2d_phase"),
        ("maxwell_demon.html", "thermo.maxwell_demon_1d", "maxwell_demon_1d_info_engine"),
        ("brownian_heat_engine.html", "thermo.brownian_heat_engine_1d", "brownian_heat_engine_tradeoff"),
        ("kuramoto_sync.html", "thermo.kuramoto_noise_1d", "kuramoto_noise_synchronization"),
        ("landauer_erasure.html", "thermo.landauer_erasure_1d", "landauer_erasure_1d_bound"),
    ]
    for filename, solver_id, recipe_name in expected_probes:
        assert f'href="{filename}"' in html, f"hub.html missing href to {filename}"
        assert solver_id in html, f"hub.html missing solver {solver_id}"
        assert recipe_name in html, f"hub.html missing recipe {recipe_name}"
        assert solver_id in registered_solvers
        assert get_recipe(recipe_name).name == recipe_name

    # Verify domain filter buttons and CLI copy paths point to real experiment.yaml files
    for domain in ("all", "quantum", "statphys", "thermo"):
        assert f'data-domain="{domain}"' in html
    cli_paths = re.findall(r'data-cli="phasebench run (reproductions/[^"]+)"', html)
    assert len(cli_paths) == 21, f"Expected 21 CLI paths in hub.html, found {len(cli_paths)}"
    for rel_spec in cli_paths:
        assert (REPO_ROOT / rel_spec).is_file(), f"Missing reproduction spec referenced by hub: {rel_spec}"
