"""Unit tests for PhaseBench zero-backend interactive browser probes."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from phasebench.core.runner import DefaultExperimentRunner
from phasebench.viz import get_recipe


REPO_ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = REPO_ROOT / "web"


def _extract_sw_yaml_template(html: str, temperature: float = 2.269185, size: int = 48) -> str:
    match = re.search(
        r"function buildSWExperimentYAML\(\)\s*\{\s*.*?return\s*\[(.*?)\]\.join\('\\n'\)\s*\+\s*'\\n';",
        html,
        re.S,
    )
    assert match is not None, "Could not locate buildSWExperimentYAML() in web/swendsen_wang.html"
    t_str = f"{temperature:.6f}"
    preview_l = min(size, 24)
    paper_l = max(size, 32)
    lines: list[str] = []
    for raw_line in match.group(1).splitlines():
        item = raw_line.strip().rstrip(",")
        if not item:
            continue
        if (item.startswith("'") and item.endswith("'")) or (
            item.startswith("`") and item.endswith("`")
        ):
            inner = item[1:-1]
            inner = (
                inner.replace("${tStr}", t_str)
                .replace("${previewL}", str(preview_l))
                .replace("${paperL}", str(paper_l))
            )
            lines.append(inner)
    return "\n".join(lines) + "\n"


def test_all_browser_probes_present_and_cross_linked() -> None:
    expected = ["index.html", "ising.html", "swendsen_wang.html"]
    for name in expected:
        path = WEB_DIR / name
        assert path.exists(), f"Missing browser probe: {path}"
        text = path.read_text(encoding="utf-8")
        assert "<!DOCTYPE html>" in text
        assert "</html>" in text
        assert 'schema_version: "1.0"' in text

    ising_html = (WEB_DIR / "ising.html").read_text(encoding="utf-8")
    sw_html = (WEB_DIR / "swendsen_wang.html").read_text(encoding="utf-8")
    assert 'href="swendsen_wang.html"' in ising_html
    assert 'href="ising.html"' in sw_html
    assert 'href="index.html"' in sw_html
    assert "statphys.swendsen_wang_2d" in sw_html
    assert "swendsen_wang_2d_cluster_dynamics" in sw_html


def test_swendsen_wang_probe_exported_yaml_is_schema_valid_and_runnable(
    tmp_path: Path,
) -> None:
    sw_html = (WEB_DIR / "swendsen_wang.html").read_text(encoding="utf-8")
    yaml_text = _extract_sw_yaml_template(sw_html, temperature=2.269185, size=48)
    spec_path = tmp_path / "swendsen_wang_2d_experiment.yaml"
    spec_path.write_text(yaml_text, encoding="utf-8")

    runner = DefaultExperimentRunner(runs_dir=tmp_path / "runs")
    spec = runner._load_and_validate(spec_path)
    assert spec["solver"] == "statphys.swendsen_wang_2d"
    assert spec["domain"] == "statphys"
    assert spec["figures"][0]["recipe"] == "swendsen_wang_2d_cluster_dynamics"
    # Verify recipe is registered
    recipe = get_recipe(spec["figures"][0]["recipe"])
    assert recipe.name == "swendsen_wang_2d_cluster_dynamics"

    # Fast end-to-end execution check on the exported spec (smaller sweep count for unit speed)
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
