"""Unit tests for the Community Reproduction Gallery and arxiv_doi audit badge generator."""

from __future__ import annotations

import json
from pathlib import Path

from phasebench.cli import main as cli_main
from phasebench.core.gallery import (
    collect_gallery_entries,
    format_shields_badge,
    render_gallery_markdown,
    render_svg_badge,
    resolve_reference_url,
    write_gallery_badges,
)


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_resolve_reference_url_supports_doi_and_arxiv() -> None:
    """Verify canonical URL resolution for DOI, modern arXiv, legacy arXiv, and empty inputs."""
    assert resolve_reference_url("10.1103/PhysRevLett.104.090602") == (
        "https://doi.org/10.1103/PhysRevLett.104.090602"
    )
    assert resolve_reference_url("arXiv:2301.00001") == "https://arxiv.org/abs/2301.00001"
    assert resolve_reference_url("arXiv:cond-mat/0505308") == (
        "https://arxiv.org/abs/cond-mat/0505308"
    )
    assert resolve_reference_url(None) is None
    assert resolve_reference_url("") is None


def test_badge_formatters_escape_and_render_valid_svg() -> None:
    """Verify Shields.io escaping, Markdown parenthesis encoding, and offline SVG rendering."""
    markdown_badge = format_shields_badge(
        "DOI",
        "10.1088/0305-4470/26/7/011",
        "#162D4C",
        link="https://doi.org/10.1088/0305-4470/26/7/011",
    )
    assert "0305--4470" in markdown_badge
    assert "](https://doi.org/10.1088/0305-4470/26/7/011)" in markdown_badge

    parenthesized_badge = format_shields_badge(
        "DOI",
        "10.1016/S0031-8914(40)90098-2",
        "#162D4C",
        link="https://doi.org/10.1016/S0031-8914(40)90098-2",
    )
    assert "](https://doi.org/10.1016/S0031-8914%2840%2990098-2)" in parenthesized_badge

    svg_markup = render_svg_badge("PhaseBench", "PASS · 10.1103/PhysRevLett.104.090602", "#0F766E")
    assert svg_markup.startswith("<svg ")
    assert "</svg>" in svg_markup
    assert 'fill="#0F766E"' in svg_markup
    assert "PASS" in svg_markup


def test_collect_gallery_entries_covers_all_thirty_reproductions() -> None:
    """Verify all 32 reproductions pass schema/registry checks and carry verified DOIs."""
    entries = collect_gallery_entries()
    assert len(entries) == 32
    assert all(entry.schema_valid for entry in entries), [
        entry.errors for entry in entries if not entry.schema_valid
    ]
    assert all(entry.registry_valid for entry in entries), [
        entry.errors for entry in entries if not entry.registry_valid
    ]
    assert all(entry.audit_status == "VERIFIED" for entry in entries)

    domains = [entry.domain for entry in entries]
    assert domains.count("quantum") == 11
    assert domains.count("statphys") == 11
    assert domains.count("thermo") == 10

    entries_with_doi = [entry for entry in entries if entry.arxiv_doi]
    assert len(entries_with_doi) == 32
    for entry in entries_with_doi:
        assert entry.reference_url is not None
        assert entry.reference_url.startswith("https://")

    entries_with_probe = [entry for entry in entries if entry.probe_file]
    assert len(entries_with_probe) == 15


def test_gallery_ledger_status_and_local_svg_badges(tmp_path: Path) -> None:
    """Verify live ledger PASS/FAIL matching and deterministic local SVG badge output."""
    ledger_path = tmp_path / "ledger.jsonl"
    records = [
        {
            "run_id": "run_pass_001",
            "experiment_id": "statphys_tasep_1d",
            "audit_passed": True,
            "arxiv_doi": "10.1088/0305-4470/26/7/011",
        },
        {
            "run_id": "run_fail_002",
            "experiment_id": "thermo_maxwell_demon_1d",
            "audit_passed": False,
            "arxiv_doi": "10.1103/PhysRevLett.104.090602",
        },
    ]
    ledger_path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")

    entries = collect_gallery_entries(ledger_path=ledger_path)
    entries_by_id = {entry.experiment_id: entry for entry in entries}
    assert entries_by_id["statphys_tasep_1d"].audit_status == "PASS"
    assert entries_by_id["statphys_tasep_1d"].run_id == "run_pass_001"
    assert entries_by_id["thermo_maxwell_demon_1d"].audit_status == "FAIL"
    assert entries_by_id["thermo_maxwell_demon_1d"].run_id == "run_fail_002"

    badges_dir = tmp_path / "badges"
    written_paths = write_gallery_badges(entries, badges_dir)
    assert len(written_paths) == 32

    tasep_svg = (badges_dir / "statphys_tasep_1d.svg").read_text(encoding="utf-8")
    assert "PASS" in tasep_svg
    assert "10.1088/0305-4470/26/7/011" in tasep_svg
    assert "#0F766E" in tasep_svg

    demon_svg = (badges_dir / "thermo_maxwell_demon_1d.svg").read_text(encoding="utf-8")
    assert "FAIL" in demon_svg
    assert "#9E2A2B" in demon_svg

    markdown = render_gallery_markdown(entries, badges_rel_dir="badges")
    assert "badges/statphys_tasep_1d.svg" in markdown
    assert "Ledger Audits" in markdown


def test_cli_gallery_json_output_and_strict_audit(tmp_path: Path, capsys) -> None:
    """Verify CLI gallery export, JSON output parsing, and --strict-audit exit codes."""
    output_markdown = tmp_path / "GALLERY.md"
    badges_dir = tmp_path / "badges"
    exit_code = cli_main(["gallery", "--output", str(output_markdown), "--badges-dir", str(badges_dir)])
    assert exit_code == 0
    assert output_markdown.is_file()
    assert len(list(badges_dir.glob("*.svg"))) == 32

    # Clear stdout from the first CLI call before testing --json output.
    capsys.readouterr()

    json_exit_code = cli_main(["gallery", "--json"])
    assert json_exit_code == 0
    json_stdout = capsys.readouterr().out
    payload = json.loads(json_stdout)
    assert len(payload) == 32

    # Strict audit must return exit code 1 when no ledger PASS records exist.
    strict_exit_code = cli_main(["gallery", "--strict-audit", "--output", str(output_markdown)])
    assert strict_exit_code == 1


def test_docs_gallery_md_is_present_and_covers_all_thirty_benchmarks() -> None:
    """Verify the checked-in docs/GALLERY.md matches the 32/32 provenance invariant."""
    gallery_path = REPO_ROOT / "docs" / "GALLERY.md"
    assert gallery_path.is_file(), "Missing docs/GALLERY.md"
    content = gallery_path.read_text(encoding="utf-8")
    assert "32/32" in content
    assert "## Quantum Mechanics (11)" in content
    assert "## Statistical Physics (11)" in content
    assert "## Thermodynamics & Stochastic Dynamics (10)" in content
    assert "10.1088/0305-4470/26/7/011" in content
    assert "10.1103/PhysRevLett.104.090602" in content
    assert "10.1209/0295-5075/81/20003" in content
    assert "![Provenance: 32/32 arxiv_doi]" in content
    assert "Reference: none" not in content
