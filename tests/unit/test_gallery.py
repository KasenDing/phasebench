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
    md_badge = format_shields_badge(
        "DOI",
        "10.1088/0305-4470/26/7/011",
        "#162D4C",
        link="https://doi.org/10.1088/0305-4470/26/7/011",
    )
    assert "0305--4470" in md_badge
    assert "](https://doi.org/10.1088/0305-4470/26/7/011)" in md_badge

    paren_badge = format_shields_badge(
        "DOI",
        "10.1016/S0031-8914(40)90098-2",
        "#162D4C",
        link="https://doi.org/10.1016/S0031-8914(40)90098-2",
    )
    assert "](https://doi.org/10.1016/S0031-8914%2840%2990098-2)" in paren_badge

    svg = render_svg_badge("PhaseBench", "PASS · 10.1103/PhysRevLett.104.090602", "#0F766E")
    assert svg.startswith("<svg ")
    assert "</svg>" in svg
    assert 'fill="#0F766E"' in svg
    assert "PASS" in svg


def test_collect_gallery_entries_covers_all_thirty_reproductions() -> None:
    entries = collect_gallery_entries()
    assert len(entries) == 30
    assert all(e.schema_valid for e in entries), [e.errors for e in entries if not e.schema_valid]
    assert all(e.registry_valid for e in entries), [e.errors for e in entries if not e.registry_valid]
    assert all(e.audit_status == "VERIFIED" for e in entries)

    domains = [e.domain for e in entries]
    assert domains.count("quantum") == 10
    assert domains.count("statphys") == 10
    assert domains.count("thermo") == 10

    with_doi = [e for e in entries if e.arxiv_doi]
    assert len(with_doi) == 30
    for entry in with_doi:
        assert entry.reference_url is not None
        assert entry.reference_url.startswith("https://")

    with_probe = [e for e in entries if e.probe_file]
    assert len(with_probe) == 15


def test_gallery_ledger_status_and_local_svg_badges(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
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
    ledger.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    entries = collect_gallery_entries(ledger_path=ledger)
    by_id = {e.experiment_id: e for e in entries}
    assert by_id["statphys_tasep_1d"].audit_status == "PASS"
    assert by_id["statphys_tasep_1d"].run_id == "run_pass_001"
    assert by_id["thermo_maxwell_demon_1d"].audit_status == "FAIL"
    assert by_id["thermo_maxwell_demon_1d"].run_id == "run_fail_002"

    badges_dir = tmp_path / "badges"
    written = write_gallery_badges(entries, badges_dir)
    assert len(written) == 30
    tasep_svg = (badges_dir / "statphys_tasep_1d.svg").read_text(encoding="utf-8")
    assert "PASS" in tasep_svg
    assert "10.1088/0305-4470/26/7/011" in tasep_svg
    assert "#0F766E" in tasep_svg

    demon_svg = (badges_dir / "thermo_maxwell_demon_1d.svg").read_text(encoding="utf-8")
    assert "FAIL" in demon_svg
    assert "#9E2A2B" in demon_svg

    md = render_gallery_markdown(entries, badges_rel_dir="badges")
    assert "badges/statphys_tasep_1d.svg" in md
    assert "Ledger Audits" in md


def test_cli_gallery_json_output_and_strict_audit(tmp_path: Path, capsys) -> None:
    out_md = tmp_path / "GALLERY.md"
    badges_dir = tmp_path / "badges"
    rc = cli_main(["gallery", "--output", str(out_md), "--badges-dir", str(badges_dir)])
    assert rc == 0
    assert out_md.is_file()
    assert len(list(badges_dir.glob("*.svg"))) == 30

    rc_json = cli_main(["gallery", "--json"])
    assert rc_json == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out.splitlines()[-1] if False else captured.out[captured.out.index("[") :])
    assert len(payload) == 30

    # Strict audit fails when ledger has no PASS entries
    rc_strict = cli_main(["gallery", "--strict-audit", "--output", str(out_md)])
    assert rc_strict == 1


def test_docs_gallery_md_is_present_and_covers_all_thirty_benchmarks() -> None:
    gallery_path = REPO_ROOT / "docs" / "GALLERY.md"
    assert gallery_path.is_file(), "Missing docs/GALLERY.md"
    text = gallery_path.read_text(encoding="utf-8")
    assert "30/30" in text
    assert "## Quantum Mechanics (10)" in text
    assert "## Statistical Physics (10)" in text
    assert "## Thermodynamics & Stochastic Dynamics (10)" in text
    assert "10.1088/0305-4470/26/7/011" in text
    assert "10.1103/PhysRevLett.104.090602" in text
    assert "10.1209/0295-5075/81/20003" in text
    assert "![Provenance: 30/30 arxiv_doi]" in text
    assert "Reference: none" not in text
