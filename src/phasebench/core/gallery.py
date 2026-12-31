"""Automated Community Reproduction Gallery and arxiv_doi audit badge generator.

This module scans every ``reproductions/<experiment_id>/experiment.yaml`` file,
validates it against the v1.0 JSON Schema and registered solvers/observables/recipes,
matches optional live audit records from ``runs/ledger.jsonl``, and generates:
  - A formatted Markdown gallery (``docs/GALLERY.md``) with clickable DOI/arXiv badges.
  - Optional deterministic, zero-dependency local SVG audit badges for offline use.
"""

from __future__ import annotations

from dataclasses import dataclass
import html
import json
from pathlib import Path
import re
from typing import Any
from urllib.parse import quote

import jsonschema
import yaml

from phasebench.core.runner import DefaultExperimentRunner, _repo_root
from phasebench.viz.recipes import RECIPES


DOMAIN_TITLES: dict[str, str] = {
    "quantum": "Quantum Mechanics",
    "statphys": "Statistical Physics",
    "thermo": "Thermodynamics & Stochastic Dynamics",
}

DOMAIN_ORDER: tuple[str, ...] = ("quantum", "statphys", "thermo")

# Palette aligned with PhaseBench's publication styling (teal PASS, navy VERIFIED, crimson FAIL).
STATUS_COLORS: dict[str, str] = {
    "PASS": "0F766E",
    "VERIFIED": "162D4C",
    "FAIL": "9E2A2B",
    "INVALID": "9E2A2B",
}


@dataclass(frozen=True)
class GalleryEntry:
    """Validated metadata and audit badge state for one reproduction benchmark."""

    experiment_id: str
    domain: str
    solver: str
    recipe: str
    spec_relpath: str
    arxiv_doi: str | None
    reference_url: str | None
    probe_file: str | None
    schema_valid: bool
    registry_valid: bool
    audit_status: str
    run_id: str | None
    n_observables: int
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize this gallery entry into a plain JSON-compatible dictionary."""
        return {
            "experiment_id": self.experiment_id,
            "domain": self.domain,
            "solver": self.solver,
            "recipe": self.recipe,
            "spec_relpath": self.spec_relpath,
            "arxiv_doi": self.arxiv_doi,
            "reference_url": self.reference_url,
            "probe_file": self.probe_file,
            "schema_valid": self.schema_valid,
            "registry_valid": self.registry_valid,
            "audit_status": self.audit_status,
            "run_id": self.run_id,
            "n_observables": self.n_observables,
            "errors": list(self.errors),
        }


def resolve_reference_url(arxiv_doi: str | None) -> str | None:
    """Resolve an arXiv identifier or DOI string into a canonical HTTPS URL.

    Args:
        arxiv_doi: Reference string such as ``"10.1103/PhysRevLett.104.090602"``
            or ``"arXiv:2301.00001"``.

    Returns:
        Canonical ``https://doi.org/...`` or ``https://arxiv.org/abs/...`` URL,
        or ``None`` if the input is empty or does not match a known prefix.
    """
    if not arxiv_doi:
        return None
    reference = arxiv_doi.strip()
    if reference.startswith("arXiv:"):
        return f"https://arxiv.org/abs/{reference[len('arXiv:'):]}"
    if reference.startswith("10."):
        return f"https://doi.org/{reference}"
    return None


def _escape_shields_segment(text: str) -> str:
    """Escape a single label or message segment for Shields.io path URLs.

    Shields.io interprets single hyphens (``-``) as field separators and single
    underscores (``_``) as spaces, so both must be doubled before URL quoting.
    """
    return quote(text.replace("-", "--").replace("_", "__"), safe="")


def format_shields_badge(
    label: str,
    message: str,
    color: str,
    link: str | None = None,
) -> str:
    """Format a Markdown Shields.io flat badge, optionally wrapped in a link.

    Args:
        label: Left-hand badge label (for example, ``"DOI"`` or ``"Audit"``).
        message: Right-hand badge text (for example, ``"VERIFIED"`` or a DOI).
        color: Hex color code with or without leading ``#``.
        link: Optional destination URL when the badge is clicked.

    Returns:
        Markdown image string (or clickable linked image string).
    """
    color_hex = color.lstrip("#")
    badge_url = (
        f"https://img.shields.io/badge/"
        f"{_escape_shields_segment(label)}-{_escape_shields_segment(message)}-{color_hex}.svg"
    )
    image_markdown = f"![{label}: {message}]({badge_url})"
    if link:
        # Percent-encode parentheses so DOIs like "10.1016/S0031-8914(40)90098-2"
        # never terminate the Markdown link destination prematurely.
        safe_link = link.replace("(", "%28").replace(")", "%29")
        return f"[{image_markdown}]({safe_link})"
    return image_markdown


def render_svg_badge(label: str, message: str, color_hex: str = "#0F766E") -> str:
    """Render a deterministic, zero-dependency flat SVG audit badge.

    Args:
        label: Left-hand badge label (rendered on a dark navy background).
        message: Right-hand status text (rendered on ``color_hex``).
        color_hex: Background color for the right-hand message box.

    Returns:
        Standalone UTF-8 SVG document string suitable for writing to ``.svg``.
    """
    color = color_hex if color_hex.startswith("#") else f"#{color_hex}"
    escaped_label = html.escape(label)
    escaped_message = html.escape(message)

    # Approximate 7 px per character plus 14 px horizontal padding keeps labels readable
    # across standard sans-serif fonts without requiring external font-metric libraries.
    label_width = max(44, len(label) * 7 + 14)
    message_width = max(44, len(message) * 7 + 14)
    total_width = label_width + message_width
    label_center_x = label_width / 2.0
    message_center_x = label_width + message_width / 2.0

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_width}" height="20" '
        f'role="img" aria-label="{escaped_label}: {escaped_message}">\n'
        f"  <title>{escaped_label}: {escaped_message}</title>\n"
        f'  <rect width="{label_width}" height="20" rx="3" fill="#162D4C"/>\n'
        f'  <rect x="{label_width}" width="{message_width}" height="20" rx="3" fill="{color}"/>\n'
        f'  <rect x="{label_width}" width="4" height="20" fill="{color}"/>\n'
        f'  <g fill="#FFFFFF" text-anchor="middle" '
        f'font-family="DejaVu Sans,Verdana,Geneva,sans-serif" font-size="11">\n'
        f'    <text x="{label_center_x:.1f}" y="14">{escaped_label}</text>\n'
        f'    <text x="{message_center_x:.1f}" y="14" font-weight="600">{escaped_message}</text>\n'
        f"  </g>\n"
        f"</svg>\n"
    )


def discover_probe_map(web_dir: Path | None = None) -> dict[str, str]:
    """Map solver IDs to their corresponding browser probe filenames from ``web/hub.html``.

    Args:
        web_dir: Optional path to the ``web/`` directory (defaults to repo ``web/``).

    Returns:
        Dictionary mapping each solver ID (for example, ``"statphys.tasep_1d"``)
        to its verified HTML filename (for example, ``"tasep.html"``).
    """
    web_directory = web_dir if web_dir is not None else (_repo_root() / "web")
    hub_path = web_directory / "hub.html"
    if not hub_path.is_file():
        return {}
    hub_html = hub_path.read_text(encoding="utf-8")
    card_pattern = re.compile(
        r'<span class="meta-k">Solver</span><span class="meta-v">([^<]+)</span>.*?'
        r'<span class="meta-k">File</span><span class="meta-v">([^<]+)</span>',
        re.S,
    )
    probe_mapping: dict[str, str] = {}
    for raw_solver_id, raw_filename in card_pattern.findall(hub_html):
        solver_id_clean = raw_solver_id.strip()
        filename_clean = raw_filename.strip()
        if (web_directory / filename_clean).is_file():
            probe_mapping[solver_id_clean] = filename_clean
    return probe_mapping


def load_latest_ledger_status(ledger_path: Path | None) -> dict[str, dict[str, Any]]:
    """Read a PhaseBench ``ledger.jsonl`` file and return the latest record per experiment.

    Args:
        ledger_path: Optional path to a JSON-lines ledger file.

    Returns:
        Dictionary keyed by ``experiment_id`` containing the most recent valid
        ledger record for each experiment. Malformed lines are skipped safely.
    """
    if ledger_path is None or not ledger_path.is_file():
        return {}
    latest_by_experiment: dict[str, dict[str, Any]] = {}
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        stripped_line = line.strip()
        if not stripped_line:
            continue
        try:
            record = json.loads(stripped_line)
        except json.JSONDecodeError:
            continue
        experiment_id = record.get("experiment_id")
        if experiment_id:
            latest_by_experiment[str(experiment_id)] = record
    return latest_by_experiment


def collect_gallery_entries(
    reproductions_dir: Path | None = None,
    ledger_path: Path | None = None,
    web_dir: Path | None = None,
) -> list[GalleryEntry]:
    """Scan, schema-validate, and audit-match all reference reproductions.

    Args:
        reproductions_dir: Directory containing ``<experiment_id>/experiment.yaml`` folders.
        ledger_path: Optional path to ``ledger.jsonl`` for attaching live PASS/FAIL status.
        web_dir: Optional path to ``web/`` for matching interactive browser probes.

    Returns:
        List of ``GalleryEntry`` objects sorted by canonical domain order and experiment ID.
    """
    repo_root = _repo_root()
    repro_dir = reproductions_dir if reproductions_dir is not None else (repo_root / "reproductions")
    schema_path = repo_root / "schemas" / "experiment.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    runner = DefaultExperimentRunner()
    registered_solvers = set(runner._solvers.keys())
    registered_observables = set(runner._observables.keys())
    registered_recipes = set(RECIPES.keys())

    probe_map = discover_probe_map(web_dir)
    ledger_map = load_latest_ledger_status(ledger_path)

    entries: list[GalleryEntry] = []
    for spec_path in sorted(repro_dir.glob("*/experiment.yaml")):
        errors: list[str] = []
        raw_spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
        if not isinstance(raw_spec, dict):
            errors.append("YAML root is not a mapping")
            raw_spec = {}

        schema_valid = True
        try:
            jsonschema.validate(instance=raw_spec, schema=schema)
        except jsonschema.ValidationError as exc:
            schema_valid = False
            errors.append(f"schema: {exc.message}")

        experiment_id = str(raw_spec.get("experiment_id", spec_path.parent.name))
        domain = str(raw_spec.get("domain", "unknown"))
        solver = str(raw_spec.get("solver", "unknown"))
        figures = raw_spec.get("figures") or []
        recipe = (
            str(figures[0].get("recipe", "none"))
            if figures and isinstance(figures[0], dict)
            else "none"
        )
        observables_list = raw_spec.get("observables") or []
        raw_arxiv_doi = raw_spec.get("arxiv_doi")
        arxiv_doi = str(raw_arxiv_doi).strip() if raw_arxiv_doi else None

        # Verify every declared solver, figure recipe, and observable is actually registered.
        registry_valid = True
        if solver not in registered_solvers:
            registry_valid = False
            errors.append(f"unregistered solver: {solver}")
        if recipe not in registered_recipes:
            registry_valid = False
            errors.append(f"unregistered recipe: {recipe}")
        for observable_spec in observables_list:
            observable_name = observable_spec.get("name") if isinstance(observable_spec, dict) else None
            if observable_name not in registered_observables:
                registry_valid = False
                errors.append(f"unregistered observable: {observable_name}")

        # Determine final badge status: INVALID > live ledger PASS/FAIL > static VERIFIED.
        ledger_record = ledger_map.get(experiment_id)
        run_id: str | None = None
        if not (schema_valid and registry_valid):
            audit_status = "INVALID"
        elif ledger_record is not None:
            run_id = str(ledger_record.get("run_id", "")) or None
            audit_status = "PASS" if bool(ledger_record.get("audit_passed", False)) else "FAIL"
        else:
            audit_status = "VERIFIED"

        try:
            spec_relpath = spec_path.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            spec_relpath = spec_path.as_posix()

        entries.append(
            GalleryEntry(
                experiment_id=experiment_id,
                domain=domain,
                solver=solver,
                recipe=recipe,
                spec_relpath=spec_relpath,
                arxiv_doi=arxiv_doi,
                reference_url=resolve_reference_url(arxiv_doi),
                probe_file=probe_map.get(solver),
                schema_valid=schema_valid,
                registry_valid=registry_valid,
                audit_status=audit_status,
                run_id=run_id,
                n_observables=len(observables_list),
                errors=tuple(errors),
            )
        )

    domain_rank = {domain_name: idx for idx, domain_name in enumerate(DOMAIN_ORDER)}
    entries.sort(key=lambda entry: (domain_rank.get(entry.domain, 99), entry.experiment_id))
    return entries


def write_gallery_badges(entries: list[GalleryEntry], badges_dir: Path) -> list[Path]:
    """Generate deterministic local SVG audit badges for every gallery entry.

    Args:
        entries: Gallery entries returned by :func:`collect_gallery_entries`.
        badges_dir: Target directory where ``<experiment_id>.svg`` files are written.

    Returns:
        List of paths to all generated SVG badge files.
    """
    badges_dir.mkdir(parents=True, exist_ok=True)
    written_paths: list[Path] = []
    for entry in entries:
        color = STATUS_COLORS.get(entry.audit_status, "475569")
        badge_text = (
            f"{entry.audit_status} · {entry.arxiv_doi}"
            if entry.arxiv_doi
            else entry.audit_status
        )
        svg_markup = render_svg_badge("PhaseBench", badge_text, color_hex=color)
        output_path = badges_dir / f"{entry.experiment_id}.svg"
        output_path.write_text(svg_markup, encoding="utf-8")
        written_paths.append(output_path)
    return written_paths


def render_gallery_markdown(
    entries: list[GalleryEntry],
    badges_rel_dir: str | None = None,
) -> str:
    """Render the full Markdown Community Reproduction Gallery (``docs/GALLERY.md``).

    Args:
        entries: Validated gallery entries to display in domain-grouped tables.
        badges_rel_dir: Optional relative directory to local SVG badges. When
            omitted, Shields.io remote flat badges are embedded instead.

    Returns:
        Complete Markdown document string ready to write to ``docs/GALLERY.md``.
    """
    total_count = len(entries)
    valid_count = sum(1 for entry in entries if entry.schema_valid and entry.registry_valid)
    doi_count = sum(1 for entry in entries if entry.arxiv_doi)
    probe_count = sum(1 for entry in entries if entry.probe_file)
    passed_count = sum(1 for entry in entries if entry.audit_status == "PASS")

    summary_badges = [
        format_shields_badge("Reproductions", f"{valid_count}/{total_count} Valid", "0F766E"),
        format_shields_badge("Provenance", f"{doi_count}/{total_count} arxiv_doi", "162D4C"),
        format_shields_badge("Browser Probes", f"{probe_count} Live", "0F766E", link="../web/hub.html"),
    ]
    if passed_count > 0:
        summary_badges.append(
            format_shields_badge("Ledger Audits", f"{passed_count}/{total_count} PASS", "0F766E")
        )

    lines: list[str] = [
        "# PhaseBench Community Reproduction Gallery",
        "",
        " ".join(summary_badges),
        "",
        "Every reference benchmark below is driven strictly by a schema-validated `experiment.yaml` (v1.0), "
        "paired 1-to-1 with an audited solver and publication `FigureRecipe`. Provenance badges link directly "
        "to canonical DOI or arXiv records when `arxiv_doi` is declared.",
        "",
        "> Regenerate this gallery (and optional offline SVG audit badges from a live `runs/ledger.jsonl`) via:",
        ">",
        "> ```bash",
        "> phasebench gallery --output docs/GALLERY.md",
        "> phasebench gallery --runs-dir runs --output docs/GALLERY.md --badges-dir runs/badges",
        "> ```",
        "",
    ]

    for domain in DOMAIN_ORDER:
        domain_entries = [entry for entry in entries if entry.domain == domain]
        if not domain_entries:
            continue
        section_title = DOMAIN_TITLES.get(domain, domain.title())
        lines.append(f"## {section_title} ({len(domain_entries)})")
        lines.append("")
        lines.append("| Benchmark | Solver & 1:1 Recipe | Browser Probe | Reference (`arxiv_doi`) | Audit Badge |")
        lines.append("| :--- | :--- | :--- | :--- | :--- |")
        for entry in domain_entries:
            spec_link = f"[`{entry.experiment_id}`](../{entry.spec_relpath})"
            solver_column = f"`{entry.solver}`<br>`{entry.recipe}`"
            probe_column = (
                f"[`{entry.probe_file}`](../web/{entry.probe_file})"
                if entry.probe_file
                else "—"
            )
            if entry.arxiv_doi and entry.reference_url:
                reference_label = "arXiv" if entry.arxiv_doi.startswith("arXiv:") else "DOI"
                reference_column = format_shields_badge(
                    reference_label,
                    entry.arxiv_doi,
                    "162D4C",
                    link=entry.reference_url,
                )
            else:
                reference_column = "—"

            if badges_rel_dir:
                audit_column = f"![Audit: {entry.audit_status}]({badges_rel_dir}/{entry.experiment_id}.svg)"
            else:
                badge_color = STATUS_COLORS.get(entry.audit_status, "475569")
                audit_column = format_shields_badge("Audit", entry.audit_status, badge_color)

            lines.append(
                f"| {spec_link} | {solver_column} | {probe_column} | {reference_column} | {audit_column} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Contributing a Paper Reproduction",
            "",
            "1. Create `reproductions/<experiment_id>/experiment.yaml` conforming to `schemas/experiment.schema.json` (include `arxiv_doi` with a canonical DOI such as `10.1103/...` or `arXiv:YYMM.NNNNN`).",
            "2. Validate and run your benchmark:",
            "   ```bash",
            "   phasebench validate reproductions/<experiment_id>/experiment.yaml",
            "   phasebench run reproductions/<experiment_id>/experiment.yaml --profile web_preview",
            "   ```",
            "3. Refresh the gallery and verify audit status:",
            "   ```bash",
            "   phasebench gallery --runs-dir runs --output docs/GALLERY.md",
            "   ```",
            "",
        ]
    )
    return "\n".join(lines)
