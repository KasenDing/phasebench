"""Automated Community Reproduction Gallery and arxiv_doi audit badge generator."""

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
    """Resolve an arXiv identifier or DOI string into a canonical HTTPS URL."""
    if not arxiv_doi:
        return None
    ref = arxiv_doi.strip()
    if ref.startswith("arXiv:"):
        return f"https://arxiv.org/abs/{ref[len('arXiv:'):]}"
    if ref.startswith("10."):
        return f"https://doi.org/{ref}"
    return None


def _shields_escape(text: str) -> str:
    return quote(text.replace("-", "--").replace("_", "__"), safe="")


def format_shields_badge(
    label: str,
    message: str,
    color: str,
    link: str | None = None,
) -> str:
    """Format a Markdown Shields.io flat badge, optionally wrapped in a link."""
    color_clean = color.lstrip("#")
    url = f"https://img.shields.io/badge/{_shields_escape(label)}-{_shields_escape(message)}-{color_clean}.svg"
    img = f"![{label}: {message}]({url})"
    if link:
        link_safe = link.replace("(", "%28").replace(")", "%29")
        return f"[{img}]({link_safe})"
    return img


def render_svg_badge(label: str, message: str, color_hex: str = "#0F766E") -> str:
    """Render a deterministic, zero-dependency flat SVG audit badge."""
    color = color_hex if color_hex.startswith("#") else f"#{color_hex}"
    lbl_esc = html.escape(label)
    msg_esc = html.escape(message)
    lbl_w = max(44, len(label) * 7 + 14)
    msg_w = max(44, len(message) * 7 + 14)
    total_w = lbl_w + msg_w
    lbl_x = lbl_w / 2.0
    msg_x = lbl_w + msg_w / 2.0
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w}" height="20" '
        f'role="img" aria-label="{lbl_esc}: {msg_esc}">\n'
        f"  <title>{lbl_esc}: {msg_esc}</title>\n"
        f'  <rect width="{lbl_w}" height="20" rx="3" fill="#162D4C"/>\n'
        f'  <rect x="{lbl_w}" width="{msg_w}" height="20" rx="3" fill="{color}"/>\n'
        f'  <rect x="{lbl_w}" width="4" height="20" fill="{color}"/>\n'
        f'  <g fill="#FFFFFF" text-anchor="middle" '
        f'font-family="DejaVu Sans,Verdana,Geneva,sans-serif" font-size="11">\n'
        f'    <text x="{lbl_x:.1f}" y="14">{lbl_esc}</text>\n'
        f'    <text x="{msg_x:.1f}" y="14" font-weight="600">{msg_esc}</text>\n'
        f"  </g>\n"
        f"</svg>\n"
    )


def discover_probe_map(web_dir: Path | None = None) -> dict[str, str]:
    """Map solver IDs to their corresponding browser probe filenames from web/hub.html."""
    wdir = web_dir if web_dir is not None else (_repo_root() / "web")
    hub_path = wdir / "hub.html"
    if not hub_path.is_file():
        return {}
    text = hub_path.read_text(encoding="utf-8")
    pattern = re.compile(
        r'<span class="meta-k">Solver</span><span class="meta-v">([^<]+)</span>.*?'
        r'<span class="meta-k">File</span><span class="meta-v">([^<]+)</span>',
        re.S,
    )
    mapping: dict[str, str] = {}
    for solver_id, filename in pattern.findall(text):
        s_clean = solver_id.strip()
        f_clean = filename.strip()
        if (wdir / f_clean).is_file():
            mapping[s_clean] = f_clean
    return mapping


def load_latest_ledger_status(ledger_path: Path | None) -> dict[str, dict[str, Any]]:
    """Read a PhaseBench ledger.jsonl file and return the latest record per experiment_id."""
    if ledger_path is None or not ledger_path.is_file():
        return {}
    latest: dict[str, dict[str, Any]] = {}
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            rec = json.loads(raw)
        except json.JSONDecodeError:
            continue
        exp_id = rec.get("experiment_id")
        if exp_id:
            latest[str(exp_id)] = rec
    return latest


def collect_gallery_entries(
    reproductions_dir: Path | None = None,
    ledger_path: Path | None = None,
    web_dir: Path | None = None,
) -> list[GalleryEntry]:
    """Scan, schema-validate, and audit-match all reference reproductions."""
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

        exp_id = str(raw_spec.get("experiment_id", spec_path.parent.name))
        domain = str(raw_spec.get("domain", "unknown"))
        solver = str(raw_spec.get("solver", "unknown"))
        figures = raw_spec.get("figures") or []
        recipe = str(figures[0].get("recipe", "none")) if figures and isinstance(figures[0], dict) else "none"
        obs_list = raw_spec.get("observables") or []
        arxiv_doi = raw_spec.get("arxiv_doi")
        arxiv_doi_str = str(arxiv_doi).strip() if arxiv_doi else None

        registry_valid = True
        if solver not in registered_solvers:
            registry_valid = False
            errors.append(f"unregistered solver: {solver}")
        if recipe not in registered_recipes:
            registry_valid = False
            errors.append(f"unregistered recipe: {recipe}")
        for obs in obs_list:
            obs_name = obs.get("name") if isinstance(obs, dict) else None
            if obs_name not in registered_observables:
                registry_valid = False
                errors.append(f"unregistered observable: {obs_name}")

        ledger_rec = ledger_map.get(exp_id)
        run_id: str | None = None
        if not (schema_valid and registry_valid):
            audit_status = "INVALID"
        elif ledger_rec is not None:
            run_id = str(ledger_rec.get("run_id", "")) or None
            audit_status = "PASS" if bool(ledger_rec.get("audit_passed", False)) else "FAIL"
        else:
            audit_status = "VERIFIED"

        try:
            relpath = spec_path.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            relpath = spec_path.as_posix()

        entries.append(
            GalleryEntry(
                experiment_id=exp_id,
                domain=domain,
                solver=solver,
                recipe=recipe,
                spec_relpath=relpath,
                arxiv_doi=arxiv_doi_str,
                reference_url=resolve_reference_url(arxiv_doi_str),
                probe_file=probe_map.get(solver),
                schema_valid=schema_valid,
                registry_valid=registry_valid,
                audit_status=audit_status,
                run_id=run_id,
                n_observables=len(obs_list),
                errors=tuple(errors),
            )
        )

    domain_rank = {d: idx for idx, d in enumerate(DOMAIN_ORDER)}
    entries.sort(key=lambda e: (domain_rank.get(e.domain, 99), e.experiment_id))
    return entries


def write_gallery_badges(entries: list[GalleryEntry], badges_dir: Path) -> list[Path]:
    """Generate deterministic local SVG audit badges for every gallery entry."""
    badges_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for entry in entries:
        color = STATUS_COLORS.get(entry.audit_status, "475569")
        msg = f"{entry.audit_status} · {entry.arxiv_doi}" if entry.arxiv_doi else entry.audit_status
        svg = render_svg_badge("PhaseBench", msg, color_hex=color)
        out_path = badges_dir / f"{entry.experiment_id}.svg"
        out_path.write_text(svg, encoding="utf-8")
        written.append(out_path)
    return written


def render_gallery_markdown(
    entries: list[GalleryEntry],
    badges_rel_dir: str | None = None,
) -> str:
    """Render the full Markdown Community Reproduction Gallery (docs/GALLERY.md)."""
    total = len(entries)
    n_valid = sum(1 for e in entries if e.schema_valid and e.registry_valid)
    n_doi = sum(1 for e in entries if e.arxiv_doi)
    n_probes = sum(1 for e in entries if e.probe_file)
    n_pass = sum(1 for e in entries if e.audit_status == "PASS")

    summary_badges = [
        format_shields_badge("Reproductions", f"{n_valid}/{total} Valid", "0F766E"),
        format_shields_badge("Provenance", f"{n_doi}/{total} arxiv_doi", "162D4C"),
        format_shields_badge("Browser Probes", f"{n_probes} Live", "0F766E", link="../web/hub.html"),
    ]
    if n_pass > 0:
        summary_badges.append(format_shields_badge("Ledger Audits", f"{n_pass}/{total} PASS", "0F766E"))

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
        dom_entries = [e for e in entries if e.domain == domain]
        if not dom_entries:
            continue
        title = DOMAIN_TITLES.get(domain, domain.title())
        lines.append(f"## {title} ({len(dom_entries)})")
        lines.append("")
        lines.append("| Benchmark | Solver & 1:1 Recipe | Browser Probe | Reference (`arxiv_doi`) | Audit Badge |")
        lines.append("| :--- | :--- | :--- | :--- | :--- |")
        for e in dom_entries:
            spec_link = f"[`{e.experiment_id}`](../{e.spec_relpath})"
            solver_col = f"`{e.solver}`<br>`{e.recipe}`"
            probe_col = f"[`{e.probe_file}`](../web/{e.probe_file})" if e.probe_file else "—"
            if e.arxiv_doi and e.reference_url:
                ref_label = "arXiv" if e.arxiv_doi.startswith("arXiv:") else "DOI"
                ref_col = format_shields_badge(ref_label, e.arxiv_doi, "162D4C", link=e.reference_url)
            else:
                ref_col = "—"

            if badges_rel_dir:
                audit_col = f"![Audit: {e.audit_status}]({badges_rel_dir}/{e.experiment_id}.svg)"
            else:
                badge_color = STATUS_COLORS.get(e.audit_status, "475569")
                audit_col = format_shields_badge("Audit", e.audit_status, badge_color)

            lines.append(f"| {spec_link} | {solver_col} | {probe_col} | {ref_col} | {audit_col} |")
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
