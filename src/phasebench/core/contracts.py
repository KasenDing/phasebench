"""Core protocols and immutable data artifacts for PhaseBench."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence


@dataclass(frozen=True)
class AuditReport:
    """Physical conservation and numerical convergence audit summary."""

    passed: bool
    residuals: dict[str, float]
    thresholds: dict[str, float]
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class SimulationResult:
    """Raw simulation fields and execution metadata returned by a Solver."""

    domain: str
    solver_name: str
    data: dict[str, Any]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class ObservableValue:
    """Measured physical observable with optional uncertainty and LaTeX macro."""

    name: str
    value: Any
    units: str = ""
    stderr: Any | None = None
    autocorr_time: float | None = None
    latex_macro: str | None = None


@dataclass(frozen=True)
class JournalStyle:
    """1:1 physical print geometry and typography settings for publication figures."""

    name: str
    width_mm: float
    font_size_pt: float
    palette: tuple[str, ...]


@dataclass(frozen=True)
class FigureArtifact:
    """Rendered vector figure bundle and post-render layout QC results."""

    pdf_path: Path
    svg_path: Path
    preview_png: Path
    tex_macros_path: Path | None
    qc_passed: bool
    qc_issues: tuple[str, ...] = ()


@dataclass(frozen=True)
class RunArtifact:
    """Immutable provenance record for a completed experiment run."""

    run_id: str
    git_commit: str
    spec_path: Path
    data_h5_path: Path
    audit: AuditReport
    observables: dict[str, ObservableValue]
    figures: tuple[FigureArtifact, ...] = ()


@dataclass(frozen=True)
class IterationDecision:
    """Keep/discard decision produced by closed-loop iterative optimization."""

    base_run_id: str
    candidate_run: RunArtifact
    accepted: bool
    objective_delta: float
    reason: str


class Solver(Protocol):
    """Protocol implemented by all domain numerical solvers."""

    name: str
    domain: str

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None: ...

    def run(
        self,
        physics_cfg: dict[str, Any],
        grid_cfg: dict[str, Any],
        seed: int,
        on_step: Callable[[int, dict[str, float]], None] | None = None,
    ) -> SimulationResult: ...

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport: ...


class Observable(Protocol):
    """Protocol for computing observables and error estimates from SimulationResult."""

    name: str
    domain: str

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue: ...


class FigureRecipe(Protocol):
    """Protocol for rendering 1:1 publication figures from experiment runs."""

    name: str
    supported_domains: tuple[str, ...]

    def render(
        self,
        runs: Sequence[RunArtifact],
        style: JournalStyle,
        out_dir: Path,
        options: dict[str, Any] | None = None,
    ) -> FigureArtifact: ...


class ExperimentRunner(Protocol):
    """Protocol for single runs, parameter sweeps, and closed-loop iteration."""

    def run_single(self, spec_path: Path, profile: str = "paper_grade") -> RunArtifact: ...

    def run_sweep(self, spec_path: Path, max_workers: int = 4) -> Sequence[RunArtifact]: ...

    def iterate_step(
        self,
        base_run_id: str,
        config_patch: dict[str, Any],
        objective_name: str,
        maximize: bool = True,
    ) -> IterationDecision: ...
