"""Core protocols and immutable data artifacts for PhaseBench.

This module defines the shared contracts between the orchestration engine
(`DefaultExperimentRunner`) and all domain plugins (solvers, observables, and
publication figure recipes). Keeping these interfaces in one place prevents
circular imports and ensures every plugin returns structured, auditable data.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence


@dataclass(frozen=True)
class AuditReport:
    """Physical conservation and numerical convergence audit summary.

    Attributes:
        passed: True if every measured residual satisfies its configured threshold.
        residuals: Mapping from audit metric name to measured numerical residual.
        thresholds: Mapping from audit metric name to maximum (or minimum) allowed bound.
        warnings: Non-fatal diagnostic notes recorded during the audit.
    """

    passed: bool
    residuals: dict[str, float]
    thresholds: dict[str, float]
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class SimulationResult:
    """Raw simulation fields and execution metadata returned by a Solver.

    Attributes:
        domain: Physics domain name (``"quantum"``, ``"statphys"``, or ``"thermo"``).
        solver_name: Registered solver identifier (for example, ``"statphys.ising_2d_mc"``).
        data: Dictionary of NumPy arrays and scalar summaries produced by the solver.
        metadata: Lightweight JSON-serializable execution metadata (grids, timings, seeds).
    """

    domain: str
    solver_name: str
    data: dict[str, Any]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class ObservableValue:
    """Measured physical observable with optional uncertainty and LaTeX macro.

    Attributes:
        name: Registered observable identifier (for example, ``"statphys.magnetization"``).
        value: Measured scalar or array value of the observable.
        units: Human-readable physical units (empty string if dimensionless).
        stderr: Optional statistical standard error (for example, from bootstrap resampling).
        autocorr_time: Optional integrated autocorrelation time for Monte Carlo estimates.
        latex_macro: Optional LaTeX macro snippet for direct inclusion in manuscripts.
    """

    name: str
    value: Any
    units: str = ""
    stderr: Any | None = None
    autocorr_time: float | None = None
    latex_macro: str | None = None


@dataclass(frozen=True)
class JournalStyle:
    """1:1 physical print geometry and typography settings for publication figures.

    Attributes:
        name: Style preset name (for example, ``"nature_single"`` or ``"aps_prl_single"``).
        width_mm: Target physical figure width in millimeters.
        font_size_pt: Base typography size in points at 1:1 print scale.
        palette: Ordered sequence of hex color codes used across curves and panels.
    """

    name: str
    width_mm: float
    font_size_pt: float
    palette: tuple[str, ...]


@dataclass(frozen=True)
class FigureArtifact:
    """Rendered vector figure bundle and post-render layout QC results.

    Attributes:
        pdf_path: Path to the publication-ready vector PDF file.
        svg_path: Path to the editable vector SVG file.
        preview_png: Path to the rasterized PNG preview for quick visual inspection.
        tex_macros_path: Optional path to exported LaTeX numerical macros.
        qc_passed: True if automated layout quality checks (overlap, clipping, bounds) passed.
        qc_issues: Human-readable descriptions of any detected layout issues.
    """

    pdf_path: Path
    svg_path: Path
    preview_png: Path
    tex_macros_path: Path | None
    qc_passed: bool
    qc_issues: tuple[str, ...] = ()


@dataclass(frozen=True)
class RunArtifact:
    """Immutable provenance record for a completed experiment run.

    Note:
        The attribute name ``data_h5_path`` is preserved for backward compatibility
        across existing recipes and tests; it points to either ``data.npz`` (default
        backend) or ``data.h5`` (when ``storage_backend="hdf5"`` is selected).
    """

    run_id: str
    git_commit: str
    spec_path: Path
    data_h5_path: Path
    audit: AuditReport
    observables: dict[str, ObservableValue]
    figures: tuple[FigureArtifact, ...] = ()


@dataclass(frozen=True)
class IterationDecision:
    """Keep/discard decision produced by closed-loop iterative optimization.

    Attributes:
        base_run_id: Identifier of the baseline run being compared against.
        candidate_run: Full artifact of the newly evaluated candidate run.
        accepted: True if the candidate passed its physics audit and improved the objective.
        objective_delta: Change in the target observable relative to the baseline run.
        reason: Plain-language explanation of why the candidate was accepted or rejected.
    """

    base_run_id: str
    candidate_run: RunArtifact
    accepted: bool
    objective_delta: float
    reason: str


class Solver(Protocol):
    """Protocol implemented by all domain numerical solvers."""

    name: str
    domain: str

    def validate_config(self, physics_cfg: dict[str, Any], grid_cfg: dict[str, Any]) -> None:
        """Validate physics and compute-profile parameters before running.

        Args:
            physics_cfg: Physical model parameters from the ``physics`` YAML block.
            grid_cfg: Discretization, sampling, and runtime settings from the selected
                ``compute_profiles`` YAML block.

        Raises:
            ValueError: If any parameter is missing, out of range, or physically invalid.
        """
        ...

    def run(
        self,
        physics_cfg: dict[str, Any],
        grid_cfg: dict[str, Any],
        seed: int,
        on_step: Callable[[int, dict[str, float]], None] | None = None,
    ) -> SimulationResult:
        """Execute a deterministic numerical simulation.

        Args:
            physics_cfg: Validated physical model parameters.
            grid_cfg: Validated discretization and sampling parameters.
            seed: Integer random seed used to guarantee bit-reproducible sampling.
            on_step: Optional progress callback invoked with ``(step_index, metrics)``.

        Returns:
            A ``SimulationResult`` containing raw numerical arrays and run metadata.
        """
        ...

    def audit(self, result: SimulationResult, thresholds: dict[str, float]) -> AuditReport:
        """Verify physical conservation laws and numerical convergence on a result.

        Args:
            result: The ``SimulationResult`` produced by :meth:`run`.
            thresholds: Allowed error bounds from the ``audit_thresholds`` YAML block.

        Returns:
            An ``AuditReport`` indicating pass/fail status and individual residuals.
        """
        ...


class Observable(Protocol):
    """Protocol for computing observables and error estimates from SimulationResult."""

    name: str
    domain: str

    def compute(self, result: SimulationResult, **params: Any) -> ObservableValue:
        """Compute one physical observable from a completed simulation.

        Args:
            result: The ``SimulationResult`` returned by a compatible solver.
            **params: Optional observable-specific parameters (such as bootstrap settings).

        Returns:
            An ``ObservableValue`` containing the measured quantity and optional uncertainty.
        """
        ...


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
    ) -> FigureArtifact:
        """Render a publication-grade figure bundle from one or more runs.

        Args:
            runs: Sequence of ``RunArtifact`` records (single run or parameter sweep).
            style: Target journal print width, font size, and color palette.
            out_dir: Output directory where PDF, SVG, PNG, and optional TeX files are saved.
            options: Optional recipe-specific rendering overrides from ``experiment.yaml``.

        Returns:
            A ``FigureArtifact`` containing output file paths and layout QC status.
        """
        ...


class ExperimentRunner(Protocol):
    """Protocol for single runs, parameter sweeps, and closed-loop iteration."""

    def run_single(self, spec_path: Path, profile: str = "paper_grade") -> RunArtifact:
        """Execute one experiment specification under the chosen compute profile.

        Args:
            spec_path: Path to a schema-valid ``experiment.yaml`` file.
            profile: Compute profile key defined under ``compute_profiles``.

        Returns:
            A persisted ``RunArtifact`` containing audit results and observables.
        """
        ...

    def run_sweep(self, spec_path: Path, max_workers: int = 4) -> Sequence[RunArtifact]:
        """Execute the Cartesian parameter sweep defined in an experiment spec.

        Args:
            spec_path: Path to a schema-valid ``experiment.yaml`` file with a ``sweep`` block.
            max_workers: Maximum number of concurrent worker processes or threads.

        Returns:
            Ordered sequence of ``RunArtifact`` objects matching each sweep point.
        """
        ...

    def iterate_step(
        self,
        base_run_id: str,
        config_patch: dict[str, Any],
        objective_name: str,
        maximize: bool = True,
    ) -> IterationDecision:
        """Evaluate a patched configuration against an existing baseline run.

        Args:
            base_run_id: Run ID of the baseline experiment stored in ``runs_dir``.
            config_patch: Nested dictionary of parameter overrides to apply.
            objective_name: Observable name used to score improvement.
            maximize: True if larger objective values are better; False to minimize.

        Returns:
            An ``IterationDecision`` recording whether the candidate was accepted.
        """
        ...
