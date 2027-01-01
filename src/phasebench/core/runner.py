"""Default ExperimentRunner implementation with schema validation and JSONL ledger.

This module orchestrates the full lifecycle of a PhaseBench experiment:
  1. Load and validate an ``experiment.yaml`` specification against the v1.0 JSON Schema.
  2. Resolve the requested solver and observables from the built-in registries.
  3. Execute single runs, content-addressed resumable parameter sweeps, or closed-loop
     iterative optimization steps.
  4. Persist numerical arrays (``.npz`` or native ``.h5``), per-run ``metadata.json``,
     and append-only ``ledger.jsonl`` provenance records.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import subprocess
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np
import yaml

from phasebench.core.contracts import (
    AuditReport,
    IterationDecision,
    Observable,
    ObservableValue,
    RunArtifact,
    Solver,
)
from phasebench.core.storage import (
    ensure_storage_backend_available,
    infer_storage_backend,
    save_run_data,
)
from phasebench.domains.quantum.anderson_mbl_1d import (
    AndersonMBL1DSolver,
    MBLEntanglementEntropyObservable,
    MBLNeelImbalanceObservable,
    MBLSpacingRatioObservable,
)
from phasebench.domains.quantum.chern_insulator_2d import (
    BulkGapObservable,
    ChernInsulator2DSolver,
    ChernNumberObservable,
    EdgeLocalizationWeightObservable,
)
from phasebench.domains.quantum.floquet_1d import (
    Floquet1DSolver,
    FloquetBandwidthObservable,
    FloquetMeanIPRObservable,
    FloquetReturnProbObservable,
)
from phasebench.domains.quantum.floquet_lindblad_1d import (
    FloquetLiouvillianGapObservable,
    FloquetLindblad1DSolver,
    FloquetNESSCurrentObservable,
    FloquetNESSPurityObservable,
)
from phasebench.domains.quantum.gpe_1d import (
    GPE1DSolver,
    GPEEnergyObservable,
    GPESolitonFidelityObservable,
)
from phasebench.domains.quantum.gpe_2d_vortex import (
    GPE2DAngularMomentumObservable,
    GPE2DVortexChargeObservable,
    GPE2DVortexPrecessionObservable,
    GPE2DVortexSolver,
)
from phasebench.domains.quantum.kitaev_chain_1d import (
    KitaevChain1DSolver,
    KitaevEdgeWeightObservable,
    KitaevMajoranaSplittingObservable,
    KitaevZ2InvariantObservable,
)
from phasebench.domains.quantum.lindblad_rk4 import (
    FinalExcitedPopObservable,
    FinalPurityObservable,
    LindbladRK4Solver,
)
from phasebench.domains.quantum.non_hermitian_skin_1d import (
    NonHermitianSkin1DSolver,
    SkinGBZBetaObservable,
    SkinMeanIPRObservable,
    SkinSpectralWindingObservable,
)
from phasebench.domains.quantum.spin_chain_ed import (
    EntanglementEntropyObservable,
    GroundStateEnergyObservable,
    SpectralGapObservable,
    SpinChainEDSolver,
)
from phasebench.domains.quantum.tdse_1d import TDSE1DSolver, TransmissionCoeffObservable
from phasebench.domains.quantum.tdse_2d import TDSE2DSolver, Transmission2DObservable
from phasebench.domains.statphys.directed_percolation_1d import (
    DPDecayExponentObservable,
    DPStationaryDensityObservable,
    DPSurvivalProbObservable,
    DirectedPercolation1DSolver,
)
from phasebench.domains.statphys.ising_2d import Ising2DSolver, MagnetizationObservable
from phasebench.domains.statphys.ising_2d_wolff import (
    BinderCumulantObservable,
    Ising2DWolffSolver,
)
from phasebench.domains.statphys.kpz_1d_growth import (
    KPZ1DGrowthSolver,
    KPZGrowthExponentObservable,
    KPZHeightSkewnessObservable,
    KPZSaturationWidthObservable,
)
from phasebench.domains.statphys.ising_3d_wolff import (
    Ising3DWolffSolver,
    MagneticSusceptibilityObservable,
)
from phasebench.domains.statphys.percolation_2d import (
    Percolation2DSolver,
    PercolationMeanClusterSizeObservable,
    PercolationSpanningProbObservable,
    PercolationStrengthObservable,
)
from phasebench.domains.statphys.potts_2d_wolff import (
    Potts2DWolffSolver,
    PottsOrderParameterObservable,
    PottsSpecificHeatObservable,
)
from phasebench.domains.statphys.spin_glass_2d_pt import (
    EAOrderParameterObservable,
    PTSwapAcceptanceObservable,
    SGSusceptibilityObservable,
    SpinGlass2DPTSolver,
)
from phasebench.domains.statphys.swendsen_wang_2d import (
    SWAutocorrTimeObservable,
    SWFKSusceptibilityObservable,
    SWLargestClusterFracObservable,
    SwendsenWang2DSolver,
)
from phasebench.domains.statphys.tasep_1d import (
    TASEP1DSolver,
    TASEPBulkDensityObservable,
    TASEPCurrentObservable,
    TASEPDensityGradientObservable,
)
from phasebench.domains.statphys.wang_landau_ising_2d import (
    WLCvPeakObservable,
    WLDOSEntropySpanObservable,
    WLTPeakObservable,
    WangLandauIsing2DSolver,
)
from phasebench.domains.statphys.xy_2d import HelicityModulusObservable, XY2DSolver
from phasebench.domains.thermo.abp_mips_2d import (
    ABPMIPS2DSolver,
    GiantNumberFluctExpObservable,
    MIPSDensityBimodalityObservable,
    SwimPressureObservable,
)
from phasebench.domains.thermo.brownian_heat_engine import (
    BrownianHeatEngine1DSolver,
    HeatEngineEfficiencyObservable,
    HeatEngineEntropyProductionObservable,
    HeatEnginePowerObservable,
)
from phasebench.domains.thermo.crooks_bar import (
    CrooksBARSolver,
    CrooksFreeEnergyObservable,
)
from phasebench.domains.thermo.flashing_ratchet import (
    FlashingRatchet1DSolver,
    RatchetDriftVelocityObservable,
    RatchetStokesEfficiencyObservable,
)
from phasebench.domains.thermo.jarzynski_1d import (
    FreeEnergyObservable,
    LangevinJarzynski1DSolver,
)
from phasebench.domains.thermo.kramers_escape import (
    KramersEscape1DSolver,
    KramersEscapeRateObservable,
)
from phasebench.domains.thermo.kuramoto_noise_1d import (
    KuramotoCriticalCouplingObservable,
    KuramotoEntropyProductionObservable,
    KuramotoNoise1DSolver,
    KuramotoOrderParameterObservable,
)
from phasebench.domains.thermo.landauer_erasure_1d import (
    LandauerErasure1DSolver,
    LandauerErasureFidelityObservable,
    LandauerExcessDissipationObservable,
    LandauerMeanWorkObservable,
)
from phasebench.domains.thermo.langevin_baoab import (
    KineticTemperatureObservable,
    LangevinBAOABSolver,
)
from phasebench.domains.thermo.maxwell_demon_1d import (
    DemonExtractedWorkObservable,
    DemonInfoEfficiencyObservable,
    DemonMutualInfoObservable,
    MaxwellDemon1DSolver,
)
from phasebench.domains.thermo.stochastic_resetting_1d import (
    ResettingCVObservable,
    ResettingMFPTObservable,
    ResettingNESSVarianceObservable,
    StochasticResetting1DSolver,
)
from phasebench.domains.thermo.tur_ring_1d import (
    TUREffectiveDiffusivityObservable,
    TUREntropyProductionObservable,
    TURProductObservable,
    TURRing1DSolver,
)


def _repo_root() -> Path:
    """Return the root directory of the PhaseBench repository."""
    return Path(__file__).resolve().parents[3]


def _default_solvers() -> dict[str, Solver]:
    """Instantiate and index all 36 built-in physics solvers by registered name."""
    solvers: list[Solver] = [
        # Quantum Mechanics (12)
        TDSE1DSolver(),
        TDSE2DSolver(),
        LindbladRK4Solver(),
        SpinChainEDSolver(),
        GPE1DSolver(),
        Floquet1DSolver(),
        FloquetLindblad1DSolver(),
        GPE2DVortexSolver(),
        NonHermitianSkin1DSolver(),
        ChernInsulator2DSolver(),
        AndersonMBL1DSolver(),
        KitaevChain1DSolver(),
        # Statistical Physics (12)
        Ising2DSolver(),
        Ising2DWolffSolver(),
        Ising3DWolffSolver(),
        Potts2DWolffSolver(),
        XY2DSolver(),
        Percolation2DSolver(),
        SwendsenWang2DSolver(),
        WangLandauIsing2DSolver(),
        SpinGlass2DPTSolver(),
        TASEP1DSolver(),
        KPZ1DGrowthSolver(),
        DirectedPercolation1DSolver(),
        # Thermodynamics & Stochastic Dynamics (12)
        LangevinJarzynski1DSolver(),
        CrooksBARSolver(),
        LangevinBAOABSolver(),
        KramersEscape1DSolver(),
        FlashingRatchet1DSolver(),
        BrownianHeatEngine1DSolver(),
        TURRing1DSolver(),
        StochasticResetting1DSolver(),
        ABPMIPS2DSolver(),
        MaxwellDemon1DSolver(),
        KuramotoNoise1DSolver(),
        LandauerErasure1DSolver(),
    ]
    return {solver.name: solver for solver in solvers}


def _default_observables() -> dict[str, Observable]:
    """Instantiate and index all 84 built-in observables by registered name."""
    observables: list[Observable] = [
        # Quantum Mechanics
        TransmissionCoeffObservable(),
        Transmission2DObservable(),
        FinalExcitedPopObservable(),
        FinalPurityObservable(),
        GroundStateEnergyObservable(),
        SpectralGapObservable(),
        EntanglementEntropyObservable(),
        GPESolitonFidelityObservable(),
        GPEEnergyObservable(),
        FloquetBandwidthObservable(),
        FloquetReturnProbObservable(),
        FloquetMeanIPRObservable(),
        FloquetNESSCurrentObservable(),
        FloquetLiouvillianGapObservable(),
        FloquetNESSPurityObservable(),
        GPE2DAngularMomentumObservable(),
        GPE2DVortexChargeObservable(),
        GPE2DVortexPrecessionObservable(),
        SkinMeanIPRObservable(),
        SkinGBZBetaObservable(),
        SkinSpectralWindingObservable(),
        ChernNumberObservable(),
        BulkGapObservable(),
        EdgeLocalizationWeightObservable(),
        MBLSpacingRatioObservable(),
        MBLNeelImbalanceObservable(),
        MBLEntanglementEntropyObservable(),
        KitaevZ2InvariantObservable(),
        KitaevMajoranaSplittingObservable(),
        KitaevEdgeWeightObservable(),
        # Statistical Physics
        MagnetizationObservable(),
        BinderCumulantObservable(),
        MagneticSusceptibilityObservable(),
        PottsOrderParameterObservable(),
        PottsSpecificHeatObservable(),
        HelicityModulusObservable(),
        PercolationStrengthObservable(),
        PercolationSpanningProbObservable(),
        PercolationMeanClusterSizeObservable(),
        SWAutocorrTimeObservable(),
        SWFKSusceptibilityObservable(),
        SWLargestClusterFracObservable(),
        WLCvPeakObservable(),
        WLTPeakObservable(),
        WLDOSEntropySpanObservable(),
        EAOrderParameterObservable(),
        SGSusceptibilityObservable(),
        PTSwapAcceptanceObservable(),
        TASEPCurrentObservable(),
        TASEPBulkDensityObservable(),
        TASEPDensityGradientObservable(),
        KPZGrowthExponentObservable(),
        KPZSaturationWidthObservable(),
        KPZHeightSkewnessObservable(),
        DPStationaryDensityObservable(),
        DPDecayExponentObservable(),
        DPSurvivalProbObservable(),
        # Thermodynamics & Stochastic Dynamics
        FreeEnergyObservable(),
        CrooksFreeEnergyObservable(),
        KineticTemperatureObservable(),
        KramersEscapeRateObservable(),
        RatchetDriftVelocityObservable(),
        RatchetStokesEfficiencyObservable(),
        HeatEnginePowerObservable(),
        HeatEngineEfficiencyObservable(),
        HeatEngineEntropyProductionObservable(),
        TURProductObservable(),
        TUREffectiveDiffusivityObservable(),
        TUREntropyProductionObservable(),
        ResettingMFPTObservable(),
        ResettingCVObservable(),
        ResettingNESSVarianceObservable(),
        MIPSDensityBimodalityObservable(),
        SwimPressureObservable(),
        GiantNumberFluctExpObservable(),
        DemonExtractedWorkObservable(),
        DemonMutualInfoObservable(),
        DemonInfoEfficiencyObservable(),
        KuramotoOrderParameterObservable(),
        KuramotoCriticalCouplingObservable(),
        KuramotoEntropyProductionObservable(),
        LandauerMeanWorkObservable(),
        LandauerErasureFidelityObservable(),
        LandauerExcessDissipationObservable(),
    ]
    return {observable.name: observable for observable in observables}


def _get_git_commit(working_dir: Path) -> str:
    """Return the short Git commit hash for ``working_dir``, or ``"unknown"`` if unavailable."""
    try:
        completed_process = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=working_dir,
            capture_output=True,
            text=True,
            check=True,
        )
        return completed_process.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """Return a new dictionary obtained by recursively overlaying ``patch`` onto ``base``."""
    merged = copy.deepcopy(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def compute_spec_hash(spec: dict[str, Any], profile: str) -> str:
    """Compute a deterministic SHA-256 content hash for a single ``(spec, profile)`` run.

    Hashes only the computational payload (``solver``, ``physics``, selected
    ``compute_profiles`` grid, ``seed``, ``audit_thresholds``, and ``observables``)
    so sweep reordering, grid expansion, ``experiment_id`` renaming, or ``arxiv_doi``
    citation edits still reuse previously persisted ledger artifacts.
    """
    profiles = spec.get("compute_profiles") or {}
    if profile not in profiles:
        raise KeyError(f"Compute profile {profile!r} not found in spec")
    payload = {
        "solver": str(spec["solver"]),
        "physics": spec["physics"],
        "profile": str(profile),
        "grid": profiles[profile],
        "seed": int(spec["seed"]),
        "audit_thresholds": {
            key: float(value) for key, value in (spec.get("audit_thresholds") or {}).items()
        },
        "observables": spec.get("observables", []),
    }
    raw_seeds = spec.get("seeds")
    if isinstance(raw_seeds, list) and len(raw_seeds) > 0:
        payload["seeds"] = [int(s) for s in raw_seeds]
    canonical_json = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def _make_run_id(experiment_id: str, spec: dict[str, Any], profile: str) -> str:
    """Generate a unique, readable run ID combining experiment ID, content hash, and nonce."""
    digest = compute_spec_hash(spec, profile)[:8]
    nonce = uuid.uuid4().hex[:6]
    return f"{experiment_id}-{digest}-{nonce}"


def _artifact_from_record(entry: dict[str, Any]) -> RunArtifact:
    """Reconstruct a ``RunArtifact`` from a persisted ``ledger.jsonl`` or ``metadata.json`` dict."""
    raw_audit = entry["audit"]
    audit = AuditReport(
        passed=bool(raw_audit["passed"]),
        residuals=dict(raw_audit["residuals"]),
        thresholds=dict(raw_audit["thresholds"]),
        warnings=tuple(raw_audit.get("warnings", [])),
    )
    observables = {
        name: _deserialize_observable(raw_payload)
        for name, raw_payload in entry.get("observables", {}).items()
    }
    return RunArtifact(
        run_id=str(entry["run_id"]),
        git_commit=str(entry.get("git_commit", "unknown")),
        spec_path=Path(entry["spec_path"]),
        data_h5_path=Path(entry["data_path"]),
        audit=audit,
        observables=observables,
    )


def _serialize_observable(observable: ObservableValue) -> dict[str, Any]:
    """Convert an ``ObservableValue`` dataclass into a plain JSON-serializable dict."""
    return asdict(observable)


def _deserialize_observable(raw: dict[str, Any]) -> ObservableValue:
    """Reconstruct an ``ObservableValue`` dataclass from a serialized dictionary."""
    return ObservableValue(**raw)


def _to_float_scalar(value: Any, name: str) -> float:
    """Validate that an observable value is a numeric scalar (excluding bool) and cast to float."""
    if isinstance(value, (int, float, np.number)) and not isinstance(value, bool):
        return float(value)
    raise TypeError(f"Observable {name!r} has non-scalar value: {value!r}")


def _set_nested(config: dict[str, Any], dotted_key: str, value: Any) -> None:
    """Assign ``value`` inside a nested dictionary using a dotted path like ``'physics.J'``."""
    parts = dotted_key.split(".")
    cursor = config
    for part in parts[:-1]:
        if part not in cursor or not isinstance(cursor[part], dict):
            cursor[part] = {}
        cursor = cursor[part]
    cursor[parts[-1]] = value


def _is_scalar_number(value: Any) -> bool:
    """Return True if ``value`` is a real numeric scalar (excluding bool)."""
    return isinstance(value, (int, float, np.number)) and not isinstance(value, bool)


def _bootstrap_mean_ci95(
    values: list[float],
    rng_seed: int,
    n_resamples: int = 2000,
) -> tuple[float, float]:
    """Compute a deterministic percentile bootstrap 95% confidence interval for the mean."""
    if len(values) <= 1:
        val = float(values[0])
        return val, val
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(rng_seed)
    indices = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = np.mean(arr[indices], axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def _aggregate_ensemble_audits(
    seed_audits: list[tuple[int, AuditReport]],
) -> AuditReport:
    """Aggregate per-seed AuditReports using all-pass gating and worst-case residuals."""
    passed = all(audit.passed for _seed, audit in seed_audits)
    all_residual_keys = sorted(
        {key for _seed, audit in seed_audits for key in audit.residuals.keys()}
    )
    residuals: dict[str, float] = {}
    for key in all_residual_keys:
        vals = [float(audit.residuals[key]) for _seed, audit in seed_audits if key in audit.residuals]
        residuals[key] = max(vals)

    thresholds: dict[str, float] = {}
    for _seed, audit in seed_audits:
        for key, val in audit.thresholds.items():
            thresholds.setdefault(key, float(val))

    warnings: list[str] = []
    seen_warnings: set[str] = set()
    for seed_val, audit in seed_audits:
        for warning in audit.warnings:
            tagged = f"[seed={seed_val}] {warning}" if len(seed_audits) > 1 else warning
            if tagged not in seen_warnings:
                seen_warnings.add(tagged)
                warnings.append(tagged)

    return AuditReport(
        passed=passed,
        residuals=residuals,
        thresholds=thresholds,
        warnings=tuple(warnings),
    )


def _aggregate_ensemble_observables(
    seed_observables: list[tuple[int, dict[str, ObservableValue]]],
    bootstrap_seed: int,
) -> tuple[dict[str, ObservableValue], dict[str, dict[str, Any]]]:
    """Aggregate scalar observables across seeds with sample std, SEM, and bootstrap 95% CI."""
    if not seed_observables:
        return {}, {}

    first_seed, first_obs_map = seed_observables[0]
    _ = first_seed
    aggregated: dict[str, ObservableValue] = {}
    ensemble_stats: dict[str, dict[str, Any]] = {}

    for idx, obs_name in enumerate(first_obs_map.keys()):
        first_val = first_obs_map[obs_name]
        per_seed_entries = [
            (seed_val, obs_map[obs_name])
            for seed_val, obs_map in seed_observables
            if obs_name in obs_map
        ]
        if all(_is_scalar_number(obs.value) for _s, obs in per_seed_entries):
            scalar_vals = [float(obs.value) for _s, obs in per_seed_entries]
            arr = np.asarray(scalar_vals, dtype=np.float64)
            mean = float(np.mean(arr))
            if len(arr) > 1:
                std = float(np.std(arr, ddof=1))
                stderr = float(std / np.sqrt(len(arr)))
            else:
                std = 0.0
                stderr = (
                    float(first_val.stderr)
                    if _is_scalar_number(first_val.stderr)
                    else 0.0
                )
            ci_low, ci_high = _bootstrap_mean_ci95(
                scalar_vals,
                rng_seed=int(bootstrap_seed) + idx * 1009 + 17,
            )
            aggregated[obs_name] = ObservableValue(
                name=first_val.name,
                value=mean,
                units=first_val.units,
                stderr=stderr,
                autocorr_time=first_val.autocorr_time,
                latex_macro=first_val.latex_macro,
            )
            ensemble_stats[obs_name] = {
                "mean": mean,
                "std": std,
                "stderr": stderr,
                "ci95_low": ci_low,
                "ci95_high": ci_high,
                "per_seed": {
                    str(seed_val): float(obs.value)
                    for seed_val, obs in per_seed_entries
                },
            }
        else:
            # Non-scalar observables retain the representative first-seed value.
            aggregated[obs_name] = first_val

    return aggregated, ensemble_stats


class DefaultExperimentRunner:
    """Validates experiment specs, runs solvers, persists NPZ/HDF5 + JSONL artifacts, and iterates."""

    def __init__(
        self,
        solvers: dict[str, Solver] | None = None,
        observables: dict[str, Observable] | None = None,
        schema_path: Path | None = None,
        runs_dir: Path | None = None,
        storage_backend: str = "npz",
    ) -> None:
        """Initialize the runner with optional custom registries, output directory, and storage backend.

        Args:
            solvers: Optional custom mapping of solver names to ``Solver`` instances.
            observables: Optional custom mapping of observable names to ``Observable`` instances.
            schema_path: Optional override path to ``experiment.schema.json``.
            runs_dir: Output directory where per-run folders and ``ledger.jsonl`` are written.
            storage_backend: Array storage format, either ``"npz"`` (default) or ``"hdf5"``.
        """
        self._storage_backend = ensure_storage_backend_available(storage_backend)
        self._solvers = solvers if solvers is not None else _default_solvers()
        self._observables = observables if observables is not None else _default_observables()
        repo_root = _repo_root()
        self._schema_path = schema_path or (repo_root / "schemas" / "experiment.schema.json")
        self._runs_dir = runs_dir or (repo_root / "runs")
        self._schema = json.loads(self._schema_path.read_text(encoding="utf-8"))
        self._ledger_lock = threading.Lock()
        self.last_sweep_stats: dict[str, int] = {"total": 0, "cached": 0, "executed": 0}

    @property
    def storage_backend(self) -> str:
        """Return the active array storage backend (``"npz"`` or ``"hdf5"``)."""
        return self._storage_backend

    @property
    def ledger_path(self) -> Path:
        """Return the path to the append-only ``ledger.jsonl`` provenance log."""
        return self._runs_dir / "ledger.jsonl"

    def _load_and_validate(self, spec_path: Path) -> dict[str, Any]:
        """Read a YAML specification file and validate it against the JSON Schema."""
        spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
        if not isinstance(spec, dict):
            raise ValueError(f"Experiment spec must be a mapping: {spec_path}")
        jsonschema.validate(instance=spec, schema=self._schema)
        return spec

    def _persist_run(
        self,
        run_id: str,
        spec_path: Path,
        spec: dict[str, Any],
        profile: str,
        git_commit: str,
        result_data: dict[str, Any],
        audit: AuditReport,
        observables: dict[str, ObservableValue],
        ensemble: dict[str, Any] | None = None,
    ) -> RunArtifact:
        """Save simulation arrays, ``metadata.json``, and a thread-safe ``ledger.jsonl`` entry."""
        run_dir = self._runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        content_hash = compute_spec_hash(spec, profile)
        data_path = save_run_data(
            run_dir,
            result_data,
            backend=self._storage_backend,
            metadata={
                "run_id": run_id,
                "content_hash": content_hash,
                "experiment_id": spec.get("experiment_id"),
                "solver": spec.get("solver"),
                "profile": profile,
                "git_commit": git_commit,
                "arxiv_doi": spec.get("arxiv_doi"),
            },
        )

        artifact = RunArtifact(
            run_id=run_id,
            git_commit=git_commit,
            spec_path=spec_path.resolve(),
            data_h5_path=data_path.resolve(),
            audit=audit,
            observables=observables,
        )

        record = {
            "run_id": artifact.run_id,
            "content_hash": content_hash,
            "storage_backend": self._storage_backend,
            "arxiv_doi": spec.get("arxiv_doi"),
            "git_commit": artifact.git_commit,
            "spec_path": str(artifact.spec_path),
            "data_path": str(artifact.data_h5_path),
            "profile": profile,
            "spec": spec,
            "audit": {
                "passed": audit.passed,
                "residuals": audit.residuals,
                "thresholds": audit.thresholds,
                "warnings": list(audit.warnings),
            },
            "observables": {
                name: _serialize_observable(observable)
                for name, observable in observables.items()
            },
        }
        if ensemble is not None:
            record["ensemble"] = ensemble
        (run_dir / "metadata.json").write_text(
            json.dumps(record, indent=2, default=str),
            encoding="utf-8",
        )
        # Serialize concurrent sweep appends so JSONL lines never interleave.
        with self._ledger_lock:
            self._runs_dir.mkdir(parents=True, exist_ok=True)
            with self.ledger_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, default=str) + "\n")
        return artifact

    def _build_ledger_cache(
        self,
        require_audit_pass: bool = True,
        storage_backend: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Index valid, on-disk ledger entries matching the target storage backend.

        A cached record is only eligible for reuse if its persisted data file still
        exists on disk, matches the requested storage backend (``.npz`` vs ``.h5``),
        and passed its physics audit (when ``require_audit_pass`` is True).
        """
        if not self.ledger_path.exists():
            return {}
        target_backend = storage_backend if storage_backend is not None else self._storage_backend
        with self._ledger_lock:
            lines = self.ledger_path.read_text(encoding="utf-8").splitlines()

        cache: dict[str, dict[str, Any]] = {}
        for line in lines:
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue

            data_path_raw = entry.get("data_path")
            if not data_path_raw or not Path(data_path_raw).is_file():
                continue

            entry_backend = entry.get("storage_backend")
            if not isinstance(entry_backend, str) or not entry_backend:
                try:
                    entry_backend = infer_storage_backend(data_path_raw)
                except ValueError:
                    continue
            if target_backend and entry_backend != target_backend:
                continue

            if require_audit_pass and not bool((entry.get("audit") or {}).get("passed", False)):
                continue

            # Support older ledger records that did not persist content_hash explicitly.
            content_hash = entry.get("content_hash")
            if not isinstance(content_hash, str) or not content_hash:
                entry_spec = entry.get("spec")
                if not isinstance(entry_spec, dict):
                    continue
                try:
                    content_hash = compute_spec_hash(
                        entry_spec,
                        str(entry.get("profile", "paper_grade")),
                    )
                except (KeyError, TypeError, ValueError):
                    continue
            cache[content_hash] = entry
        return cache

    def _load_ledger_entry(self, run_id: str) -> dict[str, Any]:
        """Look up a single historical run record by ``run_id`` from ``ledger.jsonl``."""
        if not self.ledger_path.exists():
            raise KeyError(f"Ledger not found; unknown base_run_id: {run_id!r}")
        for line in self.ledger_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            if entry.get("run_id") == run_id:
                return entry
        raise KeyError(f"Run ID not found in ledger: {run_id!r}")

    def run_single(self, spec_path: Path, profile: str = "paper_grade") -> RunArtifact:
        """Validate, run, audit, and persist a single experiment specification.

        Args:
            spec_path: Path to a schema-valid ``experiment.yaml`` file.
            profile: Compute profile key defined under ``compute_profiles``.

        Returns:
            Persisted ``RunArtifact`` with audit results and computed observables.
        """
        spec_path = Path(spec_path)
        spec = self._load_and_validate(spec_path)
        solver_name = str(spec["solver"])
        if solver_name not in self._solvers:
            raise KeyError(f"Unknown solver: {solver_name!r}")
        solver = self._solvers[solver_name]

        profiles = spec["compute_profiles"]
        if profile not in profiles:
            raise KeyError(f"Compute profile {profile!r} not found in spec {spec_path}")

        physics_cfg = dict(spec["physics"])
        grid_cfg = dict(profiles[profile])
        seed = int(spec["seed"])
        thresholds = {key: float(value) for key, value in spec["audit_thresholds"].items()}

        solver.validate_config(physics_cfg, grid_cfg)
        observable_specs: list[tuple[str, dict[str, Any]]] = []
        for item in spec.get("observables", []):
            if isinstance(item, str):
                observable_name = item
                observable_params: dict[str, Any] = {}
            else:
                observable_name = str(item["name"])
                observable_params = dict(item.get("params", {}))
            if observable_name not in self._observables:
                raise KeyError(f"Unknown observable: {observable_name!r}")
            observable_specs.append((observable_name, observable_params))

        raw_seeds = spec.get("seeds")
        ensemble_payload: dict[str, Any] | None = None
        if isinstance(raw_seeds, list) and len(raw_seeds) > 0:
            seed_list = [int(s) for s in raw_seeds]
            seed_audits: list[tuple[int, AuditReport]] = []
            seed_observables: list[tuple[int, dict[str, ObservableValue]]] = []
            representative_data: dict[str, Any] | None = None

            for run_seed in seed_list:
                seed_result = solver.run(physics_cfg, grid_cfg, run_seed)
                if representative_data is None:
                    representative_data = seed_result.data
                seed_audit = solver.audit(seed_result, thresholds)
                seed_audits.append((run_seed, seed_audit))
                obs_map = {
                    obs_name: self._observables[obs_name].compute(seed_result, **obs_params)
                    for obs_name, obs_params in observable_specs
                }
                seed_observables.append((run_seed, obs_map))

            audit = _aggregate_ensemble_audits(seed_audits)
            computed_observables, obs_stats = _aggregate_ensemble_observables(
                seed_observables,
                bootstrap_seed=seed,
            )
            result_data = representative_data if representative_data is not None else {}
            ensemble_payload = {
                "seeds": seed_list,
                "n_seeds": len(seed_list),
                "bootstrap_seed": seed,
                "per_seed_audit_passed": {
                    str(run_seed): bool(seed_audit.passed)
                    for run_seed, seed_audit in seed_audits
                },
                "observables": obs_stats,
            }
        else:
            result = solver.run(physics_cfg, grid_cfg, seed)
            audit = solver.audit(result, thresholds)
            computed_observables = {
                obs_name: self._observables[obs_name].compute(result, **obs_params)
                for obs_name, obs_params in observable_specs
            }
            result_data = result.data

        run_id = _make_run_id(str(spec["experiment_id"]), spec, profile)
        git_commit = _get_git_commit(spec_path.parent)
        return self._persist_run(
            run_id=run_id,
            spec_path=spec_path,
            spec=spec,
            profile=profile,
            git_commit=git_commit,
            result_data=result_data,
            audit=audit,
            observables=computed_observables,
            ensemble=ensemble_payload,
        )

    def run_sweep(
        self,
        spec_path: Path,
        max_workers: int = 4,
        *,
        profile: str = "paper_grade",
        resume: bool = True,
        require_audit_pass: bool = True,
    ) -> list[RunArtifact]:
        """Execute a Cartesian parameter sweep with optional content-addressed cache reuse.

        Args:
            spec_path: Path to an ``experiment.yaml`` file (with or without a ``sweep`` block).
            max_workers: Maximum number of worker threads used to run uncached sweep points.
            profile: Compute profile key defined under ``compute_profiles``.
            resume: When True, reuse matching on-disk ledger entries instead of recomputing.
            require_audit_pass: When True, only reuse cached entries whose audit passed.

        Returns:
            List of ``RunArtifact`` instances aligned with the Cartesian product order.
        """
        spec_path = Path(spec_path)
        base_spec = self._load_and_validate(spec_path)
        cache = (
            self._build_ledger_cache(require_audit_pass=require_audit_pass)
            if resume
            else {}
        )
        sweep_cfg = base_spec.get("sweep")
        if not isinstance(sweep_cfg, dict) or not sweep_cfg:
            point_hash = compute_spec_hash(base_spec, profile)
            if point_hash in cache:
                self.last_sweep_stats = {"total": 1, "cached": 1, "executed": 0}
                return [_artifact_from_record(cache[point_hash])]
            artifact = self.run_single(spec_path, profile=profile)
            self.last_sweep_stats = {"total": 1, "cached": 0, "executed": 1}
            return [artifact]

        sweep_keys = list(sweep_cfg.keys())
        value_lists = [list(sweep_cfg[key]) for key in sweep_keys]
        combinations = list(itertools.product(*value_lists))
        self._runs_dir.mkdir(parents=True, exist_ok=True)
        sweep_specs_dir = self._runs_dir / "_sweep_specs"
        sweep_specs_dir.mkdir(parents=True, exist_ok=True)

        slot_hashes: list[str] = []
        resolved: dict[str, RunArtifact] = {}
        pending_paths: dict[str, Path] = {}

        # Deduplicate sweep points by content hash so identical points execute at most once.
        for index, combination in enumerate(combinations):
            point_spec = copy.deepcopy(base_spec)
            point_spec.pop("sweep", None)
            point_spec["experiment_id"] = f"{base_spec['experiment_id']}_s{index}"
            for key, value in zip(sweep_keys, combination, strict=True):
                _set_nested(point_spec, key, value)
            point_hash = compute_spec_hash(point_spec, profile)
            slot_hashes.append(point_hash)

            if point_hash in resolved or point_hash in pending_paths:
                continue
            if point_hash in cache:
                resolved[point_hash] = _artifact_from_record(cache[point_hash])
                continue

            filename = f"{point_spec['experiment_id']}-{point_hash[:8]}-{uuid.uuid4().hex[:6]}.yaml"
            point_path = sweep_specs_dir / filename
            point_path.write_text(yaml.safe_dump(point_spec, sort_keys=False), encoding="utf-8")
            pending_paths[point_hash] = point_path

        executed_count = len(pending_paths)
        if pending_paths:
            pending_items = list(pending_paths.items())
            with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
                computed_artifacts = list(
                    pool.map(
                        lambda item: self.run_single(item[1], profile=profile),
                        pending_items,
                    )
                )
            for (point_hash, _path), artifact in zip(pending_items, computed_artifacts, strict=True):
                resolved[point_hash] = artifact

        total_count = len(combinations)
        self.last_sweep_stats = {
            "total": total_count,
            "cached": total_count - executed_count,
            "executed": executed_count,
        }
        return [resolved[point_hash] for point_hash in slot_hashes]

    def iterate_step(
        self,
        base_run_id: str,
        config_patch: dict[str, Any],
        objective_name: str,
        maximize: bool = True,
    ) -> IterationDecision:
        """Apply a configuration patch to a baseline run and make an audit-gated keep/discard decision.

        Args:
            base_run_id: Run ID of an existing ledger entry used as the baseline.
            config_patch: Nested dictionary of parameter overrides to apply.
            objective_name: Scalar observable name used to measure improvement.
            maximize: True if larger objective values are better; False to minimize.

        Returns:
            An ``IterationDecision`` describing whether the candidate was accepted.
        """
        base_entry = self._load_ledger_entry(base_run_id)
        base_spec = dict(base_entry["spec"])
        base_profile = str(base_entry.get("profile", "paper_grade"))
        base_observables = {
            name: _deserialize_observable(raw_payload)
            for name, raw_payload in base_entry.get("observables", {}).items()
        }
        if objective_name not in base_observables:
            raise KeyError(
                f"Objective {objective_name!r} missing from base run {base_run_id!r}"
            )
        base_value = _to_float_scalar(base_observables[objective_name].value, objective_name)

        candidate_spec = _deep_merge(base_spec, config_patch)
        self._runs_dir.mkdir(parents=True, exist_ok=True)
        candidate_spec_path = self._runs_dir / f"candidate-{uuid.uuid4().hex[:8]}.yaml"
        candidate_spec_path.write_text(
            yaml.safe_dump(candidate_spec, sort_keys=False),
            encoding="utf-8",
        )

        candidate_run = self.run_single(candidate_spec_path, profile=base_profile)
        # Never accept a candidate that violates physical conservation or convergence audits.
        if not candidate_run.audit.passed:
            return IterationDecision(
                base_run_id=base_run_id,
                candidate_run=candidate_run,
                accepted=False,
                objective_delta=0.0,
                reason=f"Candidate failed audit: {'; '.join(candidate_run.audit.warnings)}",
            )

        if objective_name not in candidate_run.observables:
            return IterationDecision(
                base_run_id=base_run_id,
                candidate_run=candidate_run,
                accepted=False,
                objective_delta=0.0,
                reason=f"Objective {objective_name!r} missing from candidate run",
            )

        candidate_value = _to_float_scalar(
            candidate_run.observables[objective_name].value,
            objective_name,
        )
        delta = candidate_value - base_value
        improved = delta > 0.0 if maximize else delta < 0.0
        direction = "increased" if maximize else "decreased"
        reason = (
            f"Audit passed and {objective_name} {direction} (delta={delta:.4e})"
            if improved
            else f"Audit passed but {objective_name} did not improve (delta={delta:.4e})"
        )
        return IterationDecision(
            base_run_id=base_run_id,
            candidate_run=candidate_run,
            accepted=improved,
            objective_delta=delta,
            reason=reason,
        )
