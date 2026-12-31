"""Default ExperimentRunner implementation with schema validation and JSONL ledger."""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import subprocess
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
from phasebench.domains.quantum.floquet_1d import (
    Floquet1DSolver,
    FloquetBandwidthObservable,
    FloquetMeanIPRObservable,
    FloquetReturnProbObservable,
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
from phasebench.domains.quantum.non_hermitian_skin_1d import (
    NonHermitianSkin1DSolver,
    SkinGBZBetaObservable,
    SkinMeanIPRObservable,
    SkinSpectralWindingObservable,
)
from phasebench.domains.quantum.chern_insulator_2d import (
    BulkGapObservable,
    ChernInsulator2DSolver,
    ChernNumberObservable,
    EdgeLocalizationWeightObservable,
)
from phasebench.domains.quantum.lindblad_rk4 import (
    FinalExcitedPopObservable,
    FinalPurityObservable,
    LindbladRK4Solver,
)
from phasebench.domains.quantum.tdse_1d import TDSE1DSolver, TransmissionCoeffObservable
from phasebench.domains.quantum.spin_chain_ed import (
    EntanglementEntropyObservable,
    GroundStateEnergyObservable,
    SpectralGapObservable,
    SpinChainEDSolver,
)
from phasebench.domains.quantum.tdse_2d import TDSE2DSolver, Transmission2DObservable
from phasebench.domains.statphys.ising_2d import Ising2DSolver, MagnetizationObservable
from phasebench.domains.statphys.ising_2d_wolff import (
    BinderCumulantObservable,
    Ising2DWolffSolver,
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
from phasebench.domains.statphys.swendsen_wang_2d import (
    SWAutocorrTimeObservable,
    SWFKSusceptibilityObservable,
    SWLargestClusterFracObservable,
    SwendsenWang2DSolver,
)
from phasebench.domains.statphys.wang_landau_ising_2d import (
    WLCvPeakObservable,
    WLDOSEntropySpanObservable,
    WLTPeakObservable,
    WangLandauIsing2DSolver,
)
from phasebench.domains.statphys.spin_glass_2d_pt import (
    EAOrderParameterObservable,
    PTSwapAcceptanceObservable,
    SGSusceptibilityObservable,
    SpinGlass2DPTSolver,
)
from phasebench.domains.statphys.xy_2d import HelicityModulusObservable, XY2DSolver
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
from phasebench.domains.thermo.langevin_baoab import (
    KineticTemperatureObservable,
    LangevinBAOABSolver,
)
from phasebench.domains.thermo.tur_ring_1d import (
    TUREffectiveDiffusivityObservable,
    TUREntropyProductionObservable,
    TURProductObservable,
    TURRing1DSolver,
)
from phasebench.domains.thermo.stochastic_resetting_1d import (
    ResettingCVObservable,
    ResettingMFPTObservable,
    ResettingNESSVarianceObservable,
    StochasticResetting1DSolver,
)
from phasebench.domains.thermo.abp_mips_2d import (
    ABPMIPS2DSolver,
    GiantNumberFluctExpObservable,
    MIPSDensityBimodalityObservable,
    SwimPressureObservable,
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _default_solvers() -> dict[str, Solver]:
    solvers: list[Solver] = [
        TDSE1DSolver(),
        TDSE2DSolver(),
        LindbladRK4Solver(),
        SpinChainEDSolver(),
        GPE1DSolver(),
        Floquet1DSolver(),
        GPE2DVortexSolver(),
        NonHermitianSkin1DSolver(),
        ChernInsulator2DSolver(),
        Ising2DSolver(),
        Ising2DWolffSolver(),
        Ising3DWolffSolver(),
        Potts2DWolffSolver(),
        XY2DSolver(),
        Percolation2DSolver(),
        SwendsenWang2DSolver(),
        WangLandauIsing2DSolver(),
        SpinGlass2DPTSolver(),
        LangevinJarzynski1DSolver(),
        CrooksBARSolver(),
        LangevinBAOABSolver(),
        KramersEscape1DSolver(),
        FlashingRatchet1DSolver(),
        BrownianHeatEngine1DSolver(),
        TURRing1DSolver(),
        StochasticResetting1DSolver(),
        ABPMIPS2DSolver(),
    ]
    return {solver.name: solver for solver in solvers}


def _default_observables() -> dict[str, Observable]:
    obs_list: list[Observable] = [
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
        GPE2DAngularMomentumObservable(),
        GPE2DVortexChargeObservable(),
        GPE2DVortexPrecessionObservable(),
        SkinMeanIPRObservable(),
        SkinGBZBetaObservable(),
        SkinSpectralWindingObservable(),
        ChernNumberObservable(),
        BulkGapObservable(),
        EdgeLocalizationWeightObservable(),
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
    ]
    return {obs.name: obs for obs in obs_list}


def _get_git_commit(cwd: Path) -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _make_run_id(experiment_id: str, spec: dict[str, Any], profile: str) -> str:
    canonical = json.dumps({"spec": spec, "profile": profile}, sort_keys=True, default=str)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:8]
    nonce = uuid.uuid4().hex[:6]
    return f"{experiment_id}-{digest}-{nonce}"


def _serialize_observable(obs: ObservableValue) -> dict[str, Any]:
    return asdict(obs)


def _deserialize_observable(raw: dict[str, Any]) -> ObservableValue:
    return ObservableValue(**raw)


def _to_float_scalar(value: Any, name: str) -> float:
    if isinstance(value, (int, float, np.number)) and not isinstance(value, bool):
        return float(value)
    raise TypeError(f"Observable {name!r} has non-scalar value: {value!r}")


def _set_nested(cfg: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    cursor = cfg
    for part in parts[:-1]:
        if part not in cursor or not isinstance(cursor[part], dict):
            cursor[part] = {}
        cursor = cursor[part]
    cursor[parts[-1]] = value


class DefaultExperimentRunner:
    """Validates experiment specs, runs solvers, persists NPZ/JSONL artifacts, and iterates."""

    def __init__(
        self,
        solvers: dict[str, Solver] | None = None,
        observables: dict[str, Observable] | None = None,
        schema_path: Path | None = None,
        runs_dir: Path | None = None,
    ) -> None:
        self._solvers = solvers if solvers is not None else _default_solvers()
        self._observables = observables if observables is not None else _default_observables()
        root = _repo_root()
        self._schema_path = schema_path or (root / "schemas" / "experiment.schema.json")
        self._runs_dir = runs_dir or (root / "runs")
        self._schema = json.loads(self._schema_path.read_text(encoding="utf-8"))

    @property
    def ledger_path(self) -> Path:
        return self._runs_dir / "ledger.jsonl"

    def _load_and_validate(self, spec_path: Path) -> dict[str, Any]:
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
    ) -> RunArtifact:
        run_dir = self._runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        data_path = run_dir / "data.npz"
        arrays: dict[str, Any] = {}
        for key, value in result_data.items():
            arrays[key] = np.asarray(value)
        np.savez_compressed(data_path, **arrays)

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
                name: _serialize_observable(obs) for name, obs in observables.items()
            },
        }
        (run_dir / "metadata.json").write_text(
            json.dumps(record, indent=2, default=str),
            encoding="utf-8",
        )
        self._runs_dir.mkdir(parents=True, exist_ok=True)
        with self.ledger_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=str) + "\n")
        return artifact

    def _load_ledger_entry(self, run_id: str) -> dict[str, Any]:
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
        thresholds = {k: float(v) for k, v in spec["audit_thresholds"].items()}

        solver.validate_config(physics_cfg, grid_cfg)
        result = solver.run(physics_cfg, grid_cfg, seed)
        audit = solver.audit(result, thresholds)

        computed_obs: dict[str, ObservableValue] = {}
        for item in spec.get("observables", []):
            if isinstance(item, str):
                obs_name = item
                obs_params: dict[str, Any] = {}
            else:
                obs_name = str(item["name"])
                obs_params = dict(item.get("params", {}))
            if obs_name not in self._observables:
                raise KeyError(f"Unknown observable: {obs_name!r}")
            computed_obs[obs_name] = self._observables[obs_name].compute(result, **obs_params)

        run_id = _make_run_id(str(spec["experiment_id"]), spec, profile)
        git_commit = _get_git_commit(spec_path.parent)
        return self._persist_run(
            run_id=run_id,
            spec_path=spec_path,
            spec=spec,
            profile=profile,
            git_commit=git_commit,
            result_data=result.data,
            audit=audit,
            observables=computed_obs,
        )

    def run_sweep(self, spec_path: Path, max_workers: int = 4) -> list[RunArtifact]:
        spec_path = Path(spec_path)
        base_spec = self._load_and_validate(spec_path)
        sweep_cfg = base_spec.get("sweep")
        if not isinstance(sweep_cfg, dict) or not sweep_cfg:
            return [self.run_single(spec_path)]

        keys = list(sweep_cfg.keys())
        value_lists = [list(sweep_cfg[k]) for k in keys]
        combos = list(itertools.product(*value_lists))
        self._runs_dir.mkdir(parents=True, exist_ok=True)
        sweep_specs_dir = self._runs_dir / "_sweep_specs"
        sweep_specs_dir.mkdir(parents=True, exist_ok=True)

        spec_paths: list[Path] = []
        for idx, combo in enumerate(combos):
            point_spec = copy.deepcopy(base_spec)
            point_spec.pop("sweep", None)
            point_spec["experiment_id"] = f"{base_spec['experiment_id']}_s{idx}"
            for key, val in zip(keys, combo, strict=True):
                _set_nested(point_spec, key, val)
            fname = f"{point_spec['experiment_id']}-{uuid.uuid4().hex[:6]}.yaml"
            point_path = sweep_specs_dir / fname
            point_path.write_text(yaml.safe_dump(point_spec, sort_keys=False), encoding="utf-8")
            spec_paths.append(point_path)

        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
            return list(pool.map(self.run_single, spec_paths))

    def iterate_step(
        self,
        base_run_id: str,
        config_patch: dict[str, Any],
        objective_name: str,
        maximize: bool = True,
    ) -> IterationDecision:
        base_entry = self._load_ledger_entry(base_run_id)
        base_spec = dict(base_entry["spec"])
        base_profile = str(base_entry.get("profile", "paper_grade"))
        base_observables = {
            name: _deserialize_observable(raw)
            for name, raw in base_entry.get("observables", {}).items()
        }
        if objective_name not in base_observables:
            raise KeyError(
                f"Objective {objective_name!r} missing from base run {base_run_id!r}"
            )
        base_val = _to_float_scalar(base_observables[objective_name].value, objective_name)

        candidate_spec = _deep_merge(base_spec, config_patch)
        self._runs_dir.mkdir(parents=True, exist_ok=True)
        cand_spec_path = self._runs_dir / f"candidate-{uuid.uuid4().hex[:8]}.yaml"
        cand_spec_path.write_text(yaml.safe_dump(candidate_spec, sort_keys=False), encoding="utf-8")

        candidate_run = self.run_single(cand_spec_path, profile=base_profile)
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

        cand_val = _to_float_scalar(candidate_run.observables[objective_name].value, objective_name)
        delta = cand_val - base_val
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
