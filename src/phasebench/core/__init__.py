"""Core interfaces and plugin registry for PhaseBench."""

from phasebench.core.contracts import (
    AuditReport,
    ExperimentRunner,
    FigureArtifact,
    FigureRecipe,
    IterationDecision,
    JournalStyle,
    Observable,
    ObservableValue,
    RunArtifact,
    SimulationResult,
    Solver,
)
from phasebench.core.registry import PluginRegistry
from phasebench.core.storage import (
    SUPPORTED_STORAGE_BACKENDS,
    infer_storage_backend,
    is_hdf5_available,
    load_run_data,
    save_run_data,
)

__all__ = [
    "AuditReport",
    "ExperimentRunner",
    "FigureArtifact",
    "FigureRecipe",
    "IterationDecision",
    "JournalStyle",
    "Observable",
    "ObservableValue",
    "PluginRegistry",
    "RunArtifact",
    "SUPPORTED_STORAGE_BACKENDS",
    "SimulationResult",
    "Solver",
    "infer_storage_backend",
    "is_hdf5_available",
    "load_run_data",
    "save_run_data",
]
