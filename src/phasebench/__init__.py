"""PhaseBench: Closed-loop computational physics workbench."""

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
    "SimulationResult",
    "Solver",
]
__version__ = "0.1.0"
