"""Publication-grade figure styling, recipes, LaTeX macro export, and visual QC."""

from phasebench.viz.macros import export_tex_macros
from phasebench.viz.qc import inspect_figure
from phasebench.viz.recipes import (
    RECIPES,
    BAOABEquipartitionRecipe,
    BrownianHeatEngineTradeoffRecipe,
    CrooksBARRecipe,
    FlashingRatchetTransportRecipe,
    GPE1DSolitonRecipe,
    Ising2DBinderCrossingRecipe,
    Ising2DOrderParamRecipe,
    Ising3DCriticalRecipe,
    JarzynskiWorkRecipe,
    KramersEscapeRecipe,
    LindbladQubitRecipe,
    Potts2DTransitionRecipe,
    SpinChainQPTRecipe,
    TDSE2DProbabilityRecipe,
    Tunneling1DRecipe,
    XY2DHelicityRecipe,
    get_recipe,
    resolve_style,
)
from phasebench.viz.styles import DEFAULT_PALETTE, JOURNAL_STYLES, apply_journal_style, mm_to_inches

__all__ = [
    "DEFAULT_PALETTE",
    "JOURNAL_STYLES",
    "RECIPES",
    "BAOABEquipartitionRecipe",
    "BrownianHeatEngineTradeoffRecipe",
    "CrooksBARRecipe",
    "FlashingRatchetTransportRecipe",
    "GPE1DSolitonRecipe",
    "Ising2DBinderCrossingRecipe",
    "Ising2DOrderParamRecipe",
    "Ising3DCriticalRecipe",
    "JarzynskiWorkRecipe",
    "KramersEscapeRecipe",
    "LindbladQubitRecipe",
    "Potts2DTransitionRecipe",
    "SpinChainQPTRecipe",
    "TDSE2DProbabilityRecipe",
    "Tunneling1DRecipe",
    "XY2DHelicityRecipe",
    "apply_journal_style",
    "export_tex_macros",
    "get_recipe",
    "inspect_figure",
    "mm_to_inches",
    "resolve_style",
]
