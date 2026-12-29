"""Publication-grade figure styling, recipes, LaTeX macro export, and visual QC."""

from phasebench.viz.macros import export_tex_macros
from phasebench.viz.qc import inspect_figure
from phasebench.viz.recipes import (
    RECIPES,
    Ising2DOrderParamRecipe,
    JarzynskiWorkRecipe,
    Tunneling1DRecipe,
    get_recipe,
    resolve_style,
)
from phasebench.viz.styles import DEFAULT_PALETTE, JOURNAL_STYLES, apply_journal_style, mm_to_inches

__all__ = [
    "DEFAULT_PALETTE",
    "JOURNAL_STYLES",
    "RECIPES",
    "Ising2DOrderParamRecipe",
    "JarzynskiWorkRecipe",
    "Tunneling1DRecipe",
    "apply_journal_style",
    "export_tex_macros",
    "get_recipe",
    "inspect_figure",
    "mm_to_inches",
    "resolve_style",
]
