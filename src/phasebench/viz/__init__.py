"""Track C publication figure styling, post-render visual QC, and LaTeX macro export."""

from phasebench.viz.macros import export_tex_macros
from phasebench.viz.qc import inspect_figure
from phasebench.viz.styles import JOURNAL_STYLES, apply_journal_style, mm_to_inches

__all__ = [
    "JOURNAL_STYLES",
    "apply_journal_style",
    "export_tex_macros",
    "inspect_figure",
    "mm_to_inches",
]
