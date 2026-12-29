# AGENTS.md — Engineering & Maintainer Operating Contract

This document defines the working rules for both human maintainers and AI coding agents operating on PhaseBench.

## 1. Repository Principles

- **Default Language**: English for all repository files, comments, commit messages, PRs, and issues.
- **Tone & Clarity**: Objective, concise, and concrete. Avoid filler phrases, marketing superlatives, and vague abstractions.
- **Parallel Workstreams**: Organize work by decoupled tracks in `WORKSTREAMS.md` rather than serial phases so external contributors can work concurrently against frozen contracts.
- **Thin Core, Wide Plugins**: Keep `src/phasebench/core/` minimal and stable. Put domain physics in `src/phasebench/domains/`, plotting in `src/phasebench/viz/`, and interactive UI in `web/`.
- **Schema-First Contract**: `schemas/experiment.schema.json` is the single source of truth between the Web sandbox and Python execution engine. Any configuration field change must update the schema first.
- **Physics Verification First**: Numerical code is incomplete without an `audit()` check and an analytical or exact-reference test.

## 2. Visual & Publication Quality Standards

- **Visual-First Diagrams**: Replace prose-heavy boxes with self-explanatory scientific schematics (waveforms, residual plots, phase contours, structured cards).
- **1:1 Print Scale**: Publication figure recipes must lock real physical print dimensions (`width_mm`, `font_size_pt`) and restrained, colorblind-safe palettes.
- **Mandatory Post-Render Visual Audit**: Never ship a new architecture diagram or publication figure recipe without inspecting the rendered image for text overlap, border clipping, stubby arrows, or unbalanced whitespace (target: `0 FIX / 0 WARN`).

## 3. Hard Engineering Constraints

1. **No Unaudited Solvers**: Every `Solver` implementation must return a populated `AuditReport` with explicit residuals and thresholds.
2. **Reproducibility**: All stochastic solvers must accept an explicit integer `seed` and avoid hidden global RNG state.
3. **No Generated Artifacts in Git**: Do not commit large HDF5 outputs, temporary build files, or rendered binary caches unless explicitly designated as small golden fixtures.
4. **Clean Verification Before Push**: Run `ruff check` and `pytest` before committing. Never claim tests passed without running them.

## 4. Periodic Self-Audit & Rule Evolution

At every milestone (after completing a track deliverable or merging a batch of community PRs), maintainers and agents must perform a structured repository self-audit:

1. **Cleanliness**: Remove dead code, unused dependencies, stale TODOs, and redundant files.
2. **Elegance & Modularity**: Check whether any domain logic leaked into `core/` or whether duplicated utilities should be factored into a small shared helper.
3. **Readability & Visual Polish**: Inspect the rendered GitHub homepage, diagrams, docstrings, and error messages from a first-time contributor's perspective.
4. **Maintainability**: Verify CI runtime stays fast, tests remain deterministic, and track boundaries remain obvious.
5. **Rule Reflection**: If a rule in `AGENTS.md`, `CONTRIBUTING.md`, or `WORKSTREAMS.md` proved overly rigid, ambiguous, or missing a real failure mode, update it in the same milestone with a concise rationale in the commit message.
