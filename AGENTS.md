# AGENTS.md — Engineering & Maintainer Operating Contract

This document defines the working rules for both human maintainers and AI coding agents operating on PhaseBench.

## 1. Repository Principles

- **Default Language**: English for all repository files, comments, commit messages, PRs, and issues.
- **Tone & Clarity**: Objective, concise, and concrete. Avoid filler phrases, marketing superlatives, and vague abstractions.
- **Thin Core, Wide Plugins**: Keep `src/phasebench/core/` minimal and stable. Put domain physics in `src/phasebench/domains/`, plotting in `src/phasebench/viz/`, and interactive UI in `web/`.
- **Schema-First Contract**: `schemas/experiment.schema.json` is the single source of truth between the Web sandbox and Python execution engine. Any configuration field change must update the schema first.
- **Physics Verification First**: Numerical code is incomplete without an `audit()` check and an analytical or exact-reference test.

## 2. Hard Engineering Constraints

1. **No Unaudited Solvers**: Every `Solver` implementation must return a populated `AuditReport` with explicit residuals and thresholds.
2. **Reproducibility**: All stochastic solvers must accept an explicit integer `seed` and avoid hidden global RNG state.
3. **Publication-Ready Visuals**: Figure recipes must use real print dimensions (`width_mm`, `font_size_pt`), colorblind-safe palettes, and readable typography at 1:1 scale.
4. **No Generated Artifacts in Git**: Do not commit large HDF5 outputs, temporary build files, or rendered binary caches unless explicitly designated as small golden fixtures.
5. **Clean Verification Before Push**: Run `ruff check` and `pytest` before committing. Never claim tests passed without running them.

## 3. Periodic Self-Audit & Rule Evolution

At every milestone (after adding a new domain, completing a major feature, or merging a batch of community PRs), maintainers and agents must perform a structured repository self-audit:

1. **Cleanliness**: Remove dead code, unused dependencies, stale TODOs, and redundant files.
2. **Elegance & Modularity**: Check whether any domain logic leaked into `core/` or whether duplicated utilities should be factored into a small shared helper.
3. **Readability & Visual Polish**: Review `README.md`, diagrams, docstrings, and error messages from a first-time contributor's perspective.
4. **Maintainability**: Verify CI runtime stays fast, tests remain deterministic, and plugin boundaries remain obvious.
5. **Rule Reflection**: If a rule in `AGENTS.md` or `CONTRIBUTING.md` proved overly rigid, ambiguous, or missing a real failure mode, update the rule in the same milestone with a concise rationale in the commit message.
