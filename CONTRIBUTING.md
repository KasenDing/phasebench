# Contributing to PhaseBench

Thank you for contributing to PhaseBench. This repository is built to stay clean, scientifically rigorous, and easy to extend across physics domains.

## Default Language

All code, documentation, commit messages, issues, and pull requests must be written in clear, concise **English**.

## Contribution Paths

To keep reviews fast and modular, contributions fall into four main categories:

1. **Domain Solvers & Observables (`src/phasebench/domains/<domain>/`)**
   - Implement the `Solver` and `Observable` protocols from `src/phasebench/core/contracts.py`.
   - Every solver must implement `audit()` to verify domain-appropriate physical invariants (for example, norm conservation, energy drift, or detailed balance).
   - Include at least one analytical benchmark test under `tests/analytical/` comparing numerical output against a known closed-form or exact reference value.

2. **Publication Figure Recipes (`src/phasebench/viz/`)**
   - Follow 1:1 physical print dimensions defined in `viz/styles/`.
   - Avoid overlapping text, clipped labels, or uncalibrated color scales.
   - Support deterministic regeneration from `RunArtifact` data without manual post-editing.

3. **Paper Reproductions (`reproductions/<slug>/`)**
   - Provide a self-contained `experiment.yaml`, a concise `README.md` citing the source paper, and expected observable values with tolerances.

4. **Interactive Presets & Documentation (`web/`, `docs/`)**
   - Presets exported from the web sandbox must validate cleanly against `schemas/experiment.schema.json`.

## Development Workflow

```bash
git clone https://github.com/<your-fork>/phasebench.git
cd phasebench
uv sync --extra dev
git checkout -b feat/short-descriptive-name
```

Before opening a pull request, run local checks:

```bash
uv run ruff check src tests
uv run pytest
```

## Pull Request Standards

- Keep pull requests focused on a single logical change.
- Do not modify core contracts in `src/phasebench/core/` when a domain plugin suffices.
- Use conventional commit prefixes (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`).
- Fill out the pull request checklist completely, including physical audit results for numerical changes.
