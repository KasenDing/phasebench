---
name: phasebench
description: Validate experiment specs, execute audited PhaseBench simulations, inspect AuditReport residuals, and render 1:1 publication figures. Cross-host compatible with Claude Code, Codex, Cursor, and Gemini CLI.
---

# PhaseBench Agent Skill

Use this skill whenever working with `KasenDing/phasebench` experiment YAML specs, numerical solvers, audit gates, or publication figures.

## Canonical Contracts

- **Configuration schema**: `schemas/experiment.schema.json` (`schema_version: "1.0"`, `additionalProperties: false`)
- **Python protocols & artifacts**: `src/phasebench/core/contracts.py`
  - `Solver`: `validate_config(physics_cfg, grid_cfg)`, `run(physics_cfg, grid_cfg, seed, on_step=None) -> SimulationResult`, `audit(result, thresholds) -> AuditReport`
  - `AuditReport`: `passed: bool`, `residuals: dict[str, float]`, `thresholds: dict[str, float]`, `warnings: tuple[str, ...]`
  - `RunArtifact`: `run_id`, `git_commit`, `spec_path`, `data_h5_path`, `audit`, `observables`, `figures`
  - `FigureArtifact`: `pdf_path`, `svg_path`, `preview_png`, `tex_macros_path`, `qc_passed`, `qc_issues`
  - `ExperimentRunner`: `run_single(spec_path, profile="paper_grade")`, `run_sweep(spec_path, max_workers=4)`, `iterate_step(base_run_id, config_patch, objective_name, maximize=True)`

## Standard Workflow

1. **Validate the experiment spec against `schemas/experiment.schema.json`** before running any solver:
   ```bash
   python -c "
   import json, yaml, jsonschema
   schema = json.load(open('schemas/experiment.schema.json'))
   spec = yaml.safe_load(open('reproductions/<case>/experiment.yaml'))
   jsonschema.validate(instance=spec, schema=schema)
   print('VALID:', spec['experiment_id'])
   "
   ```
   Verify all required keys exist: `schema_version`, `experiment_id` (`^[a-z0-9][a-z0-9_-]{1,63}$`), `domain` (`quantum`|`statphys`|`thermo`), `solver`, `seed` (int >= 0), `physics`, `compute_profiles.paper_grade`, and positive-float `audit_thresholds`.

2. **Check domain plugin registration & profile selection**:
   - Use `compute_profiles.web_preview` only for fast exploratory checks.
   - Use `compute_profiles.paper_grade` for reported metrics, comparisons, and figures.
   - Pass an explicit integer `seed` for reproducibility; never rely on hidden global RNG state.

3. **Run the audited experiment & enforce the `AuditReport` gate**:
   - Execute `runner.run_single(spec_path, profile="paper_grade")` (or `run_sweep` for parameter grids).
   - Inspect `artifact.audit.passed`, every entry in `artifact.audit.residuals` vs. `artifact.audit.thresholds`, and any `artifact.audit.warnings`.
   - **Hard rule**: If `audit.passed` is `False`, do **not** report observables as verified or promote the run. Diagnose discretization (`dt`, grid resolution), boundary damping (CAP), or equilibration steps first.

4. **Render 1:1 publication figures & run visual QC**:
   - Use `FigureRecipe.render(runs, style, out_dir, options)` with real print geometry (`JournalStyle`: `aps_prl_single`, `aps_prl_double`, `nature_single`, `nature_double`).
   - Enable `export_tex_macros: true` when downstream LaTeX papers consume numerical values from `ObservableValue.latex_macro`.
   - Inspect `FigureArtifact.preview_png` and verify `qc_passed == True` (`0 FIX / 0 WARN`: no clipping, text overlap, or legend occlusion).

5. **Keep Git clean**:
   - Never commit generated HDF5 outputs, temporary render caches, or unverified scratch files.
   - Run `uv run ruff check` and `uv run pytest` before committing changes.

## Failure Modes & Guardrails

- **Schema drift**: Never add undeclared keys to `experiment.yaml`; update `schemas/experiment.schema.json` first.
- **Unphysical norm/energy drift**: Never loosen `audit_thresholds` to force `audit.passed = True`. Fix the numerical scheme or profile resolution instead.
- **Silent non-determinism**: Keep `seed` pinned across keep/discard comparisons.
