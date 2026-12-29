# PhaseBench AutoResearch Iteration Program (`program.md`)

A closed-loop protocol for autonomous and human-in-the-loop computational physics iteration against `schemas/experiment.schema.json` and `AuditReport`.

## 1. Setup & Fixed Compute Budget

- **Target spec**: `reproductions/<case>/experiment.yaml`
- **Baseline commit**: Record `git rev-parse --short HEAD` before iteration `0`.
- **Compute profile**: Pin a fixed budget per trial (e.g., `compute_profiles.paper_grade`, max wall-clock seconds, fixed `seed`).
- **Primary objective**: One named observable from `experiment.yaml` (e.g., `quantum.transmission_coeff`, `statphys.magnetization`, `thermo.jarzynski_free_energy`) with explicit direction (`maximize` or `minimize`, or minimize `|observable - analytical_ref|`).
- **Hard gate**: `run.audit.passed == True` with **unchanged** `audit_thresholds`. Never relax thresholds to pass a candidate.

## 2. Allowed Edit Surface

Per iteration (`ExperimentRunner.iterate_step`), modify **at most one** hypothesis-driven variable or compact block:
- Physical control parameters under `physics` (e.g., `barrier_width`, `k0`, `barrier_height`)
- Numerical discretization under `compute_profiles` (only when tightening accuracy or diagnosing an audit failure)
- Never edit `schemas/experiment.schema.json`, `audit_thresholds`, or analytical reference assertions during an optimization loop.

## 3. Iteration Loop

Repeat until the iteration budget `N_max` is exhausted or the stopping criterion is met:

1. **Propose**: State a single testable physics hypothesis and the exact `config_patch`.
2. **Validate**: Verify the patched spec against `schemas/experiment.schema.json`.
3. **Execute**: Call `runner.iterate_step(base_run_id, config_patch, objective_name, maximize=...)` under the fixed compute budget.
4. **Gate**:
   - If `candidate_run.audit.passed` is `False` -> **DISCARD** immediately (`reason: audit_failed`), log the failing residual and threshold.
   - If `objective_delta` does not improve beyond numerical noise (`stderr` or tolerance) -> **DISCARD** (`reason: no_improvement`).
   - Otherwise -> **KEEP**, promote `candidate_run.run_id` as the new `base_run_id`.
5. **Log**: Append one row to the ledger below (never rewrite or delete discarded rows).

## 4. Keep / Discard Ledger

| Iter | Run ID | Base ID | Patch Summary | Objective | Delta vs. Base | `audit.passed` | Worst Residual / Threshold | Decision | Reason |
| ---: | :--- | :--- | :--- | ---: | ---: | :---: | :--- | :---: | :--- |
| 0 | `baseline` | — | Initial spec | `TBD` | `0.0` | `true` | `max_norm_error: TBD` | `KEEP` | Baseline anchor |
| 1 | `iter_01` | `baseline` | `physics.<param>=<val>` | `TBD` | `TBD` | `true/false` | `key: val / thr` | `KEEP/DISCARD` | Concise rationale |

## 5. Stop Conditions & Final Verification

Stop the loop when any of the following holds:
- Target observable matches the analytical or paper reference within tolerance.
- `K` consecutive iterations are discarded (default `K = 5`).
- Wall-clock or iteration budget is reached.

Before finalizing:
1. Render the final figure from the winning `base_run_id` with `export_tex_macros: true`.
2. Verify `FigureArtifact.qc_passed == True` (`0 FIX / 0 WARN`).
3. Confirm no temporary artifacts remain untracked in Git.
