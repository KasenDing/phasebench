## Summary

Briefly describe what this PR adds or fixes, and which track (`Track A`–`Track E`) it belongs to.

## Verification Checklist

- [ ] `pytest` passes locally (including analytical benchmark tests for any solver change)
- [ ] `ruff check src tests` reports zero errors
- [ ] Any new or modified `experiment.yaml` passes `phasebench validate <spec>`
- [ ] Physical audit thresholds (`Solver.audit()`) are enforced and pass under `web_preview`
- [ ] Any new publication figure passes `src/phasebench/viz/qc.py` with zero overlap/clipping errors
