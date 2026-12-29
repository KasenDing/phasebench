# 1D Crooks Fluctuation Theorem & BAR Free-Energy Reproduction

Verifies the Crooks fluctuation theorem $\frac{P_F(W)}{P_R(-W)} = e^{\beta(W - \Delta F)}$ and estimates the equilibrium free-energy difference $\Delta F$ via the Bennett Acceptance Ratio (BAR) bidirectional estimator (`thermo.crooks_bar`).

## Run

```bash
# Validate against schemas/experiment.schema.json
phasebench validate reproductions/crooks_1d_bar/experiment.yaml

# Fast bidirectional ensemble check (N_F = N_R = 2,000 trajectories, <2s CPU)
phasebench run reproductions/crooks_1d_bar/experiment.yaml --profile web_preview

# Publication-grade ensemble (N_F = N_R = 15,000 trajectories)
phasebench run reproductions/crooks_1d_bar/experiment.yaml --profile paper_grade
```

## Physical Audit Gate

- **BAR free-energy error**: $|\Delta F_{\text{BAR}} - \Delta F_{\text{exact}}| \le 0.12$, where $\Delta F_{\text{exact}} = \frac{1}{2} k_B T \ln(k_{\text{final}} / k_{\text{init}}) = \ln 2 \approx 0.6931\,k_B T$ for $k_{\text{init}} = 1.0 \to k_{\text{final}} = 4.0$.
- **Finite-array check**: Both forward (`work_forward`) and reverse (`work_reverse`) work ensembles must be non-empty and contain only finite values.
