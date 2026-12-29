# 1D Jarzynski Non-Equilibrium Work Reproduction

Verifies the Jarzynski equality $\langle e^{-\beta W} \rangle = e^{-\beta \Delta F}$ for an overdamped Brownian particle dragged by a translating harmonic optical trap (`thermo.langevin_jarzynski_1d`).

## Run

```bash
# Validate against schemas/experiment.schema.json
phasebench validate reproductions/jarzynski_1d_work/experiment.yaml

# Fast ensemble check (N = 3,000 trajectories)
phasebench run reproductions/jarzynski_1d_work/experiment.yaml --profile web_preview

# Publication-grade ensemble (N = 20,000 trajectories)
phasebench run reproductions/jarzynski_1d_work/experiment.yaml --profile paper_grade
```

## Physical Audit Gate

- **Jarzynski residual**: $|\langle e^{-\beta W} \rangle - e^{-\beta \Delta F_{\text{exact}}}| \le 0.12$, where $\Delta F_{\text{exact}} = \frac{1}{2} k_B T \ln(k_{\text{final}} / k_{\text{init}}) = 0$ for a pure translation protocol.
- **Second-law check**: Mean work satisfies $\langle W \rangle > \Delta F$ while rare negative-work trajectories ($W < \Delta F$) dominate the exponential average.
