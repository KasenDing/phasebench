# 2D Ising Phase Transition Reproduction

Reproduces spontaneous magnetization $\langle |M| \rangle(T)$ across the Onsager critical point $T_c / J = 2 / \ln(1 + \sqrt{2}) \approx 2.2692$ on a periodic square lattice using vectorized checkerboard Metropolis updates (`statphys.ising_2d_mc`).

## Run

```bash
# Validate against schemas/experiment.schema.json
phasebench validate reproductions/ising_2d_phase_transition/experiment.yaml

# Fast single-temperature audit (T = 2.0 J, L = 16)
phasebench run reproductions/ising_2d_phase_transition/experiment.yaml --profile web_preview

# Temperature sweep across T_c
phasebench run reproductions/ising_2d_phase_transition/experiment.yaml --sweep --max-workers 4
```

## Physical Audit Gate

- **Thermalization drift**: Relative energy difference between the first and second halves of the post-thermalization sample window must satisfy $\Delta E / |\bar{E}| \le 0.08$.
- **Analytical benchmark**: At $T = 2.0\,J$ ($L \ge 16$), Onsager's exact spontaneous magnetization is $M_{\text{exact}} = [1 - \sinh^{-4}(2J/T)]^{1/8} \approx 0.9113$.
