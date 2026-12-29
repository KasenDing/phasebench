# Reproduction: 1D Quantum Wavepacket Tunneling

First reproducible benchmark case study for PhaseBench (`Track E`), driven strictly by `experiment.yaml` and executed end-to-end by `DefaultExperimentRunner` + `quantum.tdse_1d_split_step`.

## Physical System

A normalized 1D Gaussian wavepacket ($\hbar = m = 1$) initialized at $x_0 = -35$ with spatial width $\sigma_0 = 5.0$ and mean momentum $k_0 = 2.0$ (mean kinetic energy $E_0 \approx \hbar^2 k_0^2 / (2m) = 2.0$) scatters off a rectangular potential barrier centered at $x = 0$ with width $a = 2.0$ and height $V_0 = 2.2$ ($E_0 < V_0$, tunneling regime).

The numerical solver evolves the time-dependent Schrödinger equation using second-order Split-Step FFT (Strang splitting).

## Exact Analytical Reference

For a plane wave of energy $E < V_0$ incident on a rectangular barrier of width $a$ and height $V_0$, the exact transmission coefficient is:

$$T_{\text{exact}}(E) = \left[ 1 + \frac{V_0^2}{4 E (V_0 - E)} \sinh^2(\kappa a) \right]^{-1}, \quad \kappa = \frac{\sqrt{2m(V_0 - E)}}{\hbar}$$

A finite-width Gaussian wavepacket contains a momentum spread $\Delta k = 1 / (2\sigma_0)$, so its integrated transmission probability $T_{\text{wp}} = \int |\tilde{\psi}(k)|^2 T_{\text{exact}}(k^2/2)\,dk$ provides the exact benchmark against `quantum.transmission_coeff`.

## Compute Profiles

| Profile | `nx` | Domain | `dt` | `n_steps` | Purpose |
| :--- | ---: | :--- | ---: | ---: | :--- |
| `web_preview` | 512 | `[-80, 80]` | 0.02 | 1500 | Fast interactive verification |
| `paper_grade` | 2048 | `[-100, 100]` | 0.005 | 6000 | Converged audit & figure plate |

## Run & Audit

```bash
python -c "
from pathlib import Path
from phasebench.core.runner import DefaultExperimentRunner

runner = DefaultExperimentRunner()
art = runner.run_single(Path('reproductions/quantum_tunneling_1d/experiment.yaml'), profile='web_preview')
print('audit.passed:', art.audit.passed, art.audit.residuals)
print('transmission:', art.observables['quantum.transmission_coeff'])
"
```

All reported runs must satisfy `AuditReport.passed == True` under the thresholds pinned in `experiment.yaml` (`max_norm_error <= 1e-8`, `max_energy_drift <= 1e-4`).
