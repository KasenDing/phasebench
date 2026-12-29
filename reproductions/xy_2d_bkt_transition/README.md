# 2D XY BKT Transition Reproduction

Reproduces the helicity modulus (superfluid stiffness) $\Upsilon(T)$ across the Berezinskii–Kosterlitz–Thouless (BKT) transition at $T_{\text{BKT}} / J \approx 0.893$ on a periodic square lattice using vectorized checkerboard Metropolis updates (`statphys.xy_2d_mc`).

## Run

```bash
# Validate against schemas/experiment.schema.json
phasebench validate reproductions/xy_2d_bkt_transition/experiment.yaml

# Fast single-temperature audit (T = 0.893 J, L = 16, <2s CPU)
phasebench run reproductions/xy_2d_bkt_transition/experiment.yaml --profile web_preview

# Temperature sweep across T_BKT
phasebench run reproductions/xy_2d_bkt_transition/experiment.yaml --sweep --max-workers 4
```

## Observable

The helicity modulus along the $x$-bonds is defined as:

$$\Upsilon = \langle e_x \rangle - \beta N \langle j_x^2 \rangle$$

where $e_x = \frac{J}{N}\sum_{x\text{-bonds}}\cos(\theta_i - \theta_{i+\hat{x}})$ and $j_x = \frac{J}{N}\sum_{x\text{-bonds}}\sin(\theta_i - \theta_{i+\hat{x}})$.

## Physical Audit Gate

- **Thermalization drift**: Relative energy difference between the first and second halves of the post-thermalization sample window must satisfy $\Delta E / |\bar{E}| \le 0.10$.
- **Analytical limits**:
  - Low-$T$ spin-wave stiffness ($T \ll T_{\text{BKT}}$): $\Upsilon(T) \approx J\left(1 - \frac{T}{4J}\right)$.
  - High-$T$ disordered limit ($T \gg T_{\text{BKT}}$): $\Upsilon(T) \to 0$.
