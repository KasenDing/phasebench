# Reproduction: Underdamped Langevin BAOAB Equipartition

Reproduces canonical thermal equilibrium and exact harmonic configurational sampling for the 1D underdamped Langevin equation using the symmetric Leimkuhler–Matthews **BAOAB** splitting integrator (`thermo.langevin_baoab_1d`).

## Physical System

An ensemble of independent 1D particles ($m = 1$, $k_B T = 1$, friction $\gamma = 1$) evolves under:

$$dq = \frac{p}{m}\,dt, \qquad dp = -\nabla U(q)\,dt - \gamma p\,dt + \sqrt{2 m \gamma k_B T}\,dW_t$$

with harmonic potential $U(q) = \frac{1}{2} k q^2$ ($k = 1$). The BAOAB splitting applies half-step momentum kick (**B**), half-step drift (**A**), exact Ornstein–Uhlenbeck thermostat (**O**), half-step drift (**A**), and half-step momentum kick (**B**), yielding exact canonical position variance $\langle q^2 \rangle = k_B T / k$ for any stable harmonic time step.

## Validation and Execution

```bash
phasebench validate reproductions/thermo_baoab_equipartition/experiment.yaml
phasebench run reproductions/thermo_baoab_equipartition/experiment.yaml --profile web_preview
phasebench run reproductions/thermo_baoab_equipartition/experiment.yaml --profile paper_grade
```

## Audit Gate and Observable

- **Equipartition audit**: enforces relative kinetic temperature error $|\langle p^2 / m \rangle - k_B T| / k_B T \le 0.05$ and (for harmonic potentials) relative potential equipartition error $|2\langle U \rangle - k_B T| / k_B T \le 0.05$.
- **Observable**: `thermo.kinetic_temperature` reports the time- and ensemble-averaged kinetic temperature $T_{\text{kin}} = \langle p^2 / m \rangle$ with bootstrap uncertainty.
