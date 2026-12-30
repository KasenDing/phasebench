# 1D Gross-Pitaevskii Equation (BEC Bright & Dark Solitons)

Reproduces nonlinear Bose-Einstein condensate (BEC) bright and dark/gray soliton dynamics via a time-symmetric Strang split-step Fourier integrator of the 1D Gross-Pitaevskii equation:

$$
i \hbar \frac{\partial \psi}{\partial t} = \left[-\frac{\hbar^2}{2 m} \frac{\partial^2}{\partial x^2} + V(x) + g |\psi(x, t)|^2 \right] \psi(x, t).
$$

## Physics Benchmarks
- **Attractive Bright Soliton ($g < 0$)**: Exact sech-profile propagation with inverse width $\kappa = m|g|N/(2\hbar^2)$ and total GPE energy $E = \frac{1}{2} m N v^2 - \frac{m g^2 N^3}{24\hbar^2}$.
- **Repulsive Dark / Gray Soliton Pair ($g > 0$)**: Periodic-compatible counter-propagating solitons with Bogoliubov sound speed $c_s = \sqrt{g n_0 / m}$, healing length $\xi_h = \hbar / \sqrt{m g n_0}$, and core density $n_{\min} = n_0 (v / c_s)^2$.
- **Soliton Elastic Collision & Kohn's Theorem**: Counter-propagating bright solitons emerge intact after collision; displaced condensates in a harmonic trap $V(x) = \frac{1}{2} m \omega^2 x^2$ undergo exact dipole oscillation $\langle x(t) \rangle = x_0 \cos(\omega t)$ independent of $g$.
- **Symplectic Conservation**: Norm conserved to $< 10^{-12}$ and GPE energy functional conserved to $O(\Delta t^2)$.

## Quick Start

```bash
phasebench validate reproductions/quantum_gpe_soliton/experiment.yaml
phasebench run reproductions/quantum_gpe_soliton/experiment.yaml --profile web_preview
```
