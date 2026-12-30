# Flashing Brownian Ratchet (1D Overdamped Non-Equilibrium Transport)

Reproduces directed noise-rectified transport and Stokes efficiency in a 1D overdamped flashing Brownian ratchet driven by a smooth asymmetric two-harmonic potential:

$$
\gamma \dot{x} = -s(t) U'(x) + F_{\mathrm{ext}} + \sqrt{2 \gamma k_B T}\,\xi(t),
$$

with

$$
U(x) = U_0 \left[\sin\left(\frac{2\pi x}{L}\right) + \frac{\alpha}{4}\sin\left(\frac{4\pi x}{L}\right)\right],
$$

where $s(t) \in \{0, 1\}$ switches periodically with period $T_{\mathrm{flash}}$ and duty cycle $d$.

## Physics Benchmarks
- **Second Law & Detailed Balance**: Static limits ($d = 0$ or $d = 1$) and symmetric potentials ($\alpha = 0$) yield zero net current ($v = 0$) at $F_{\mathrm{ext}} = 0$.
- **Parity Reversal**: Inverting potential asymmetry ($\alpha \to -\alpha$) reverses the directed drift ($v(-\alpha) = -v(\alpha)$).
- **Resonant Current Peak**: Sweeping $T_{\mathrm{flash}}$ exhibits a non-monotonic transport peak between the fast-flashing averaged-potential limit ($T_{\mathrm{flash}} \to 0$) and the slow-flashing adiabatic limit ($T_{\mathrm{flash}} \to \infty$).
- **Stochastic Energetics**: Tracks Sekimoto switching work $\Delta W_{\mathrm{in}} = [s(t^+) - s(t^-)] U(x(t))$ to compute input power $\dot{W}_{\mathrm{in}} \ge 0$ and Stokes efficiency $\eta_{\mathrm{Stokes}} = \gamma v^2 / \dot{W}_{\mathrm{in}} \in [0, 1]$.

## Quick Start

```bash
phasebench validate reproductions/thermo_flashing_ratchet/experiment.yaml
phasebench run reproductions/thermo_flashing_ratchet/experiment.yaml --profile web_preview
```
