# Reproduction: 2D Quantum Double-Slit Interference

Reproducible PhaseBench benchmark targeting the `quantum.tdse_2d_split_step` solver contract with a smooth quadratic Complex Absorbing Potential (CAP) along all four domain boundaries.

## Physical System

A normalized 2D Gaussian wavepacket ($\hbar = m = 1$) centered at $(x_0, y_0) = (-8.0, 0.0)$ with width $\sigma_0 = 2.5$ and initial wavevector $(k_{x0}, k_{y0}) = (4.0, 0.0)$ propagates toward a rectangular double-slit barrier located at $x = 0$:

- Barrier width: $1.5$, barrier height: $V_0 = 12.0$
- Two slits centered at $y = \pm 3.0$ (`slit_sep = 6.0`), each of width $2.0$
- Quadratic CAP sponge (`cap_width = 4.0`, `cap_strength = 2.5`) applied near all four outer edges to suppress periodic wrap-around reflections.

Evolution uses the second-order 2D Strang split-step Fourier method (`np.fft.fft2` / `np.fft.ifft2`). When `cap_strength = 0.0`, the propagator is strictly unitary; when `cap_strength > 0.0`, the half-step potential operator $\exp[-i(V - iW)\Delta t/(2\hbar)]$ yields monotonically non-increasing probability norm.

## Compute Profiles

| Profile | Grid | Domain | `dt` | Steps | Total Time | Purpose |
| :--- | :---: | :---: | ---: | ---: | ---: | :--- |
| `web_preview` | `64x64` | $[-16, 16]^2$ | `0.02` | `200` | `4.0` | Fast interactive check |
| `paper_grade` | `256x256` | $[-20, 20]^2$ | `0.01` | `600` | `6.0` | High-resolution interference pattern |

## Validation and Execution

```bash
phasebench validate reproductions/quantum_tdse_2d_double_slit/experiment.yaml
phasebench run reproductions/quantum_tdse_2d_double_slit/experiment.yaml --profile web_preview
phasebench run reproductions/quantum_tdse_2d_double_slit/experiment.yaml --profile paper_grade
```

## Audit Gate and Observable

- **Audit (`cap_strength > 0.0`)**: requires `max_norm_increase <= 1.0e-8` and `0.0 <= final_norm <= 1.0 + 1.0e-8`.
- **Observable**: `quantum.transmission_2d` computes the integrated probability $\int_{x > x_{\text{split}}} |\psi(x, y, t_f)|^2\,dx\,dy$ with `x_split = 2.0`.
