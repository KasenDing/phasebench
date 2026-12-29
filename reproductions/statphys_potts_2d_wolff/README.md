# 2D $q$-State Potts Model (Wolff Single-Cluster Monte Carlo)

Reproduces the phase transition of the 2D periodic square-lattice $q$-state Potts model with Hamiltonian $H = -J \sum_{\langle i, j \rangle} \delta_{s_i, s_j}$ ($s_i \in \{0, \dots, q-1\}$) using the single-cluster Wolff Monte Carlo solver (`statphys.potts_2d_wolff`).

For the default $q = 3$ configuration, the exact self-dual critical temperature is $k_B T_c(3) / J = 1 / \ln(1 + \sqrt{3}) \approx 0.994973$ with exact critical internal energy $e_c(3) / J = -(1 + 1/\sqrt{3}) \approx -1.577350$ (continuous transition for $q \le 4$; first-order transition with latent heat for $q \ge 5$).

## Commands

```bash
phasebench validate reproductions/statphys_potts_2d_wolff/experiment.yaml
phasebench run reproductions/statphys_potts_2d_wolff/experiment.yaml --profile web_preview
phasebench run reproductions/statphys_potts_2d_wolff/experiment.yaml --profile paper_grade
phasebench run reproductions/statphys_potts_2d_wolff/experiment.yaml --sweep --max-workers 4
```
