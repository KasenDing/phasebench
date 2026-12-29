# 3D Simple-Cubic Ising Model (Wolff Single-Cluster Monte Carlo)

Reproduces the spontaneous magnetization $\langle |M| \rangle(T)$, fourth-order Binder cumulant $U_4(T)$, and connected magnetic susceptibility $\chi(T)$ across the 3D simple-cubic Ising critical point $k_B T_c / J = 1 / \beta_c \approx 4.511523$ ($\beta_c J = 0.221654626$, $U_4^* \approx 0.4655$) on a periodic $L \times L \times L$ cubic lattice using the single-cluster Wolff Monte Carlo solver (`statphys.ising_3d_wolff`).

## Commands

```bash
phasebench validate reproductions/ising_3d_wolff_critical/experiment.yaml
phasebench run reproductions/ising_3d_wolff_critical/experiment.yaml --profile web_preview
phasebench run reproductions/ising_3d_wolff_critical/experiment.yaml --profile paper_grade
phasebench run reproductions/ising_3d_wolff_critical/experiment.yaml --sweep --max-workers 4
```
