# 2D Ising Wolff Single-Cluster Critical Reproduction

Reproduces the spontaneous magnetization $\langle |M| \rangle(T)$ and fourth-order Binder cumulant $U_4(T) = 1 - \frac{\langle M^4 \rangle}{3\langle M^2 \rangle^2}$ across the Onsager critical point $T_c / J = 2 / \ln(1 + \sqrt{2}) \approx 2.269185$ on a periodic $L \times L$ square lattice using the single-cluster Wolff Monte Carlo solver (`statphys.ising_2d_wolff`).

## Run

```bash
# Validate against schemas/experiment.schema.json
phasebench validate reproductions/ising_2d_wolff_critical/experiment.yaml

# Fast single-temperature preview at T_c (L = 16)
phasebench run reproductions/ising_2d_wolff_critical/experiment.yaml --profile web_preview

# Paper-grade run at T_c (L = 64)
phasebench run reproductions/ising_2d_wolff_critical/experiment.yaml --profile paper_grade

# Temperature sweep across T_c
phasebench run reproductions/ising_2d_wolff_critical/experiment.yaml --sweep --max-workers 4
```

## Physical Audit Gate

- **Thermalization drift**: Absolute energy difference between the first and second halves of the post-thermalization sample window must satisfy $|\bar{E}_1 - \bar{E}_2| \le 0.15$.
- **Bounds & finiteness**: All sampled energies lie in $[-2J, 2J]$, all flipped cluster sizes lie in $(0, L^2]$, and all arrays are finite.
- **Cluster diagnostics**: `mean_cluster_fraction` ($\langle |C| \rangle / L^2$) is recorded in the audit residuals.
- **Analytical benchmarks**: At $T = 1.8\,J$, Onsager's exact spontaneous magnetization is $M_{\text{exact}} = [1 - \sinh^{-4}(2J/T)]^{1/8} \approx 0.9539$; at $T = T_c$, the universal 2D Ising Binder cumulant is $U_4^* \approx 0.6107$.
