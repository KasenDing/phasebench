# Open Quantum Systems Lindblad Qubit Reproduction

Verifies the Gorini–Kossakowski–Sudarshan–Lindblad (GKSL) master equation for a damped, dephased two-level qubit (`quantum.lindblad_rk4`) with strict trace, Hermiticity, and positivity audits.

## Run

```bash
# Validate against schemas/experiment.schema.json
phasebench validate reproductions/quantum_lindblad_qubit/experiment.yaml

# Fast audit check (<1s CPU)
phasebench run reproductions/quantum_lindblad_qubit/experiment.yaml --profile web_preview

# High-accuracy run
phasebench run reproductions/quantum_lindblad_qubit/experiment.yaml --profile paper_grade
```

## Physical Audit Gate

- **Trace preservation**: $\max_t |\operatorname{Tr}(\rho) - 1| \le 10^{-8}$
- **Hermiticity**: $\max_t \|\rho - \rho^\dagger\|_F \le 10^{-8}$
- **Positivity**: $\max_t \max(0, -\lambda_{\min}(\rho)) \le 10^{-8}$
- **Analytical references**: $T_1$ amplitude damping $\rho_{11}(t) = e^{-\gamma_1 t}$ and $T_2$ coherence decay $|\rho_{01}(t)| = \frac{1}{2} e^{-(\gamma_1/2 + \gamma_\phi)t}$.
