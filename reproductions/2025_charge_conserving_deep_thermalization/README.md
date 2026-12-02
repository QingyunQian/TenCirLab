# Charge-conserving deep thermalization

Two measurements of a bath in different bases give the same reduced state on the unmeasured spins when their outcomes are averaged. The second moment of the conditional pure states can distinguish the two measurements. Chang, Shrotriya, Ho and Ippoliti predict a generalized Scrooge ensemble (GSE) from the charge distribution of the input and the information that the bath measurement reveals. The observable here is the trace distance between the measured and predicted second moments. [Paper](https://doi.org/10.1103/PRXQuantum.6.020343)

## Run

From this directory in a TenCirLab environment:

```sh
python main.py
python main.py --scale test --out ./test-results
python verify.py
```

The default writes two figures and `outputs/distances.npz`. The test uses two sizes per figure and three angles per axis. The optional `--scale paper --out DIR` uses nine sizes and 128 circuits for Figure 10. Its estimated cost is documented in the metadata. [Scale definitions and measurements](meta.yaml)

## Comparison

| Observable | Paper | TenCirLab | Earlier TensorCircuit-NG draft |
| --- | --- | --- | --- |
| Figure 10 plateau at 8, 10, 12, 14 spins | ≈0.188, 0.0991, 0.0508, 0.0260 | 0.1881, 0.09842, 0.05035, 0.02579 | 0.1830, 0.0956, 0.0508, 0.0265 |
| Figure 10 exponent in $2^{-aN}$ | 0.49 (nine sizes) | 0.478 (four sizes) | 0.464 (four sizes) |
| Figure 11(b) angle average at 10 and 20 spins | ≈0.0902, 0.00342 | 0.09542, 0.003021 | 0.09016, 0.002964 |
| Figure 11(b) exponent | 0.48 | 0.498 | 0.491 |

The paper's distances are readings from plotted markers. Its exponents are the authors' fits. The two implementations use independent random streams. JAX samples the TenCirLab circuits and states. [Paper Figure 10](https://arxiv.org/pdf/2408.15325#page=17) · [Paper Figure 11](https://arxiv.org/pdf/2408.15325#page=18)

[Figure 10](outputs/dynamics.png) starts from $|01\rangle^{\otimes N/2}$, keeps the first two sites, and measures the others at $\theta_{\rm out}=\pi/4$. Lines average 24 circuits per size, with one standard error across circuits. Each red point averages depths 96, 112 and 128 within each circuit, then averages over circuits. The paper averages 128 circuits per size and reaches $N=24$.

[Figure 11](outputs/result.png) uses the paper's infinite-depth model. At each input angle the state has the charge probabilities of an alternating rotated product input and an independent complex Haar direction in each charge sector. The same state is measured at every output angle. Both axes run from 0 to $\pi/2$ in steps of $\pi/20$. Four states are drawn for each size and input angle. Means in panel (b) use the measured distances before the logarithmic color clipping in panel (a).

## Reference and data

For a density matrix with eigenvalues $\lambda_i$, the Scrooge second moment is diagonal in the normalized symmetric pair basis. The diagonal entry for $i\leq j$ is

$$
2\int_0^\infty \frac{\lambda_i\lambda_j}{(1+t\lambda_i)(1+t\lambda_j)\prod_k(1+t\lambda_k)}\,dt.
$$

The component integrates on a uniform grid of $\log t$ and mixes the result over bath outcomes of equal Hamming weight. For Figure 10 the paper estimates this reference using $10^8$ Monte Carlo samples. The verifier independently enumerates the 16 bath outcomes of a six-spin state and integrates over Haar intensities with Gauss–Jacobi quadrature. [Section VI.C and Appendix D](https://arxiv.org/abs/2408.15325)

`sweep` in the data archive is indexed by size, state draw, input angle, output angle. `dynamics` is indexed by size, circuit draw, depth. The remaining arrays are `sweep_sizes`, `circuit_sizes`, `angles` and `depths`. [Download the data](outputs/distances.npz)
