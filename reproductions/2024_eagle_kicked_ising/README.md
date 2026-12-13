# Kicked Ising dynamics on IBM Eagle

[Tindall, Fishman, Stoudenmire and Sels, PRX Quantum **5**, 010308 (2024)](https://doi.org/10.1103/PRXQuantum.5.010308)
· [arXiv:2306.14887v3](https://arxiv.org/pdf/2306.14887v3)
· [Numerical data](outputs/observables.npz)

**Partial.** Five-step magnetization agrees with independent light-cone
contractions to double precision. Higher-weight observables improve as the
retained bond dimension grows. At 20 steps the small-bond tensor network
overestimates the residual spin polarization. At 50 steps it misses much
of the entropy growth for large kick angles.

## Run

From this folder with TenCirLab installed, run

~~~sh
python main.py --scale test
python verify.py --out test_output
python main.py --scale default
python verify.py
~~~

The test scale keeps the graph and depths, and reduces bond dimensions,
cluster size and angular sampling. The published arrays were computed in
separate CPU stages with the same kernels and parameters as the default
command. Their measured times total about 41 min 5 s including assembly
and rendering. The largest individual peak RSS was 1.12 GiB. Peak memory for a single combined run has not been measured.
The four-core test command took 68 s with 781 MiB peak RSS.

## Circuit and contraction

The 127 vertices have degrees one, two and three with multiplicities 2,
89 and 36 respectively. The 144 couplers are split into matchings of size
52, 46 and 46. The product state starts in $|0\rangle^{\otimes 127}$. One
step applies TensorCircuit-NG rotations in the order

$$
U(\theta_h) =
\left[\prod_{(i,j)} R_{ZZ}^{ij}(-\pi/2)\right]
\left[\prod_i R_X^i(\theta_h)\right].
$$

`tencirlab.simple_update.graph_magnetization` updates the two tensors on
each bond by a truncated SVD. For the echoes, long traces and periodic
cell, each period ends with two synchronous belief propagation (BP)
iterations from identity messages. A directed message contracts the
double tensor with the incoming messages on all other legs. Factoring
the two resulting environments and taking an SVD across the bond gives
the Vidal gauge update. The fixed iteration count only approximates a BP
fixed point. Truncation and the product environment on loops both affect
the answer. The default of zero iterations preserves the previous API.

## Figure 3 · Five kicks

![Mean Z and signed Clifford echoes with absolute errors](outputs/figure3.png)

For the mean $M_z$ we cancel the final diagonal gates, then use ordinary
simple updates at $\chi=16$. A separate solver pulls the observable through
the last ZZ layer and exactly eliminates binary indices within the remaining
light cone. The radius-four neighborhoods of individual spins are trees,
so isomorphic rooted cones share a contraction. The maximum error over
17 angles is $3.55\times10^{-15}$.

For the strings we append the inverse of the five-period Clifford circuit
at $\theta_h=\pi/2$ and measure $Z_{13}$ or $Z_{58}$ (Eq. 4). Adjacent
inverse ZZ layers cancel and the middle X rotations combine. In the
convention $Y=iXZ$, forward Clifford conjugation yields
$X_{13,29,31}Y_{9,30}Z_{8,12,17,28,32}$ and
$-X_{37,41,52,56,57,58,62,79}Y_{75}Z_{38,40,42,63,72,80,90,91}$.
The latter sign makes the Clifford endpoint positive as plotted. The
verifier derives both words and signs, and tests the light-cone solver
against a five-qubit state vector with a loop. Panel (c) retains the
whole angular range. Zero errors have no marker on a log scale.

| $\chi$ | Weight 10 RMS | Weight 17 RMS | Weight 17 max |
| ---: | ---: | ---: | ---: |
| 16 | 0.02045 | 0.04409 | 0.12258 |
| 24 | 0.01100 | 0.02059 | 0.05896 |
| 32 | 0.00666 | 0.01194 | 0.03368 |

## Figure 4(b–f) · Central spin

![Twenty steps, bond fits and three time traces](outputs/figure4.png)

`tencirlab.pauli_propagation.ising_z_evolution` propagates $Z_{62}$
backwards, retaining strings covered by a connected cluster of at most
seven sites after each ZZ layer. This independent approximation loses
extended strings. The reference is the authors' BP extrapolation. Its
uncertainty is separate from the differences reported here.

* **(b)** On the 32 archived angles the step-20 RMS differences are
  0.14960 for BP at $\chi=16$ and 0.01152 for Pauli propagation.
  The largest absolute differences are 0.35988 at 0.9 and 0.03308 at
  0.6, respectively. We also simulate both Clifford endpoints. Shading
  spans the archived $\chi=500$ and extrapolated curves.
* **(c)** Blue crosses are our $\chi=16,20,24,32$ results. Gray crosses
  are the authors' $\chi=250$ through 500 data. The red dashed fit
  $A+B/\chi$ uses only our four points. At angles 0.7 and 1.0 it gives
  intercepts 0.4657 and 0.1788 versus 0.4819 and 0.0191. Small bonds
  cannot support a reliable infinite-bond estimate here.
* **(d–f)** Insets give the absolute deviations from the archived BP
  traces, floored at $10^{-16}$ for display. Each RMS below includes
  steps 0–20. The two published datasets have slightly different
  extrapolations at step 20, so each panel uses its own reference.

| Method | 0.6 | 0.8 | 1.0 |
| --- | ---: | ---: | ---: |
| Simple update, 16 | 0.00909 | 0.11827 | 0.17210 |
| BP, 16 | 0.01047 | 0.13018 | 0.18091 |
| BP, 24 | 0.00496 | 0.08807 | 0.13902 |
| BP, 32 | 0.00268 | 0.06760 | 0.11329 |
| Pauli, seven sites | 0.04747 | 0.02739 | 0.00967 |

The six-step observable in Figure 4(a), hardware measurements and
competitor simulations are outside the scope of these panels.

## Figure 5 · Finite and periodic lattices

![Bulk Z and entanglement per bond for the five-site unit cell](outputs/figure5.png)

We compare $Z_{62}$ on Eagle with $Z_3$ (one-based label in the paper)
in the five-site periodic cell at $\theta_h=0.9$. With $\chi=24$ their
RMS separation is 0.00633 over steps 0–50, even though each retains too
much polarization. At step 20 the finite value is 0.35716 versus the
archived 0.10730 at $\chi=400$.

The dashed finite-lattice path in the paper contains 21 points at printed
abscissas $0,2.5,\ldots,50$. Its second ordinate 0.621598 matches the
first kick $\cos(0.9)=0.621610$. Its last ordinate 0.107291 matches
the archived **step 20** at the same angle and bond within 0.000013.
The dotted curve preserves the printed axis. Open circles show the same
ordinates by sample index as a diagnostic. We do not infer a step-50
reference from these points.

The lower panel uses the mean over the six cell bonds of
$-\sum_i p_i\log_2 p_i$, with $p_i=\lambda_i^2$ from normalized bond
spectra. Solid curves use $\chi=48$, dashed curves the paper's
extrapolation, with $\theta_h=0.1,0.2,\ldots,0.9$ from light to dark.
Through angle 0.5 the RMS difference stays below 0.021 bits. At 0.9 the
step-50 entropy rises from 2.335 to 3.027 bits on doubling $\chi$ from
24 to 48, far below the extrapolated 7.68 bits. Even the upper bound
$\log_2 48=5.585$ bits is too small. The paper itself cautions that its
late-time entropy above $\pi/4$ is uncertain.

## Data provenance

`outputs/observables.npz` holds only computed results and grids. The
`exact` rows are the three light-cone calculations. `echo` runs over
the listed bond dimensions. `bp` and `pauli` use `grid`. `scan` holds
bonds 24 and 32 at angles 0.6 through 1.1 in increments of 0.1, `mid`
holds bond 20 at 0.7 and 1.0, and `plain` holds 0.6, 0.8 and 1.0.
`larger` stores periodic-cell magnetization and entropy at the larger
bond for each `cell_angles` entry.

Only plotting and verification use `reference/tindall.npz`. Its
`theta`, `z20`, `series` (ordered by `large_bonds`) and `traces` are
from [the authors' archive](https://github.com/JoeyT1994/BP-TNS-Data/tree/713db15e3f9073c4bd5510cebfba2c4b270a05eb/IBMHeavyHexData),
files `Z62TrotterSteps20BPTNS.npz` and
`DynamicsThetah{0.6,0.8,1.0}BPTNSChiInfty.npz`. The remaining arrays
are vector readings from [Figure 5, page 7](https://arxiv.org/pdf/2306.14887v3#page=7).
We calibrated the two dashed-curve panels against their axis ticks
and linearly interpolated entropy paths at integer steps. The finite
magnetization path retains its original vertex coordinates.
