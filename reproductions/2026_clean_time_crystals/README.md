# Clean two-dimensional discrete time crystals

K. Shinjo, K. Seki, T. Shirakawa, R.-Y. Sun and S. Yunoki,
[*npj Quantum Information* **12**, 41 (2026)](https://doi.org/10.1038/s41534-026-01193-3).
The [preprint and supplement](https://arxiv.org/abs/2403.16718v2) include the
112-spin control.

**Partial.** The simulation recovers the half-frequency line and the field-dependent
sidebands on the 133-site heavy hexagon. It retains too much magnetization late in
the drive. This matters most in the thermalizing regime. The simulated signal
there cannot establish the location of a thermalization crossover.

![Fourier spectra, envelope frequencies and side-peak intensities](outputs/figure3.png)

## Drive and readout

One period of the kicked Ising model is

$$
U_F = \prod_i R_{Z_i}(\theta_z)
      \prod_{\langle i,j\rangle}R_{Z_i Z_j}(-\pi/2)
      \prod_i R_{X_i}(\theta_x), \qquad
R_P(\theta)=\exp(-i\theta P/2).
$$

The calculation applies the rightmost factor first. The longitudinal rotation
commutes through all Ising gates, so the on-site matrix is $R_Z R_X$. The three
disjoint edge sets of sizes 54, 49 and 47 follow the parallel schedule in the
[authors' implementation](https://github.com/r-ccs-cms/2dtn-dtc-2026).
The exact Ising gates commute. Their order can matter after truncation.

We initialize alternating rows in $\lvert 0\rangle$ and $\lvert 1\rangle$,
including each row's outgoing bridges. Figure 4(a) fixes the stripe boundaries.
For 133 spins the observable is the mean $Z$ on sites 57–71, and for the
28-spin patch it is the mean on sites 63–71, using the original labels.
Both start at $-1$. Measurements are noiseless expectations. Experimental
traces are displayed for comparison only. No readout errors, shot noise,
hardware circuits or error-mitigation calibration are simulated.

## Numerical checks and limitations

### Figure 1(b,d) · 28 and 133 spins

![Short-time validation against the paper's classical simulations](outputs/figure1.png)

At $(\theta_x,\theta_z)=(0.8\pi,0.5\pi)$ we compare the same local
tensor update at both sizes against the authors' classical references.
The 28-site graph contains all 30 bonds of the induced subgraph.
The results below exclude the known initial value.

| Reference | RMS over steps 1–10 | RMS over steps 1–50 |
| --- | ---: | ---: |
| 28 spins, paper state vector | 0.0000653 | 0.0614 |
| 133 spins, paper $\chi=200$ | 0.0000654 | 0.0380 |

The 133-site error over 50 steps falls from 0.0654 at $\chi=8$ to 0.0380
at $\chi=16$. A separate $\chi=24$ check using a reduced Gram matrix gave
0.0269. These are truncation diagnostics. The default uses QR and SVD,
with $\chi=16$ throughout the two-dimensional scan.

Each site carries the spectra on all incident edges. To update an edge, remove
one copy of its shared spectrum, compress the degree-three site's spectator
legs by QR, apply the physical gate and retain the leading singular values.
The readout contracts each weighted site with its conjugate, approximating
the environment by independent branches. Loops and truncation break the
exact tree argument. The paper also iterates identity updates to restore
Vidal gauge. We omit those sweeps. An offline one-sweep check at $\chi=8$
for Figure 1(d) changed the step-50 magnetization from $-0.3506$ to $-0.3518$.
The finite bond dimension and environment approximation both limit the
long-time comparison.

### Figure 2 · Dynamics across the drive scan

![Raw and mitigated hardware traces with the TCNG dynamics](outputs/figure2.png)

Cyan circles and gold diamonds are the authors' raw and mitigated values.
Purple points are independent predictions. The grid below gives magnetization
RMS differences from the mitigated series over all plotted times.

| $\theta_x/\pi$ | $\theta_z=0$ | $\theta_z=0.5\pi$ | $\theta_z=\pi$ |
| ---: | ---: | ---: | ---: |
| 0.90 | 0.1760 | 0.1284 | 0.0730 |
| 0.85 | 0.1883 | 0.1012 | 0.0740 |
| 0.80 | 0.2806 | 0.1461 | 0.1602 |
| 0.70 | 0.1577 | 0.0778 | 0.1302 |

The first three rows run to $100T$, the last to $50T$. At $0.7\pi$ and
zero longitudinal field the RMS magnetization at steps 21–50 is 0.185
against 0.033 in the paper. An offline bond check at that point gave
0.271, 0.185 and 0.153 at $\chi=8,16,24$. The trend supports a finite-bond
effect but does not resolve the difference.

### Figure 3 · Fourier analysis

We transform steps $0,\ldots,99$ with a rectangular window and divide the
magnitude by 100. Step 100 is only used in Figure 2. All 27 spectra have
their largest peak at $\omega T/(2\pi)=0.5$. The RMS difference over the
2,700 frequency bins is 0.0132. At zero longitudinal field the central
heights are 0.819, 0.665 and 0.518 versus 0.660, 0.498 and 0.273.
The plotted spectra are separated by 0.10, measured from the source axes.
The caption quotes 0.05. No offset enters the analysis.

For each spectrum take the strongest strict local maximum at bins 35–49,
and its reflected partner. The envelope frequency is the distance to bin
50 divided by 100. The side intensity is the sum of the two heights.
This rule uses no fitted peak threshold. It also counts small leakage
peaks when the modulation is weak. Such peaks alone do not imply order.

| $\theta_z/\pi$ | Computed offsets for $\theta_x/\pi=0.90,0.85,0.80$ | Figure 3(d) |
| ---: | --- | --- |
| 0.250 | 0.02, 0.03, 0.03 | 0.02, 0.03, 0.04 |
| 0.375 | 0.03, 0.04, 0.05 | 0.03, 0.04, 0.05 |
| 0.500 | 0.03, 0.05, 0.06 | 0.04, 0.05, 0.06 |
| 0.625 | 0.04, 0.06, 0.07 | 0.04, 0.06, 0.08 |
| 1.000 | 0.05, 0.07, 0.08 | 0.05, 0.07, 0.09 |

Eleven of fifteen offsets agree exactly on this grid, and four differ by
one bin. A 100-period record cannot establish irrationality of a frequency.
The RMS intensity discrepancy against Figure 3(e) is 0.1081.

**Published-data cross-check.** Applying the same peak rule to the published
spectra at $\theta_z=\pi$ gives side sums of 0.1576, 0.0940 and 0.0701.
Panel (e) shows 0.0595, 0 and 0 there. For the 19 positive markers in
panel (e), the largest discrepancy with the published spectra falls from
0.1021 to 0.000019 when comparing to $\pi-\theta_z$. This suggests a possible
reversal of the field ordering. It does not explain the zero markers,
and the original peak-selection procedure is unavailable. We preserve
the published abscissae for every plot and quantitative comparison.

### Supplementary Figure S15 · One-dimensional control

![Two longitudinally driven open-chain controls](outputs/figureS15.png)

Following Figure S13, the open chain traverses seven rows of 15 sites
and one bridge each. We average over chain indices 48–62, the same 15
physical qubits as in the 133-site run. A directional derivative of the
ket overlap sums the 15 single-$Z$ insertions and dividing by the norm
accounts for truncation. The published data extend beyond the visible
interval in the source file. We compare steps 0–50.

At $\theta_z=0.5\pi$ the RMS differences from the published $\chi=1000$
MPS are 0.0030 and 0.0374 at $\chi=64$ for $\theta_x=0.9\pi$ and
$0.8\pi$, respectively. At $\chi=32$ they were 0.0066 and 0.0628.
The RMS magnetizations over steps 21–50 are 0.057 and 0.054 in one
dimension versus 0.433 and 0.215 on the heavy hexagon. The stronger
late-time signal in two dimensions is clear, although the simulated
one-dimensional oscillations at $0.8\pi$ are still above the paper's
$\chi=1000$ RMS of 0.0071.

## Running and verifying

From this directory in an installed TenCirLab environment, use a CPU
backend with single-threaded BLAS for each of the four parallel traces.

```bash
python main.py --scale test
python main.py --scale default
python verify.py
```

The test uses the same lattices, fields and windows with bond capacities
3 and 4. The default uses 16 and 64. Both accept the shared `--out DIR`
option. Run `verify.py --out DIR` against a rerun. The default check
compares the saved arrays to the paper and checks the frequency extraction.
The smaller test retains shape, normalization, first-kick and exact checks.

The independent six-spin check compares ten periods of an unfused TCNG
circuit against a full-weight Pauli sweep, a brickwork MPS and graph
evolution without truncation. Maximum absolute errors were below
$1.1\times10^{-14}$. The perfect $\pi$ pulse also flips all 133 spins
every step. These tests verify the drive convention and the exact limits
of the algorithms. They do not establish convergence on a loopy lattice.

[Observables](outputs/observables.npz) contains the angle grids in units
of $\pi$, bond capacities, signed trajectories, unshifted spectra,
offsets and intensities. [Reference readings](reference/readings.npz)
come from the [arXiv v2 source](https://arxiv.org/src/2403.16718v2).
The vector paths in `fig2.pdf`, `fig3.pdf`, `fig4.pdf` and `figs15.pdf`
correspond to Figures 1, 2, 3 and S15. We calibrated ordinates against
the plotted ticks, used error-bar midpoints for four omitted polyline
vertices and read panel (d) on its frequency grid. Padding after step 50
in the last row of Figure 2 is NaN. The nine shared hardware spectra
recomputed from Figure 2 agree with the Figure 3 paths within
$1.5\times10^{-5}$. Only plotting and verification load the reference file.
