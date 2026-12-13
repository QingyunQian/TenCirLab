# Clean two-dimensional discrete time crystals

K. Shinjo, K. Seki, T. Shirakawa, R.-Y. Sun and S. Yunoki,
[*npj Quantum Information* **12**, 41 (2026)](https://doi.org/10.1038/s41534-026-01193-3).
The [preprint and supplement](https://arxiv.org/abs/2403.16718v2) include the
112-spin control.

**Partial.** All 27 spectra on the 133-site heavy hexagon peak at half
the drive frequency. All 15 measured sideband offsets agree with the
paper to within one Fourier bin. The late-time amplitudes in Figure 2
and in the one-dimensional control still differ appreciably.
The spectral analysis covers Figure 3(a–d).

![Fourier spectra and envelope frequencies](outputs/figure3.png)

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

![Comparison of published ibm_torino measurements with published and TCNG classical simulations](outputs/figure1.png)

At $(\theta_x,\theta_z)=(0.8\pi,0.5\pi)$ both panels overlay the published
error-mitigated `ibm_torino` measurements (gold diamonds with error bars
from `fig2.pdf`) against the paper's classical simulations and our
reproduced curves (red circles). For numerical accuracy we compare our
simulations to the paper's classical traces, excluding the known initial
value; against `ibm_torino` over steps 1–50, the RMS differences are
0.0386 ($L=28$) and 0.0604 ($L=133$, versus 0.0478 for the paper's
$\chi=200$ trace).

| Calculation | Reference | RMS over steps 1–10 | RMS over steps 1–50 |
| --- | --- | ---: | ---: |
| 28 spins, full state vector | State vector | 0.0000165 | 0.0000135 |
| 133 spins, $\chi=32$ | $\chi=200$ | 0.0000160 | 0.0187 |

The patch retains all 30 bonds and all $2^{28}$ amplitudes in single
precision. In the local basis defined by $S=\mathrm{diag}(1,i)$ the
matrix $S^\dagger R_X S$ is real. Grouping four rotations at a time
allows the real and imaginary components to evolve separately. Up to
a global phase the diagonal layer multiplies each bit string by
$i^{n_1-n_{\rm dw}}$, where $n_1$ counts ones and $n_{\rm dw}$ counts
edges with unequal bits. The largest absolute error over 50 periods is
$2.54\times10^{-5}$ against the digitized curve. In a separate check
on the first 16 patch sites, an unfused double-precision TCNG circuit
agreed over ten steps to a maximum absolute difference of
$8.1\times10^{-8}$.

For 133 spins we use a double-precision tensor network stored by actual
site degree (39 degree-three, 89 degree-two, and 5 degree-one sites, with
no padded virtual legs). The 50-step RMS error falls from 0.0380 at
$\chi=16$ to 0.0187 at $\chi=32$. Each simple update removes one copy of
the shared bond spectrum, compresses only degree-three spectator legs by
QR (scanning degree-three bonds sequentially to bound workspace while
updating degree-two and degree-one bonds directly by SVD), and truncates
to $\chi$. The local readout treats the incident branches as independent.
The actual graph has loops. We omit the paper's iterative identity updates
to restore Vidal gauge. In a separate $\chi=16$ diagnostic, two such
sweeps per period gave 0.0391 RMS. The long-time result remains sensitive
to the bond dimension.

### Figure 2 · Dynamics across the drive scan

![Raw and mitigated hardware traces with the TCNG dynamics](outputs/figure2.png)

We evolve the mean $Z$ in the Heisenberg picture for all 30 field
pairs. The Ising layer at $-\pi/2$ permutes Pauli strings with signs.
After the full layer we retain every string whose support fits in a
connected cluster of at most $K$ vertices, including disconnected
supports when the connecting sites fit. The on-site rotation uses
TCNG's one-qubit Pauli transfer matrix. There is no threshold on
coefficient magnitudes or rescaling of the retained norm. Discarded
strings can return in the exact dynamics, so this projection can
distort the envelope.

The main scan uses $K=6$ (1,903,377 coefficients). Repeating at $K=5$
(306,705) changes individual traces by at most 0.0318 RMS. The $K=6$
and $\chi=32$ predictions at the Figure 1(d) parameters differ by
0.0358 RMS over steps 0–50. These checks probe the truncation error
without using experimental data to set the predictions.

Cyan circles and gold diamonds show the authors' raw and mitigated
measurements. Purple points show TCNG predictions. The table gives
RMS differences from the mitigated series over the plotted intervals.

| $\theta_x/\pi$ | $\theta_z=0$ | $\theta_z=0.5\pi$ | $\theta_z=\pi$ |
| ---: | ---: | ---: | ---: |
| 0.90 | 0.0846 | 0.1289 | 0.1331 |
| 0.85 | 0.1285 | 0.1111 | 0.1366 |
| 0.80 | 0.0810 | 0.0832 | 0.1082 |
| 0.70 | 0.0270 | 0.0254 | 0.0266 |

For (a–i) the pooled RMS is 0.1126 over steps 0–100. It grows from
0.0326 over steps 1–10 to 0.1354 over steps 51–100. In an independent
reading of Supplementary Figure S7(a–c), even the authors' $\chi=20$
simulations differ from the mitigated traces by 0.1752, 0.1284 and
0.0731 RMS. The $K=6$ results also differ from those simulations by
0.1073, 0.0263 and 0.0921 RMS. The discrepancy cannot be assigned to
hardware alone.

For (j–l) the pooled RMS is 0.0264 over steps 0–50. The calculation
recovers the rapid decay at $0.7\pi$, with RMS magnetization of
0.0058, 0.0019 and 0.0052 over steps 21–50. The corresponding
experimental values are 0.0327, 0.0237 and 0.0256.

### Figure 3(a–d) · Fourier analysis

We transform steps $0,\ldots,99$ with a rectangular window and divide
the magnitude by 100. Step 100 is used only in Figure 2. All 27
spectra peak at $\omega T/(2\pi)=0.5$. The RMS difference across
2,700 bins is 0.01074 at $K=6$ and 0.01019 at $K=5$. The small
all-bin error hides larger peak-height differences. At zero longitudinal
field the central heights are 0.729, 0.605 and 0.340 versus 0.660,
0.498 and 0.273. We use the vertical separation of 0.10 read from the
plotted axes. The caption quotes 0.05. No shift enters the analysis.

For each spectrum we take the strongest strict local maximum at bins
35–49. The envelope frequency is its distance to bin 50 divided by
100. This rule also detects small leakage peaks when modulation is
weak. Filled symbols show the computation and open symbols mark the
paper's readings in (d).

| $\theta_z/\pi$ | Computed offsets for $\theta_x/\pi=0.90,0.85,0.80$ | Figure 3(d) |
| ---: | --- | --- |
| 0.250 | 0.02, 0.03, 0.03 | 0.02, 0.03, 0.04 |
| 0.375 | 0.03, 0.04, 0.05 | 0.03, 0.04, 0.05 |
| 0.500 | 0.03, 0.05, 0.06 | 0.04, 0.05, 0.06 |
| 0.625 | 0.04, 0.06, 0.07 | 0.04, 0.06, 0.08 |
| 1.000 | 0.05, 0.07, 0.09 | 0.05, 0.07, 0.09 |

All 15 offsets agree between $K=5$ and $K=6$. Twelve match the
published bins exactly. The remaining three are one bin (0.01)
lower. A 100-period record cannot establish irrationality of a frequency.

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
dimension versus 0.445 and 0.207 on the heavy hexagon. The stronger
late-time signal in two dimensions is clear, although the simulated
one-dimensional oscillations at $0.8\pi$ are still above the paper's
$\chi=1000$ RMS of 0.0071.

As a separate check, applying the same cluster method used in two
dimensions to this chain gave RMS differences of 0.0488 and 0.0186
at $K=7$. The $0.8\pi$ late-time RMS dropped to 0.0054, while the
$0.9\pi$ value rose to 0.1113 (reference 0.0567). We keep the MPS
method for both panels.

## Running and verifying

Run from this directory in an installed TenCirLab environment. Use a
CPU backend and single-threaded BLAS for the four concurrent field traces.

```bash
python main.py --scale test
python main.py --scale default
python verify.py
```

| Scale | State vector patch | Graph bonds | Cluster sizes | Chain bond |
| --- | ---: | ---: | ---: | ---: |
| `test` | First 20 sites | 4 and 2 | 3 and 2 | 4 |
| `default` | All 28 sites | 32 and 16 | 6 and 5 | 64 |

Both scales accept `--out DIR`. Run `verify.py --out DIR` against a
rerun. The smaller test checks normalization, the first kick, Fourier
conventions and exact limits. At default scale the checks also bound
published-curve residuals and compare the two cluster sizes.

An independent six-spin check compares ten periods of an unfused TCNG
circuit against full-weight and full-cluster Pauli propagation, a
brickwork MPS and graph evolution without truncation. Maximum absolute
errors were below $1.1\times10^{-14}$. A perfect $\pi$ pulse also flips
all 133 spins every step. These checks verify the drive convention and
exact limits. They do not establish convergence on a loopy lattice.

[Observables](outputs/observables.npz) contains the angles in units of
$\pi$, truncation parameters, signed trajectories, unshifted spectra
and envelope frequencies. [Reference readings](reference/readings.npz)
come from the [arXiv v2 source](https://arxiv.org/src/2403.16718v2).
The vector paths in `fig2.pdf`, `fig3.pdf`, `fig4.pdf` and `figs15.pdf`
correspond to Figures 1, 2, 3 and S15, including the `ibm_torino`
error-mitigated values and vertical error bars in Figure 1(b,d). We
calibrated ordinates against the plotted ticks, used error-bar midpoints for four omitted polyline
vertices and read Figure 3(d) on its frequency grid. Padding after step 50
in the last row of Figure 2 is NaN. The nine shared hardware spectra
recomputed from Figure 2 agree with the Figure 3 paths within
$1.5\times10^{-5}$. Only plotting and verification load the reference
file. The separate Figure S7 check uses `figs7.pdf` from the same archive.
