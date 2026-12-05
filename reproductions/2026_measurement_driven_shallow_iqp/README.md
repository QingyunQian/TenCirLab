# Measurement-driven IQP sampling on a square grid

Chenfeng Cao and Jens Eisert use mid-circuit measurements and classical feedforward to implement long Pauli rotations with bounded two-qubit depth. Figures 2(a,b) test how well the resulting parity architecture mixes. Figure 3(b) tests whether exact X-basis output probabilities spread over the computational basis at a scale comparable to Haar-random states. [Physical Review Letters **136**, 080601 (2026)](https://doi.org/10.1103/4b99-xmqn) · [arXiv and Supplemental Material](https://arxiv.org/abs/2505.04705)

## Results

| Paper panel | Observable | Reproduction |
|---|---|---|
| 2(a) | Alternating system and auxiliary sites with a sampled Hamiltonian path | The 5 × 5 schematic shows an actual draw from Algorithm 2. |
| 2(b) | Eigenvalues of the standardized architecture covariance | On the 41 × 41 physical lattice, the maximum gap between the cumulative histograms and the published bars is 0.00603 for measured circuits and 0.00787 for local CNOTs in the displayed window. |
| 3(b) | Absolute per-circuit departure from the Haar collision probability | At 25 systems the measured circuit's visible median is 0.00451 against the paper's 0.00401. The controlled-phase/SWAP comparator differs substantially. |

![Sampled checkerboard and architecture spectrum, panels 2(a,b)](outputs/result.png)

![Collision-probability deviations, panel 3(b)](outputs/figure3b.png)

### Architecture

Place 841 system and 840 auxiliary sites on a checkerboard. Each of the four paths starts as a snake and undergoes 2,000 split-and-mend moves. The snake fixes an endpoint pair. On odd squares we randomize its orientation using transposition and a 180° rotation. Run a forward and a backward ladder, resetting the auxiliaries after every X-basis readout. Each directional round uses one copy/write pair on the path and one randomized pair on eligible nearest-neighbour edges. As in Algorithm 1, the extra copy allows $j=i$, and the extra write requires $k>j+1$. We pick eligible neighbours uniformly without replacement within each extra sublayer. On even squares a single lower-left auxiliary corner is absent from the physical lattice throughout the circuit, as in Appendix A. Rerouting takes place on the remaining sites. Reflection about the diagonal through that corner and reversal of the path preserve the same physical systems and the same $n-1$ auxiliary sites in every round.

For each of eight independent circuits per family we propagate the system Z operators through a TCNG stabilizer tableau, build the binary matrix $A$, and diagonalize $(2A-1)(2A-1)^T/n$. The local comparison uses the same 841 logical sites on a compact 29 × 29 grid, with 32 random maximal nearest-neighbour CNOT matchings. The paper specifies comparable depth and shows a representative spectrum. Its instance seeds and local matching schedule are unavailable.

The full-spectrum Kolmogorov distances to the aspect-one Marchenko–Pastur law average **0.00737** for the measured circuits and **0.58353** for the control. The first displayed bin contains 0.1788 and 0.6996 of the respective in-window spectral mass, versus 0.1760 and 0.6918 read from the paper. The archive retains outliers. The largest eigenvalues range from 4.02 to 4.76 for the measured circuits and from 726 to 734 for the controls. Random 32 × 32 minors reach rank at least 30 in **510 of 512** measured samples and **0 of 512** controls. Mean pairwise Hamming distances are 0.500 and 0.500 per bit along the measured rows and columns. Across instances the row-weight width is 0.98–1.46 times the binomial standard deviation. These finite tests address individual parts of Criterion 1. [Eigenvalues](outputs/spectra.npz) · [Per-circuit rank and Hamming diagnostics](outputs/architecture.csv) · [Published and simulated bins](outputs/spectrum_comparison.csv)

### Output collisions

Prepare `|+⟩` on each system qubit. Interleave three layers of independent uniform Z phases in `[0, 2π)` with two staircases, each with two paths. Computational bits $x$ in a measurement round reach system $Bx$ and auxiliary $Cx$. For X-basis outcome $m$, the byproduct has sign $(-1)^{m^T Cx}$. Applying the classical Pauli frame $B^{-T}C^T m$ removes it on every branch. The large runs use this exact corrected logical map. A Walsh transform evaluates the resulting phase polynomial on all bit strings, and a second gives the final X-basis amplitudes. Its state storage grows as $2^n$, with $O(n2^n)$ arithmetic. Both phase evaluation and readout use double precision.

For circuit $C$ let $R_C=(2^n+1)\sum_x p_C(x)^2/2$. Each plotted dot is $|R_C-1|$, following the published vertical axis. The paper also defines an ensemble collision probability. The archive gives the ensemble mean of $R_C$ with a 4,000-resample bootstrap interval over independent **whole circuits**, as well as the full and plot-window medians. The comparison below applies the same approximate visible window $[0.0003,30]$ to both sources. Source markers encode absolute values and their visible counts can be below 1,000.

| Family | System qubits | Our visible median (95% bootstrap interval) | Paper visible median |
|---|---:|---:|---:|
| Measured IQP | 5 | 0.28069 (0.23632–0.32800) | 0.14429 |
| Measured IQP | 8 | 0.09204 (0.07756–0.11129) | 0.10061 |
| Measured IQP | 13 | 0.03421 (0.02935–0.04136) | 0.03898 |
| Measured IQP | 18 | 0.01647 (0.01343–0.02057) | 0.01565 |
| Measured IQP | 25 | 0.00451 (0.00322–0.00549) | 0.00401 |
| Local Z + CNOT | 25 | 0.06514 (0.05111–0.12773) | 0.08708 |
| Local Z + CZ + SWAP | 25 | 0.03609 (0.02590–0.04611) | 6.21042 |

At 25 qubits the measured ensemble mean ratio is **1.01382** (95% interval 1.00746–1.02159, all 96 instances). Of those circuits 92 lie inside the plot window. The paper's visible medians lie inside our measured-family intervals for four of five sizes. The five-qubit value lies outside, as does the controlled-phase/SWAP comparison at every size.

The measured family uses $n=5,8,13,18,25$ on square lattices of sides 3 through 7, with 192, 192, 192, 128 and 96 circuits. Each local family uses $n=6,9,12,16,20,25$, with 192, 192, 192, 128, 128 and 96 circuits. All 2,656 circuit instances are independent draws within their ensemble. The two local controls have the same total native two-qubit layer count as the implementation. In each of the two blocks we use 16 random local CNOT matchings, or 16 layers alternating a uniformly phased controlled-phase matching and a SWAP matching. Both controls have three single-Z epochs. The paper gives gate sets and comparable depth but leaves the per-layer local pairing and gate distribution unspecified.

The End Matter counts $4\mathfrak D$ two-qubit layers per staircase. Explicitly scheduling both copy/write pairs of Algorithm 1 gives four sublayers per directional round, or $8\mathfrak D$ per staircase. The measured state construction uses the same rounds under either count. For the Figure 3 controls we also ran 16 total native layers at all six sizes, with 48 seeded circuits per size and family. At 25 qubits the respective CNOT and controlled-phase/SWAP medians became **1.192** and **0.977** (95% intervals 0.978–1.553 and 0.601–1.124). Depth strongly affects these controls. Neither tested random controlled-phase schedule explains the published 6.210. The overall reproduction is **partial**.

The result concerns finite-size anticoncentration at fixed two-qubit depth. The inference of classical sampling hardness in the paper additionally assumes its average-case hardness conjecture and noncollapse of the polynomial hierarchy. Figure 2(c,d)'s minimum-depth scans, Figure 3(a)'s entanglement cost, Figure 3(c,d)'s noise tests and Figure 4's reservoir classifier are outside this reproduction. [All collision probabilities](outputs/collisions.csv) · [Ensemble statistics and paper markers](outputs/collision_summary.csv)

## Running and verifying

Run these commands in the reproduction directory with the TenCirLab environment active.

```sh
python main.py --scale test --out test-results
python main.py --scale default --workers 6
python verify.py
python main.py --scale default --control-depth 16 --circuits-per-size 48 --workers 3 --out depth16-results
```

Independent seeds depend only on experiment, family, size and circuit index. Worker count changes scheduling. Specifying `--circuits-per-size 1000 --out paper-statistics` reproduces the plotted order of repetition at every published coordinate. Two thousand routing moves are used for both the default and depth comparison. The test scale uses six moves and tiny registers.

`verify.py` explicitly evolves five systems and four auxiliaries with physical TCNG gates. It checks every one of the 16 X-readout branches in each of eight successive rounds, then compares the corrected final probabilities with the Walsh calculation to absolute tolerance $2\times10^{-12}$. It checks fixed physical system and auxiliary site sets across eight seeds at sides 4, 6 and 7. It also checks direct controlled-phase/SWAP evolution on six sites, Eq. (A4) on a bare ladder, and the truncated projector identity behind Theorem 1 at every allowed nonzero discrete angle for $k=1,2,3$ on all 128 seven-bit basis strings.

The cold test took 9.6 s on two CPU cores (396 MiB peak RSS). The default took **8 min 47 s** with six CPU workers sharing 24 cores. Their process tree reached 9.29 GiB proportional set size sampled every two seconds. On a fixed four-core allocation, two warmed runs per coordinate included circuit construction, both transforms and the synchronized collision reduction. Mean times were 0.404 s for the measured 18-qubit circuit and 15.98, 18.35 and 15.19 s for the three 25-qubit families. Peak single-process RSS reached 1.67 GiB. Summing these measured costs across all 17 coordinates projects to **14.36 four-core wall hours** for 1,000 circuits per coordinate, before cold compilation. The full Figure 2 diagnostics took 1.22 s at 21 × 21 and 4.65 s at 41 × 41 (314 and 337 MiB peak RSS).

The comparison tables in `reference/` come from the authors' vector plots in arXiv v3. In Figure 2(b), the linear ticks 0–4 calibrate the bin edges and logarithmic density ticks calibrate the heights. We normalize each displayed histogram to unit mass within its plotted edges. Figure 3(b) uses the centers of the colored markers, resolves the horizontal groups by the 6–26 ticks, and calibrates their log heights against 1 and 0.001. Markers outside the panel are excluded. These readings describe what is visible in the published figure. The paper directs requests for the underlying data to the authors. [Author source and figures](https://arxiv.org/src/2505.04705v3) · [Published spectrum bins](reference/paper_spectrum_bins.csv) · [Published collision quartiles](reference/paper_collision_markers.csv)
