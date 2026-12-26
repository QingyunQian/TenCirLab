# Nonstabilizerness and error resilience in noisy quantum circuits

Fabian Ballar Trigueros and José Antonio Marín Guzmán, *Physical Review Letters* **136**, 240602 (2026). This entry follows version 3, in which the main figures differ from the first preprint. [Paper](https://arxiv.org/abs/2506.18976v3) · [Journal](https://doi.org/10.1103/cbjz-x45n) · [Authors' data](https://doi.org/10.5281/zenodo.15688890)

## Protocol

The code encodes $k=N/2$ logical qubits and $N-k$ ancillas, all initialized to zero, with $4N$ alternating layers. Odd layers contain independent, uniform single-qubit Cliffords. Even layers apply $\exp(-i\pi XX/4)$ to uniformly shuffled disjoint pairs. Each physical qubit then undergoes amplitude damping of strength $p$ followed by $R_z(\alpha)$. The inverse encoder and projection of the ancillas onto zero yield a logical state and a syndrome probability. Each curve reuses a seeded set of encoders across noise strengths. Error bars are one standard error across independent encoders.

TensorCircuit-NG supplies the Clifford tableaus, Kraus maps, single-qubit density matrices and pure-state stabilizer Rényi entropy. The transfer map preserves the physical $X$ mask. Grouping paths by this mask avoids constructing a density matrix for each encoder. Identical coherent rotations give a polynomial in the flip mask and Pauli weight. Seeded complex128 tests at $N=4,6,8$ compare an independent dense encoder, noisy density matrix and ancilla projection with the syndrome probability, every conditional logical Pauli expectation and the coherent amplitudes, at absolute tolerance $2\times10^{-12}$. [Dense-circuit tests](../../tests/test_stabilizer_codes.py)

The robustness $\mathcal R$ is the signed stabilizer-decomposition norm of each normalized logical state. We average over encoders whose postselection succeeds and archive the count at each strength. One logical qubit uses the Bloch octahedron, and two or three use a full linear program. At larger sizes a conserved Pauli, when present, labels two orthogonal blocks. Measuring that Pauli preserves each block, and mixing their optimal stabilizer decompositions attains the probability-weighted sum of their norms.

For a general state, a restricted linear program supplies an upper bound. Walsh–Hadamard transforms find violated constraints in fixed-size tiles, and a complete scan certifies a new feasible witness. An existing feasible lower bound can also close the gap. The solver reuses its unrestricted simplex basis within each noise sweep, with an absolute gap tolerance of $2\times10^{-6}$. The four-qubit regression test compares this method with a full primal LP over 36,720 stabilizers on a seeded mixed state. The test generates its vertices from the Clifford orbit of the all-zero state using Stim. [Column generation](https://doi.org/10.22331/q-2024-09-05-1461) · [Robustness tests](../../tests/test_magic.py)

A single-qubit depolarizing control in the verifier uses the same three inputs. Its robustness is $\max(1,(1-p)\lVert\mathbf r\rVert_1)$ throughout the sweep. For any system size, convexity bounds the robustness after global depolarization by $(1-p)\mathcal R(\rho)+p$.

## Figure comparisons

| Panel | Simulation and comparison |
| --- | --- |
| 1(B), decoding fidelity | Independent $N=8,10,12$ Clifford ensembles on all 21 published strengths. Lines show Eq. (3), including $N=20,100$ and the infinite-size step at $p_c=2^{7/4}-2^{3/2}$. The archive also stores the success-weighted mean to compare with the annealed formula. RMS differences from Zenodo are 0.00329, 0.00286 and 0.00255, respectively. The success-weighted estimator differs from Eq. (3) by at most 0.00120 RMS. |
| 1(C), pure damping | Exact per-encoder robustness at $N=4,6,8$. The peak sampled robustness decreases from $1.1214\pm0.0064$ to $1.1111\pm0.0071$ and $1.0924\pm0.0242$. The $N=8$ curve has RMS difference 0.00859 from the authors' values. That curve uses 16 encoders, so the peak position and the size dependence have sizeable sampling uncertainty. |
| 2(A,B), local generation and fidelity boundary | The $\lvert+\rangle$ input attains $\mathcal R=1.25$ at $p=0.75$, the phase state $\lvert H\rangle$ attains $1.50$ at $p=0.5$, and $\lvert0\rangle$ remains at one. The three sampled traces agree with Zenodo. The phase boundary solves $2-p+2\sqrt{1-p}\cos\alpha=2^{1+r}$ at $r=1/2$. |
| 2(C), competing noise | At $\alpha=1.3$, local damping suppresses logical magic even on the error-vulnerable side of the fidelity boundary. The $N=6,8$ curves have RMS differences 0.00666 and 0.02198 from the published traces. For $N=8$ the robustness goes from $2.209\pm0.080$ at $p=0$ to $1.059\pm0.015$ at $p=0.5$. |
| 3(A), concentration under damping | Four sizes $N=6,8,10,12$, each at the 20 published strengths. The plot shows the mean squared Hilbert–Schmidt distance. The numerical archive also includes the mean of $D=\Vert \tilde\rho_U-\bar\rho\Vert _2$ specified by the caption. For the four sizes in ascending order the squared-distance RMS differences from the published artwork are 0.00316, 0.00178, 0.00161 and 0.00045. For the mean distance specified by the paper they are 0.1643, 0.1509, 0.1372 and 0.1248. |
| 3(B,C), coherent contrast | The logical density matrix remains pure for each successful encoder. Panel B uses $N=6,8,10,12,14,16$. The five unlabeled traces in C match $N=8,10,12,14,16$ in order of peak height. The entropy uses natural logarithms as in Eq. (7). RMS differences range from 0.00140 to 0.00889 for distance and from 0.00675 to 0.01249 for entropy. |
| 4, heralded preparation | A two-qubit TCNG circuit prepares a Bell pair, postselects the no-jump Kraus outcome on the system and measures that qubit in the $X$ basis. Applying $Z^b$ to the ancilla gives the same pure state in both branches. Its stabilizer Rényi entropy peaks at $\ln(4/3)=0.287682$ at $p=2(\sqrt{2}-1)=0.828427$. The success probability there is $2-\sqrt{2}=0.585786$. The entropy curve agrees with the 200 published vector vertices to RMS $6.51\times10^{-6}$. |

The Fig. 4 inset in the source artwork labels the feedback gate $X^b$. The manuscript describes a Pauli-$Z$ phase correction. Both simulated measurement branches give $(|0\rangle+\sqrt{1-p}|1\rangle)/\sqrt{2-p}$ after $Z^b$, which is the correction shown here.

For the Fig. 2(C) inset the printed axis reads $\ln\mathcal R/N$. On all 32 shared interior vertices, the main-panel data predict the inset with RMS $1.10\times10^{-5}$ using $\ln\mathcal R/k$ and $0.05475$ using $\ln\mathcal R/N$. Our inset labels $k=N/2$ and shades one standard error. For $N=6$ and 8 the two adjacent points bracketing the apparent crossing at $p\approx0.215$ differ by less than one combined standard error. The simulation does not resolve this crossing or establish a thermodynamic magic threshold.

## Reference data and cost

The calculation and figures run from scratch. Only the verifier reads the compact reference archive. The authors' CC BY 4.0 Zenodo deposit supplies the numerical tables (archive paths below). The v3 source artwork supplies the revised panels absent from the deposit. The plotted markers in this reproduction are independent simulations.

| Reference keys | External data |
| --- | --- |
| `fidelity`, `rom`, `local` | Zenodo 15688890, `Fidelity_ED.csv`, `Rom_AD.csv` and `AD_traces.csv`. The archived column `T` is the phase state labelled $H$ in v3. |
| `mixed`, `mixed_inset` | Vector line vertices from `Images/Fig3_v3.pdf` in the arXiv v3 source, calibrated on the tick marks. The main panel has $p=0,0.05,\ldots,0.95$. The inset comparison uses the shared $0.10$ through $0.45$ vertices. |
| `hs_ad`, `hs_coherent`, `sre` | The v3 source figure `Images/Concent_Bound.pdf`. Straight segments spanning more than one published grid interval are linearly sampled on that grid. |
| `heralded` | The 200 blue curve vertices of `Images/Disitll_AD.pdf` from the same source, calibrated against the published $p$ and entropy ticks. |

Two four-core default runs returned identical values for all 50 archived arrays in 9 min 4 s and 10 min 1 s. The archived run peaked at 2.30 GiB summed RSS across the parent and workers, including shared pages. The two robustness cuts took 1 min 2 s, 4 min 19 s and 1 min 54 s at $N=4,6,8$. Across both runs the $N=8$ stage took 103–114 s for 16 encoders. Scaling this stage to 1,000 encoders gives 1.8–2.0 four-core wall hours for both cuts. A matched run of two encoders at five strengths over both cuts took 19.6 s with the revised solver and 68.5 s with the previous solver on the same four cores and software versions. Peak process RSS was 450 MiB and 439 MiB respectively. Their largest absolute difference was $1.02\times10^{-10}$. On the revised solver alone, clearing HiGHS solver state before every solve took 33.2–36.8 s, versus 16.3–18.1 s with reuse, across two runs in opposite orders. The results agreed within $6.51\times10^{-10}$. [Decision 0014](../../docs/records/decisions/0014-incremental-highs.md)

The test scale includes two independent $N=8$ encoders at five strengths on each cut and took 45 s with 516 MiB peak process RSS.

Figure 1(C) specifies 1,000/500/300 encoders at $N=8,10,12$ on 21 strengths, including two stabilizer endpoints. Figure 2(C) adds $N=6,8,10,12$ at $\alpha=1.3$ on 20 strengths, including the coherent endpoint, where the published $N=12$ robustness reaches 3.84. Its caption gives no ensemble counts. Using the Fig. 1(C) counts at their shared sizes is an extrapolation assumption.

A complete warm pricing pass took 0.0024, 0.087 and 14.1 s on four CPU cores at $k=4,5,6$. At $k=6$ the 2.27 MiB lookup tables cover 315,057,600 stabilizers and the process peaked at 456 MiB. Four simultaneous pricing workers sharing four cores used 1.72 GiB summed RSS, including shared pages. As a unit-cost illustration, 300 encoders at 39 strengths times one unsplit pass of 14.1 s gives 46 four-core wall hours. A solver can need several passes or avoid them by symmetry. This arithmetic alone cannot predict the elapsed time of the ensemble.

| Physical qubits | Encoder index | $(p,\alpha)$ | Certified $\mathcal R$ | Timing |
| --- | --- | --- | --- | --- |
| 10 | 0 | $(0.5,0)$, $(0,1.3)$, $(0.5,1.3)$ | 1.063178, 3.163217, 1.011178 | Complete five-logical-qubit solves with a conserved Pauli. |
| 12 | 2 | $(0.5,0)$ | 1.061122 | 5.63 s solving, 7.08 s including encoder and solver setup. |
| 12 | 2 | $(0.5,1.3)$ | 1.047808 | 11.54 s solving, 12.47 s including setup. |
| 12 | 0 | $(0.5,0)$, $(0,1.3)$ | Open | Timed out at 240 s and 180 s respectively. Peak process RSS within the cutoffs was 502 MiB. |

An independent check reconstructed the six-qubit density matrix and diagonalized two commuting Pauli flags. In each of the four sectors we solved the full signed primal over all 36,720 four-qubit stabilizers generated by a Clifford orbit. The resulting primal–dual gaps at $p=0.5$ were $8.4\times10^{-12}$ or less for damping and $1.16\times10^{-9}$ or less for competing noise. Both primal optima agreed with the single-point solver values to $5\times10^{-11}$.

At $N=12$, encoder 2 splits into four four-qubit sectors at $p=0.5$. Complete 21-strength sweeps on both cuts took 43.94 s and 467 MiB peak RSS at $N=10$ (seed 0), and 87.16 s and 497 MiB at $N=12$ (seed 2), including one extra stabilizer endpoint on the competing-noise cut. If all 500 or 300 encoders cost as much as those symmetry-reduced examples, the two cuts would take 6.1 or 7.3 four-core wall hours at the respective sizes. At $p=0.5$ we checked both cuts for all 300 seeded $N=12$ encoders. At each cut 52 reduced to blocks of at most four logical qubits, 103 needed blocks of up to five, and 145 had no conserved Pauli. The seed-0 timeouts bound those individual runtimes only. The paper-scale ensemble runtime and GPU cost remain open. [Five- and six-logical-qubit solver work](https://github.com/tensorcircuit/TenCirLab/issues/99)

To repeat the two timed sweeps, call `configure()` followed by `magic_chunk((n, [seed], np.linspace(0, 1, 21)))` from the reproduction's `main` module for the $(N,\mathrm{seed})$ values $(10,0)$ and $(12,2)$. Sweep times cover encoder generation, postselection and all LP solves, with Python imports excluded.

Run from the repository root with the project installed.

~~~sh
python reproductions/2026_noisy_circuit_magic/main.py
python reproductions/2026_noisy_circuit_magic/verify.py
~~~

### Certified sweeps at larger sizes

The optional pilot for [#99](https://github.com/tensorcircuit/TenCirLab/issues/99) takes the same predeclared encoder indices 0, 1 and 2 for each size and both cuts. This includes the difficult unsplit $N=12$ encoder 0 and the reduced encoder 2. The default and test scales do not run the pilot.

~~~sh
for n in 10 12
do
    python reproductions/2026_noisy_circuit_magic/main.py --ensemble "$n" --count 3 --seconds 35
    python reproductions/2026_noisy_circuit_magic/verify.py --ensemble "$n"
done
~~~

Each solver reuses its unrestricted simplex basis along a cut and resets between encoders. Pure damping uses 21 strengths including the two endpoints. The competing channel uses the 20 published strengths through 0.95. Each encoder and cut has its own solver deadline. The remaining budget is passed to the incremental HiGHS master on each solve, accounting for its cumulative run time. Pricing tiles, compilation and the small-sector LPs can still overrun the deadline. The first timed-out point is marked in `censored`, and later eligible points on that sweep remain unattempted. The agreement checks compare only strengths with a complete eligible sample.

The separate `ensemble_output` directory holds raw moments and witnesses by seed, postselection probabilities (the identity sum divided by $2^{N/2}$), lower and upper bounds, retained counts, sample means, standard errors, and solver, master and pricing seconds. The process RSS high-water mark is cumulative (KiB on Linux). The largest LP block records the actual logical width after symmetry reduction. A zero-probability postselection contributes no conditional state. One unfinished eligible solve suppresses both the mean and the error at that strength. With fewer than two retained encoders the error is undefined.

Verification reconstructs every witness objective, checks the gaps and recomputes the ensemble statistics. For the two pure-damping samples below it also projects the state and the witness into their conserved Z sectors. Each sector is four qubits. An independent Clifford orbit gives 36,720 stabilizers per sector. We check all witness overlaps, solve a primal LP on nearly tight signed columns and charge any residual Pauli coefficients their full absolute sum. This gives an independent upper bound, since each normalized Pauli admits a unit-cost signed stabilizer decomposition. The tests also solve the full four-qubit primal for a generic mixed state.

| $N$ | Encoder | $p$ | Conserved Z masks | Independent lower | Independent upper |
| ---: | ---: | ---: | --- | ---: | ---: |
| 10 | 0 | 0.5 | 18 | 1.063177537230 | 1.063177537240 |
| 12 | 2 | 0.5 | 2, 60 | 1.061122102037 | 1.061122102275 |

#### A certificate without a symmetry reduction

Before starting the restricted LP, try to pay for each off-diagonal entry of $\rho$ using two-term stabilizers $(|i\rangle+u|j\rangle)/\sqrt{2}$ with $u\in\{1,-1,i,-i\}$. The real and imaginary parts require total weight $2(|\Re\rho_{ji}|+|\Im\rho_{ji}|)$ for each unordered pair. A signed sum of basis states accounts for the residual diagonal.

For a lower bound, select the strongest real or imaginary coherence relative to one endpoint population. Use $W=I-2|i\rangle\langle i|+u|j\rangle\langle i|+\bar u|i\rangle\langle j|$ with the matching phase. A stabilizer has equal probabilities on its support. When both indices are present the expectation lies between $1-4/s$ and $1$ for support size $s\ge2$. With either index absent only the diagonal contributes. This proves dual feasibility. The solver accepts a certificate at an absolute gap of at most $2\times10^{-6}$.

For the unsplit $N=12$ encoder 0 at $p=0.05$ on the pure cut, the interval was $[1.000003993149,1.000004392948]$. An additional full pricing pass over 315,057,600 stabilizers found maximum absolute witness overlap 1 in 14.59 s. The shortcut applies only when both bounds agree to tolerance.

#### Four-qubit blocks without an exact symmetry

For a near-stabilizer state with five or more logical qubits, the solver can keep four independent X masks and partition the basis into cosets of their span. It prioritizes coherences that consume more than the available diagonal population in the pair decomposition. The extra LP is attempted only if that decomposition has at most 0.5% negative weight and the full master has not started.

* **Lower bound.** Each coset is an outcome of measuring commuting Z operators. A projected stabilizer is either zero or proportional to a stabilizer on four qubits. The direct sum of the block witnesses is therefore feasible. Its objective uses the original state.
* **Upper bound.** Pay for cross-block entries with the two-term states above. Subtract their diagonal contributions before solving each signed block LP. A residual block may have negative populations, so the normalized-state shortcuts do not apply. Sum the block bounds and the cost of the pairs. The same absolute gap of $2\times10^{-6}$ determines acceptance. Wider intervals go on to the symmetry reduction or full LP.

For the first five block certificates we also scanned the full five- or six-qubit stabilizer set. The largest absolute witness overlap was within $10^{-14}$ of 1. The verification script independently constructs four-qubit atoms by Clifford orbits and pays for cross-sector terms directly in the density matrix. For the unsplit $N=12$ encoder 0 at $p=0.10$, it obtained $[1.000034453088,1.000035359813]$.

#### Restricted master in the computational basis

At five or more logical qubits, a sparse linear map converts Pauli moments into populations and twice the real and imaginary off-diagonal components. In these coordinates a two-term stabilizer has only three nonzero entries. The master starts with all such rows. A diagonal unit vector is a computational-basis state, and a coherence unit vector is half the difference of two opposite-phase stabilizer states. Each coordinate therefore has a signed decomposition of unit cost.

For the upper bound, sum the absolute row multipliers and charge the residual its full coordinate one-norm. Half the difference of the two reduced costs recovers each residual component because the common penalty cancels. The common objective scale is removed from both terms. For the lower bound, keep the best feasible witness from the four-qubit blocks. When a block has a large gap, optimize its witness on the original block while reusing the shifted LP basis. The unrestricted master tries violated constraints on supports of size at most four first. A new unrestricted witness must still pass the complete stabilizer scan. A previously feasible witness can close the gap without another full scan.

#### Dense pure states under competing noise

At the first strength on this cut the coherent rotation is present even though $p=0$. For a pure state the solver tries to remove fourth-root phases using a diagonal Clifford. It checks that each conjugated X generator is a Pauli by testing its phase ratios against the Walsh characters. In this frame a bounded search finds invertible binary permutations that preserve the populations. The solver ties entries of the real symmetric witness under the group generated by these permutations. Each orbit uses one signed LP variable. The next strength keeps the feasible witness and drops the state-specific constraints.

The orbit average preserves stabilizer mixtures because binary linear permutations are Clifford operations and complex conjugation maps stabilizer states to stabilizer states. The signed row weights therefore pay for a decomposition of the projected target. Distributing each reduced cost uniformly over its orbit preserves its one-norm. The bound also pays for the entire projection residual in the original coordinates, including any error from grouping rounded populations. A residual above $10^{-9}$ skips the reduction. Pricing checks the lifted witness in the original Pauli frame.

At $N=10$, encoders 1 and 2 each admitted eight permutations. Their 1,024 coordinates collapsed to 156 and 123 variables. At $p=0.05$ the states have both coherence quadratures and no nontrivial population-preserving binary permutation. The unrestricted master runs again.

#### Mixed states near the stabilizer polytope

For a fresh five-qubit master with purity at most $2/d$, the solver first tries a nonnegative stabilizer fit. Each round selects atoms from one pricing tile by their correlation with the residual. Adding a constant identity term makes all these overlaps positive without changing their order. L-BFGS-B updates the weights and the next round retains only active atoms. A six-qubit test exceeded the 35 s solve budget, so the fit is limited to five qubits.

For moments $p$, atom matrix $A$ (one stabilizer per row) and weights $x$, the identity witness gives 1 and the primal upper bound is $\|x\|_1+\|p-A^T x\|_1$. Each residual Pauli divided by $d$ has a unit-cost expansion in stabilizer eigenstates. The LP takes over if the fit stalls or the 24 rounds end without a certificate. Fit time counts toward master time.

#### Three-encoder pilot

The previous run used the same coherence master without orbit reduction. Both runs used four shared CPU cores per process and 35 s per encoder and cut. Counts list certified strengths for encoders 0, 1 and 2 in order, out of 21 for pure damping and 20 for competing noise. Current wall times and cumulative process peak RSS include moment generation and writes. Shared load affects the last point reached. The extra two strengths for the already split $N=12$ encoder 2 do not measure the orbit speedup.

| Cut | N | Previous counts | Current counts | Censored sweeps | Wall (s) | Peak RSS (MiB) |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| Pure damping | 10 | 21, 3, 4 | 21, 3, 4 | 2 | 79.72 | 544.4 |
| Competing | 10 | 20, 0, 0 | 20, 1, 1 | 2 | 103.25 | 551.8 |
| Pure damping | 12 | 4, 7, 21 | 4, 7, 21 | 2 | 83.86 | 589.1 |
| Competing | 12 | 0, 0, 6 | 0, 0, 8 | 3 | 106.45 | 589.1 |

The table includes all complete interior pure-damping means and the only complete competing-noise mean. At $p=0$ pure damping gave 1 at both sizes. The SEM measures variation within three encoders. The competing-noise estimate differs substantially from the published curve. The small pilot cannot establish agreement with the paper. Differences use unrounded values.

| Cut | N | p | Retained | Pilot mean | SEM | Published mean | Difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Competing | 10 | 0 | 3 | 3.178104 | 0.012067 | 2.938594 | +0.239510 |
| Pure damping | 10 | 0.05 | 3 | 1.000550 | 0.000105 | 1.008728 | −0.008179 |
| Pure damping | 10 | 0.10 | 3 | 1.002313 | 0.000420 | 1.016099 | −0.013785 |
| Pure damping | 12 | 0.05 | 3 | 1.000450 | 0.000223 | 1.005318 | −0.004868 |
| Pure damping | 12 | 0.10 | 3 | 1.001939 | 0.000952 | 1.010208 | −0.008270 |
| Pure damping | 12 | 0.15 | 3 | 1.004674 | 0.002279 | 1.018525 | −0.013851 |

The largest certificate gap in this pilot was $1.974\times10^{-6}$ or less. The $N=10$ competing-noise values at $p=0$ were 3.163217, 3.201998 and 3.169097. An independent enumeration of affine supports and quadratic phases checked all 2,423,520 stabilizers against each of these three witnesses. The maximum absolute overlap was 1 within $10^{-9}$. For the two new certificates, reconstructing the density matrix from the LP row weights and charging the remaining entries recovered the upper bounds within $6\times10^{-14}$. Solve times also include setup and row insertion.

| Cut | N | Encoder | p | Solve (s) | Master (s) | Pricing (s) | Gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Competing | 10 | 1 | 0 | 7.79 | 5.76 | 1.73 | 9.90e-14 |
| Competing | 10 | 2 | 0 | 6.05 | 3.81 | 1.96 | 6.35e-14 |
| Pure damping | 10 | 1 | 0.10 | 13.44 | 10.81 | 1.90 | 1.92e-6 |
| Pure damping | 10 | 2 | 0.10 | 7.00 | 6.10 | 0.67 | 1.84e-6 |
| Pure damping | 12 | 0 | 0.15 | 10.64 | 7.71 | 2.15 | 1.54e-6 |

Fresh solves with a separate 120 s limit certified two more pure-damping points. For $N=10$ encoder 1 at $p=0.15$ the interval was $[1.003556692488,1.003557441189]$ in 55.96 s. For $N=12$ encoder 0 at $p=0.20$ it was $[1.000277313071,1.000279183904]$ in 34.00 s. That sweep had only 18.33 s left when it reached the point. These standalone checks are excluded from the pilot statistics.

#### Standalone competing-noise checks

Each encoder received a fresh 35 s limit at $p=0.50$, $\alpha=1.3$. At $N=10$ the three estimates were 1.011178, 1 and 1. The mean was **1.003726** (SEM 0.003726), compared with 1.030970 in the paper. The unrestricted master alone timed out for encoder 1 and HiGHS returned `Unknown` for encoder 2. The nonnegative fits certified both within tolerance. Independent checks verified closure of every retained signed Pauli group and reconstructed both upper bounds within $10^{-12}$. At $N=12$ only encoder 2 finished, so the mean and SEM remain undefined. These fresh solves are excluded from the sequential pilot. Cumulative peak RSS was 428.3 MiB at $N=10$ and 473.8 MiB at $N=12$.

| N | Encoder | Solve (s) | Master (s) | Pricing (s) | Result |
| ---: | ---: | ---: | ---: | ---: | --- |
| 10 | 0 | 7.19 | 5.14 | 1.01 | 1.011178, gap 9.65e-7 |
| 10 | 1 | 6.14 | 3.64 | 2.46 | 1, gap 7.42e-10 |
| 10 | 2 | 4.42 | 3.35 | 1.02 | 1, gap 7.74e-7 |
| 12 | 0 | 35.01 | 31.82 | 1.72 | Timeout |
| 12 | 1 | 35.01 | 31.12 | 2.92 | Timeout |
| 12 | 2 | 13.42 | 10.56 | 1.44 | 1.047808, gap 9.64e-7 |

To repeat the independent midpoint checks, run the pilot first and use the saved moments. Run the following from the reproduction directory with the repository on `PYTHONPATH`.

~~~python
from time import perf_counter

import jax
import numpy as np

from tencirlab.magic import RobustnessSolver

jax.config.update("jax_enable_x64", True)
for n in (10, 12):
    order = (1, 2, 0) if n == 10 else (0, 1, 2)
    for seed in order:
        with np.load(f"ensemble_output/mixed_{n}_seed{seed}.npz") as record:
            row = record["moments"][10]
        solver = RobustnessSolver(n // 2)
        try:
            cert = solver.certificate(row / row[0], deadline=perf_counter() + 35)
        except TimeoutError:
            print(n, seed, "timeout", solver.stats)
            continue
        print(n, seed, cert.lower, cert.upper, solver.stats)
~~~

#### Remaining work

The previous $N=10$ encoder 1 trial at $p=0$ on the competing cut timed out after 120 s. Both newly certified encoders now reach $p=0.05$, where the unrestricted masters consumed 26.66 and 28.32 s before the sweep budgets expired. At $N=12$, encoder 0 still has 1,120 orbit variables and encoder 1 has a dense five-qubit sector. Their first strengths timed out with 34.63 and 34.49 s in the master. No unsplit sweep finished. [#99](https://github.com/tensorcircuit/TenCirLab/issues/99) tracks the missing ensembles and full-run cost. Figure 1(C) specifies 500 and 300 encoders. Using those counts for Fig. 2(C) remains a budgeting assumption.
