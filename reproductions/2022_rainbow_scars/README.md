# Rainbow scars from area to volume law

A product of Bell pairs joining mirror sites can be an exact eigenstate embedded in a thermal spectrum. Across the middle every pair is split, so the entropy is maximal. Across a cut containing whole pairs it vanishes. A conserved magnetization produces a tower of these states with a measurable oscillation frequency. [Published paper](https://doi.org/10.1103/PhysRevB.105.L060301) · [arXiv v3 and supplement](https://arxiv.org/html/2107.03416v3)

| Main-text target | Model and observable | Quantitative result |
|---|---|---|
| 1(a,b) | Mean entanglement over fixed-size random bipartitions and the mirror-pair schematic | At the half cut, $S_{\rm av}/N=0.348315$ for the caption's 200 spins. The plotted marker is 0.350077. |
| 2(a,b) | Second-order Rényi entropy of every eigenstate for two cuts of 12 spins | The random model has one scar at $E=1.25$. The local model has two at $E=\pm0.0875$. All three have entropies **4.158883 and 0**. |
| 3(a,b) | Rainbow overlap and the zero-magnetization entropy spectrum | Seven equally spaced energies from $-2.625$ to $3.375$. The largest amplitude is **0.559017** (digitized **0.559027**). |
| 3(c,d) | Collective transverse spin oscillation and inverse lifetime | Without anisotropy the maximum error against $\cos^2(t/2)$ is $1.1\times10^{-13}$ or less. Across 56 published rate markers the largest absolute difference is **0.000962**. |
| 4(c,d) | Inversion-pair correlators after rainbow and Néel quenches | In the last 1.5 units of $t\Omega$, the rainbow correlator's peak-to-peak range is **0.966** with nearest neighbours and **0.209** with all van der Waals couplings. |

The four plots retain the paper's panel labels. Figure 4(a) illustrates the chain geometry. Figure 4(b) measures the maximum overlap of a blockade-projected state with an individual energy eigenstate as the interaction is swept. Neither panel nor the supplementary figures enters the numerical status above.

## Entanglement and spectra

Each split spin-$1/2$ Bell pair contributes $\ln 2$ to the entropy. For a uniformly chosen set of $\ell$ sites, the program counts the cuts with each possible number of split pairs. It gives $S_{\rm av}=\ell(2N-\ell)\ln 2/(2N-1)$. The caption of Figure 1(a) specifies $2N=200$. For each candidate size, we round the horizontal marker coordinates to the nearest integer subsystem length. All 101 markers read from the source agree with the **100-spin** expression to $1.9\times10^{-5}$ in $S_{\rm av}/N$. The maximum difference for the caption's size is 0.00177. Both comparisons can be repeated with the command below.

In Figure 2(a) one complex Hermitian Gaussian draw sets $H_1$, with independent unit-variance real and imaginary entries before Hermitian symmetrization. The right chain is its negative conjugate in reversed site order. The two chains couple through $5\,\mathbf{S}_N\cdot\mathbf{S}_{N+1}$. A TCNG circuit prepares the rainbow state, whose overlap with the eigenvector at $5/4$ is unity to double precision. We used an independent random seed. The mean adjacent-gap ratio is **0.606**, compared with **0.594** in the paper. Figure 2(b) uses Eq. (3) with $J_x=0.20$, $J_y=0.15$ and $J_z=0.25$. Both panels show the entire spectrum. Blue denotes the usual half-chain cut and red the central half of the chain, which contains complete mirror pairs. The source inset reverses the colors used in its caption. Our inset follows the caption and the plotted scar points.

Figure 3(a) diagonalizes Eq. (4) both with and without U(1) symmetry. For six pairs, projection of the rainbow state onto a magnetization sector gives squared overlaps $\binom{6}{k}/2^6$ and energies $E_k=0.375+(k-3)$. Their digitized overlap amplitudes agree to $0.00002$. The plotted energies differ from the equally spaced Hamiltonian eigenvalues by up to 0.12 on the paper's energy axis. Figure 3(b) includes every one of the 924 zero-magnetization eigenstates, over the energy interval from −6.2221 to 6.0531. Within the exact degeneracy at $E=0.375$ we select the projected rainbow direction, which makes the entropy assignment reproducible. Its entropy is $\ln 20$. The remaining orthogonal scar at that energy and the singlet scar at $E=-1.125$ both have entropy $6\ln 2$. Projected $I$ and $Z$ differ only by a phase in each allowed magnetization sector.

## Quenches and agreement

The collective-spin observable in Figure 3(c) is $\langle(S^x)^2\rangle/N$ with $2N$ total spins. Panel (d) labels these total counts as $2N$. The caption specifies **18 spins** and the body text mentions **20**. The displayed result follows the caption, with $dt=0.1$, $\mu=0.5$, $J_x=1$, $J_y=1+D$, $J_z=2$, $\tilde J=0.5$ and $\lambda_c=1.5$. RMS discrepancies against the source curves at $D=0,0.125,0.25,0.5$ are **0.00007, 0.00314, 0.00863, 0.01705**. Repeating the strongest perturbation with 20 spins gives 0.01506.

For Figure 3(d), we fit $1/2+A\exp(-\gamma t)\cos(2\mu t)$ on $0\leq t\leq30$ and fit the resulting $\gamma$ through the origin versus $D^2$. The thin upper envelopes in 3(c) start at the known initial value. The fitted slopes at **12, 14, 16 and 18 spins** are **0.3834, 0.4725, 0.4793 and 0.5172**. Applying the same through-origin regression to the authors' digitized markers gives **0.3798, 0.4715, 0.4780 and 0.5145**. The paper summarizes the golden-rule coefficient as approximately 0.40. All 14 positive anisotropies and both fit parameters for each size are archived.

Figure 4(c) evolves the full $|Z\rangle$ rainbow state, and 4(d) evolves the Néel state, using Eq. (5) in units of $\Omega$. The default has 16 atoms, $V_0/\Omega=12$, and a central spacing $\tilde a=12^{1/6}=1.51309$, consistent with the reported $\tilde a\sim1.51$ and a central interaction equal to $\Omega$. Both central sites have detuning $\Omega/2$. Nearest-neighbour evolution retains the central bond. The all-to-all Hamiltonian includes every $1/r^6$ pair. The comparison below uses the source's vector-line vertices, with simulated values interpolated in time.

| Source trace | Nearest-neighbour RMS error | All-to-all RMS error |
|---|---:|---:|
| 4(c), mirror $XX$ in the rainbow state | 0.02358 | 0.01208 |
| 4(d), mirror $ZZ$ in the Néel state | 0.00051 | 0.00036 |

The largest pointwise difference is 0.0773 in the fast nearest-neighbour $XX$ oscillation. The entropy, tower and lifetime checks are independent of the Rydberg spacing. [Original vector figures](https://arxiv.org/src/2107.03416v3)

## Run and verify

From the reproduction directory, with TenCirLab installed:

~~~sh
python main.py --scale test
python verify.py --out test_output
python main.py
python verify.py --compare
~~~

Both commands accept `--out DIR`. The test simulation writes to `test_output/` and the default simulation writes to `outputs/`. The verifier checks the requested archive against exact eigenstates and unperturbed dynamics. The additional `--compare` option uses default-scale results for comparison with the digitized paper figures.

The test run took 12.7 s on two CPU cores with 443 MiB peak RSS. Two full runs on the same eight CPU cores took **9 min 6 s** and **8 min 32 s**, with peak RSS at most **1.72 GiB**. With the same seed and six BLAS threads, all 24 numerical arrays matched exactly and produced four byte-identical PNGs. A clean rerun with eight BLAS threads took 8 min 33 s. The largest eigensolver difference was 6.4 × 10⁻¹¹ in a nearly zero overlap. Repeating the tower diagonalization at six and eight threads reproduced the respective values exactly. The time traces, fitted rates and four PNGs agreed exactly across all three runs. A warmed 26-vector Krylov block spanning one time unit and ten readouts took 0.063 s and 1.80 s at 14 and 18 spins on the same four cores. Increasing the Krylov dimension from 26 to 36 changed the strongest 18-spin trace by at most $9.9\times10^{-11}$ through $t=5$. Increasing it from 45 to 60 changed both 16-atom long-range observables by less than $4\times10^{-15}$ through $t\Omega=1$. The maximum norm drift in the full run was $2.3\times10^{-13}$.

[Simulation arrays](outputs/results.npz) hold spectra, both cuts, overlaps, all computed time traces, amplitudes, rates and norm errors. [Paper readings](reference/figure_readings.npz) hold coordinates digitized independently from the axes of the authors' vector PDFs. Both archives open with NumPy's default numeric-only loader. The reference arrays are read only by the comparison. Small-system checks enumerate every cut of a six-spin Bell circuit, compare the matrix-free spin action with a Pauli Hamiltonian, and compare both Rydberg observables with a separate dense eigensolver.

The digitized coordinates are adapted from the figures by Christopher M. Langlett and colleagues in arXiv v3, distributed under CC BY 4.0. [Source figures](https://arxiv.org/html/2107.03416v3) · [License](https://creativecommons.org/licenses/by/4.0/)
