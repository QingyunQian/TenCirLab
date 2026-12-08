# Nonstabilizerness and error resilience in noisy quantum circuits

Fabian Ballar Trigueros and José Antonio Marín Guzmán, *Physical Review Letters* **136**, 240602 (2026). This entry follows version 3, in which the main figures differ from the first preprint. [Paper](https://arxiv.org/abs/2506.18976v3) · [Journal](https://doi.org/10.1103/cbjz-x45n) · [Authors' data](https://doi.org/10.5281/zenodo.15688890)

## Protocol

The code encodes $k=N/2$ logical qubits and $N-k$ ancillas, all initialized to zero, with $4N$ alternating layers. Odd layers contain independent, uniform single-qubit Cliffords. Even layers apply $\exp(-i\pi XX/4)$ to uniformly shuffled disjoint pairs. Each physical qubit then undergoes amplitude damping of strength $p$ followed by $R_z(\alpha)$. The inverse encoder and projection of the ancillas onto zero yield a logical state and a syndrome probability. Each curve reuses a seeded set of encoders across noise strengths. Error bars are one standard error across independent encoders.

TensorCircuit-NG supplies the Clifford tableaus, Kraus maps, single-qubit density matrices and pure-state stabilizer Rényi entropy. In the repeated noisy calculations the transfer map preserves the physical $X$ mask. This groups the input stabilizers and decoded logical Paulis before summing the channel paths. Identical coherent rotations also admit a short polynomial indexed by flip mask and Pauli weight. Independent dense-circuit checks at $N=4,6,8$ agreed to $7.8\times10^{-16}$ on logical Pauli expectations and $3.4\times10^{-16}$ on syndrome probabilities.

The robustness $\mathcal R$ is the signed stabilizer-decomposition norm of each **normalized** logical state. We average those norms across encoders. The solver uses the Bloch octahedron for one qubit, a full linear program for two or three, and a smaller linear program with constraints added from the full stabilizer dictionary for four. Its upper and feasible lower bounds differ by at most $2\times10^{-6}$ in that last case. Each pricing pass uses a fast Walsh–Hadamard transform over all commuting stabilizer groups, retains the strongest constraints in bounded blocks and computes the maximum violation over the whole dictionary. At Clifford endpoints some encoders have exactly zero syndrome probability. The averages use the encoders whose postselection succeeds, with the counts recorded in the archive.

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

With four CPU cores the four-figure default run took 19 min 1 s. The sampled sum of resident memory across the parent and workers peaked at 2.11 GiB (including shared pages). Fidelity took 43 s in total, damping concentration 73 s and coherent observables 49 s. Exact robustness for the two channels took 1 min 9 s, 4 min 21 s and 10 min 24 s for $N=4,6,8$. On the CI dependency versions the four-figure test scale took 22 s and 473 MiB peak process RSS.

The paper used 1,000/500/300 encoders at $N=8,10,12$ for Fig. 1(C). A full column-pricing pass with bounded candidate selection took roughly 0.0016 s, 0.083 s and 10.0–14.2 s on four CPU cores for $k=4,5,6$. At $k=6$ it tested all 315,057,600 stabilizer states and peaked at 4.9 GiB process RSS, down from 7.84 GiB with the dense character product. Setting up the reusable six-qubit dictionary took 51 s in one run and 548 s in another on the shared CPU. At $N=12$, one pass on each of 300 encoders at the 19 interior strengths accounts for about 16–22 four-core hours. A nontrivial state needs multiple passes and restricted linear programs. At $p=0.5$ one seeded five-qubit solve exceeded 185 s and a six-qubit solve exceeded 240 s, including setup, without closing the primal–dual gap. Peak process RSS in these pilots was 0.54 and 4.96 GiB respectively. These limited runs do not establish a full-scan runtime. The larger robustness ensembles remain open.

Run from the repository root with the project installed.

~~~sh
python reproductions/2026_noisy_circuit_magic/main.py
python reproductions/2026_noisy_circuit_magic/verify.py
~~~
