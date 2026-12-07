# Two-dimensional toric-code phase recognition

Leon C. Sander, Nathan A. McMahon, Petr Zapletal, and Michael J. Hartmann, *Phys. Rev. Research* **7**, L042032 (2025). [Published paper](https://doi.org/10.1103/vpyw-nszk) · [Preprint and supplemental material](https://arxiv.org/abs/2407.04114v2)

The phase-recognition circuit applies a Clifford convolution to expose the toric code's plaquette and vertex syndromes. The pooling stages correct nearby errors, keep a subset of the qubits, and report the mean sign of the remaining syndromes. We evaluate the same gates as Boolean operations on the syndrome snapshots.

| Target | Observable |
| --- | --- |
| Figure 3 | Depth-zero, one, and two plaquette readouts across the Z-field transition, including the near-critical inset. |
| Figure 4 | Seven depths on a torus with independent Pauli-Z errors. |
| Figure 5(a,b) | Uncorrelated and correlated pooling across a Y field with independent Pauli-Y errors of probability 0.03. |
| Supplemental Figure 9 | Seven depths for Pauli-Y noise. The first layer uses correlated pooling and later layers use the uncorrelated rule. |

## Ground states and sampling

For a pure Z field, fix the vertex stabilizers to $+1$ and use plaquette spins. After a dual basis rotation, the plaquette operators are onsite $Z$ and the edge field becomes nearest-neighbor $XX$. The finite cylinder is open along its length and periodic around its circumference. We average only the targets whose causal cones fit between the open ends at each depth.

For a pure Y field, a basis label $g$ records a product $Y^g$ applied to the toric-code reference state. A field term flips one bit of $g$, and a stabilizer contributes the sign of its syndrome. Keep both edge orientations in every column. At the left end the vertex check omits the exterior horizontal edge. At the right end the plaquette check omits the exterior vertical edge. The coupling on every retained term is unity at $h_Y=1$.

Let $M$ map edge bits to check bits in (vertex, plaquette) order and let $R$ reverse the open columns. The boundary terms make $M^T=RMR$. For the chosen windows the length is a multiple of the circumference, and $M$ is invertible over $\mathbb{F}_2$. The basis transform $U=FRP_M$, with Hadamards $F=H^{\otimes N}$ and $P_M|g\rangle=|Mg\rangle$, exchanges checks and fields and satisfies $U H(h_Y) U^\dagger=h_Y H(1/h_Y)$. An exact $2\times2$ test compares the two MPOs as dense matrices under this transform.

The native TensorCircuit-NG solver follows the topological branch from the low-field side and uses the reflected X-basis readout of the reciprocal-field MPS for the polarized branch. At $h_Y=1$ both phase-selected variational states have the same energy by symmetry. The finite Hamiltonian has a unique symmetric ground state because its single-bit flips connect the full error basis. The plotted states represent the two phase limits. The paper obtains the two limits with distinct infinite-cylinder iDMRG initializations.

We draw 2,000 shots per point through `tencirlab.mps_sampling`, which calls `tensorcircuit.MPSCircuit.sample`. We add independent Pauli-Y noise with probability $0.03$ on each edge before pooling. The noise uses the same open-window syndrome map as the Hamiltonian, with wrapping only around the circumference. For Figure 5, each accepted light cone leaves at least one column between its check support and either end. For uncorrelated pooling, a shot contributes both stabilizer marginals. The standard error across these shots includes their covariance. The MPO compiler and DMRG sweep are native APIs in TensorCircuit-NG's experimental `tnalg` module.

## Pooling and comparison

The uncorrelated layer retains one site per $3\times3$ cell and follows the eight CNOT controls drawn in Supplemental Fig. 10(a). The Toffoli gates with two controls inside the same cell cancel in pairs. The correlated first layer shifts the plaquette sublattice so a Pauli-Y error is a diamond, then keeps one site per $2\times2$ cell. The noise-only simulation samples independent edge errors by geometric gaps and propagates their syndromes in batches of independent snapshots. [Supplemental gate diagrams](https://arxiv.org/html/2407.04114v2)

The finite-depth crossing estimates in Figures 4 and S9 are **2.262%** and **3.487%**, compared with **2.28%** and **3.48%** in the paper. We refine the probability grid around each published guide. The estimator finds the unique descending crossing of depths 3 and 6 in the range where the depth-three output is between 0.55 and 0.97, then interpolates over the sampled brackets [2.205%, 2.280%] and [3.480%, 3.500%]. Both measured unpooled curves agree with the independent-error formula $(1-2p)^4$ within $1.2\times10^{-4}$. The RMS errors of the deepest curves against the digitized paper are 0.0341 and 0.0212.

The energy-curvature maximum of the $18\times9$ Z-field cylinder is at $h_Z=0.345$. At the paper's shared Figure 3 field points, the RMS residuals are 0.0136, 0.0039 and 0.0174 at depths 0, 1 and 2. The near-critical inset is more sensitive. Its corresponding residuals are 0.0231, 0.0562 and 0.1557. At $h_Z=0.34$, increasing the bond dimension from 48 to 64 changes the energy per plaquette by $1.91\times10^{-4}$.

In the $h_Z=0.28$–$0.40$ interval, all ten points reached the five-sweep cap. At $h_Z=0.345$ the last energy change per plaquette was $9.86\times10^{-6}$, above the $2\times10^{-7}$ stopping tolerance.

An offline check diagonalized a physical $3\times2$ torus with fields confined to a $2\times2$ window. Its energies agreed with the earlier, clipped Y-error orbit to $3.2\times10^{-14}$ at $h_Y=0.6,1.0,1.4$ after subtracting constant exterior stabilizers. The repository test covers the new self-dual MPO separately.

### Figure 5 boundary control

The earlier termination kept all $2LW$ checks and $2(L-1)W$ field edges. The unperturbed topological and polarized product states then have equal variational energies at $L/(L-1)$, giving 1.059 and 1.091 at the two earlier lengths. This is a surface bias whose relative contribution grows as the length shrinks. With the same window lengths, keeping the missing field edges restores the exact exchange of checks and fields. The earlier Y scan also hit the five-sweep cap at several fields between 1.05 and 1.20. At $h_Y=1$ the two original directions either had unequal final energies or converged to the same branch.

Using the two self-dual $\chi=32$ states, we estimated the linearized shift from deleting the end fields. The shifts are +0.0459 and +0.0741 at the earlier $18\times9$ and $12\times6$ windows. With the longer cylinders, the shifts fall to +0.0302 at $27\times9$ and +0.0460 at $18\times6$. Each value is the difference in end-field expectation divided by the difference on the remaining fields. The estimate evaluates the perturbation on fixed states.

On the clipped $12\times6$ cylinder, extending the directional runs to up to 15 sweeps still brackets the crossing between $h_Y=1.100$ and $1.125$. At 1.100 the mean field polarization of the two states is 0.370 and 0.799. The polarized state is higher in energy by $3.13\times10^{-4}$ per check. At 1.125 it is lower by $9.47\times10^{-3}$ per check. Both branches are resolved at each field, even with the original open ends.

### Figure 5 readouts

The finite-window curves reproduce both phase branches at $h_Y=1$ and the improvement in the near-critical readout from using correlated pooling. Against the authors' vector points, including the two critical points, the depths 0–2 RMS errors are 0.0112, 0.0178, and 0.0289 in (a), and 0.0039, 0.0057, and 0.0147 in (b).

| Panel and depth-two output | Topological at $h_Y=1$ | Polarized at $h_Y=1$ |
| --- | ---: | ---: |
| (a) TCNG | 0.4965 ± 0.0142 | −0.0085 ± 0.0158 |
| (a) paper | 0.5580 | 0.0055 |
| (b) TCNG | 0.7920 ± 0.0103 | −0.0020 ± 0.0159 |
| (b) paper | 0.7700 | −0.0085 |

The largest residual is 0.0615 on the topological depth-two branch of Figure 5(a). At $h_Y=0.90$, uncorrelated pooling reduces the readout from 0.6792 to 0.5925, while correlated pooling raises it from 0.6786 to 0.8555. The correlated run at $h_Y=1$ changes its energy per check by $3.48\times10^{-5}$ as $\chi$ increases from 32 to 48. The two depth-two readouts change by 0.0015 and 0.0035. The last sweep change at $\chi=32$ is $1.25\times10^{-7}$ in (b) and $7.57\times10^{-7}$ in (a), where the sweep cap was reached.

To test the remaining amplitude difference in (a), we sampled the same central $27\times9$ window from cylinders of lengths 27 and 36, with circumference 9, $\chi=32$, and 8,192 shots at each field. The depth-two topological readouts at $h_Y=1$ are $0.4886\pm0.0072$ and $0.4883\pm0.0072$. At $h_Y=0.90$ they are $0.5945\pm0.0067$ and $0.5912\pm0.0067$. The residual persists when increasing the length at fixed width and bond dimension. On the matched $18\times9$ cylinder, increasing $\chi$ from 32 to 48 changes the critical energy per check by $8.04\times10^{-5}$.

## Runtime

The cold-size run took 3 min 03 s at 1,012 MiB peak RSS. The default workloads were measured on four CPU cores per stage. Their sum is 89 min 24 s, with a maximum stage peak RSS of 2.67 GiB.

| Stage | Wall time |
| --- | ---: |
| Figure 3 field sweep | 18 min 38 s |
| Figure 4 noise sweep | 25 min 32 s |
| Figure 5(a) field sweep | 27 min 37 s |
| Figure 5(b) field sweep | 9 min 07 s |
| Supplemental Figure 9 noise sweep | 8 min 29 s |

The Z-field sweep used 75 DMRG sweeps across 21 fields. A crude extrapolation
from the warm bond-dimension-64 sweeps, cubic in bond dimension and linear in
length at fixed width, gives 32–39 four-core CPU hours per sweep at
$27\times9$ and bond dimension 1,250. The observed 75-sweep count gives a
scale of 2,400–3,000 hours on this finite solver. At the paper's sample
windows, the real float64 MPS and two padded environments would occupy about
63 GiB for the Z-field run and 156 GiB and 69 GiB for the two Y-field
runs, before local solver workspace is allocated. [iDMRG component tracking](https://github.com/tensorcircuit/TenCirLab/issues/79)

## Run

```bash
python reproductions/2025_toric_code_qcnn/main.py
python reproductions/2025_toric_code_qcnn/main.py --scale test
python reproductions/2025_toric_code_qcnn/verify.py
```

The `outputs/observables.npz` archive contains per-field readouts, sampling errors, energy densities and sweep energies, the Figure 5 boundary-bias estimates, and the depth-resolved noise curves. `reference/paper_readings.npz` contains vector readings from the cited arXiv source for comparison.
