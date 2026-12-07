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

For a pure Y field, a basis label $g$ records a product $Y^g$ applied to the toric-code reference state. A field term flips one bit of $g$, and a stabilizer multiplies the state by its syndrome sign. We include each field edge whose complete syndrome lies inside the finite cylinder. These syndromes are independent because an empty syndrome forces the horizontal edge flips and then the vertical edge flips to vanish, column by column from the open end. We initialize the DMRG sweep from both field directions around the first-order transition and take the lower variational energy at each overlap field.

The field sweeps call `tensorcircuit.tnalg.make_dmrg_sweep`, build the operators with `tensorcircuit.tnalg.compile_mpo`, and use `tencirlab.mps_sampling` for 2,000 shots per plotted point. The plotted uncertainties are standard errors across shots. The reference curves use infinite-cylinder DMRG at higher bond dimensions. Their $h_Z=0.34$ and $h_Y=1$ guides are marked on the plots.

## Pooling and comparison

The uncorrelated layer retains one site per $3\times3$ cell and follows the eight CNOT controls drawn in Supplemental Fig. 10(a). The Toffoli gates with two controls inside the same cell cancel in pairs. The correlated first layer shifts the plaquette sublattice so a Pauli-Y error is a diamond, then keeps one site per $2\times2$ cell. The noise-only simulation samples independent edge errors by geometric gaps and propagates their syndromes in batches of independent snapshots. [Supplemental gate diagrams](https://arxiv.org/html/2407.04114v2)

The finite-depth crossing estimates in Figures 4 and S9 are **2.262%** and **3.487%**, compared with **2.28%** and **3.48%** in the paper. We refine the probability grid around each published guide. The estimator finds the unique descending crossing of depths 3 and 6 in the range where the depth-three output is between 0.55 and 0.97, then interpolates over the sampled brackets [2.205%, 2.280%] and [3.480%, 3.500%]. Both measured unpooled curves agree with the independent-error formula $(1-2p)^4$ within $1.2\times10^{-4}$. The RMS errors of the deepest curves against the digitized paper are 0.0341 and 0.0212.

The energy-curvature maximum of the $18\times9$ Z-field cylinder is at $h_Z=0.345$. At the paper's shared Figure 3 field points, the RMS residuals are 0.0136, 0.0039 and 0.0174 at depths 0, 1 and 2. The near-critical inset is more sensitive. Its corresponding residuals are 0.0231, 0.0562 and 0.1557. At $h_Z=0.34$, increasing the bond dimension from 48 to 64 changes the energy per plaquette by $1.91\times10^{-4}$.

For the Y-field model, direct diagonalization of a physical $3\times2$ torus with fields confined to a $2\times2$ window agrees with the Y-error orbit energy to $3.2\times10^{-14}$ at $h_Y=0.6,1.0,1.4$, after subtracting the constant exterior stabilizer energy.

On the correlated $12\times6$ cylinder, increasing the bond dimension from 32 to 48 changes the energy per check by $4.5\times10^{-6}$ at $h_Y=0.90$ and $1.21\times10^{-4}$ at $h_Y=1.10$. At these two fields, the depth-two readouts change by 0.0233 and 0.0123 with independently sampled shots.

In Figure 5 at $h_Y=0.90$, depth-two pooling gives 0.6335 for the uncorrelated cylinder and 0.8810 for the correlated cylinder. Their depth-zero readouts are 0.6890 and 0.6933, respectively. These finite-window contrasts include the endpoint columns at depth zero, and the depth-two light cones can touch the open ends. The paper extracts bulk readouts from infinite-cylinder samples. Both finite cylinders jump between $h_Y=1.10$ and $1.15$. The paper shows both degenerate branches at $h_Y=1$. Each finite-cylinder field point in our plots shows the branch with the lowest variational energy. The depth-two RMS residuals against the paper are 0.1552 and 0.2779, respectively, with the degenerate point $h_Y=1$ excluded from the interpolation.

## Runtime

The cold-size run took 1 min 34 s at 871 MiB peak RSS. The default workloads were measured on four CPU cores per stage. Their sum is 49 min 55 s, with a maximum stage peak RSS of 2.00 GiB.

| Stage | Wall time |
| --- | ---: |
| Figure 3 field sweep | 10 min 21 s |
| Figure 4 noise sweep | 11 min 11 s |
| Figure 5(a) field sweep | 17 min 30 s |
| Figure 5(b) field sweep | 6 min 27 s |
| Supplemental Figure 9 noise sweep | 4 min 25 s |

The Z-field sweep used 75 DMRG sweeps across 21 fields. A crude extrapolation
from the warm bond-dimension-64 sweeps, cubic in bond dimension and linear in
length at fixed width, gives 32–39 four-core CPU hours per sweep at
$27\times9$ and bond dimension 1,250. The observed 75-sweep count gives a
scale of 2,400–3,000 hours on this finite solver. At the paper's sample
windows, the MPS and two padded environments would occupy about 68 GiB
for the Z-field run and 153 GiB and 70 GiB for the two Y-field runs,
before local solver workspace is allocated.

## Run

```bash
python reproductions/2025_toric_code_qcnn/main.py
python reproductions/2025_toric_code_qcnn/main.py --scale test
python reproductions/2025_toric_code_qcnn/verify.py
```

The `outputs/observables.npz` archive contains per-field readouts, sampling errors, energy densities and sweep energies, and the depth-resolved noise curves. `reference/paper_readings.npz` contains vector readings from the cited arXiv source for comparison.
