# Classically Estimating Observables of Noiseless Quantum Circuits

[Angrisani et al., Phys. Rev. Lett. **135**, 170602 (2025)](https://doi.org/10.1103/lh6x-7rc3) · [Preprint and supplement](https://arxiv.org/abs/2409.01706v2)

**Figure 2** asks how accurately a low-weight Pauli expansion can estimate a
corner spin after the light cone has reached all 64 qubits. At cutoff $k=3$ the
largest mean squared error across six depths is $9.874\times10^{-4}$.
The probability of finding a large operator and its contribution to the
expectation can be very different.

![Mean square error, measured CPU time and Pauli weights on the eight-by-eight grid](outputs/figure2.png)

## What matches the paper

| Panel | Published result | This run |
| --- | --- | --- |
| (a) | $k=3$ stays below $10^{-3}$, with about $5.70\times10^{-5}$ at $L=3$ | $9.874\times10^{-4}$ at $L=1$, $5.345\times10^{-5}$ at $L=3$ and $2.47\times10^{-7}$ at $L=6$ |
| (b) | About 10 s for $k=3$, $L=3$ on one laptop CPU thread | 0.467 s for the same size after warm-up on four CPU cores |
| (c) | Modal weights 1, 41, 46, 47 at $L=1,2,3,4$ | The same four modes. Half the sum of absolute bin differences is 0.0069, 0.0078, 0.0070 and 0.0047. |

The inset at $L=4$, weight 2, gives $1.14\times10^{-5}$ compared with
$5.55\times10^{-6}$ in the figure. This small bin differs by a factor of
two even though the full histograms agree closely. At the same depth,
our weight-3 point is visible at $2.37\times10^{-6}$, above the
$10^{-6}$ axis floor. The paper shows no corresponding point above that
floor. The other 16 visible inset points agree within 13%.

The grey variance curve agrees within 1.6% at every depth. Of the 20 visible
MSE markers, 18 agree within 12%. The two exceptions are $k=4$ at repetitions
3 and 4. This is why the overall status is **partial** even though the
headline accuracy result holds at full size. The per-batch standard errors
cover our sampling uncertainty only. The paper gives neither a seed nor
per-marker sampling errors.

| $L$ | Figure 2(a), $k=4$ | Path estimate ± one standard error | Direct sampling check |
| --- | --- | --- | --- |
| 3 | $2.24\times10^{-5}$ | $(1.276\pm0.021)\times10^{-5}$ | $1.258\times10^{-5}$ |
| 4 | $5.31\times10^{-6}$ | $(2.323\pm0.043)\times10^{-6}$ | $2.208\times10^{-6}$ |

The two absolute differences amount to 1.61% and 3.79% of the corresponding
zero-estimator variances in the paper. Relative to the much smaller $k=4$
errors themselves, the estimates are 43% and 56% lower.

The last column comes from an independent check with 24 million paths.
For each bond we sampled the binary branches of the 15 elementary rotations
in the same ZXZ convention as the main run, without resampling or averaging
the last spin axes. Only 302 and 53 paths crossed the cutoff and ended on
I/Z strings. The exact binomial 95% intervals for this check alone are
$[1.120,1.409]\times10^{-5}$ and $[1.654,2.889]\times10^{-6}$.
Moving the cutoff to the end of each SU(4) block on the same paths lowers
the estimates further to $6.79\times10^{-6}$ and $1.17\times10^{-6}$.
Weighting discarded paths by $3^{-w}$ as in the inset gives
$1.262\times10^{-5}$ and $2.368\times10^{-6}$.

A second check propagates the surviving second moments deterministically.
Orthogonality of paths gives the following identity by Eq. (B21) in arXiv v2.

$$
\mathrm{MSE}_3-\mathrm{MSE}_4
=\mathbb E[f_4^2]-\mathbb E[f_3^2].
$$

The right side is $4.091\times10^{-5}$ and $7.236\times10^{-6}$ at the
two disputed depths. Our sampled differences agree within 0.6% there and
within 1.3% over all six depths. The differences read from the paper are
$3.459\times10^{-5}$ and $5.519\times10^{-6}$. The source of this discrepancy
is unresolved. Neither the figure readings nor the timing data affect the
estimated errors.

## Circuit and estimator

Start at $Z_0$ and propagate in the Heisenberg picture toward the zero input.
Each repetition traverses all 112 open-grid bonds in diagonal order, visiting
right and then down from each site. We use the
[staircase](https://github.com/SparqleSim/PauliPropagation.jl/blob/26d7f2d33c0ee986c876727901f7e196b08c55e8/src/Circuits/topologies.jl#L146-L176)
and [KAK gate convention](https://github.com/SparqleSim/PauliPropagation.jl/blob/26d7f2d33c0ee986c876727901f7e196b08c55e8/src/Circuits/builders.jl#L200-L229)
of the authors' library. The paper calls the gates random SU(4). We take
the 15 elementary angles independently uniform over one period, consistent
with the [full-period error estimator](https://github.com/SparqleSim/PauliPropagation.jl/blob/26d7f2d33c0ee986c876727901f7e196b08c55e8/src/numericalcertificates.jl#L4-L24).
This parameter measure differs from Haar measure on SU(4). In a separate
two-million-path check, Haar gates give a mean weight of 28.81 after one
repetition, compared with 21.31 for the default KAK run and about 21.30 in
Figure 2(c). Each block has local ZXZ rotations on both sites, XX, YY and
ZZ couplings, and another local pair of ZXZ rotations. Propagation reverses
this order.

We use `tc.pauliprop.PauliPropagationEngine(2, 2).get_ptm_2q` to compute the
15 two-site Pauli transfer matrices and reorder both axes by Pauli weight.
Each quarter turn gives a signed permutation $Q$ that determines both the
continuous-angle action and the path probabilities.

- **(a)** For independent uniform angles, each anticommuting Pauli stays
  or switches to its partner with equal probability. Commuting Paulis stay
  fixed. We compose these squared transfer matrices and record whether a
  path ever visited a two-site term within a block. Dropping only at block
  boundaries would keep paths that previously exceeded $k$. Equation (A21)
  of the PRL End Matter, Eq. (H6) in arXiv v2, gives the MSE from paths
  that exceed $k$ and end on I/Z strings.
  We integrate the last ZXZ rotations conditionally. Between repetitions
  we resample with weight $h(w_{new})/h(w_{old})$ where $h(w)=2^{-w}$,
  carrying the normalization and removing the incoming tilt at measurement.
  This keeps rare low-weight paths represented. The zero estimator has
  MSE $\mathrm{Var}[f]$ since the mean vanishes.
- **(b)** On each anticommuting subspace the rotation is
  $I\cos\theta+Q\sin\theta$. For every fixed choice of spectator Paulis we
  propagate the 15 active coefficients, or six when only one more site
  is allowed. The latter projection is applied after each rotation.
  The packed basis has $\sum_{w=1}^{k}3^w\binom{64}{w}$ coefficients with
  no magnitude pruning. Timings cover block assembly, a sweep and the
  synchronized zero-state readout for each successive prefix of one seeded
  circuit. They exclude setup, angle generation and compilation. Short runs
  ($k=1,2$) report medians of nine trials. Absolute times depend on the
  hardware and implementation. For example, the $k=1$ prefix timings are
  2.81–16.6 ms here and 0.13–0.73 ms in the figure. For $k=4$ the six
  repetitions take 71.1 s here and about 2,040 s in the figure.
- **(c)** A separate set of unweighted paths measures the final weight $w$.
  The inset plots $P(w)3^{-w}$, as specified in the figure's
  [LaTeX source](https://arxiv.org/src/2409.01706v2) and confirmed by the bars.
  Panel (a) uses the actual I/Z overlap, since finite ZXZ sequences retain
  some dependence on the incoming Pauli axis.

## Why the 64-site sweep uses packed coefficients

In `tensorcircuit-nightly 1.11.0.dev20261207`, the global
`PauliPropagationEngine(64, k)` allocates an int32 neighbor table of shape
`(dim + 1, 64, 4)`. Its size alone is 1.09 GiB at $k=3$ and 50.17 GiB at
$k=4$, calculated from the shape before accounting for the basis or workspace.
`SparsePauliPropagationEngine` keeps a fixed number of terms by magnitude,
which can discard terms inside the weight cutoff.

Figure 2 truncates by weight alone. For the traceless corner spin,
`low_weight_evolution` stores all 52,608,720 nonidentity coefficients at
$k=4$ and computes each bond's indices on demand from the colexicographic
rank of the occupied sites. The full default run peaked at 1.06 GiB RSS.

## Running and verifying

Run from this folder with TenCirLab installed.

```bash
python main.py --scale test
python verify.py --out test_output
python main.py
python verify.py
python verify.py --moments
```

The test uses a $3\times3$ grid with 8 groups of 2,048 paths per estimator.
The default uses $8\times8$ and 256 independent groups of 16,384 paths
for each of (a) and (c). Both use the same six prefixes and four cutoffs.
The optional last command also performs the deterministic 64-site check.
The standard verification compares a four-qubit sweep with the global
TCNG engine and a state vector, enumerates four-site paths exactly and
checks the analytic $k=1$ retained mass on the full grid.

`outputs/observables.npz` stores the variance, MSE, standard errors (variance
first, then the four cutoffs), seconds, single-circuit expectations, weight
histograms and inset contributions. Rows index cutoff for the timed and
truncated results, and repetition for the histograms and inset.
`reference/figure_readings.npz` contains only vector readings from the
published figure in the preprint source. Log ordinates were mapped through
the tick positions. Points below the displayed axis floor are left as NaN.
The source drawing rounds bar coordinates, so the extracted histograms
need not sum to exactly one. Only `verify.py` reads this file.
