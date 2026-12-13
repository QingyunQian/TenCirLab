# Accurate simulation for finite projected entangled pair states in two dimensions

W.-Y. Liu, Y.-Z. Huang, S.-S. Gong and Z.-C. Gu,
[Phys. Rev. B **103**, 235155 (2021)](https://doi.org/10.1103/PhysRevB.103.235155).
Equation, figure and table numbers follow [arXiv:1908.09359v3](https://arxiv.org/pdf/1908.09359v3).

**Partial reproduction.** We obtain the eight triangular-lattice energies and the
$D=3$ kagome energy to high accuracy. We also compare the two Monte Carlo samplers
on the same square-lattice wavefunction. The square-lattice calculation uses smaller
virtual bonds and a restricted ansatz, and its energy is visibly above the paper's.

## Table III · Frustrated clusters

![Projected PEPS energies alongside the paper's PEPS and ED columns](outputs/table3.png)

All energies are per spin in units of $J_1=1$. The Hamiltonian is
$H=\sum_{ij}J_{ij}(X_iX_j+Y_iY_j+Z_iZ_j)/4$. The open $4\times4$ triangular
model has first-neighbor offsets $(1,0),(0,1),(1,1)$ and second-neighbor
offsets $(1,-1),(2,1),(1,2)$. The virtual links form a square grid as in
Fig. 7(a). The 12-site periodic kagome graph comprises $2\times2$ cells of three
spins with virtual links on the nearest-neighbor bonds.

The small systems permit a direct contraction with all physical legs open.
We sum exactly over the $S^z=0$ sector (12,870 and 924 states, respectively)
and evaluate the Rayleigh quotient using TenCirPauli's `U1Sector` and
`PauliOperator.restrict_charge`. We project the amplitudes onto even spin inversion
and, for the triangle, diagonal reflection and 180-degree rotation. $D$ describes
the tensors **before** projection. These projections can increase the effective
variational capacity. We optimize real site tensors with JAX reverse-mode
differentiation and L-BFGS-B, using seed 90. The published energies are used
only for comparison.

- At $D=8$ all eight triangular points are within $1.9\times10^{-6}$ of the
  six-decimal PEPS column. The largest excess over independently diagonalizing
  the spin-exchange Hamiltonian is $6.24\times10^{-10}$ per site.
  The first point used 180 iterations and subsequent points used 90 each,
  warm-started at the preceding coupling. Every point reached the iteration cap.
- On kagome we start each $D$ independently. At $D=3$ we obtain
  $-0.453739601414$ after 130 iterations, within $2\times10^{-14}$ of ED.
  At $D=2$ we hit 1,350 iterations at $-0.453512711060$ compared with the
  published $-0.4519551985$. Our projected state remains $2.27\times10^{-4}$
  above ED. The ansatz and optimizer differ, so this comparison does not
  establish a better optimum for the original ansatz. We omit $D=4$ through 8.

## Figures 1 and 2 · Square-lattice sampling and optimization

![Running energy versus pooled Monte Carlo sweeps, with a late-time zoom](outputs/figure1.png)

The state is a bosonic `PEPS` on an open $8\times8$ square at half filling.
Virtual bond dimension $D=2$ and boundary dimension $D_c=3$ replace the
paper's $D=8$ and $D_c=24$ in Fig. 1. The two samplers start from the same
32 chains after three global exchange sweeps and use distinct random streams.

| Method | Energy per site | Staggered $M^2$ |
| --- | ---: | ---: |
| Random | $-0.607818\pm0.000262$ | $0.15369\pm0.00075$ |
| Sequential | $-0.607973\pm0.000332$ | $0.15233\pm0.00079$ |
| Liu et al., Table IV, $L=8$ | $-0.619019$ | $0.13503$ |

Uncertainties are the standard errors across 32 chain means at fixed optimized
parameters. Each chain contributes 320 sweeps. The horizontal axis pools the
chains, giving 10,240 sweeps per sampler. The inset enlarges the last three
quarters of the run. The two energy estimates differ by 0.000155, much less than
their approximately 0.011 gap to the $D=8$ reference. The chain errors exclude
training variability, finite-$D$ bias and contraction errors.

- For Eq. (8), `exchange_sweep` chooses an antiparallel nearest-neighbor pair
  uniformly and attempts $N$ exchanges per sweep. If $K(s)$ counts eligible bonds,
  `exchange_metropolis` uses the acceptance ratio
  $|\psi(s')/\psi(s)|^2 K(s)/K(s')$. This branch contracts each trial amplitude
  exactly at this small $D$.
- For Eq. (9), `BoundaryMPS.sweep` visits every horizontal and vertical bond
  once per sweep, reusing the environments of two adjacent rows. The boundary
  compression makes the sampling approximate. Both methods use `pauli_local`
  and `local_energy` with the same boundary ratios for the energy.
- We estimate $M^2=N^{-2}\sum_{ij}\eta_i\eta_j\langle\mathbf S_i\cdot\mathbf S_j\rangle$ with checkerboard sign $\eta_i$. Each sample includes
  every longitudinal pair, the on-site transverse term $1/(2N)$, and 16
  uniformly drawn up-down pairs with replacement. Half filling gives the
  transverse exchange average a prefactor of $1/4$. Because these pairs span
  arbitrary distances, the default run evaluates their amplitude ratios with
  exact `model.amplitude` at this small $D$; larger $D$ or widths would
  require `BoundaryMPS.amplitude`.

![Energy during the four-stage gradient schedule with the last 20 steps in the inset](outputs/figure2.png)

The $D=2$ tensors tie coefficients by coordination (corner, edge, bulk),
number of occupied virtual legs and whether two occupied legs are opposite.
For physical spin bit $s$, checkerboard bit $a$ and virtual count $k$, their
sign is $(-1)^{sa+(s+a)k}$. This incorporates Marshall signs and constrains
the wavefunction under global spin inversion. We omit a separate fit without
spin inversion. Each coordination starts with weights
$(1,0.40,0.09,0.04,0.01,0.09)$.

We use eight burn-in sweeps with `sample_sweeps` and one stochastic
reconfiguration step (`sr_solve`, shift 0.25, step 0.055) in place of the
paper's simple-update initialization. The following 170 updates use the
random sign-gradient rule in Eq. (10). `BoundaryMPS.estimators` computes
scores and amplitude ratios together. `sr_moments` streams the energy-score
covariance in blocks of 16. Each tied coefficient receives an independent
uniform step multiplier. Step lengths 0.005, 0.002, 0.001 and 0.0005 last
25, 65, 60 and 20 iterations respectively.

Our first 10 and final 20 steps average $-0.60136$ and $-0.60693$.
With one sweep per chain per update the trace is noisier than Fig. 2, where
the authors used 45,000 sweeps per update on $32\times32$ at $D=8$.
The comparison tests the update rule and energy trend only.

## Figure 11(a) · Boundary compression

![Relative error in four amplitudes versus boundary dimension](outputs/figure11.png)

Four independent uniform configurations in the zero-magnetization sector
(seed 275) give a median relative amplitude error of 0.186 at $D_{c1}=1$,
$2.89\times10^{-5}$ at 3 and $2.05\times10^{-11}$ at 8. The denominator
uses the exact amplitude of our optimized $8\times8$, $D=2$ state. The
paper uses $D_{c1}=200$ as its reference at $32\times32$, $D=8$. Individual
errors need not decrease monotonically. We omit panel (b).

## Single-chain sweep timings

A separate four-core CPU benchmark isolates the cost of visiting the bonds.
For this comparison both methods use boundary MPS. The random sampler calls
`exchange_sweep` with `BoundaryMPS.amplitude` for every proposal, while
`BoundaryMPS.sweep` reuses the row environments. Neither timing includes
the local energy or gradient. The random sampler here therefore differs from
the exact-amplitude baseline in the small-$D$ energy plot.

| $8\times8$ | Random (s) | Sequential (s) | Speedup |
| --- | ---: | ---: | ---: |
| $D=4$, $D_c=12$ | 0.342 | 0.0328 | 10.42× |
| $D=8$, $D_c=24$ | 10.177 | 3.009 | 3.38× |

For each row use one checkerboard configuration and a real bosonic PEPS
with independent normal entries divided by $D$ (JAX seed 42). Set the sweep
key to 60, warm each compiled function once and take the median of three
synchronized calls with the same inputs. These measurements compare proposal
costs on random tensors. Effective independent samples per second also
depend on autocorrelations. Separate runs including local energy measurements
supply the scale estimates in `meta.yaml`.

## Checks and scope

Run from this folder in the project environment with 64-bit JAX on CPU.

```sh
python main.py --scale test --out test_output
python verify.py --out test_output
python main.py --scale default
python verify.py
```

`verify.py` constructs each sparse Hamiltonian independently from diagonal
spin products and opposite-spin swaps. It compares `vmc.scores` with boundary
scores on $3\times3$ and checks four sampled local energies against exact
contraction. The maximum local-energy difference is $1.04\times10^{-6}$ per
site at the default scale.

A separate quadratic fit in $1/L$ to the **published** 11 whole-lattice rows of
Table IV gives $E_\infty=-0.669402$, $M_\infty^2=0.09266$ and
$M_\infty=0.3044$, compatible with Table I. This reanalysis uses the rounded
tabulated values. The only square size simulated at default scale is $L=8$.
The independent size scans, large frustrated square lattice and correlation
curves of Figs. 3–6 and Table II remain outside this calculation.

`outputs/observables.npz` holds the optimized tensors, sampled checks, update
history, acceptance rates, cluster energies and cutoff errors. The `series`
axes are sampler (random, sequential), sweep, chain and observable ($E,M^2$).
The metadata records runtime and the cost of increasing $D$.
