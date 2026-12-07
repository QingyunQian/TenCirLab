# Rydberg scars and thermalization inside Hilbert space fragments

Zhao, Datla, Tian, Aliyu and Loh show that a Rydberg array can relax within a connected component of its Hamiltonian while retaining which component it started in. Figures 4 and 5 show the relaxation and parity memory. The published Figure 8 establishes that the single-drive revivals also persist in a 45-atom array and can be traced to a tower of atypical eigenstates. Panel numbers follow the published article. [Phys. Rev. X 15, 011035](https://doi.org/10.1103/PhysRevX.15.011035)

| Output | Calculation and result |
| --- | --- |
| [Figure 8](outputs/figure8.png) | A 45-atom scar quench, a 24-atom mixed fragment with two independently reviving segments, and a 29-atom spectrum with 14 scar eigenstates. |
| [Figure 4](outputs/figure4.png) | The two-drive coupling graph, magnetization, frozen-site probability, measured microstate projections and single-site entropy. The [TCNG comparison](outputs/figure4_comparison.png) shows simulated microstate projections. |
| [Figure 5](outputs/figure5.png) | Measured site-resolved $\langle Z\rangle$ for equal-energy preparations with excitations at $(2,8,12)$ and $(3,9,13)$. The right panels show the measured late-time ground-state means and SEM with white diamonds for TCNG. The [TCNG comparison](outputs/figure5_comparison.png) shows simulated site dynamics. |
| [Figure 2(e)](outputs/figure2.png) | The 13-atom $\mathbb Z_4$ and 19-atom $\mathbb Z_6$ spectra, with the authors' theory in solid lines, TCNG in dashed lines, and measured diamonds and circles. The inset pairs the readout-corrected TCNG curves with measured ground-state probabilities for subarrays B and C. |

## Figure 8

The inactive parity stays in the ground state under the effective open-chain QPXPQ Hamiltonian. The active end atoms are pinned to the excited state. In the active interior a hole can flip only when both of its neighbours are hole-free, so the evolution from the alternating initial configuration stays within a nearest-neighbour-blockaded hole basis. The 45-atom chain has 21 dynamic sites and 28,657 basis states. The mixed case starts with excitations at sites $1,5,9,13,16,20,24$, identified from the initial color strip. The two ground-state sites between the excited sites 13 and 16 remain frozen, and the 13- and 9-site segments contribute 65 joint basis states. An independent exact diagonalization on the original 24-site projector graph verifies their factorized evolution.

The 29-atom spectrum uses 610 basis states. To match the spectral panel, use the other alternating phase in the active interior with both end excitations still pinned, and split the active interior into alternating sites for the entropy. These choices were inferred from the published markers. Energies are in units of $\Omega/2$. The shared `sector_renyi_entropies` component computes the von Neumann entropies in nats with `order=1`. The 14 red crosses select the states of largest overlap in the energy windows of the forward-scattering approximation. The windows come from the Hamiltonian and the initial state. The red-cross states carry a combined initial-state weight of 0.5460.

| Published comparison | RMS error against the authors' Zenodo arrays |
| --- | ---: |
| Figure 8(a) site-resolved $\langle Z\rangle$ | $6.25\times10^{-4}$ |
| Figure 8(b) site-resolved $\langle Z\rangle$ | $4.27\times10^{-4}$ |
| Figure 8(c) scar energy in $\Omega/2$ | $5.5\times10^{-15}$ |
| Figure 8(c) initial-state overlap | $1.9\times10^{-15}$ |
| Figure 8(c) entanglement entropy of the 14 scar states in nats | $2.5\times10^{-9}$ |

The full Figure 8(c) cloud uses the eigenbasis returned by the diagonalization. Its eight zero-energy vectors span a degenerate subspace, so a rotation within that subspace can change the entropy of each vector. Against the Zenodo `ent_entropy` array, the maximum absolute difference is 0.303 nats among those eight vectors and $2.56\times10^{-9}$ nats at the 602 nondegenerate energies. The table reports the separate comparison of the 14 marked scar states. [Zenodo spectrum data](https://doi.org/10.5281/zenodo.14509452)

The traces are compared on the common samples of the published and TCNG time grids. The direct 24-site projector evolution agrees with the factorized site populations within $7.8\times10^{-9}$. Tightening the 45-atom integration tolerance from $10^{-8}$ to $10^{-10}$ changes any site population by at most $1.4\times 10^{-6}$.

## Figures 4 and 5

The 13-atom primary blockade block contains 610 configurations. The odd, mixed and even groups contain 127, 420 and 63 configurations. The second drive expands the connected component of the original scar from 13 to 127 states. The microcanonical window has 17 odd-sector and 9 even-sector eigenstates and gives magnetization −0.01825 and active-site ground probabilities 0.52097 and 0.53386, compared with −0.019, 0.52 and 0.53 in the paper.

Figure 4(c) uses the measured bit-string projections on each protocol's native time grid. The archived KRT measurements have 126 rows and the simulated fragment has 127. The Hamming-distance ordering also leaves ties. At matched late experimental times the effective participation, $1/\sum_i p_i^2$ with $p_i$ conditioned on the projection, is 58.8 in the KRT simulation and 52.1 in the experiment. For QPXPQ the corresponding values are 4.6 and 11.4. In Figure 4(d) the active and frozen KRT entropy residuals are 0.00066 and 0.00577 nats RMS. At the published 1.48 MHz drive the QPXPQ residuals are $4.27\times10^{-5}$ and $1.06\times10^{-5}$ nats. For Figure 4(b), the KRT magnetization residuals are 0.03683 against the authors' simulation and 0.06490 against experiment. The single-drive oscillations are underdamped, with respective residuals of 0.1723 and 0.2542. The magnetization uses subarray A for QPXPQ and the boundary-inclusive $A'$ for KRT. Panels (b) and (d) label each protocol's time scale.

| Figure 5 initial fragment | Active-site mean ground probability | Frozen-site mean ground probability | Full density trace RMS | Late site-mean RMS |
| --- | ---: | ---: | ---: | ---: |
| Even | 0.555 | 0.933 | 0.08300 | 0.04138 |
| Odd | 0.558 | 0.951 | 0.09970 | 0.06194 |

The RMS comparisons use the readout-adjusted simulation on the experimental time grid for the density trace and average $2.7$–$3.0\,\mu\mathrm{s}$ for each late site mean. The Zenodo heatmap scripts `figure5_a.m` and `figure5_c.m` label raw column $j$ as site $14-j$. The authors' bar scripts use the raw column numbers. Here both panels use the caption's site numbering. The reference archive reverses the site axis of the trajectories, means and SEM together. The peaks at $t=0.02\,\mu\mathrm{s}$ then occupy $(2,8,12)$ and $(3,9,13)$, the two caption preparations. The error bars use the caption's SEM across seven group means. The MATLAB bar scripts compute sample standard deviations. [Published Figure 5](https://doi.org/10.1103/PhysRevX.15.011035) · [Zenodo Figure 5 scripts and data](https://doi.org/10.5281/zenodo.14509452)

## Driven Rydberg model and spectral limitations

The effective graphs use open boundaries and $Z=+1$ for excitation. In Eq. (B11), the two next-nearest neighbours facilitate a flip when the nearest neighbours are vacant. The single-neighbour process in Eq. (B12) uses conjugate phases for excitation and de-excitation from Eq. (A2), making the two-drive Hamiltonian Hermitian. The drive ratio is 1.2. The microcanonical half-width is $0.24\,\Omega_F$, with uniform weight per eigenvector.

The full 13-atom quenches keep all van der Waals pair interactions in Eq. (1). The modulated detuning in Eq. (A1) uses $\Omega/(2\pi)=1.48$ MHz, $V_1/(2\pi)=5$ MHz and the dimensionless modulation index 2.4 at frequency $V_1$. The single drive in Figure 4 also uses the 1.48 MHz calibration in the caption and $\Delta=2V_1$. For Figure 2(e), the physical scar drive is 1.45 MHz as stated in its caption. The plotting script separately uses 1.48 MHz to normalize the theory frequency axis. A fourth-order split composes exact diagonal phases with TCNG RX layers. Halving the internal step from 0.0005 to 0.00025 μs changes the site populations of the 7 μs KRT quench by at most $3.8\times10^{-4}$. At the finer step the short-time populations agree with TCNG's adaptive ODE solver through 0.5 μs within $1.9\times10^{-6}$.

The disorder averages for Figures 2(e) and 4(b) use a hard blockade that excludes excitation pairs separated by fewer than two sites for $\mathbb Z_4$ and fewer than three sites for $\mathbb Z_6$. The 13- and 19-atom bases retain 610 and 1,873 states, respectively. Appendix F uses the complete Hilbert space for these panels. The 32 fixed-seed realizations of position and Doppler disorder start from ideal product states. The longitudinal displacements give a $0.087\,\mu\mathrm{m}$ bond-length RMS uncertainty in the linearized Appendix E estimate, and the Doppler width follows from $19\,\mu\mathrm{K}$ and the counter-propagating excitation wavelengths. The magnetization, spectra and final site-density comparisons use ground and Rydberg readout fidelities 0.99 and 0.97. The authors also model imperfect preparation.

Figure 2(e) follows the Zenodo plotting script. The theory uses $0.01\,\mu\mathrm{s}$ samples through 3.0 and 2.5 μs, with the frequency normalized by 1.48 MHz. The experimental spectra use 0.1 μs samples and normalize the frequencies by 1.48 and 1.46 MHz. All spectra subtract the mean and normalize the one-sided power on their native frequency grids. At the last measured inset time, $2.4\,\mu\mathrm{s}$, the readout-adjusted TCNG ground-state probabilities for subarrays B and C are 0.9492 and 0.9498. The corresponding measured probabilities are 0.8796 and 0.8724.

The signed theory observables include the boundary sites. For $\mathbb Z_4$ the imbalance is the mean readout-corrected excitation on the initially excited sites minus that on the initially unexcited sites of the active subarray, with equal weight for the two groups. It starts at $+0.960$ in both TCNG and the author's array. The $\mathbb Z_6$ convention uses the staggered $Z$ average with a negative initial sign. It starts at $-0.957$ in TCNG and $-0.888$ in the archive. Fig. 4(b) uses its separate staggered magnetizations with initial values $-0.964$ and $-0.957$. The first-step loss in the published imbalance traces is about twice the ideal-preparation TCNG loss. The numerical MAT files supply the traces and do not specify the underlying pulse calibration or preparation-error model.

| Spectrum | TCNG peak $(\omega/\Omega,\mathrm{power})$ | Authors' theory peak | Experimental peak |
| --- | ---: | ---: | ---: |
| $\mathbb Z_4$ | (0.6734, 0.7363) | (0.6734, 0.6277) | (0.6539, 0.5281) |
| $\mathbb Z_6$ | (0.8076, 0.4373) | (0.8076, 0.4173) | (0.8219, 0.3009) |

Both theory peak locations agree with the archive. The signed imbalance RMS errors are 0.0627 for $\mathbb Z_4$ and 0.1543 for $\mathbb Z_6$. The $\mathbb Z_4$ peak is about 17% too high, and the $\mathbb Z_6$ peak power differs by 0.0200. The peak and inset discrepancies, hard-blockade approximation, and underdamped single-drive magnetization in Figure 4(b) motivate the partial overall status.

As a preparation sensitivity check, estimate the loss probability on each intended Rydberg site from the first $\mathbb Z_4$ experimental reading after correcting for readout. Simulate the ideal state and each single-loss state with the same 32 disorder draws. Independent losses give these states 94.8% of the total probability. After conditioning on this set, the peak changes from 0.7363 to 0.7145, and the time-domain imbalance RMS against the authors' theory drops from 0.0627 to 0.0504. The default calculation uses ideal preparation.

## Run and verify

From the reproduction directory with TenCirLab installed:

~~~sh
python main.py --scale test
python verify.py --out test_output
python main.py
python verify.py
~~~

Pass `--out DIR` to choose an output directory. The test scale uses short time grids and smaller chains. The default exercises the published sizes. Verification checks both Hamiltonians, the fragment topology, the independent mixed-sector evolution and the comparisons to the authors' data.

The default takes **5 min 45 s** and peaks at **775 MiB RSS**. The test scale takes **27.8 s** and peaks at **592 MiB RSS**. On four CPU cores, the default spends 94.4 s on coherent quenches, 65.0 s on the Figure 2 disorder ensembles, 105.6 s on the Figure 4 disorder ensembles and observable reduction, and 61.9 s on Figure 8.

The 13-atom modulated quench through 0.5 μs took 3.36–3.90 s over two warm runs with indexed flips and 2.47–2.81 s with reshaped RX pairs on the same four cores. Peak process RSS was about 402 and 401 MiB, respectively, and the maximum site-population difference was $6.1\times10^{-15}$.

The [simulation archive](outputs/observables.npz) holds the computed site densities, entropies, microstate weights, coupling coordinates and spectra. The [reference archive](reference/zhao_data.npz) selects numeric arrays from the authors' CC BY 4.0 data. Figure 2(e) uses the experimental and theoretical imbalance files in ExptData/ForFigure2 and follows Figures/figure2e.m. Figure 4 uses the QPXPQ and KRT runs in ForFigure4 and the corresponding SimResults theory. Figure 5 uses the seven groups in the site-survival archive, with SEM evaluated after averaging the last four times. For Figure 8, Figures/Appendix/AppendixFig8 supplies Z4_sz.npy, density_24_mixed.npy, times.npy and the marked eigenstate arrays. [Author data and license](https://doi.org/10.5281/zenodo.14509452) · [Published article](https://doi.org/10.1103/PhysRevX.15.011035)
