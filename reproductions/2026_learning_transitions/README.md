# Learning transitions in classical Ising models and deformed toric codes

Malte Pütz, Samuel J. Garratt, Hidetoshi Nishimori, Simon Trebst, and Guo-Yi Zhu, *Physical Review Letters* 136, 190402 (2026). [Article](https://doi.org/10.1103/4dwm-kn11) · [Supplement](https://arxiv.org/html/2504.12385v3) · [Author data](https://doi.org/10.5281/zenodo.15227834)

## Targets

- Figure 2 at \(\beta=\beta_c\) measures the entropy across the finite tricritical threshold \(\gamma_T\).
- Figure 3 at \(\gamma=0.30\) measures the thermal crossing at \(\beta_c\) and its Ising finite-size scaling.
- The \(\beta=0\) cut independently checks the Nishimori endpoint used in Figures 1(b) and 4(a). The full phase diagram and the exponent scans across the transition lines are outside the target.

The boundary moments stored alongside the entropy check the Bayes identity from Appendix E.1. The linear mean \([C_s]\) stays at its prior value, while \([C_s^2]\) and \([|C_s|]\) change with \(\gamma\).

## Strip and measurement

The distance-\(d\) graph has \(d-1\) columns of \(d\) bulk spins and a single spin wired to each end column. It has \(d^2+(d-1)^2\) observable bonds. The transverse edges are free. Every bond, including the end stars, enters the Ising prior and the measurement channel.

We draw teacher configurations from the ferromagnetic prior with Swendsen–Wang updates. Each chain discards 40 sweeps (24 in the broad thermal scan) and retains one configuration every four sweeps. An independent binary flip of probability \((1-\gamma)/2\) converts each teacher bond to its outcome. For repeated measurement strengths at the same temperature, the draws and uniforms are shared between strengths. Standard errors and the bootstrap use entire independent chains.

For each record \(s\), the posterior has bonds \(K_e=\beta+\operatorname{atanh}(\gamma)s_e\). We rotate the longitudinal transfer matrices into a parity basis and propagate their real fermionic Gaussian frame. Retaining the left end spin as an ancilla gives a Gaussian boundary state. The right end contraction extracts the ratio between the odd and even amplitudes, which equals the signed \(C_s=\langle \sigma_L\sigma_R\rangle_s\). This transfer is exact up to floating-point precision. It uses `tc.FGSSimulator.orthogonal` between blocks of short transfer steps and after every step for the strongest measurement records. The entropy is \(I_c=[H_2((1+C_s)/2)]\).

The verification compares this transfer to TensorCircuit-NG's dense Gaussian evolution and to direct enumeration with both signs of the posterior couplings. A separate `tc.Circuit` check applies the weak-measurement Kraus operators for all 32 records on the \(d=2\) strip. Recording the end-spin parity in a reference qubit gives the same two posterior weights as the Gaussian contraction.

## Results

| Quantity | This run | Paper |
| --- | ---: | ---: |
| Figure 2 tricritical measurement strength \(\gamma_T\) | 0.599(9) | 0.598(2) |
| Figure 2 scaling exponent \(\nu_\gamma\) | 2.61(21) | 2.66(5) |
| Figure 2 scaling exponent \(\eta_\gamma\) | 0.031(28) | 0.042(3) |
| Figure 3 thermal crossing \(\beta_c'/\beta_c\) | 0.99934(11) | 1.001 |
| Figure 3 thermal exponent \(\nu_\beta\) | 1.031(3) | 0.998(5) |
| Nishimori measurement strength \(\gamma_N\) | 0.7810(7) | 0.782 |
| Nishimori exponent \(\nu_\gamma\) | 1.589(25) | 1.564(46) |

At \(\gamma=0,\beta=\beta_c\), the independent transfer gives \(C_s=\sqrt{2}-1\) and \(I_c=0.872429\). At \(d=128\), \(I_c\) falls to approximately 0.063 at \(\gamma=0.68\) and 0.0047 at \(\gamma=0.71\), above the tricritical threshold. The \(\nu_\gamma\) estimates distinguish the tricritical and Nishimori endpoints. The Monte Carlo uncertainty in the tricritical \(\eta_\gamma\) is comparable to its fitted value. In Figure 3, varying the window and polynomial order shifts \(\nu_\beta\) across 1.003–1.087. This fit sensitivity exceeds the bootstrap uncertainty.

Comparison with the Zenodo entropy gives per-size RMS residuals of 0.0015–0.0082 for Figure 2, 0.0031–0.0079 in the focused Figure 3 sweep, at most \(6\times10^{-5}\) in the far regions of Figure 3, and 0.0035–0.0051 along the Nishimori cut.

A shared local polynomial estimates \(\gamma_c\) or \(\beta_c'/\beta_c\), \(\nu\), and \(\eta\) from the simulated entropy alone. The point selection uses a fixed shrinking window in the bare coordinate. The reported bootstrap standard errors describe the chain statistics. The saved results also report the variation from changing the window and polynomial degree, to expose finite-size and fitting effects. The author data are used for independent curve comparisons.

## Scale and runtime

Figure 2 uses \(d=8,16,32,64,128\) and respectively 8,192, 8,192, 6,144, 2,048, and 384 records per field, on a coarser field mesh than the paper. Figure 3 uses \(d=8,16,32,64\). For every size it uses the published 50-point critical grid and the portions of the published 100-point wide grid outside that interval. The high-statistics anchor points use 4,096 records through \(d=32\) and 1,536 at \(d=64\). The 50-point scans use 512 records per point through \(d=32\) and 192 at \(d=64\). The complementary scans use 512, 512, 256, and 64 per point in order of increasing size. The plotted range contains respectively 84, 120, 138, and 146 simulated points. The Nishimori cut uses 4,096 through \(d=32\) and 2,048 at \(d=64\).

The included default-scale stages total about 1 h 57 min on four CPU cores per stage, with at most 533 MiB peak process RSS. The total excludes trial points outside the final grid. The stages ran in parallel and the default command runs them serially. At \(\gamma=0.598\), the posterior transfer took about 0.010 s per record at \(d=64\) and 0.19 s at \(d=128\). At \(d=128,\gamma=0.82\) it took 0.45 s per record. The latter two rates give a four-core CPU estimate of 8–19 h for the 75-field \(d=128\) Zenodo grid with 2,000 records per field, excluding further independent batches and prior sampling. The frame has quadratic storage in the strip width and the dense QR and boundary solve dominate at large widths.

The default writes one array archive for both figures and the Nishimori cut. The columns in each `*_value` entry are \(I_c\), \([C_s]\), \([C_s^2]\), and \([|C_s|]\), with corresponding `*_sem` entries. The reference archive extracts numerical values and standard errors from `betac.jld2`, `sweep_pd_vertical.jld2` and `sweep_pd_singlespinupdates.jld2` at \(\gamma=0.30\), and `sweep_pd_horizontal.jld2` at \(\beta=0\). The [Zenodo record](https://doi.org/10.5281/zenodo.15227834) makes these data available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

```bash
python reproductions/2026_learning_transitions/main.py --scale test
python reproductions/2026_learning_transitions/main.py
python reproductions/2026_learning_transitions/verify.py
```
