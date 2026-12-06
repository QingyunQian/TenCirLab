# String breaking and dynamical localization

A four-spin string decays rapidly on resonance in a periodic Ising chain. Increasing the longitudinal field by two percent separates the string band from the two-meson continuum, and the string survives for the observed prethermal window. The related single-meson impurity model has a localization transition at the edge of its bath spectrum. These are the two quantitative tests in Figures 2 and 3 of Verdel, Zhu and Heyl. [Published article](https://doi.org/10.1103/PhysRevLett.131.230402) · [Manuscript and supplement](https://arxiv.org/abs/2304.12957)

## Results at the paper's sizes

| Panel | Quantity and comparison to published graphics |
| --- | --- |
| 2(b), 2(c) | All 272 momentum-resolved energies agree within 0.00012 in units of the panel hopping. All 252 nondegenerate marker colors give IPR within 0.0041. At `h_z/J = 1.02`, the isolated upper band has IPR 0.974–0.975 and a gap of 21.73 hopping units. |
| 2(d), 2(e) | At 171 sampled points the full Ising survival probabilities differ by at most 0.000008. The effective curves differ by at most 0.00035 on resonance and 0.00135 off resonance. Over `3000 ≤ Jt ≤ 10000`, the full-model averages are 0.01920 and 0.94083. The effective-model averages are 0.02820 and 0.97301. |
| 3(a) | Redrawn schematic of the impurity levels, bath and emission process. |
| 3(b) | Across all four bath sizes the lowest-mode IPR agrees with 155 published line vertices within 0.00021. |
| 3(c) | The 188 published collapse markers differ vertically from the rescaled curves by at most 2.04 on the plotted 0–100 scale. The independent estimates are `Λc/T = 1.414214`, `ν = 1.040` and `ζ = 1.038`. The caption reports 1.41(1), 1.00(5) and 1.02(5). |
| 3(d) | At 40 line vertices the maximum absolute difference in the long-time autocorrelation is 0.00412. At `Λ/T = 1, 2, 10`, the calculation gives 0.00249, 0.59269 and 0.98980. |

Figure 1's domain-wall maps, field scans and entanglement, the diagram in Figure 2(a), and the supplemental figures are outside the selected targets. The impurity critical coupling applies to the single-meson model. The full spin-chain calculation measures survival up to a finite time.

## Calculation

- **Full spin chain.** TensorCircuit-NG assembles all terms of Eq. (1) in the computational basis, including the periodic bond. A cyclic translation projector keeps the exact momentum sectors and the shorter-period spin configurations. The 16-spin ring has nine inequivalent sectors with dimensions 4,080–4,116. Diagonalizing each block gives the spectral weights of the localized four-down-spin state. Conjugate momenta contribute equal weights. The TCNG backend sums their amplitudes coherently before taking the absolute square. Energies and probabilities use double precision.
- **Meson graph.** Each block of Eq. (S9) contains one string and relative distances `d = 2,…,L/2` with an open endpoint as in the plotted eight-band spectrum. The mesons hop with `v(h_z) = Δ₀ − Δ₊`, the string couples to `d = 3` by `Δ₋ − Δ₀`, and the contact at `d = 2` costs `9v(h_z)/2`. The supplement specifies the near-resonance correction only in words. At the detuned point we retain the masses of Eq. (S6), `m₄ = 4J + 8h_z` and `m₁ = 4J + 2h_z − h_x²/(3J)`. This convention recovers the published spectrum. Both time axes use the common resonant `v = h_x²/(3J)`. The Brillouin-zone edge is repeated only for display.
- **Impurity.** In Eq. (S10) first rotate the two impurity states into their dark and bright combinations. At `M/T = 10, μ/T = 2` the on-site energy is uniform and the remaining open tridiagonal chain has first bond `Λ` followed by bath bonds `−T`. Rotate the eigenvectors back to the physical impurity levels for the IPR. For positive coupling, the exact infinite-time memory is twice the sum of the squared products of dark and bright mode amplitudes. At zero coupling dephase within the degenerate energy block. This gives `2/(N+2)` for even bath size, including 0.00249 for the 800-site bath. The published line starts at zero.
- **Finite-size scaling.** Locate each IPR minimum separately, extrapolate its position quadratically in `1/N`, then fit the critical IPR and its logarithmic coupling derivative across the four bath sizes. Their slopes against log size give `−ζ/ν` and `1/ν`. As a separate check, the semi-infinite chain has a decaying bound-state envelope with length ratio `1/√[(Λ/T)²−1]`, giving threshold `√2`. To draw panel (c), use the independent critical point, the full one-particle dimension `N+2`, and the caption's rounded exponents `ν=1.00`, `ζ=+1.02`. The main text gives a negative sign for the IPR decay exponent. The positive compensation power matches the published ordinate. The authors used pyfssa. Here the finite-size estimates and the plotting parameters are recorded separately.

## Run and verify

Run these commands from this directory in an installed TenCirLab checkout.

```bash
python main.py --scale test --out /tmp/string-breaking-test
python verify.py --out /tmp/string-breaking-test
python main.py
python verify.py
```

The default runs the 16-spin ring and the 100-, 200-, 400- and 800-site baths. The 20,001 spin readouts span `0 ≤ Jt ≤ 10000`. The impurity scan uses spacing 0.01 for the ground mode and 0.02 for the memory in units of `Λ/T`. The test uses a 10-spin ring and baths of 20–160 sites. Two PNGs and one numerical archive are the published outputs. The verifier separately checks a six-site spin ring against direct dense propagation and two small impurity baths against dephasing the physical spin operator, including its degenerate subspace.

## Reference readings

`reference/paper_readings.npz` contains numerical readings from the authors' vector Figures 2 and 3. They are used only by the verifier. Marker centers and line vertices were calibrated against the printed ticks. For the spin curves, the ends of each logarithmic path fix the time calibration and the vertices are rounded to the half-unit `Jt` grid. Up to 100 logarithmically spaced queries per trace select distinct existing vertices. Spectral colors are decoded against the 256-color Viridis scale. Eigenvectors at exactly degenerate energies can rotate, so the comparison checks the energy of every dot and the color of each nondegenerate dot. The panels, markers, labels and curve styles in the new figures are drawn from the calculated observables. Original figures © 2023 Roberto Verdel, Guo-Yi Zhu and Markus Heyl, published under CC BY 4.0. [Article and license](https://doi.org/10.1103/PhysRevLett.131.230402)
