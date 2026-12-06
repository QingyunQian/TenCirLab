---
pr: 69
date: 2026-12-06
kind: reproduction
reproductions: [2023_string_breaking_localization]
components: [tencirlab.spectral, tencirlab.reproduction_io]
---

# String breaking and dynamical localization

[Reproduction issue #68](https://github.com/tensorcircuit/TenCirLab/issues/68)

## Plan

| Unit | Source | Work at the paper's scale |
| --- | --- | --- |
| Periodic Ising Hamiltonian | TensorCircuit-NG Pauli sum with sparse output | 48 terms on 65,536 basis states for each of two longitudinal fields |
| Momentum blocks and spectral return probability | New `tencirlab.spectral` with cyclic projectors and a blocked TCNG kernel | Nine dense solves per field, largest dimension 4,116, followed by 20,001 time readouts |
| Meson graph | Paper Eqs. (S6)–(S9) and SciPy Hermitian eigensolver | Eight bands at 16 distinct momenta per field |
| Impurity mode and spin memory | SciPy tridiagonal eigensolver and physical-basis observables | Four baths up to 800 sites, 4,004 ground modes and 501 couplings for the memory |

## Decisions

Use the full finite ring for the Ising curves and keep the printed relative-coordinate graph as its own effective model. For the detuned graph retain the masses of Eq. (S6), the field-dependent hopping and pair-creation amplitudes, and the published contact ratio. Compare to the authors' drawn vector paths without importing those readings into the simulation. Redraw Figure 3(a) and use a three-parameter fit to simulated data for Figure 3(c).

## Review

| Finding | Disposition | Change |
| --- | --- | --- |
| 1. Fit the collapse used in panel 3(c). | Fixed | Minimize the relative spread of four simulated IPR curves over 25 common scaling coordinates. Draw the markers with all three fitted parameters. Retain the minima and slope estimates as a cross-check. |
| 2. Check the live effective graph in CI. | Fixed | Construct the real-space eight-site graph independently at both fields. Compare the union of all momentum spectra and coherent return probabilities against dense propagation on every verifier invocation. |

## Outcome

All seven numerical panels in Figures 2(b–e) and 3(b–d) reproduce at the paper's sizes. The full-chain curves agree within 0.000008 across 171 readings. The four-size collapse gives an impurity localization threshold of 1.41420 and a log spread of 0.00295 in the fit window. The largest long-time memory difference is 0.00412. The complete default took 11 min 14 s and 1.24 GiB peak RSS on eight CPU cores. The test scale took 7.6 s and 391 MiB.
