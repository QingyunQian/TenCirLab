---
pr: 67
date: 2026-12-06
kind: reproduction
reproductions: [2023_string_breaking_localization]
components: [tencirlab.spectral, tencirlab.reproduction_io]
---

# String breaking and dynamical localization

## Plan

| Unit | Source | Work at the paper's scale |
| --- | --- | --- |
| Periodic Ising Hamiltonian | TensorCircuit-NG Pauli sum with sparse output | 48 terms on 65,536 basis states for each of two longitudinal fields |
| Momentum blocks and spectral return probability | New `tencirlab.spectral` with cyclic projectors and a blocked TCNG kernel | Nine dense solves per field, largest dimension 4,116, followed by 20,001 time readouts |
| Meson graph | Paper Eqs. (S6)–(S9) and SciPy Hermitian eigensolver | Eight bands at 16 distinct momenta per field |
| Impurity mode and spin memory | SciPy tridiagonal eigensolver and physical-basis observables | Four baths up to 800 sites, 4,004 ground modes and 501 couplings for the memory |

## Decisions

Use the full finite ring for the Ising curves and keep the printed relative-coordinate graph as its own effective model. For the detuned graph retain the masses of Eq. (S6), the field-dependent hopping and pair-creation amplitudes, and the published contact ratio. Compare to the authors' drawn vector paths without importing those readings into the simulation. Redraw the Figure 3(a) schematic. Extrapolate the IPR minima and measure the scaling slopes independently. Use the published positive compensation exponent for the Figure 3(c) ordinate.

## Review

The separate pre-submission review covers the private candidate.

## Outcome

All seven numerical panels in Figures 2(b–e) and 3(b–d) reproduce at the paper's sizes. The full-chain curves agree within 0.000008 across 171 readings. The impurity localization threshold is 1.414214, with the largest long-time memory discrepancy 0.00412 and the largest scaling-plot deviation 2.04 on a 0–100 ordinate. The two standalone 16-site diagonalizations took 303 and 319 s on eight CPU cores.
