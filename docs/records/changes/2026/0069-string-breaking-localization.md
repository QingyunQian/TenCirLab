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
| Momentum blocks and spectral return probability | New `tencirlab.spectral` with cyclic projectors and a blocked JAX spectral sum | Nine dense solves per field, largest dimension 4,116, followed by 20,001 time readouts |
| Meson graph | Paper Eqs. (S6)–(S9) and SciPy Hermitian eigensolver | Eight bands at 16 distinct momenta per field |
| Impurity mode and spin memory | SciPy tridiagonal eigensolver and physical-basis observables | Four baths up to 800 sites, 4,004 ground modes and 501 couplings for the memory |

## Decisions

Use the full finite ring for the Ising curves and keep the printed relative-coordinate graph as its own effective model. For the detuned graph retain the masses of Eq. (S6), the field-dependent hopping and pair-creation amplitudes, and the published contact ratio. Compare to the authors' drawn vector paths without importing those readings into the simulation. Redraw Figure 3(a) and use a three-parameter fit to simulated data for Figure 3(c).

## Review

| Finding | Disposition | Change |
| --- | --- | --- |
| 1. Fit the collapse used in panel 3(c). | Fixed | Minimize the relative spread of four simulated IPR curves over 25 common scaling coordinates. Draw the markers with all three fitted parameters. Retain the minima and slope estimates as a cross-check. |
| 2. Check the live effective graph in CI. | Fixed | Construct the real-space eight-site graph independently at both fields. Compare the union of all momentum spectra and coherent return probabilities against dense propagation on every verifier invocation. |
| 3. Stage the whole spectral sum in JAX. | Fixed | Pad the time grid to a multiple of the block size and evaluate it in one compiled loop. Transfer each completed trace once for plotting and archiving. Check the batched gradient against an analytic two-level result. |
| 4. Keep the cyclic basis and reproduction entry point consistent with repository conventions. | Fixed | Remove the permutation sort and argument checks. Use the standard paper header and resolve the published output path in the verifier. |

## Outcome

All seven numerical panels in Figures 2(b–e) and 3(b–d) reproduce at the paper's sizes. The full-chain curves agree within 0.000008 across 171 readings. The four-size collapse gives an impurity localization threshold of 1.41420 and a log spread of 0.00295 in the fit window. The largest long-time memory difference is 0.00412. The complete default took 11 min 29 s and 1.21 GiB peak RSS on eight CPU cores. The test scale took 5.9 s and 397 MiB. Across both fields the largest change in the archived probabilities was 3.4 × 10⁻¹⁴. Both published PNGs were byte-identical after regeneration.

The spectral benchmark reuses the same double-precision resonance spectra on eight pinned CPU cores. Each time is the median of three warm calls, including the final transfer to NumPy. Peak RSS covers a fresh process per implementation and input. The scan processes 32 time points per step and unrolls two steps per iteration. The 16-spin return probabilities changed by at most 7.1 × 10⁻¹⁵.

| Spectrum | Time points | Previous → JAX scan | Process peak RSS |
| --- | ---: | ---: | ---: |
| 16-spin ring, 36,883 levels | 20,001 | 7.32 → 5.25 s | 418 → 390 MiB |
| 16-site meson graph, 128 levels | 20,001 | 80.8 → 34.1 ms | 342 → 348 MiB |
| 10-spin test ring, 616 levels | 2,001 | 19.8 → 14.4 ms | 339 → 349 MiB |
