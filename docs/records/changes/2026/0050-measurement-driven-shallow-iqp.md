---
pr: 50
date: 2026-12-05
kind: reproduction
reproductions: [2026_measurement_driven_shallow_iqp]
components: [tencirlab.iqp]
---

# Measurement-driven IQP sampling on a square grid

## Plan

Track the measuring protocol, the two-dimensional parity spectrum and the output collision distributions in [issue #49](https://github.com/tensorcircuit/TenCirLab/issues/49).

| Unit | Source | Cost at the paper's scale |
|---|---|---|
| Square-grid routes, measured ladders and Pauli frames | Algorithms 1–2, physical TCNG circuit checks | Four paths × 2,000 reroutes for an 841-site architecture. All 16 small-system measurement branches are checked in every round. |
| Pauli support propagation and spectrum | Public TCNG stabilizer tableaus via the new `tencirlab.iqp` component, then a symmetric eigensolve | A 841 × 841 covariance. A measured architecture with all diagnostics took 4.65 s on four CPU cores and 337 MiB peak RSS. |
| Diagonal phases, SWAP routing and exact X readout | New `tencirlab.iqp` phase compiler and Walsh transforms. Direct TCNG statevectors provide the independent reference. | 33,554,432 probabilities at 25 qubits. The three warmed circuits took 15.98, 18.35 and 15.19 s per instance on the same four cores. Peak process RSS was 1.67 GiB. |

## Decisions

Use Algorithm 1's inclusive extra-copy condition and its strict extra-write condition on 2D neighbours. Eliminate the uniformly sampled auxiliary measurement analytically after applying its outcome-dependent Pauli frame. A direct physical TCNG circuit checks all branches. TCNG stabilizer tableaus handle the 841-site architecture and an exact Walsh readout handles up to 25 output qubits.

The measured and local families in Figure 3(b) have different published horizontal coordinates. Preserve those coordinates and compare the plotted absolute per-circuit deviation inside the visible window. Archive the raw collision probabilities as well as the signed Haar ratios, ensemble means, and whole-circuit bootstrap intervals. Use 32 native local layers for the primary depth-matched comparison and test the End Matter's nominal count of 16 separately.

## Review

| Finding | Disposition | Change |
|---|---|---|
| A path-dependent missing corner uses an extra physical auxiliary in even-sided circuits. | Fixed | Remove the lower-left corner before the first reroute and restrict symmetries to those preserving the board. Test both sublattices over eight seeds for sides 4, 6 and 7. Regenerate the two affected size groups and check all 320 circuits in an independent run. |
| The gallery label calls the Figure 3(b) values collision probabilities. | Fixed | Name the plotted observable as the absolute deviation of each circuit's Haar-normalized collision from one. |
| NumPy's default relative tolerance weakens the stated absolute check. | Fixed | Set `rtol=0` in the physical, routing and synthesis checks. The independent strict run recorded a maximum absolute error of $3.82\times10^{-14}$. |

## Outcome

The Figure 2(b) cumulative spectral histograms agree with the published bars to about 0.00603 and 0.00787 in the visible window. At 25 qubits the measured Figure 3(b) median deviation is 0.00451 (paper 0.00401) and the ensemble mean Haar ratio is 1.01382. The five-qubit deviation and the local controlled-phase/SWAP distributions differ from the paper. At 25 qubits the latter medians are 0.0361 at 32 layers and 0.977 at 16 layers against 6.21 in the published plot. The gate schedules and random seeds of the original local controls are unavailable. Status is partial.

The cold test took 10 s. The default took 8 min 47 s on 24 CPU cores with 9.29 GiB sampled peak process-tree PSS. Each 25-qubit family was replayed. All 2,336 unaffected collisions and all spectra agree with the pre-correction archive. The paper-specific computation has 403 counted lines and 134 plotting lines.
