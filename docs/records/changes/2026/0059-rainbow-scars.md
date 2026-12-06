---
pr: 59
date: 2026-12-06
kind: reproduction
reproductions: [2022_rainbow_scars]
components: [tencirlab.dynamics, tencirlab.entanglement, tencirlab.vmc, tencirlab.reproduction_io]
---

# Rainbow scars under two entanglement cuts

## Plan

Reproduce Figures 1(a,b), 2(a,b), 3(a–d) and 4(c,d) of Langlett et al. Compare exact spectra, spin lifetimes and mirror correlations with the published plots. [Issue #58](https://github.com/tensorcircuit/TenCirLab/issues/58) · [Paper](https://arxiv.org/abs/2107.03416v3)

| Unit | Implementation | Paper scale |
|---|---|---|
| Bell preparation and entropy | TCNG circuits, exact random-cut counts and `sector_renyi_entropies` for eigenvectors in a computational-basis sector | 200 spins for the cut average, all 4,096 eigenstates in each Figure 2 model, batches of 32 for both cuts |
| Spin and atom time evolution | `pauli_action` groups the TenCirPauli Hamiltonian by flipped sites. `krylov_observations` measures observables on restarted TCNG Krylov blocks. | Up to 18 spins for 15 anisotropies and 16 atoms for four Rydberg traces |
| Run and verify | Reuse `tencirlab.reproduction_io` for simulation and verification directories | Both small and full runs write the same five output files |

## Decisions

Use the caption's 200 spins for Figure 1(a) and 18 for 3(c). Check the alternative sizes implied by the markers and by the text. Resolve the degenerate eigenspace in the tower along the projected rainbow state. For Figure 4, set the central interaction equal to the drive using the unrounded spacing. Keep digitized reference coordinates separate from the simulation outputs.

The statevector action and the existing VMC local-energy estimator share the same TenCirPauli flip masks and row-basis phases. Reusing TenCirLab's Walsh transform gives each group one set of weights on its Z support and one statevector flip. Passing the weights to the compiled solver lets it reuse the executable across Hamiltonians. The sector entropy component embeds batches of eigenvectors and delegates both the reduced density matrix and the Rényi entropy to TCNG.

## Review

| Finding | Disposition | Change |
|---|---|---|
| A real product state changed the Krylov scan's carry type on its first step. | Fixed | Convert once with TCNG's public tensor conversion. Verify real input against the analytic two-level trajectory. |
| The Figure 1(a) comparison interpolated an integer subsystem size. | Fixed | Match all 101 digitized markers to their integer cut lengths. Document the 100-spin and 200-spin errors. |
| Figure 3(b)'s horizontal limits hid nine eigenstates. | Fixed | Include the complete energy range of the 924-state sector. |
| The Figure 3 spin labels left the normalization and number of pairs ambiguous. | Fixed | Label the normalized spin observable and identify total spin counts as $2N$. |
| Three figure files predated their plotting code. | Fixed | Regenerate all panels and compare the four rendered PNGs from two complete calculations byte for byte. |
| The reproduction defined its own Pauli actions and the Krylov solver hard-coded reorthogonalization. | Fixed | Spin and Rydberg Hamiltonians and observables use the shared matrix-free action. The solver exposes TCNG's `none` and `full` modes, with `none` as the default. |
| Sector entropies and Rydberg readouts created fresh JIT closures. The spin solver embedded state-sized constants. | Fixed | Compile the entropy batches and both trace kernels at module scope. Pass the operator weights and the Rydberg readout selection as arguments. |
| The positional scale settings were difficult to read and the size-budget note was stale. | Fixed | Use named scale parameters and remove the note under the 400-line threshold. |
| An exact Pauli phase could promote single-precision coefficients when JAX x64 was enabled. | Fixed | Preserve the precision of supplied coefficients and use TCNG's configured precision for defaults. Test an analytic single-qubit evolution in mixed-precision settings. |
| The performance and archive claims still described the earlier implementation. | Fixed | Measure both scales on CPU, rerun the dense and paper comparisons, and compare all 24 arrays and four regenerated PNGs with the previous archive. |
| Repeated frequencies within a Pauli flip group could overwrite earlier coefficients. | Fixed | Add coefficients at each frequency before the Walsh transform and test two contributions to the same frequency. |

## Outcome

The ten selected panels are **reproduced**. The Figure 2 scar entropies are $6\ln2$ and zero. Across all 56 Figure 3(d) rates the maximum absolute difference from the published markers is 0.000962. The largest trace RMS difference is 0.02358 in Figure 4(c)'s nearest-neighbour evolution. The source-size and color discrepancies and the scope of Figure 4 are documented in the reproduction.

The three computation modules total 304 counted lines, down from 353 across four modules. Plotting accounts for 331 lines. The warmed 18-spin block with ten spin and norm readouts took 0.91 s and 682 MiB peak RSS, compared with 1.38 s and 1,442 MiB on the same four CPU cores before the refactor. Four 16-atom Rydberg traces shared one compiled solver.

The final test scale took 11.8 s and 571 MiB on two cores. The default took 6 min 26 s and 1.40 GiB on eight cores. All eigenvalues and entropies agreed exactly with the previous archive. Spin and Rydberg trace differences were below $2.7\times10^{-14}$, and all four rendered PNGs matched byte for byte. [Reproduction and run instructions](../../../../reproductions/2022_rainbow_scars/README.md)
