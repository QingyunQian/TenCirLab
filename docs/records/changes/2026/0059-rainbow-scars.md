---
pr: 59
date: 2026-12-06
kind: reproduction
reproductions: [2022_rainbow_scars]
components: [tencirlab.dynamics, tencirlab.reproduction_io]
---

# Rainbow scars under two entanglement cuts

## Plan

Reproduce Figures 1(a,b), 2(a,b), 3(a–d) and 4(c,d) of Langlett et al. Compare exact spectra, spin lifetimes and mirror correlations with the published plots. [Issue #58](https://github.com/tensorcircuit/TenCirLab/issues/58) · [Paper](https://arxiv.org/abs/2107.03416v3)

| Unit | Implementation | Paper scale |
|---|---|---|
| Bell preparation and entropy | Public TCNG circuits, reduced density matrices and Rényi entropy, with counting for random cuts | 200 spins for the cut average, all 4,096 eigenstates in each Figure 2 model |
| Spin and atom time evolution | New `tencirlab.dynamics.krylov_observations` measures observables on restarted TCNG Krylov blocks | Up to 18 spins for 15 anisotropies and 16 atoms for four Rydberg traces |
| Run and verify | Reuse `tencirlab.reproduction_io` for simulation and verification directories | Both small and full runs write the same five output files |

## Decisions

Use the caption's 200 spins for Figure 1(a) and 18 for 3(c). Check the alternative sizes implied by the markers and by the text. Resolve the degenerate eigenspace in the tower along the projected rainbow state. For Figure 4, set the central interaction equal to the drive using the unrounded spacing. Keep digitized reference coordinates separate from the simulation outputs.

## Review

| Finding | Disposition | Change |
|---|---|---|
| A real product state changed the Krylov scan's carry type on its first step. | Fixed | Convert once with TCNG's public tensor conversion. Verify real input against the analytic two-level trajectory. |
| The Figure 1(a) comparison interpolated an integer subsystem size. | Fixed | Match all 101 digitized markers to their integer cut lengths. Document the 100-spin and 200-spin errors. |
| Figure 3(b)'s horizontal limits hid nine eigenstates. | Fixed | Include the complete energy range of the 924-state sector. |
| The Figure 3 spin labels left the normalization and number of pairs ambiguous. | Fixed | Label the normalized spin observable and identify total spin counts as $2N$. |
| Three figure files predated their plotting code. | Fixed | Regenerate all panels and compare the four rendered PNGs from two complete calculations byte for byte. |

## Outcome

The ten selected panels are **reproduced**. The Figure 2 scar entropies are $6\ln2$ and zero. Across all 56 Figure 3(d) rates the maximum absolute difference from the published markers is 0.000962. The largest trace RMS difference is 0.02358 in Figure 4(c)'s nearest-neighbour evolution. The source-size and color discrepancies and the scope of Figure 4 are documented in the reproduction.

The test uses two CPU cores, 12.7 s and 443 MiB. Two full runs on eight cores took 8 min 32 s and 9 min 6 s with peak RSS at most 1.72 GiB. A third run with eight BLAS threads took 8 min 33 s. The largest eigensolver difference was 6.4 × 10⁻¹¹ in a nearly zero overlap, and the dynamics, fitted rates and four PNGs matched exactly. The reproduction has 353 counted computation lines and 331 plotting lines. Both output-directory entry points accept `--out`, and test runs protect the published directory, its descendants and symlinks to them. [Reproduction and run instructions](../../../../reproductions/2022_rainbow_scars/README.md)
