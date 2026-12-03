---
pr: 22
date: 2026-12-03
kind: migration
reproductions: [2023_mixed_dimensional_hole_pairing]
components: [tencirlab.thermal_mps]
---

# Magnetic hole pairing in a two-leg ladder

The original reproduction issue tracks both panels and the bond-dimension performance follow-up. [Issue #21](https://github.com/tensorcircuit/TenCirLab/issues/21)

## Plan

| Unit | Source | Cost for Figures 2(a) and 3(a) |
| --- | --- | --- |
| Infinite-temperature purification and imaginary-time evolution | New `tencirlab.thermal_mps` built on public TensorCircuit MPS gates | 28 qutrit tensors, 40 full and six fractional steps. The retained tensors at bond dimension 128 use 14.7 MiB. |
| Fermionic hopping and exchange | Projected t–J ladder in the reproduction | Route rung and leg gates through at most one spectator physical site with fermionic swaps. |
| Born sampling, detector channels and correlators | Public `tc.MPSCircuit.sample` with explicit uniforms, followed by paper-specific sector statistics | Nine million physical samples with two loss channels, reduced in batches of 1,000 |
| Spatial curve, magnetic thermometer and paper comparison | Reproduction-specific plots and data | Seven separations, nine temperatures and four independent graphical readings |

## Decisions

- Migrate the unpublished TensorCircuit-NG calculation with credit and compare its archived values against an independent random stream. The numerical theory for Figure 2(a) and experimental markers for both panels come from the publisher. Figure 3(a)'s theory comparison uses readings from the published line.
- Keep the paper's physical ladder and the draft's bond dimension 128, time step 0.025 and one million draws per temperature. The study reports a range of bond dimensions and leaves the settings for these panels partly unspecified. The sector weights and chemical potential are documented alongside both figures.
- Evolve the purified state with symmetric second-order gates. Keep model parameters and detector analysis outside the reusable thermal MPS component. Check the fermionic signs and the wavefunction independently on mixed-dimensional and standard ladders.

## Review

| Finding | Disposition | Change |
| --- | --- | --- |
| 1. The default SVD center causes redundant QR moves between adjacent gates. | Fixed | Place each center on the edge toward the next gate, including the final return to site zero. The full step takes 102 one-site QR moves, down from 206. At bond dimension 128 the median synchronized step fell from 28.73 to 26.49 s across five alternating pairs on the same input. The two normalized outputs have unit squared overlap to within $10^{-14}$. |
| 2. The component duplicates TensorCircuit’s public Born sampler. | Fixed | Remove the custom sampler and vectorize `tc.MPSCircuit.sample(status=...)` inside the detector block. With identical uniforms on the same 28-qutrit state, all 12,000 full snapshots agreed digit by digit. The median per 1,000 draws was 0.371 s with the custom sampler and 0.355 s with the public API. Six paired 4,000-shot blocks including both detector channels took 1.43 and 1.58 s respectively and returned identical sector counts and sums. |

Both comparisons used complex128 tensors on the same eight CPU cores. The input was the bond-dimension-128 state after two full steps of 0.025, with the center at site zero. Timings exclude JIT warm-up and synchronize every output.

## Outcome

Figure 2(a) has an RMSE of 0.00487 over seven separations against the numerical MPS source data. In Figure 3(a), the largest difference from four graphical readings at fixed singlet strength is 0.01048. The rung correlation rises from 0.1260 ± 0.0027 at the hottest point to 0.3718 ± 0.0029 at the coldest. The paper uses W-II evolution. Its exact sector histogram, chemical potential and panel-specific bond dimensions are unavailable.

The full-ladder CPU test took 46 s and reached 672 MiB peak RSS. The default generated nine million snapshots in 41 min 7 s on eight CPU cores with 1033 MiB peak RSS. The reproduction has 329 counted lines, including both detector channels and the paper-specific plots.

At bond dimension 400, a synchronized full step took 707.86 s (median of three) and a 4,000-shot block took 6.58 s (median of five). Individual step times ranged from 482.7 to 1455.29 s, and block times from 5.99 to 8.29 s on the shared CPU. Both used the same eight cores as the bond-dimension-128 comparisons. The step benchmark began after one full warm-up, and each detector block contained four batches of 1,000 draws from the evolved state. The tensors occupied 128.1 MiB. Peak process RSS over initialization, JIT compilation, evolution and sampling was 2.57 GiB. The former quadratic memory projection from the default was 9.8 GiB. Multiplying these measured medians by 46 steps and 2,250 blocks projects 13.2 wall-hours plus setup for the two panels. Using the fastest and slowest observed trials gives 9.9–23.8 h. The earlier 17.2-hour projection from bond dimension 192 falls within this range.
