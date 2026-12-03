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
| Infinite-temperature purification, imaginary-time evolution and direct Born sampling | New `tencirlab.thermal_mps` built on public TensorCircuit MPS operations | 28 qutrit tensors, 40 full and six fractional steps. The retained tensors at bond dimension 128 use 14.7 MiB. |
| Fermionic hopping and exchange | Projected t–J ladder in the reproduction | Route rung and leg gates through at most one spectator physical site with fermionic swaps. |
| Detector channels and correlators | Paper-specific, streamed sufficient statistics grouped by detected hole sector | Nine million physical samples with two loss channels, reduced in batches of 1,000 |
| Spatial curve, magnetic thermometer and paper comparison | Reproduction-specific plots and data | Seven separations, nine temperatures and four independent graphical readings |

## Decisions

- Migrate the unpublished TensorCircuit-NG calculation with credit and compare its archived values against an independent random stream. The numerical theory for Figure 2(a) and experimental markers for both panels come from the publisher. Figure 3(a)'s theory comparison uses readings from the published line.
- Keep the paper's physical ladder and the draft's bond dimension 128, time step 0.025 and one million draws per temperature. The study reports a range of bond dimensions and leaves the settings for these panels partly unspecified. The sector weights and chemical potential are documented alongside both figures.
- Evolve the purified state with symmetric second-order gates. Keep model parameters and detector analysis outside the reusable thermal MPS component. Check the fermionic signs and the wavefunction independently on mixed-dimensional and standard ladders.

## Review

After the charge-conserving reproduction merged, the combined CI run found two script-local modules named `figures`. Name this reproduction's module `pairing_figures` so Pylint resolves each example's plotting functions.

| Finding | Disposition | Change |
| --- | --- | --- |
| 1. Truncation on the routing swaps contributes finite-bond error, including for a zero-length step on an entangled MPS. | Fixed | Document the approximation in the component and the reproduction. Report the seven-rung diagnostic and distinguish finite-bond bias from the plotted Monte Carlo SEM. |
| 2. The Figure 2(a) plotting window clips the upper error band and the line cap at zero separation. | Fixed | Draw the full theory stroke and band through the upper plot boundary, preserving the published ticks and the axis limits. Regenerate the figure from the archived samples. |
| 3. The bare test command selects the published output directory and exits. | Fixed | Default the test to `test_output/` and keep the guard on explicitly supplied destinations inside `outputs/`. |

## Outcome

Figure 2(a) has an RMSE of 0.00484 over seven separations against the numerical MPS source data. In Figure 3(a), the largest difference from four graphical readings at fixed singlet strength is 0.0104. The rung correlation rises from 0.1259 ± 0.0027 at the hottest point to 0.3718 ± 0.0029 at the coldest. The paper’s W-II integrator, exact sector histogram and panel-specific bond dimensions limit the comparison.

The full-ladder CPU test took 61 s. The default used 1 h 25 min 23 s on eight CPU cores and 1027 MiB peak process memory. Extrapolating step and sampling timings from bond dimensions 64, 128 and 192 gives about 17.2 eight-core wall-hours at 400. Device-specific GPU throughput is unmeasured. The reproduction has 323 counted lines, including the two experimental detector channels and figure-specific artists.
