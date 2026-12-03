# Magnetic hole pairing in a two-leg ladder

Hirthe et al. studied mobile holes in an antiferromagnetic ladder. Suppressing tunnelling between the legs preserves a magnetic energy gain when two holes sit on the same rung. Figure 2(a) measures how localized that pair is. Figure 3(a) tests the magnetic interpretation by following the rung hole correlation as the rung spin correlations strengthen on cooling. This example recalculates the light-blue mixed-dimensional theory curves and redraws the authors’ experimental markers for both ladders. [Nature article](https://doi.org/10.1038/s41586-022-05437-y) · [Figure 2](https://www.nature.com/articles/s41586-022-05437-y/figures/2) · [Figure 3](https://www.nature.com/articles/s41586-022-05437-y/figures/3)

![Recalculated thermal curves and published experimental circles](outputs/result.png)

## Run

From this directory in the TenCirLab environment, run

```sh
python main.py
python main.py --scale test
python verify.py
```

The default cools the open $2\times7$ ladder at nine temperatures from $T/J_\perp=1.4$ to $0.5$. It uses bond dimension 128, a purification time step of 0.025 and one million independent Born draws per temperature. The test uses the same ladder, three temperatures, bond dimension 9, step 0.12 and 16,384 draws per temperature. The default writes the two panels, a [numerical archive](outputs/summary.npz) and the [point-by-point paper comparison](outputs/comparison.json). The archive contains the Monte Carlo standard errors, retained counts for the charge and spin channels, and the scale parameters.

The bare test command writes to `test_output/`. Pass `--out DIR` to select another location.

## Model and observables

Each projected site has three states, empty, spin up or spin down. With $J_\perp=1$, the leg terms of the $t$–$J$ Hamiltonian use $t_\parallel=0.7$ and $J_\parallel=0.047$. The rung hopping vanishes. The thermal MPS starts from 14 physical–ancilla Bell pairs, applies a symmetric second-order approximation to $\exp[-\beta(H-\mu N)/2]$ and samples the physical marginal in the occupation basis. Fermionic swaps supply the exchange sign for a hop across an occupied physical site.

For each block, `tc.MPSCircuit.sample` draws the full occupation basis on 28 qutrits using one independent uniform per site and shot. The detector uses the 14 physical sites in each draw. The charge channel applies detection fidelities 0.987 and 0.958 to 61% and 39% of shots respectively. The spin channel uses the full-spin-resolution fidelity of 0.958 and an independent loss draw on the same physical snapshot. Both channels keep two to four detected holes with a leg-to-leg difference of at most one. The three sectors carry weights $[91,165,70]/326$, read from the bar heights in Extended Data Figure 4(a). The physical chemical potential $\mu/J_\perp=0.3$ comes from the original reproduction. Detector loss allows different physical hole counts to enter the same measured sector, so the unreported chemical potential and the graphical histogram both contribute to uncertainty. [Methods and Extended Data](https://doi.org/10.1038/s41586-022-05437-y)

For Figure 2(a), divide each cross-leg hole coincidence by the two site densities and subtract one before averaging pairs with the same separation. For Figure 3(a), condition each rung on both sites being occupied and subtract the product of its conditional magnetizations to obtain the spin thermometer $|C(0,1)|$. Error bands show one standard error from 20 independent blocks in the default run. The top temperature ticks are interpolated on the calculated thermometer.

## Quantitative comparison

| Observable | Nature | TenCirLab | Original TCNG |
| --- | --- | --- | --- |
| Figure 2(a), rung correlation at $T/J_\perp=0.8$ | 0.2333 ± 0.0037 | 0.2274 ± 0.0027 | 0.2262 ± 0.0030 |
| Figure 2(a), seven separations | Source MPS values | RMSE 0.00487, maximum error 0.00859 | RMSE 0.00613, maximum error 0.01228 |
| Figure 3(a), rung correlation at $\lvert C\rvert=0.25,0.35,0.45,0.50$ | ≈0.148, 0.232, 0.297, 0.335 | 0.158, 0.222, 0.291, 0.326 | 0.158, 0.221, 0.295, 0.327 |
| Rung correlation at $T/J_\perp=0.5$ | Graphical curve | 0.3718 ± 0.0029 | 0.3728 ± 0.0020 |

Across the nine temperatures the rung correlations differ from the original TCNG production results by at most 1.46 combined Monte Carlo standard errors. The largest corresponding difference for the spin thermometer is 2.12 standard errors. Regenerating the full default with the revised center routing and the public sampler shifted the rung correlation by at most 0.00016 and the spin thermometer by at most 0.00005 relative to the previous PR revision.

Figure 2(a) has numerical theory values in the publisher’s workbook. Figure 3(a) has experimental data in its workbook and a theoretical line in the panel. Four samples of that line provide a separate comparison on the published singlet-strength axis. The largest absolute difference across the four readings is 0.01048. Each point lies within its graphical precision of 0.011–0.013 in the rung hole correlation, including line thickness and pixel registration. The output records those readings separately from the simulation’s sampling errors. The original TCNG draft supplies a third, independent Monte Carlo realization. [Source Data Figure 2](https://media.springernature.com/full/springer-static/esm/art%3A10.1038%2Fs41586-022-05437-y/MediaObjects/41586_2022_5437_MOESM4_ESM.xlsx) · [Source Data Figure 3](https://media.springernature.com/full/springer-static/esm/art%3A10.1038%2Fs41586-022-05437-y/MediaObjects/41586_2022_5437_MOESM5_ESM.xlsx)

The Figure 3(a) readings use the publisher’s 1,002 × 464 pixel image. The singlet-strength ticks 0.2 and 0.5 are centered at horizontal pixels 113.5 and 435. The vertical pixels 242.5 and 124 correspond to rung correlations 0 and 0.5. At each selected singlet strength the reading is the center of the pale-blue stroke. [Publisher’s Figure 3 image](https://media.springernature.com/full/springer-static/image/art%3A10.1038%2Fs41586-022-05437-y/MediaObjects/41586_2022_5437_Fig3_HTML.png)

The authors used TeNPy's W-II imaginary-time integrator and reported bond dimensions 50–400 across their simulations. The article omits the bond dimension for these specific panels, the snapshot count, chemical potential, device and runtime. In the original TCNG draft at $T=0.8$, increasing the bond dimension from 128 to 192 changed the rung correlation by 0.00044, and halving the time step changed it by 0.00032. At $T=0.5$, the original production estimate at bond dimension 128 and a separate 192-bond run differed by 0.00156. The first two shifts are smaller than the individual sampling errors. The cold-point difference is below the combined standard error of 0.00320. [TCNG convergence data](reference/tcng_convergence.csv)

With four projected sites, the full purified amplitude can be compared to a dense Gibbs operator. Halving the time step from 0.05 to 0.025 reduces the maximum amplitude error from $5.97\times10^{-6}$ to $1.49\times10^{-6}$ for the mixed-dimensional ladder and from $4.72\times10^{-5}$ to $1.18\times10^{-5}$ for the standard ladder. The verifier also checks all 81 physical outcome probabilities and directly enumerates a biased ensemble to test the sector reweighting.

The bond cap applies to every routing swap as well as each imaginary-time gate. A swap can raise the intermediate Schmidt rank, so its inverse may not recover discarded weight. After four steps of 0.12 on the seven-rung ladder, an additional zero-time step gave squared overlaps of 0.99595 and 0.99647 at bond dimensions 9 and 27. At 27 the central rung’s mean $4S^z_1 S^z_2$, conditional on both sites being occupied, shifted by 0.00057. This diagnostic illustrates routing error at small bond dimension. The full-rank four-site test checks the gate sequence. At the default bond dimension, the convergence data above test the combined effect on the observables. The plotted bands quantify sampling uncertainty alone.

## CPU cost

The full nine-temperature run at bond dimension 128 took 41 min 7 s on eight CPU cores and reached 1033 MiB peak RSS. On eight cores at bond dimension 400, one warmed step took 707.86 s and one 4,000-shot block with both detector channels took 6.58 s (medians). The benchmark peaked at 2.57 GiB RSS including compilation. For 46 evolution steps and 2,250 blocks these timings project 13.2 wall-hours plus setup. [Benchmark and review details](../../docs/records/changes/2026/0022-magnetic-hole-pairing.md)

## Data credit

Hirthe et al. (2023) provide the experimental marker coordinates and uncertainties in the two source workbooks. The reference CSVs transcribe those values, the Figure 2(a) numerical theory and four graphical readings of the Figure 3(a) line. The Figure 3 source includes a standard-ladder bin at $|C|=0.485$ with uncertainty 0.6482 that the published panel omits. The CSV retains it and the redraw follows the panel. The schematics and layout are redrawn, and the light-blue lines and uncertainty bands come from TenCirLab. [Article and original figures](https://doi.org/10.1038/s41586-022-05437-y) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
