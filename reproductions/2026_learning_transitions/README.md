# Learning transitions in classical Ising models and deformed toric codes

Malte Pütz, Samuel J. Garratt, Hidetoshi Nishimori, Simon Trebst, and Guo-Yi Zhu, *Physical Review Letters* 136, 190402 (2026). [Article](https://doi.org/10.1103/4dwm-kn11) · [Supplement](https://arxiv.org/html/2504.12385v3) · [Author data](https://doi.org/10.5281/zenodo.15227834)

## Targets

- Figure 2 at $\beta=\beta_c$ measures the entropy across the finite tricritical threshold $\gamma_T$.
- Figure 3 at $\gamma=0.30$ measures the thermal crossing at $\beta_c$ and its Ising finite-size scaling.
- The $\beta=0$ cut independently checks the Nishimori endpoint used in Figures 1(b) and 4(a). The full phase diagram and the exponent scans across the transition lines are outside the target.

The boundary moments stored alongside the entropy check the Bayes identity from Appendix E.1. The linear mean $[C_s]$ stays at its prior value, while $[C_s^2]$ and $[|C_s|]$ change with $\gamma$.

## Strip and measurement

The distance-$d$ graph has $d-1$ columns of $d$ bulk spins and a single spin wired to each end column. It has $d^2+(d-1)^2$ observable bonds. The transverse edges are free. Every bond, including the end stars, enters the Ising prior and the measurement channel.

We draw teacher configurations from the ferromagnetic prior with Swendsen–Wang updates. Each chain discards 40 sweeps (24 in the broad thermal scan) and retains one configuration every four sweeps. An independent binary flip of probability $(1-\gamma)/2$ converts each teacher bond to its outcome. For repeated measurement strengths at the same temperature, the draws and uniforms are shared between strengths. Standard errors and the bootstrap use entire independent chains.

For each record $s$, the posterior has bonds $K_e=\beta+\operatorname{atanh}(\gamma)s_e$. We rotate the longitudinal transfer matrices into a parity basis and propagate their real fermionic Gaussian frame. Retaining the left end spin as an ancilla gives a Gaussian boundary state. The right end contraction extracts the ratio between the odd and even amplitudes, which equals the signed $C_s=\langle \sigma_L\sigma_R\rangle_s$. This transfer is exact up to floating-point precision. It uses `tc.FGSSimulator.orthogonal` between blocks of short transfer steps and after every step for the strongest measurement records. The entropy is $I_c=[H_2((1+C_s)/2)]$.

The verification compares this transfer to TensorCircuit-NG's dense Gaussian evolution and to direct enumeration with both signs of the posterior couplings. A separate `tc.Circuit` check applies the weak-measurement Kraus operators for all 32 records on the $d=2$ strip. Recording the end-spin parity in a reference qubit gives the same two posterior weights as the Gaussian contraction.

## Results

| Quantity | This run | Paper |
| --- | ---: | ---: |
| Figure 2 tricritical measurement strength $\gamma_T$ | 0.599(9) | 0.598(2) |
| Figure 2 scaling exponent $\nu_\gamma$ | 2.61(21) | 2.66(5) |
| Figure 2 scaling exponent $\eta_\gamma$ | 0.031(28) | 0.042(3) |
| Figure 3 thermal crossing $\beta_c'/\beta_c$ | 0.99934(11) | 1.001 |
| Figure 3 thermal exponent $\nu_\beta$ | 1.031(3) | 0.998(5) |
| Nishimori measurement strength $\gamma_N$ | 0.7810(7) | 0.782 |
| Nishimori exponent $\nu_\gamma$ | 1.589(25) | 1.564(46) |

At $\gamma=0,\beta=\beta_c$, the independent transfer gives $C_s=\sqrt{2}-1$ and $I_c=0.872429$. At $d=128$, $I_c$ falls to approximately 0.063 at $\gamma=0.68$ and 0.0047 at $\gamma=0.71$, above the tricritical threshold. The $\nu_\gamma$ estimates distinguish the tricritical and Nishimori endpoints. The Monte Carlo uncertainty in the tricritical $\eta_\gamma$ is comparable to its fitted value. On Figure 3, relative to chain-bootstrap errors alone, the baseline fit gives $\beta_c'/\beta_c=0.99934(11)$ ($15.1\sigma$ below the paper's 1.001 and $6.0\sigma$ below exact 1.0) and $\nu_\beta=1.031(3)$ ($5.7\sigma$ above the paper's $0.998(5)$ and $10.3\sigma$ above exact 1.0); varying the window and polynomial order shifts $\nu_\beta$ across 1.003–1.087, demonstrating that finite-size and fit-window systematics substantially exceed bootstrap sampling uncertainty.

Comparison with the Zenodo entropy gives per-size RMS residuals of 0.0015–0.0082 for Figure 2, 0.0031–0.0079 in the focused Figure 3 sweep, about $6.1\times10^{-5}$ in the far regions of Figure 3, and 0.0035–0.0051 along the Nishimori cut.

A shared local polynomial estimates $\gamma_c$ or $\beta_c'/\beta_c$, $\nu$, and $\eta$ using only the simulated entropy curves inside fixed shrinking windows (`FIT_SPECS`). Note that the pre-selected window centers ($0.60, 1.0, 0.78$) and shrinking exponents ($0.39, 0.86, 0.60$) incorporate prior knowledge of the published thresholds and approximate $1/\nu$ exponents so that the selected points remain fixed during nonlinear optimization. The reported bootstrap standard errors describe the chain statistics, and the saved `*_fit_window` entries record variation across window widths and polynomial degrees to expose finite-size and fitting effects. The author data are used solely for independent curve comparisons.

## Scale and runtime

Figure 2 uses $d=8,16,32,64,128$ and respectively 8,192, 8,192, 6,144, 2,048, and 384 records per stochastic field ($\gamma>0$), on a coarser field mesh than the paper (23, 23, 21, 19, and 17 stochastic fields plus exact $\gamma=0$ at $d\le 32$; 551,296 stochastic records vs 72.0M published, a $131\times$ reduction overall and $521\times$ per field / $2{,}298\times$ total at $d=128$). Figure 3 uses $d=8,16,32,64$ on the published 50-point critical grid and the portions of the published 100-point wide grid outside that interval (25, 59, 79, and 89 points). The high-statistics anchor points (14, 11, 9, and 7 points) use 4,096 records through $d=32$ and 1,536 at $d=64$; the 50-point focused scans use 512 through $d=32$ ($98\times$ reduction) and 192 at $d=64$ ($260\times$ reduction) versus 50,000 published; the complementary wide scans use 512, 512, 256, and 64 ($20\times$–$156\times$ reduction) versus 10,000 published (305,344 total vs 12.52M published, a $41\times$ reduction overall and $130\times$ at $d=64$). The plotted range contains respectively 84, 120, 138, and 146 simulated points. The Nishimori cut uses 15 fields per size with 4,096 records through $d=32$ and 2,048 at $d=64$ (215,040 vs 9.15M published, a $43\times$ reduction). The `--scale test` run (`d=4, 8`, 8 bootstrap replicates) runs all three `collapse` fits, their window/degree variations, and both Figure 2 and Figure 3 collapse insets.

In the [Zenodo archive](https://doi.org/10.5281/zenodo.15227834), each `average_*.jl` script pools `n_samples` batches of `N_sweeps = 100` draws per field: Figure 2 (`betac/29`, 1 folder, `n_samples = 2,000`) aggregates **200,000** records per field across 63, 72, 75, 75, and 75 fields for $d=8\text{–}128$ (confirmed exactly by $N = 1 + ([C_s^2] - [C_s]^2)/\mathrm{SEM}(C_s)^2 = 200{,}000$ on every field in `reference/author_observables.npz`); Figure 3 focused (`sweep_pd_vertical`, 5 folders, `n_samples = 100`) and Nishimori (`sweep_pd_horizontal`, 5 folders, `n_samples = 100`) aggregate **50,000** records per field (consistent with the bundled entropy SEM ratios); and the broad Figure 3 cut (`sweep_pd_singlespinupdates`, 1 folder, `n_samples = 100`) aggregates **10,000** records per field.

The included default-scale stages total about 1 h 57 min on four CPU cores per stage, with at most 533 MiB peak process RSS (excluding trial points outside the final grid). The committed `outputs/observables.npz` was assembled by invoking `main.py`'s `sweep()` in parallel per `(target, size)` stage (each has an independent deterministic seed folded from `100 * size + index(target)`; `main.py` itself has no `--stage` flag and runs all stages serially via `SCALES["default"]`). After adding the near-cancellation `window=1` guard (`|tanh(beta - atanh(gamma))| < 0.05`), fields that retain `window=4` agree with fresh serial `sweep()` calls to `< 1e-15`, while newly guarded near-cancellation fields shift up to `~1e-6` in the transfer (e.g. `1.8e-9` at `critical d=16, x=0.40` vs SEM `1.8e-3`, and `4.4e-8` at `thermal d=16, x=0.7003` vs `C_s` SEM `3.1e-5`, well below Monte Carlo uncertainty). `SIZE_FIELDS` omits saturated far-tail points and two redundant off-peak fields (`0.32` at $d=64$, `0.53` at $d=128$) to stay within the two-hour CPU compute limit. At the four-core default-run rates at $d=128$ (0.19 s/record at $\gamma=0.598$, `window=4`; 0.45 s/record at $\gamma=0.82$, `window=1`), the 75-field $d=128$ Figure 2 transfers alone (15.0M records) require **792–1,875 four-core CPU hours** (**~1,066 h** for the 56/19 $\gamma\ge 0.68$ split, or **~1,239 h** for the 44/31 split adding `window=1` where $|\tanh(\beta-\operatorname{atanh}\gamma)|<0.05$). Warm multi-core CPU rates measured across all widths (including steady-state Swendsen–Wang prior sampling at $\beta_c$ with `thin=4`, plus 10% `burn=40` or 6% `burn=24` overhead per 100-draw chain, excluding exact $\beta=0$ Bernoulli points) give the following full published workload under the guarded `window=1` schedule:

| Cut (published grid × records/field) | Transfer (CPU h) | Prior SW (CPU h) | Total (CPU h) | Default vs archive |
| --- | ---: | ---: | ---: | ---: |
| Figure 2 (`d=8..128`, 360 fields × 200k; shared prior) | 679.2 | 1.9 | 681.1 | 551k vs 72.0M (131×) |
| Figure 2 (if independent prior per $\gamma$ field) | 679.2 | 143.8 | 823.0 | 551k vs 72.0M (131×) |
| Figure 3 (`d=8..64`, 50×50k + comp. wide×10k) | 9.8 | 7.3 | 17.1 | 305k vs 12.52M (41×) |
| Nishimori (`d=8..64`, 183 fields × 50k) | 19.4 | ~0 | 19.4 | 215k vs 9.15M (43×) |

(Without the near-cancellation `window=1` guard at $|\tanh(\beta-\operatorname{atanh}\gamma)|<0.05$, transfer totals are 555.5 CPU h for Figure 2 and 9.0 CPU h for Figure 3.) Per-record warm benchmark rates (`window=4` / `window=1` / Swendsen–Wang `thin=4` at $\beta_c$) are 0.047 / 0.068 / 0.053 ms ($d=8$), 0.157 / 0.306 / 0.230 ms ($d=16$), 1.20 / 3.21 / 1.63 ms ($d=32$), 8.17 / 25.5 / 5.33 ms ($d=64$), and 75.0 / 245 / 24.1 ms ($d=128$); using all 100 wide fields per size in Figure 3 adds 0.7 CPU h (~17.8 CPU h). The combined full archive (~718 CPU h with shared Figure 2 priors, or ~860 CPU h with independent priors; ~1,239+ four-core CPU hours at $d=128$ alone) far exceeds a single-device two-day budget on CPU (~4.0–7.4 GFLOP/s effective QR throughput). On a single GPU, all 200,000 `int8` spin configurations at $d=128$ occupy 3.03 GiB (or 31 MiB per 2,000-record batch), so the current batched design already fits in device memory; fusing `prior -> measure -> reduce` into an on-device streaming loop (tracked in issue #98) is an optional GPU throughput and memory optimization, and actual GPU wall time awaits GPU benchmarking.

**Bottleneck and memory.** At large widths ($d=128$ is 89% of Figure 2 transfer time), dense $O(d^3)$ QR orthogonalization (`tc.FGSSimulator.orthogonal`) and the boundary linear solve over $O(d)$ columns dominate, increasing $3.3\times$ per record when `window` drops from 4 to 1 for $\gamma\ge 0.68$ or near-zero posterior coupling $|\tanh(\beta-\operatorname{atanh}\gamma)|<0.05$ (e.g. $\beta/\beta_c\approx 0.70$ at $\gamma=0.30$, where `window=4` loses ~10 digits of precision). Along Figure 3 ($\gamma=0.30$, $d\le 64$), $\beta$ changes at every field, so Shiloach–Vishkin Swendsen–Wang cluster sampling (`sample_ising_spins`) accounts for ~43% of runtime. Gaussian frame storage scales as $O(\text{chunk}\cdot d^2)$ (1.0 MiB at $d=64$, `chunk=16`; 2.0 MiB at $d=128$, `chunk=8`), with measured process peak RSS of 449–533 MiB. Materializing all 200,000 `int8` spin configurations ($d(d-1)+2$ nodes) in one call at $d=128$ would require 3.03 GiB (192 MiB for 50,000 at $d=64$); pooling independent 2,000-record batches keeps spin storage to 31 MiB at $d=128$ (38 MiB per 10,000-record batch at $d=64$) and peak RSS near 0.5–0.6 GiB.

The default writes one array archive for both figures and the Nishimori cut. The columns in each `*_value` entry are $I_c$, $[C_s]$, $[C_s^2]$, and $[|C_s|]$, with corresponding `*_sem` entries. The reference archive extracts numerical values and standard errors from `betac.jld2`, `sweep_pd_vertical.jld2` and `sweep_pd_singlespinupdates.jld2` at $\gamma=0.30$, and `sweep_pd_horizontal.jld2` at $\beta=0$. The [Zenodo record](https://doi.org/10.5281/zenodo.15227834) makes these data available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

```bash
python reproductions/2026_learning_transitions/main.py --scale test
python reproductions/2026_learning_transitions/main.py
python reproductions/2026_learning_transitions/verify.py
```
