# Ensemble phase transitions in measurement-unitary hybrid quantum circuits

A reference qubit starts in a Bell pair with site one of an open chain, scrambles for $N$ brickwork layers, and evolves through $2N$ brickwork layers interleaved with single-site projective measurements at rate $r$. Comparing random Clifford circuits against Haar random circuits separates 3-design behavior from higher-order pseudorandomness across the trajectory and projected ensembles. [Mandal and Roy, arXiv:2611.17322v1](https://arxiv.org/html/2611.17322v1)

| Target | Calculation | Comparison with published markers |
| --- | --- | --- |
| [Figure 2(a,b)](outputs/figure2.png) | Haar trajectories at $N=8,10$ ($128$ histories), $N=12$ ($256$ histories), and $N=14$ at four rates ($128$ histories), $16$ circuits/point | Over 18 markers in 2(a), MAEs are `0.01765` (`te_h`) and `0.01613` (`te_i`). Over $N=8$–$14$ in 2(b), fitted exponential slopes at $r=0.02,0.10,0.20,0.30$ are `0.219`, `0.094`, `0.035`, and `0.122`; shared $N=12,14$ MAE against 2(b) is `0.01420`. |
| [Figure 3(a–d)](outputs/result.png) | $8,277$ Clifford circuits across $N=32,64,128,256,512$ | Free binomial fit gives $r_c=0.15931$ (95% CI `0.15863–0.16000`) and $\nu=1.394$ (`1.21–1.60`); MAEs are `0.00876` (`h3`) and `0.00910` (`h4`). Empirical $r\ge 0.3$ counts `[0, 331, 339, 338]` yield $k=3,4$ Haar distances `0.00374` and `0.10000`. |
| [Figure 4(a,b)](outputs/figure4.png) | Projected-ensemble fourth moments at $N=12,14$ ($128$ circuits), $N=16$ ($32$ circuits), and $N=18$ ($24$ circuits at four rates) | Across 43 markers, MAE is `0.00891` (max `0.03007`). |

## Method and scope

Both scales (`test` and `default`) run the exact same simulation pipeline parameterized by `SCALES` in [`main.py`](main.py), writing [`estimates.csv`](outputs/estimates.csv), [`summary.json`](outputs/summary.json), and the three figures. Trajectory-ensemble bounds use grouped conditional Bloch fourth-moment estimators (`tencirlab.measurement_instruments.conditional_fourth_moments` and `fourth_moment_bounds`) with 95% Bonferroni-corrected circuit bootstrap intervals; projected-ensemble distances contract exact terminal states via `tencirlab.projected_ensembles.projected_moment`; Clifford trajectories evolve under `tencirlab.monitored_circuits.clifford_probe_axis` and pool the surviving probe Pauli axis across circuits.

The status is **partial** because the paper's larger Haar trajectory-ensemble sizes ($N=15$–$20$ in Figure 2(b)), full $N=24$ projected ensemble in Figure 4, and rarest subleading Clifford tails lie outside the CPU `default` scale. Measured single-H200 `complex128` benchmarks project the full paper Figure 2(a) grid ($N=12$–$20$) at ~22 minutes and Figure 4 ($N=12$–$24$) at ~30 minutes (~45 minutes including per-trajectory scrambling), well within one GPU budget.

## Running and verification

```sh
python main.py --scale test
python main.py --scale default
python verify.py
```

The `test` scale finishes in ~3 s on CPU. The `default` scale finished in **13 min 56 s** (Clifford `524.6 s` with 8 workers, Haar TE `209.6 s`, Haar PE `101.4 s`). [`verify.py`](verify.py) checks exact multi-branch Born trees, dense grouped conditional fourth-moment estimators (`N=4, 7`), dense Clifford probe propagation, analytic `r=0, 1` limits, and compares the saved outputs against the digitized [paper markers](reference/paper_points.csv) and [Figure 2(b) readings](reference/figure2b_reference.csv).
