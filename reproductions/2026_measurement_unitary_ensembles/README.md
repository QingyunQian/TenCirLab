# Ensemble phase transitions in measurement-unitary hybrid quantum circuits

A reference qubit starts in a Bell pair with site one of an open chain, scrambles for $N$ brickwork layers, and evolves through $2N$ brickwork layers interleaved with single-site projective measurements at rate $r$. Comparing random Clifford circuits against Haar random circuits separates 3-design behavior from higher-order pseudorandomness across the trajectory and projected ensembles. [Mandal and Roy, arXiv:2611.17322v1](https://arxiv.org/html/2611.17322v1)

| Target | Calculation | Comparison with published markers |
| --- | --- | --- |
| [Figure 2(a,b)](outputs/figure2.png) | Default CPU: $N=8,10$ ($128$ histories), $N=12$ ($256$ histories), $N=14$ at four rates ($128$ histories), $16$ circuits/point (`--scale paper` extends Fig. 2(b) across all 36 coordinates $N=12$–$20$ with $64\times 32$ at $r=0.02,0.10,0.20$ and $12\times 1,024$ at $r=0.30$) | Over 18 markers in 2(a), MAEs are `0.01765` (`te_h`) and `0.01613` (`te_i`). Over $N=8$–$14$ in 2(b), fitted slopes (95% circuit bootstrap) are `0.219 (0.102–0.375)`, `0.094 (0.038–0.148)`, `0.035 (-0.010–0.078)`, and `0.122 (0.080–0.166)`; shared $N=12,14$ MAE against 2(b) is `0.01420`. At $N=12, r=0.02$, the default is `0.00571` (`0.00299–0.00892`), and an earlier 512-circuit confirmation test at scrambling depth $N$ gave a 95% lower bound `0.00494` above the paper's `0.00392` (doubling warm-up shifts the weak-rate slope to `0.402`). |
| [Figure 3(a–d)](outputs/result.png) | $8,277$ Clifford circuits across $N=32,64,128,256,512$ | Free binomial fit gives $r_c=0.15931$ (95% CI `0.15863–0.16000`) and $\nu=1.394$ (`1.21–1.60`); MAEs are `0.00876` (`h3`) and `0.00910` (`h4`). Empirical $r\ge 0.3$ counts `[0, 331, 339, 338]` yield $k=3,4$ Haar distances `0.00374` and `0.10000`. |
| [Figure 4(a,b)](outputs/figure4.png) | Projected-ensemble fourth moments at $N=12,14$ ($128$ circuits), $N=16$ ($32$ circuits), and $N=18$ ($24$ circuits at four rates) | Across 43 markers, MAE is `0.00891` (max `0.03007`). |

## Method and scope

Both scales (`test` and `default`) plus the full 36-coordinate Figure 2(b) grid (`--scale paper`) run the exact same simulation pipeline parameterized by `SCALES` in [`main.py`](main.py), writing [`estimates.csv`](outputs/estimates.csv), [`summary.json`](outputs/summary.json), and the three figures. Trajectory-ensemble bounds use grouped conditional Bloch fourth-moment estimators (`tencirlab.measurement_instruments.conditional_fourth_moments` and `fourth_moment_bounds`) in the computational basis with 95% Bonferroni-corrected circuit bootstrap intervals (and 95% circuit-bootstrap intervals on the Figure 2(b) size-decay slopes); projected-ensemble distances contract exact terminal states via `tencirlab.projected_ensembles.projected_moment`; Clifford trajectories evolve under `tencirlab.monitored_circuits.clifford_probe_axis` and pool the surviving probe Pauli axis across circuits. Re-running all 92 default `N=8`–`14` TE rows through the pure-JAX `fourth_moment_bounds` path matches `outputs/estimates.csv` within `2.22e-16`.

The status is **partial** because `--scale default` covers $N=8$–$14$ in Figure 2(b) (leaving $N=15$–$20$, the full $N=24$ projected ensemble in Figure 4, and rarest subleading Clifford tails to GPU `--scale paper` / future runs), and the weak-rate $N=12, r=0.02$ discrepancy (`0.00494` lower bound vs `0.00392`) remains open at scrambling depth $N$. For `--scale paper` across $N=12$–$20$ (`64×32` at $r=0.02,0.10,0.20$ and `12×1,024` at $r=0.30$ in the computational basis), the earlier multi-precision A800 run reached `348 / 78 / 10 histories/s` at $r=0.30, N=12, 16, 20$ (`35 / 278 / 926 MB` allocator peak; `~1.29 h` projected for `--scale paper`, `2.430 A800-hours` for the earlier 4,096-history scan), whereas the pure-JAX CPU benchmark on eight cores (`0.841 GiB` peak RSS; `1.276–1.719 s/hist` at $N=20$) projects `14.82 h` (`3.71 h` for `16×32 + 12×256`). Measured single-H200 `complex128` benchmarks project the full paper Figure 2(a) grid ($N=12$–$20$) at ~22 minutes and Figure 4 ($N=12$–$24$) at ~30 minutes (~45 minutes including per-trajectory scrambling), well within one GPU budget.

## Running and verification

```sh
python main.py --scale test
python main.py --scale default
python main.py --scale paper
python verify.py
```

The `test` scale finishes in ~3 s on CPU. The `default` scale finished in **13 min 56 s** (Clifford `524.6 s` with 8 workers, Haar TE `209.6 s`, Haar PE `101.4 s`). [`verify.py`](verify.py) checks exact multi-branch Born trees, dense grouped conditional fourth-moment estimators (`N=4, 7`), dense Clifford probe propagation, analytic `r=0, 1` limits, and compares the saved outputs against the digitized [paper markers](reference/paper_points.csv) and [Figure 2(b) readings](reference/figure2b_reference.csv).
