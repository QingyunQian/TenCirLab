# Ensemble phase transitions in measurement-unitary hybrid quantum circuits

A reference qubit starts in a Bell pair with site one of an open chain, scrambles for $N$ brickwork layers, and evolves through $2N$ brickwork layers interleaved with single-site projective measurements at rate $r$. Comparing random Clifford circuits against Haar random circuits separates 3-design behavior from higher-order pseudorandomness across the trajectory and projected ensembles. [Mandal and Roy, arXiv:2611.17322v1](https://arxiv.org/html/2611.17322v1)

| Target | Calculation | Comparison with published markers |
| --- | --- | --- |
| [Figure 2(a,b)](outputs/figure2.png) | Fig. 2(a) samples $N=8,10,12,14$. Fig. 2(b) covers all 36 coordinates at $N=12$–$20$, using 64 circuits with 32 histories each at $r=0.02,0.10,0.20$ and 12 circuits with 1,024 histories each at $r=0.30$. | Over 18 markers in 2(a), MAEs are `0.01430` (`te_h`) and `0.01282` (`te_i`). The 2(b) MAE is `0.00447` over 36 markers. In order of increasing rate, the fitted slopes (95% circuit-bootstrap intervals) are `0.283 (0.252–0.315)`, `0.083 (0.067–0.098)`, `0.026 (0.013–0.041)`, and `0.117 (0.079–0.150)`. At $N=12, r=0.02$, `te_i` is `0.00552 (0.00431–0.00678)` against the paper marker `0.00392`. |
| [Figure 3(a–d)](outputs/result.png) | $8,277$ Clifford circuits across $N=32,64,128,256,512$ | Free binomial fit gives $r_c=0.15931$ (95% CI `0.15863–0.16000`) and $\nu=1.394$ (`1.21–1.60`); MAEs are `0.00876` (`h3`) and `0.00910` (`h4`). Empirical $r\ge 0.3$ counts `[0, 331, 339, 338]` yield $k=3,4$ Haar distances `0.00374` and `0.10000`. |
| [Figure 4(a,b)](outputs/figure4.png) | Projected-ensemble fourth moments at $N=12,14$ ($128$ circuits), $N=16$ ($32$ circuits), and $N=18$ ($24$ circuits at four rates) | Across 43 markers, MAE is `0.00891` (max `0.03007`). |

## Method and scope

The `test`, `cpu`, and `default` scales use the same simulation pipeline parameterized by `SCALES`. The archived `outputs/` contain the full `default` grid, fit statistics, and three figures. [`main.py`](main.py) · [`estimates.csv`](outputs/estimates.csv) · [`summary.json`](outputs/summary.json)

Trajectory-ensemble bounds use grouped conditional Bloch fourth-moment estimators (`tencirlab.measurement_instruments.conditional_fourth_moments` and `fourth_moment_bounds`) in the computational basis with 95% Bonferroni-corrected circuit-bootstrap intervals. Figure 2(b) uses 4,000 circuit-bootstrap resamples for the 95% intervals on the size-decay slopes. Projected-ensemble distances contract exact terminal states via `tencirlab.projected_ensembles.projected_moment`. Clifford trajectories evolve under `tencirlab.monitored_circuits.clifford_probe_axis` and pool the surviving probe Pauli axes. The earlier pure-JAX migration reproduced all 92 estimates from the reduced CPU TE scan within `2.22e-16`.

The archived A800 run used the full grid, which was named `paper` when the run was performed. It used JAX 0.7.0 in `complex128` with 16 Born histories per batch. Four A800s shared disjoint trajectory-ensemble coordinates and projected-ensemble sizes, and eight CPU workers ran the Clifford scan. The GPU stage took 7 min 28 s including compilation (0.498 A800-hours), and the Clifford stage took 16 min 44 s. The stages overlapped.

The status is **partial** because Figure 2(a) samples a subset of the published rates and sizes, Figure 4 reaches $N=18$ of the published scan through $N=24$, and the rarest subleading Clifford tails need more sampling. The weak-rate discrepancy at $N=12, r=0.02$ persists at scrambling depth $N$. An earlier 512-circuit confirmation gave a 95% lower bound of `0.00494` against the marker `0.00392`, and doubling the warm-up changed the weak-rate slope to `0.402`.

## Running and verification

```sh
python main.py --scale test
python main.py --scale cpu
python verify.py --out cpu_output
python main.py
python verify.py
```

The `cpu` scale uses the reduced $N=8,10,12,14$ grid for Figure 2(b) and writes `cpu_output/`. The CPU `test` scale finished in about 3 s and `cpu` finished in 13 min 56 s (Clifford `524.6 s` with eight workers, Haar TE `209.6 s`, Haar PE `101.4 s`). The default command regenerates `outputs/` with the full grid. `--scale paper` runs the same full grid in `paper_output/`, which can be checked with `python verify.py --out paper_output`.

The verifier checks the no-argument CLI's output path and sampling grid, exact multi-branch Born trees, dense grouped conditional fourth-moment estimators ($N=4,7$), dense Clifford probe propagation, and analytic $r=0,1$ limits. It reads the run scale from `summary.json` and requires `default` metadata and all 36 Figure 2(b) coordinates for the published `outputs/`. [`verify.py`](verify.py) · [Paper markers](reference/paper_points.csv) · [Figure 2(b) readings](reference/figure2b_reference.csv)
