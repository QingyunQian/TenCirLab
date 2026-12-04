---
pr: 32
date: 2026-12-04
kind: migration
reproductions: [2026_measurement_unitary_ensembles]
components: [tencirlab.monitored_circuits, tencirlab.measurement_instruments, tencirlab.random_circuits, tencirlab.projected_ensembles]
---

# Reference ensembles in monitored random circuits

## Plan

| Computational unit | Source | Cost at the reported scale |
| --- | --- | --- |
| Monitored Haar trajectory | Extend the existing open-chain brickwork layer to evolve several reference amplitudes together and sample a complete Born outcome per layer | The reference and $N$ sites need $2^{N+1}$ complex amplitudes per trajectory. |
| Conditional probe moments | New grouped JAX measurement instruments with variance reduction, independently checked against a variable-size CPU implementation | At $N=20,r=0.30$ a batch of eight yields 10 histories/s and an allocator peak of 0.93 GB on one A800. |
| Projected moments | Extend the symmetric second moment to general copy order, retaining the existing two-copy API | The Gram matrix at order four on a single qubit is $5\times5$. The $N=24$ CPU readout and evolution took 974 s with 5.45 GiB peak RSS for one trajectory. |
| Clifford probe | Public TCNG stabilizer measurements with a uniform table of two-qubit Clifford gates | Five sizes through 512, with 8,277 independent circuits. |

## Decisions

Keep the projected, fixed-circuit trajectory and pooled Clifford moments distinct. Preserve the original paper’s markers, logarithmic axes, insets and notation. Carry the authors’ vector readings in separate reference tables. The paper-size computation keeps its simulation records and a seed-level regeneration command, so reproducing its uncertainty analysis on CPU takes seconds. The full seed generator uses no reference coordinates. [Issue #31](https://github.com/tensorcircuit/TenCirLab/issues/31)

Include the CPU Born-tree implementation to replay the exact and compressed samples that contributed to the high-statistics panel. The common monitored evolution and grouped JAX estimator live in the library. Reuse the public TCNG stabilizer circuit. The new declared dependency supplies its tableau backend. [Stim runtime decision](../../decisions/0005-stim-tableau-runtime.md)

## Review

| Finding | Disposition | Change |
| --- | --- | --- |
| Figure 2(a) omitted the four measured $N=14$ values. | Fixed | Show the sparse size as open markers in the rate plot and collapse inset. Figure 4(a) now likewise includes the measured $N=18$ points and labels the size. |
| The published-size rate scans for Figures 2(a) and 4 had no runnable entry point or full-grid cost estimate. | Fixed | Add a selectable size/rate/replicate command with defaults matching the 23 and 26 published rates. At the illustrative sample budgets in the metadata the estimated serial four-core costs are 567 and 1,160 hours respectively. |
| With no measurements the conditional estimator silently assumed an initially mixed probe. | Fixed | Initialize terminal Bloch moments from the input state's reduced probe matrix. A pure product probe with an empty measurement mask now gives its correct even and odd moments. The Bell-pair study obeys the original assumption. |

## Outcome

The reproduction has 1,572 counted paper-specific lines across the eight panels, replay and uncertainty analysis. The declared size exception and computational breakdown are in its metadata.

Figures 2–4 are **partial**. The Clifford crossing and exponent agree at the reported precision. Figure 2(b) covers all 36 published coordinates. Its independent weak-rate lower bound exceeds the paper marker at scrambling depth $N$. Figure 4 reaches $N=18$ in the ensemble average. The original base production cost is estimated at 96 min using eight CPU workers, and the separate formal A800 run took 2.430 GPU-hours. The CI-scale reproduction took 23 s on two cores and its independent verification took 30 s.

Migrating the circuit records recovered the numerical tables to their stored precision. Figure 3 and the standalone Figure 2(b) reproduce the original pixels. The reviewed rate plots also show the sparse largest-size measurements. Recomputing at least one seed block at every base size changed the central estimates by at most $1.2\times10^{-16}$. The single-state brickwork and two-copy moment returned identical results to the previous implementation on the same four CPU cores. Eight alternating warmed trials gave medians of 27.8/30.1 ms and 53.5/49.3 ms (previous/current) at 18 qubits and $4\times 2^{16}$ amplitudes respectively. The compiled temporary buffers were unchanged at 4,210,944 and 20,971,520 bytes.
