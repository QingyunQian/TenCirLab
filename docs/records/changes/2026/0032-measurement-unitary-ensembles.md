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
| The published-size rate scans for Figures 2(a) and 4 had no runnable entry point or full-grid cost estimate. | Fixed | Add a selectable size/rate/replicate command with defaults matching the 23 and 26 published rates. At the illustrative sample budgets in the metadata the estimated serial four-core costs are 315 and 1,160 hours respectively. |
| With no measurements the conditional estimator silently assumed an initially mixed probe. | Fixed | Initialize terminal Bloch moments from the input state's reduced probe matrix. A pure product probe with an empty measurement mask now gives its correct even and odd moments. The Bell-pair study obeys the original assumption. |
| The direct finite-history norm in Figure 2(a) overstated the Haar distance and missed trajectory bias in its interval. | Fixed | Rate scans and the paper-grid command now compute both target distances from a conditional moment, with an upper estimate and two lower witnesses. Both panels use the same circuits and intervals at all eight overlaps. At $N=12,r=0.30$ they give 0.02978 (0.01664–0.04305). |
| Test scale read all size-study records from the archive. | Fixed | Generate 64 seeded circuits, write and read 72 per-tier records and select one terminal tier per circuit. A separate dense calculation checks both serialized distances and both lower witnesses. The default scale retains the paper-size archive. |

## Outcome

The reproduction has 1,817 counted paper-specific lines across the eight panels, replay and uncertainty analysis. The declared size exception and computational breakdown are in its metadata.

Figures 2–4 are **partial**. The Clifford crossing and exponent agree at the reported precision. Figure 2(b) covers all 36 published coordinates. Its independent weak-rate lower bound exceeds the paper marker at scrambling depth $N$. Figure 4 reaches $N=18$ in the ensemble average. The updated base scan projects to 77 min with eight Clifford workers. The separate formal scan used 2.430 A800-hours. A CPU redraw of the default took 24 s. The CI-scale reproduction from seeds took 30 s on two cores.

Reanalysis of all 5,346 size-study rows recovered the original target estimates and witnesses exactly. Figures 2(b), 3 and 4 and the nine size-study comparison tables reproduce their archived versions. Across 18 graphical markers per target, the updated Figure 2(a) mean absolute errors are 0.0132 to Haar and 0.0105 to identity. The single-state brickwork and two-copy moment returned identical results to the previous implementation on the same four CPU cores. Eight alternating warmed trials gave medians of 27.8/30.1 ms and 53.5/49.3 ms (previous/current) at 18 qubits and $4\times 2^{16}$ amplitudes respectively. The compiled temporary buffers were unchanged at 4,210,944 and 20,971,520 bytes.
