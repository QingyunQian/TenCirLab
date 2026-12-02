---
pr: 17
date: 2026-12-02
kind: migration
reproductions: [2025_charge_conserving_deep_thermalization]
components: [tencirlab.projected_ensembles, tencirlab.random_circuits]
---

# Deep thermalization with charge conservation

## Plan

| Unit | Source | Cost at the paper's scale |
| --- | --- | --- |
| Charge-sector Haar state and Born-weighted two-copy moment | New in `tencirlab.projected_ensembles` | One state at a time, a 10-by-10 Gram matrix accumulated in blocks of 1,024 bath outcomes |
| Charge-conditioned Scrooge moment | Same component, Eqs. (21)–(23) | Sum over at most 23 bath-charge classes at 24 sites and 352 one-dimensional quadrature nodes |
| Haar charge-preserving gates and brickwork layers | JAX complex Haar matrices and public TensorCircuit gates in `tencirlab.random_circuits` | 292 four-core wall-hours for 128 circuits per size, nine sizes and 1,200 sublayers per circuit |
| Bath rotation and readout | Public `tc.Circuit` gates and the streamed moment | 282 four-core wall-hours at one readout per period, extrapolated from timings at all nine sizes |
| Initial states, scans, fits and figures | Reproduction-specific orchestration | The full six-size angle grid is included in the default |

## Decisions

- Credit QingyunQian's unpublished TensorCircuit-NG draft. Its stored distances supply a numerical comparison with an independent random stream.
- Name the reproduction for the 2025 journal publication. Use the paper's 128 circuits at each of four sizes and retain the complete angular grid. Record the circuit-size extension as an unexecuted paper profile.
- Keep input charge weights fixed across all bath measurements on a sample. Take trace distances before averaging over draws. Use deterministic quadrature to eliminate reference Monte Carlo noise.

## Review

| Finding | Disposition | Note |
| --- | --- | --- |
| 1. The old Figure 10 clock and first bond gave the wrong early transient. | Fixed | Apply odd bonds first, even bonds second, then measure once per period. Regenerate the default and guard the three early markers in the verifier. [Maintainer comparison](https://github.com/tensorcircuit/TenCirLab/pull/17#pullrequestreview-6153556412) |
| 2. CPU timings leave the two-day single-GPU target unverified. | Deferred | Doubling gate sublayers with a fixed readout count gives about 574 four-core wall-hours. Keep the synchronized GPU timing, memory and full-scale extrapolation in the [original reproduction issue #15](https://github.com/tensorcircuit/TenCirLab/issues/15). |

## Outcome

At ten sites and periods 1, 8 and 16, the distances are 0.732, 0.231, 0.120 against paper readings of about 0.720, 0.224 and 0.113. The four plateaus are 0.18527, 0.09642, 0.05016, 0.02624 and the size exponent is 0.470 (paper 0.49). Figure 11 retains the same per-state distances and exponent 0.498 (paper 0.48). Its final mean is about 12% below the plotted marker.

The reproduction contains 235 counted lines. On four CPU cores the test used 23 s and 483 MiB, and the default used 7 min 47 s and 636 MiB. The paper's nine-size circuit run and single-GPU throughput remain open.
