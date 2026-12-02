---
pr: 16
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
| Haar charge-preserving gates and brickwork layers | JAX complex Haar matrices and public TensorCircuit gates in `tencirlab.random_circuits` | 146 four-core hours for 128 circuits, nine sizes, 600 layers |
| Bath rotation and readout | Public `tc.Circuit` gates and the streamed moment | 282 four-core hours at one readout per layer, extrapolated from timings at all nine sizes |
| Initial states, scans, fits and figures | Reproduction-specific orchestration | The full six-size angle grid is included in the default |

## Decisions

- Credit QingyunQian's unpublished TensorCircuit-NG draft. Its stored distances supply a numerical comparison with an independent random stream.
- Name the reproduction for the 2025 journal publication. Preserve the earlier four-size circuit benchmark and the complete angular grid. Record the circuit-size extension as an unexecuted paper profile.
- Keep input charge weights fixed across all bath measurements on a sample. Take trace distances before averaging over draws. Use deterministic quadrature to eliminate reference Monte Carlo noise.

## Review

Independent review pending.

## Outcome

The four Figure 10 plateaus agree within 1% of the published marker readings. Every angle pair in Figure 11 decreases at each size step. At N=20 the angle average is about 12% below the plotted marker.

The fitted exponents are 0.478 and 0.498, compared with 0.49 and 0.48 in the paper and 0.464 and 0.491 in the earlier draft. The test and default CPU runs took 28 s and 8 min 9 s. The status is partial because the larger circuit trajectories and the GPU throughput required by the paper profile are unverified.
