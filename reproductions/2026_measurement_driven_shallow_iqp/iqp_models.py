"""The three circuit ensembles compared in Figure 3(b)."""

import numpy as np

import grid_paths as grid
from tencirlab.iqp import parity_masks, routed_phase_terms, z_architectures

SEED = 250504705


def local_cx(n, depth, rng):
    return [gate for _ in range(depth) for gate in grid.matching(n, rng)]


def local_diagonal_gates(n, rng, depth=32):
    """One documented native-gate schedule for the controlled-phase comparator."""
    operations = []
    for epoch in range(3):
        operations.extend(("z", a, a, rng.uniform(0, 2 * np.pi)) for a in range(n))
        if epoch < 2:
            for layer in range(depth // 2):
                for a, b in grid.matching(n, rng):
                    if layer % 2:
                        operations.append(("swap", a, b, 0.0))
                    else:
                        operations.append(("cp", a, b, rng.uniform(0, 2 * np.pi)))
    return operations


def collision_terms(n, model, rep, reroutes, control_depth):
    """Build the effective Z polynomial on the final system register, Eq. (1)."""
    rng = np.random.default_rng([SEED, 3, n, model, rep])
    if model == 2:
        masks, angles = routed_phase_terms(
            n, local_diagonal_gates(n, rng, control_depth)
        )
    else:
        if model == 0:
            side = int(np.ceil(np.sqrt(2 * n - 1)))
            blocks = [grid.staircase(side, 2, rng, reroutes) for _ in range(2)]
        else:
            blocks = [local_cx(n, control_depth // 2, rng) for _ in range(2)]
        masks = np.concatenate([parity_masks(a) for a in z_architectures(n, blocks)])
        angles = rng.uniform(0, 2 * np.pi, len(masks))
    # A fixed shape keeps varying matching lengths from recompiling.
    capacity = 3 * n + 16 * (n // 2) * 3
    return np.pad(masks, (0, capacity - len(masks))), np.pad(
        angles, (0, capacity - len(angles))
    )
