"""
Reproduction of "Efficient tensor network simulation of IBM's Eagle kicked
Ising experiment"
Link: https://arxiv.org/abs/2306.14887

Description:
This script reproduces Figures 3, 4(b–f) and 5 (right) with TenCirLab.
"""

import argparse
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import opt_einsum as oe
import tensorcircuit as tc

from figures import plot
from tencirlab._reproduction_io import add_output_argument, output_directory
from tencirlab.influence import tree_influence_z
from tencirlab.pauli_propagation import ising_z_evolution
from tencirlab.simple_update import graph_magnetization, lightcone_magnetization


def eagle():
    """Fig. 1. Qubits 13 and 113 have only one neighbor."""
    rows = [0, 18, 37, 56, 75, 94, 112]
    layers = [[], [], []]
    for r, origin in enumerate(rows):
        parity = r % 2
        for x in range(int(r == 6), 14 - int(r == 0)):
            layers[(x - parity) % 3].append((origin + x, origin + x + 1))
        if r < 6:
            for j in range(4):
                x = 4 * j + 2 * parity
                b = (14 if not r else origin + 15) + j
                layers[(x + 1 - parity) % 3].append((origin + x, b))
                layers[(x + parity) % 3].append((b, rows[r + 1] + x))
    return layers


def gates(h):
    return tc.gates.rx_gate(theta=h).tensor, tc.gates.rzz_gate(theta=-np.pi / 2).tensor


def evolve(h, chi, periods, cell=False, iterations=2, all_bonds=False):
    # The periodic unit cell in Fig. 5 has two hubs and three links.
    # Edge 0, (2, 1), is the vertical bridge crossed by the Fig. 5 red cut.
    if cell:
        layers = [[(2, 1), (0, 3)], [(2, 3), (0, 4)], [(2, 4), (0, 1)]]
    else:
        layers = eagle()
    start = jnp.tile(jnp.array([1.0, 0.0]), (5 if cell else 127, 1))
    values = graph_magnetization(
        start,
        layers,
        *gates(h),
        chi,
        periods,
        bp_iterations=iterations,
        return_entropy=cell,
    )
    if cell:
        z, entropy = values
        return np.asarray(z[:, 2]), np.asarray(entropy if all_bonds else entropy[:, 0])
    return np.asarray(values[:, 62])


def deep_scan(grid, bond, steps):
    return np.array([evolve(float(h), bond, steps) for h in grid])


def pauli_scan(grid, cluster, steps):
    propagate = ising_z_evolution(127, sum(eagle(), []), cluster)
    z = jax.nn.one_hot(62, 127, dtype=jnp.float64)
    return np.array(
        [propagate(gates(float(h))[0], jnp.zeros(127, int), z, steps) for h in grid]
    )


def cell_scan(angles, bond, length):
    finite = evolve(0.9, bond, length)
    magnet, entropy = zip(*(evolve(float(x), bond, length, cell=True) for x in angles))
    return {"finite": finite, "cell": np.array(magnet), "entropy": np.array(entropy)}


def magnetization(h, chi):
    """Drop the final diagonal gates in the five-kick mean."""
    single, zz = gates(h)
    identity = jnp.eye(4, dtype=complex).reshape(2, 2, 2, 2)
    start = jnp.tile(jnp.array([1.0, 0.0]), (127, 1))
    z = graph_magnetization(
        start, eagle(), single, jnp.stack([zz] * 4 + [identity]), chi, 5
    )
    return np.asarray(z[-1]).mean()


def echoes(h, chi):
    """Measure the two Clifford echoes after cancelling the middle ZZ layers."""
    single, zz = gates(h)
    inv = tc.gates.rx_gate(theta=-np.pi / 2).tensor
    rotations = [single] * 4 + [inv @ single] + [inv] * 4
    interactions = [zz] * 4 + [zz.conj()] * 4
    start = jnp.tile(jnp.array([1.0, 0.0]), (127, 1))
    return np.array(
        [
            lightcone_magnetization(start, eagle(), rotations, interactions, chi, site)
            for site in (13, 58)
        ]
    )


def strings():
    # X sites (including Y), Z sites (including Y) of the two strings in Fig. 3.
    return [
        ({9, 13, 29, 30, 31}, {8, 9, 12, 17, 28, 30, 32}),
        ({37, 41, 52, 56, 57, 58, 62, 75, 79}, {38, 40, 42, 63, 72, 75, 80, 90, 91}),
    ]


def cone_terms(edges, x, z, depth):
    """Double-layer light cone after pulling the last Clifford ZZ layer through."""
    z = set(z)
    phase = len(x & z)
    for a, b in edges:
        if (a in x) != (b in x):
            z.symmetric_difference_update((a, b))
            phase += 1
    sign = (1j ** (phase - len(x & z))).real
    support = x | z
    terms = []
    for i in sorted(support):
        op = "Y" if i in x & z else "X" if i in x else "Z"
        terms.append((op, ((depth - 1, i, 1), (depth - 1, i, 0))))
    for t in range(depth - 1, 0, -1):
        previous = set(support)
        for i, j in edges:
            if i in support or j in support:
                previous.update((i, j))
                for side, g in enumerate(("zz", "zzc")):
                    terms.append(
                        (
                            g,
                            (
                                (t, i, side if i in support else 0),
                                (t, j, side if j in support else 0),
                            ),
                        )
                    )
        for i in sorted(previous):
            for side, g in enumerate(("r", "rc")):
                legs = ((t, i, side if i in support else 0),)
                terms.append(
                    (g, legs + ((t - 1, i, side),)) if t > 1 else (g + "0", legs)
                )
        support = previous
    return sign, terms


def exact_cone(edges, x, z, angles):
    sign, terms = cone_terms(edges, x, z, 5)
    ops = {a: jnp.asarray(getattr(tc.gates, a.lower())().tensor) for a in "XYZ"}
    uniq = sorted({v for _, axes in terms for v in axes})
    symbols = {v: oe.get_symbol(i) for i, v in enumerate(uniq)}
    eq = ",".join("".join(symbols[v] for v in axes) for _, axes in terms) + "->"
    shapes = [(2,) * len(axes) for _, axes in terms]
    path, _ = oe.contract_path(
        eq, *shapes, shapes=True, optimize=oe.RandomGreedy(max_repeats=64)
    )
    _, zz = gates(0.0)
    phase = jnp.diag(zz.reshape(4, 4)).reshape(2, 2)

    def evaluate(h):
        r = tc.gates.rx_gate(theta=h).tensor
        table = {
            "r": r,
            "rc": r.conj(),
            "r0": r[:, 0],
            "rc0": r[:, 0].conj(),
            "zz": phase,
            "zzc": phase.conj(),
            **{a: r.conj().T @ o @ r for a, o in ops.items()},
        }
        return (
            sign * jnp.einsum(eq, *(table[op] for op, _ in terms), optimize=path).real
        )

    return np.asarray(jax.jit(jax.vmap(evaluate))(jnp.asarray(angles, jnp.float64)))


def reference_curves(grid):
    edges = sum(eagle(), [])

    # Radius four is a tree on Eagle. Rooted isomorphic cones give equal Z.
    def branch(v, parent, k):
        if k == 0:
            return ()
        return tuple(sorted(branch(i, v, k - 1) for i in adj[v] if i != parent))

    adj = [[] for _ in range(127)]
    for i, j in edges:
        adj[i].append(j)
        adj[j].append(i)
    cache = {}
    values = []
    for site in range(127):
        key = branch(site, -1, 4)
        if key not in cache:
            cache[key] = exact_cone(edges, set(), {site}, grid)
        values.append(cache[key])
    ten, seventeen = [exact_cone(edges, x, z, grid) for x, z in strings()]
    # Clifford propagation of Z58 produces minus the unsigned Pauli word.
    return np.stack((np.mean(values, axis=0), ten, -seventeen))


def settings(scale):
    if scale == "default":
        # Retain the uniform control grid and add the published markers.
        markers = np.r_[np.arange(1, 16) / 10, 1.56]
        angles = np.sort(np.r_[np.linspace(0, np.pi / 2, 17), markers])
        grid = np.r_[0.0, 0.01, np.arange(1, 32) / 20, np.pi / 2]
        return {
            "grid": grid,
            "angles": angles,
            "markers": np.searchsorted(angles, markers),
            "bonds": np.array([16, 20, 24, 32, 48]),
            "echo_bonds": np.array([32, 64, 128]),
            "cluster": 7,
            "cell_angles": np.arange(1, 10) / 10,
            "cell_bonds": np.array([24, 48, 64, 80, 96]),
            "temporal_bonds": np.array([32, 48]),
            "bp_check_iters": np.array([0, 2, 10, 20]),
            "bp_check_bond": 24,
            "bp_cell_bond": 48,
        }
    return {
        "grid": np.array([0.0, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, np.pi / 2]),
        "angles": np.linspace(0, np.pi / 2, 3),
        "markers": np.arange(3),
        "bonds": np.array([2, 2, 2, 4, 4]),
        "echo_bonds": np.array([2]),
        "cluster": 3,
        "cell_angles": np.array([0.3, 0.9]),
        "cell_bonds": np.array([2, 2, 4, 4, 4]),
        "temporal_bonds": np.array([4, 8]),
        "bp_check_iters": np.array([0, 2, 6]),
        "bp_check_bond": 2,
        "bp_cell_bond": 2,
    }


def compute(v):
    grid, angles = v["grid"], v["angles"]
    first, second, third, fourth, fifth = map(int, v["bonds"])
    probes = np.arange(6, 12) / 10
    v["mean"] = np.array(
        [magnetization(float(h), int(v["echo_bonds"][0])) for h in angles]
    )
    v["echo"] = np.stack(
        [
            np.array([echoes(float(h), int(c)) for h in angles]).T
            for c in v["echo_bonds"]
        ]
    )
    v["exact"] = reference_curves(angles)
    v["bp"] = deep_scan(grid, first, 20)
    v["pauli"] = pauli_scan(grid, v["cluster"], 20)
    v["mid"] = deep_scan([0.7, 1.0], second, 20)
    v["high"] = deep_scan([0.7, 1.0], fifth, 20)
    v["scan"] = np.stack([deep_scan(probes, c, 20) for c in (third, fourth)])
    v["plain"] = np.stack([evolve(x, first, 20, iterations=0) for x in [0.6, 0.8, 1.0]])
    scan_rank, trace_rank = map(int, v["temporal_bonds"])
    v["influence"] = np.array(
        [tree_influence_z(*gates(float(x)), 20, scan_rank) for x in grid]
    )
    v["refinement"] = np.flatnonzero((grid >= 0.5) & (grid <= 1.0))
    v["refined"] = np.array(
        [
            tree_influence_z(*gates(float(grid[i])), 20, trace_rank)
            for i in v["refinement"]
        ]
    )
    v["long"] = np.asarray(tree_influence_z(*gates(0.9), 50, scan_rank))

    small, large, higher, check, largest = map(int, v["cell_bonds"])
    v.update(cell_scan(v["cell_angles"], small, 50))
    v["larger"] = np.stack(
        [evolve(float(x), large, 50, cell=True) for x in v["cell_angles"]]
    )
    v["cell_scan"] = np.stack(
        [evolve(float(x), higher, 50, cell=True) for x in probes[:5]]
    )
    v["cell_peak"] = np.stack(evolve(0.9, largest, 50, cell=True))
    v["cell_step40_hi"] = evolve(0.8, check, 40, cell=True)[1]

    # Quantify BP iteration sensitivity and six-bond symmetry spread separately.
    v["bp_eagle"] = np.stack(
        [
            evolve(1.0, int(v["bp_check_bond"]), 20, iterations=int(m))
            for m in v["bp_check_iters"]
        ]
    )
    bp_cell_runs = [
        evolve(
            0.9,
            int(v["bp_cell_bond"]),
            50,
            cell=True,
            iterations=int(m),
            all_bonds=True,
        )
        for m in v["bp_check_iters"]
    ]
    v["bp_cell_z"] = np.stack([z for z, _ in bp_cell_runs])
    v["bp_cell_bonds"] = np.stack([e for _, e in bp_cell_runs])

    # Keep the periodic-cell fit separate from the finite Eagle data.
    def pair(chi):
        return [evolve(x, chi, 20, cell=True)[0][-1] for x in (0.7, 1.0)]

    v["cell_fit"] = np.stack([pair(large), v["cell_scan"][[1, 4], 0, 20], pair(check)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=("test", "default"), default="default")
    add_output_argument(parser)
    args = parser.parse_args()
    out = output_directory(parser, __file__, args.out, scale=args.scale)
    out.mkdir(parents=True, exist_ok=True)
    tc.set_backend("jax")
    tc.set_dtype("complex128")
    jax.config.update("jax_enable_x64", True)
    start = perf_counter()
    values = settings(args.scale)
    compute(values)
    np.savez_compressed(out / "observables.npz", **values)
    plot(values, out)
    print(f"{args.scale} finished in {perf_counter()-start:.1f} s")


if __name__ == "__main__":
    main()
