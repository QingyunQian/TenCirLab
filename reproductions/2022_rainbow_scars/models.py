"""Open-chain spin models and initial states of Langlett et al., Eqs. (1)–(5)."""

import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc
from tencirpauli import PauliOperator


def word(sites, letters, positions):
    codes = ["I"] * sites
    for letter, position in zip(letters, positions):
        codes[position] = letter
    return "".join(codes)


def rainbow(pairs, phase=False, opposite=False):
    # TensorCircuit installs its named gate methods dynamically.
    # pylint: disable=no-member
    circuit = tc.Circuit(2 * pairs)
    for left in range(pairs):
        right = 2 * pairs - 1 - left
        circuit.h(left)
        circuit.cnot(left, right)
        if phase:
            circuit.z(left)
        if opposite:
            circuit.x(right)
    return circuit.state()


def translation_terms(sites):
    terms = []
    for i in range(sites - 1):
        for a, strength in (("X", 0.20), ("Y", 0.15)):
            terms.append((word(sites, a * 2, (i, i + 1)), strength / 4))
    for i in range(sites - 2):
        terms.append((word(sites, "ZZZ", (i, i + 1, i + 2)), 0.25 / 8))
    return terms


def heisenberg(sites, strength):
    middle = sites // 2
    return [(word(sites, a * 2, (middle - 1, middle)), strength / 4) for a in "XYZ"]


def xyz_terms(sites, jx, jy):
    pairs = sites // 2
    terms = heisenberg(sites, 1.5)
    for i in range(pairs):
        for sites_on_left, letters, coefficient in (
            ((i, i + 1), "XX", jx / 4),
            ((i, i + 1), "YY", jy / 4),
            ((i, i + 1), "ZZ", 2.0 / 4),
            ((i, i + 2), "ZZ", 0.5 / 4),
        ):
            if sites_on_left[-1] < pairs:
                reflected = tuple(sites - 1 - j for j in sites_on_left)
                terms.append((word(sites, letters, sites_on_left), coefficient))
                terms.append((word(sites, letters, reflected), -coefficient))
    terms.extend((word(sites, "Z", (i,)), 0.5 / 2) for i in range(sites))
    return terms


def diagonal_action(diagonal, flips):
    """Apply the precomputed diagonal and the short list of XOR transitions."""
    indices = jnp.arange(len(diagonal), dtype=jnp.int32)
    diagonal = jnp.asarray(diagonal)
    weights = [(mask, jnp.asarray(weight)) for mask, weight in flips]

    def apply(state):
        result = diagonal * state
        for mask, weight in weights:
            result = result + weight * state[indices ^ mask]
        return result

    return apply


def spin_action(sites, jx, jy):
    """Group real XYZ matrix elements with the same flipped bits."""
    labels = np.arange(1 << sites, dtype=np.int32)
    z = [1 - 2 * ((labels >> (sites - 1 - i)) & 1) for i in range(sites)]
    diagonal = np.zeros(len(labels))
    flips = {}
    for string, coefficient in xyz_terms(sites, jx, jy):
        ids = [i for i, letter in enumerate(string) if letter != "I"]
        letters = [string[i] for i in ids]
        if letters[0] == "Z":
            diagonal += coefficient * np.prod([z[i] for i in ids], axis=0)
        else:
            mask = sum(1 << (sites - 1 - i) for i in ids)
            weight = (
                coefficient
                if letters[0] == "X"
                else -coefficient * z[ids[0]] * z[ids[1]]
            )
            flips[mask] = flips.get(mask, 0) + weight
    return diagonal_action(diagonal, flips.items())


def rydberg_diagonal(sites, long_range, spacing=1.51):
    """Eq. (5) in units of Omega, with occupation one for sigma_z=+1."""
    positions = np.arange(sites, dtype=float)
    middle = sites // 2
    positions[middle:] += spacing - 1
    labels = np.arange(1 << sites, dtype=np.int32)
    occupation = [1 - ((labels >> (sites - 1 - i)) & 1) for i in range(sites)]
    diagonal = -6 / spacing**6 * (occupation[middle - 1] + occupation[middle])
    for i in range(sites - 1):
        for j in range(i + 1, sites if long_range else i + 2):
            diagonal += (
                12 / (positions[j] - positions[i]) ** 6 * occupation[i] * occupation[j]
            )
    return diagonal


def x_action(sites, masks, weight):
    labels = jnp.arange(1 << sites, dtype=jnp.int32)

    def apply(state):
        return sum(state[labels ^ mask] for mask in masks) * weight

    return apply


def real_sparse(terms):
    return PauliOperator.from_strings(terms).csr().to_scipy().real.tocsr()
