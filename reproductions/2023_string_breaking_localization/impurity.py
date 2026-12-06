"""Single-meson impurity observables and an independent finite-size estimate."""

import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import least_squares, minimize_scalar


def impurity_states(size, coupling, *, lowest):
    """Eq. (S10) in dark, bright, bath order; drop the common (M-2T) shift."""
    diagonal = np.zeros(size + 2)
    bonds = np.full(size + 1, -1.0)
    bonds[0] = coupling
    if lowest:
        return eigh_tridiagonal(diagonal, bonds, select="i", select_range=(0, 0))[1][
            :, 0
        ]
    return eigh_tridiagonal(diagonal, bonds, lapack_driver="stemr")[1]


def mode_ipr(size, coupling):
    """IPR in the physical basis of the two impurity levels and N bath sites."""
    mode = impurity_states(size, coupling, lowest=True)
    dark, bright = mode[:2]
    plus, minus = (bright + dark) / np.sqrt(2), (bright - dark) / np.sqrt(2)
    return plus**4 + minus**4 + np.sum(mode[2:] ** 4)


def autocorrelation(size, coupling):
    """Infinite-time average from spectral projectors for the initial bright state."""
    if coupling == 0:
        # The isolated dark level overlaps a zero-energy bulk mode only for even N.
        return 2 / (size + 2) if size % 2 == 0 else 0.0
    dark, bright = impurity_states(size, coupling, lowest=False)[:2]
    return 2 * np.sum((dark * bright) ** 2)


def estimate_scaling(sizes):
    """Extrapolate the IPR minima, then measure the log-IPR slope and critical IPR."""
    minima = np.array(
        [
            minimize_scalar(
                lambda g, n=n: mode_ipr(n, g),
                bounds=(1, 1.5),
                method="bounded",
                options={"xatol": 1e-12},
            ).x
            for n in sizes
        ]
    )
    # Leading and subleading shifts in the position of the finite-chain minimum.
    critical = np.polynomial.polynomial.polyfit(1 / sizes, minima, 2)[0]
    critical_ipr = np.array([mode_ipr(n, critical) for n in sizes])
    # d log(IPR)/dg at the critical point scales as N**(1/nu).
    step = 1e-5
    slopes = [
        (np.log(mode_ipr(n, critical + step)) - np.log(mode_ipr(n, critical - step)))
        / (2 * step)
        for n in sizes
    ]
    power = -np.polyfit(np.log(sizes), np.log(critical_ipr), 1)[0]
    inv_nu = np.polyfit(np.log(sizes), np.log(slopes), 1)[0]
    return np.array([critical, 1 / inv_nu, power / inv_nu]), minima


def fit_collapse(sizes, seed):
    """Fit a common scaled IPR across sizes within four finite-size widths."""
    x = np.linspace(-4, 4, 25)
    lengths = sizes + 2

    def log_profiles(parameters):
        critical, inv_nu, power = parameters
        return np.array(
            [
                np.log([mode_ipr(n, critical + z / length**inv_nu) for z in x])
                + power * np.log(length)
                for n, length in zip(sizes, lengths)
            ]
        )

    def residual(parameters):
        profiles = log_profiles(parameters)
        return (profiles - profiles.mean(axis=0)).ravel()

    initial = [seed[0], 1 / seed[1], seed[2] / seed[1]]
    fit = least_squares(residual, initial, x_scale=[0.01, 0.1, 0.1])
    critical, inv_nu, power = fit.x
    exponents = np.array([critical, 1 / inv_nu, power / inv_nu])
    return exponents, x, np.exp(log_profiles(fit.x))


def impurity_curves(sizes, coupling_step, memory_step):
    """Return the coupling scans, finite-size estimates and IPR minima."""
    coupling = np.arange(round(10 / coupling_step) + 1) * coupling_step
    memory_coupling = np.arange(round(10 / memory_step) + 1) * memory_step
    ipr = np.array([[mode_ipr(n, g) for g in coupling] for n in sizes])
    memory = np.array([autocorrelation(sizes[-1], g) for g in memory_coupling])
    slope_scaling, minima = estimate_scaling(sizes)
    scaling, fit_x, fit_profiles = fit_collapse(sizes, slope_scaling)
    critical, nu, zeta = scaling
    length = sizes[:, None] + 2
    collapse_x = (coupling - critical) * length ** (1 / nu)
    collapse_y = ipr * length ** (zeta / nu)
    return {
        "sizes": sizes,
        "coupling": coupling,
        "impurity_ipr": ipr,
        "memory_coupling": memory_coupling,
        "memory": memory,
        "scaling": scaling,
        "slope_scaling": slope_scaling,
        "fit_x": fit_x,
        "fit_profiles": fit_profiles,
        "minima": minima,
        "collapse_x": collapse_x,
        "collapse_y": collapse_y,
    }
