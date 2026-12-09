"""Draw the two domain-wall entropy cuts in the published layouts."""

import matplotlib.pyplot as plt
import numpy as np

BLUE = {
    4: "#e1eff6",
    8: "#c5def1",
    16: "#a2cbe5",
    32: "#6bafd6",
    64: "#3188bd",
    128: "#0b589f",
}
RED = {4: "#ffcdb7", 8: "#fc9272", 16: "#fb6041", 32: "#dc2d26", 64: "#ab171c"}
STYLE = {
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 11,
    "axes.linewidth": 1.35,
    "xtick.major.width": 1.2,
    "ytick.major.width": 1.2,
    "xtick.major.size": 5,
    "ytick.major.size": 5,
}


def curve(ax, data, target, size, color, fit=None):
    key = f"{target}_{size}"
    x = data[f"{key}_x"]
    y = data[f"{key}_value"][:, 0]
    dy = data[f"{key}_sem"][:, 0]
    if fit is None and target == "thermal":
        take = x <= 1.5
        x, y, dy = x[take], y[take], dy[take]
    elif fit is not None:
        point, nu, eta = fit
        x = (x / point - 1) * size ** (1 / nu)
        scale = size ** (eta / nu)
        select = abs(x) <= 3.5
        x, y, dy = x[select], y[select] * scale, dy[select] * scale

    return ax.errorbar(
        x,
        y,
        yerr=dy,
        color=color,
        fmt="o",
        ms=4.2 if fit is None else 2.7,
        mec="#2b2b2b",
        mew=0.24 if fit is None else 0.18,
        ecolor="#5c5c5c",
        elinewidth=0.42 if fit is None else 0.32,
        capsize=0,
        linestyle="none",
    ).lines[0]


def fitted_label(symbol, value, sigma, digits):
    if sigma > 0:
        digits = max(digits, int(np.ceil(-np.log10(2 * sigma))))
    return "$" + rf"{symbol}={value:.{digits}f}({round(sigma * 10**digits)})$"


def plot(out, data, target, filename):
    thermal = target == "thermal"
    palette = RED if thermal else BLUE
    figure, ax = plt.subplots(figsize=(7.4, 3.65))
    figure.subplots_adjust(bottom=0.21, top=0.975, left=0.115, right=0.985)
    point = data.get(f"{target}_fit")
    if not thermal and point is not None:
        ax.axvspan(-0.05, point[0], color="#fff1f6", alpha=0.72)
    if thermal or point is not None:
        ax.axvline(1 if thermal else point[0], color="#808080", lw=1.5, ls=(0, (3, 3)))

    sizes = data[f"{target}_sizes"]
    handles = [curve(ax, data, target, d, palette[d]) for d in sizes]
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(-0.05, 1.55 if thermal else 1.05)
    ax.set_xticks([0.0, 0.5, 1.0, 1.5] if thermal else [0.0, 0.5, 1.0])
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_ylabel(r"$I_c$", fontsize=17)
    ax.set_xlabel(
        r"deformation $\beta/\beta_c$" if thermal else r"measurement strength $\gamma$",
        fontsize=17,
        labelpad=6,
    )
    legend = ax.legend(
        handles[::-1],
        [str(d) for d in sizes[::-1]],
        title=r"$d$",
        loc="lower left",
        bbox_to_anchor=(0.008, 0.028),
        borderaxespad=0,
        labelspacing=0.22,
        handlelength=1.1,
        handletextpad=0.4,
        markerscale=1.28,
        frameon=False,
    )
    legend.get_title().set_fontsize(12)
    if point is not None:
        error = data[f"{target}_fit_error"]
        symbol = (
            (r"\beta_c'/\beta_c", r"\nu_\beta", r"\eta_\beta")
            if thermal
            else (r"\gamma_c", r"\nu_\gamma", r"\eta_\gamma")
        )
        digits = (3, 3, 3) if thermal else (3, 2, 3)
        text = "\n".join(
            fitted_label(s, a, e, n) for s, a, e, n in zip(symbol, point, error, digits)
        )
        ax.text(
            0.985 if thermal else 0.195,
            0.96 if thermal else 0.075,
            text,
            transform=ax.transAxes,
            ha="right" if thermal else "left",
            va="top" if thermal else "bottom",
            fontsize=14,
            linespacing=1.3,
        )
        inset = ax.inset_axes(
            [0.24, 0.25, 0.22, 0.47] if thermal else [0.765, 0.45, 0.215, 0.49]
        )
        inset.axvspan(
            -1.25 if thermal else -2.0, 1.75 if thermal else 2.0, color="#f0f0f0"
        )
        for d in sizes:
            curve(inset, data, target, d, palette[d], fit=point)
        inset.set_xticks([-2, 0, 2])
        inset.set_xlim(-3, 3)
        inset.set_ylim(-0.05, 1.08)
        inset.set_yticks([0, 0.5, 1.0])
        inset.set_yticklabels([])
        inset.tick_params(labelsize=9, length=3, pad=2)
        inset.set_xlabel(
            (
                r"$(\beta-\beta_c)/\beta_c \cdot d^{\,1/\nu_\beta}$"
                if thermal
                else r"$(\gamma-\gamma_c)/\gamma_c \cdot d^{\,1/\nu_\gamma}$"
            ),
            fontsize=9,
            labelpad=2,
        )
        inset.set_ylabel(
            (
                r"$I_c \cdot d^{\,\eta_\beta/\nu_\beta}$"
                if thermal
                else r"$I_c \cdot d^{\,\eta_\gamma/\nu_\gamma}$"
            ),
            fontsize=9,
            labelpad=2,
        )
        if not thermal:
            ax.text(0.014, 0.94, r"$I$", color="#d73925", fontsize=16)
            ax.text(point[0] - 0.05, 0.94, r"$T$", color="#d8679b", fontsize=16)
    figure.savefig(out / filename, dpi=180)
    plt.close(figure)


def draw(out, data):
    """Save Figures 2 and 3, including the independently fitted collapses."""
    with plt.rc_context(STYLE):
        plot(out, data, "critical", "figure2.png")
        plot(out, data, "thermal", "figure3.png")
