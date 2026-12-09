"""Render Figures 1, 3, 4, 5, and 6 of PRL 134, 160801 (2025)."""

import matplotlib
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

PRIME_STYLES = {
    2: ("#1f77b4", "*", True),
    3: ("#ff7f0e", "o", False),
    5: ("#2ca02c", "^", False),
    7: ("#d62728", "+", True),
    11: ("#9467bd", "x", True),
    13: ("#8c564b", "s", False),
    17: ("#e377c2", "3", True),
    19: ("#7f7f7f", "d", False),
}

BASE_RC = {
    "font.family": "serif",
    "font.size": 10,
    "mathtext.fontset": "cm",
    "axes.linewidth": 0.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "legend.frameon": True,
    "legend.framealpha": 0.92,
}


def _marker_kwargs(d: int, ms: float = 5.5) -> dict:
    color, marker, filled = PRIME_STYLES[int(d)]
    if filled:
        return {
            "color": color,
            "marker": marker,
            "markersize": ms,
            "markeredgewidth": 1.1,
        }
    return {
        "color": color,
        "marker": marker,
        "markersize": ms,
        "markerfacecolor": "none",
        "markeredgewidth": 1.25,
    }


def plot_figure1(path, data: dict) -> None:
    """Figure 1: exact shadow norm of a rank-1 stabilizer-state projector (k=0, 1)."""
    primes = [int(d) for d in data["fig1_primes"]]
    ns = np.asarray(data["fig1_ns"])
    sn_k0 = np.asarray(data["fig1_sn_k0"])
    sn_k1 = np.asarray(data["fig1_sn_k1"])

    with plt.rc_context(BASE_RC):
        fig, (ax_top, ax_bot) = plt.subplots(
            2, 1, figsize=(5.2, 5.1), sharex=True, gridspec_kw={"hspace": 0.08}
        )
        for idx, d in enumerate(primes):
            mk = _marker_kwargs(d, ms=5.8)
            ax_top.plot(ns, sn_k0[idx], linestyle="--", linewidth=0.85, **mk)
            ax_bot.plot(
                ns,
                sn_k1[idx],
                linestyle="--",
                linewidth=0.85,
                label=rf"$d = {d}$",
                **mk,
            )

        ax_top.set_ylabel(r"$\|\mathfrak{O}_0\|_{\mathrm{sh}}^2$", fontsize=12)
        ax_top.set_ylim(0.0, 40.0)
        ax_top.set_yticks([0, 10, 20, 30, 40])
        ax_top.set_xlim(0.0, 51.2)
        ax_top.tick_params(labelbottom=False)

        ax_bot.set_ylabel(r"$\|\mathfrak{O}_0\|_{\mathrm{sh}}^2$", fontsize=12)
        ax_bot.set_xlabel(r"$n$", fontsize=12)
        ax_bot.set_ylim(0.0, 8.0)
        ax_bot.set_yticks([0, 2, 4, 6, 8])
        ax_bot.set_xticks([0, 10, 20, 30, 40, 50])
        ax_bot.legend(
            ncol=4,
            loc="lower right",
            fontsize=8.3,
            columnspacing=0.9,
            handlelength=1.8,
            handletextpad=0.4,
            borderpad=0.45,
        )
        fig.savefig(path, dpi=240, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)


def plot_figure3(path, data: dict) -> None:
    """Figure 3: local qutrit Clifford shadows on 1D open-boundary AKLT chains."""
    sites = np.asarray(data["fig3_sites"])
    corr_true = np.asarray(data["fig3_corr_true"])
    corr_est = np.asarray(data["fig3_corr_est"])
    n_grid = np.asarray(data["fig3_energy_ns"]) / 1e4
    mse_small = np.asarray(data["fig3_mse_small"])
    mse_large = np.asarray(data["fig3_mse_large"])
    n_small = int(data["fig3_n_small"])
    n_large = int(data["fig3_n_large"])

    with plt.rc_context(BASE_RC):
        fig, (ax_l, ax_r) = plt.subplots(
            1, 2, figsize=(6.8, 3.0), gridspec_kw={"wspace": 0.44}
        )
        ax_l.plot(sites, corr_true, color="#1f77b4", lw=1.6, label="True value")
        ax_l.plot(
            sites,
            corr_est,
            linestyle="none",
            marker="s",
            markersize=6.2,
            color="#d62728",
            markerfacecolor="none",
            markeredgewidth=1.4,
            label="Shadow",
        )
        ax_l.set_xlabel(r"Lattice site $i$", fontsize=11)
        ax_l.set_ylabel(r"$\langle S_0^z S_i^z \rangle$", fontsize=11)
        ax_l.set_xticks(sites[::2] if len(sites) >= 5 else sites)
        ax_l.set_ylim(-0.5, 0.2)
        ax_l.set_yticks([-0.4, -0.2, 0.0, 0.2])
        ax_l.legend(loc="lower right", fontsize=9.0)

        ax_r.plot(
            n_grid,
            mse_large,
            linestyle="-.",
            marker="o",
            markersize=5.0,
            lw=1.3,
            color="#ff7f0e",
            label=rf"$n = {n_large}$",
        )
        ax_r.plot(
            n_grid,
            mse_small,
            linestyle=":",
            marker="s",
            markersize=5.0,
            lw=1.3,
            color="#2ca02c",
            label=rf"$n = {n_small}$",
        )
        ax_r.set_xlabel(r"Sample number ($\times 10^4$)", fontsize=11)
        ax_r.set_ylabel(r"MSE of $\langle H \rangle$", fontsize=11)
        ymax = float(np.max(mse_large)) * 1.16
        ax_r.set_ylim(0.0, ymax)
        ax_r.legend(loc="upper right", fontsize=9.0)
        fig.savefig(path, dpi=240, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)


def plot_figure4(path, data: dict) -> None:
    """Figure 4: inverse MSE in global fidelity estimation for |GHZ> and T|GHZ>."""
    primes = [int(d) for d in data["fig4_primes"]]
    n_grid = np.asarray(data["fig4_sample_grid"], dtype=np.float64) / 1e3
    inv_mse = np.asarray(data["fig4_inv_mse"], dtype=np.float64) / 1e3  # (2, 3, P, S)
    x_line = np.linspace(0.0, float(n_grid[-1]), 50)

    titles = [
        [
            "(a) " + r"$|\mathrm{GHZ}\rangle$" + "\n     Clifford",
            "(b) " + r"$|\mathrm{GHZ}\rangle$" + "\n     Clifford " + r"$+ T$",
            "(c) " + r"$|\mathrm{GHZ}\rangle$" + "\n     Clifford " + r"$+ 2T$",
        ],
        [
            "(d) " + r"$T|\mathrm{GHZ}\rangle$" + "\n     Clifford",
            "(e) " + r"$T|\mathrm{GHZ}\rangle$" + "\n     Clifford " + r"$+ T$",
            "(f) " + r"$T|\mathrm{GHZ}\rangle$" + "\n     Clifford " + r"$+ 2T$",
        ],
    ]

    with plt.rc_context(BASE_RC):
        fig, axes = plt.subplots(
            2,
            3,
            figsize=(8.4, 4.7),
            sharex=True,
            sharey=True,
            gridspec_kw={"wspace": 0.12, "hspace": 0.08},
        )
        is_full = float(n_grid[-1]) >= 9.0
        ylim_top = 5.4 if is_full else float(np.max(inv_mse)) * 1.15
        for row in range(2):
            for col in range(3):
                ax = axes[row, col]
                for pidx, d in enumerate(primes):
                    y = inv_mse[row, col, pidx]
                    mk = _marker_kwargs(d, ms=4.5)
                    color = mk["color"]
                    ax.plot(n_grid, y, linestyle="none", **mk)
                    slope, intercept = np.polyfit(n_grid, y, 1)
                    ax.plot(x_line, slope * x_line + intercept, color=color, lw=1.05)
                ax.text(
                    0.06,
                    0.93,
                    titles[row][col],
                    transform=ax.transAxes,
                    va="top",
                    ha="left",
                    fontsize=9.2,
                )
                ax.set_xlim(0.0, float(n_grid[-1]))
                ax.set_ylim(0.0, ylim_top)
                if is_full:
                    ax.set_xticks([0, 2, 4, 6, 8, 10])
                    ax.set_yticks([0, 1, 2, 3, 4, 5])

        for row in range(2):
            axes[row, 0].set_ylabel(
                r"$1 / \langle \varepsilon^2 \rangle\ (\times 10^3)$", fontsize=11
            )
        fig.supxlabel(r"Number of samples ($\times 10^3$)", fontsize=11, y=0.01)

        handles = []
        for d in primes:
            mk = _marker_kwargs(d, ms=5.0)
            (h,) = axes[0, 0].plot(
                [], [], linestyle="-", lw=1.1, label=rf"$d = {d}$", **mk
            )
            handles.append(h)
        fig.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(0.91, 0.89),
            fontsize=9.2,
            frameon=True,
        )
        fig.savefig(path, dpi=240, bbox_inches="tight", pad_inches=0.05)
        plt.close(fig)


def plot_figure5(path, data: dict) -> None:
    """Figure 5: shadow-norm violin distributions of random two-qudit observables."""
    primes = [int(d) for d in data["fig5_primes"]]
    dense_vals = np.asarray(data["fig5_dense"])  # (P, 3, M)
    diag_vals = np.asarray(data["fig5_diag"])  # (P, 3, M)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    offsets = [-0.24, 0.0, 0.24]
    x_pos = np.arange(len(primes), dtype=np.float64)

    def draw_violins(ax, arr):
        for k in range(3):
            dataset = [arr[p, k] for p in range(len(primes))]
            parts = ax.violinplot(
                dataset,
                positions=x_pos + offsets[k],
                widths=0.22,
                showmeans=False,
                showmedians=False,
                showextrema=True,
            )
            for body in parts["bodies"]:
                body.set_facecolor(colors[k])
                body.set_edgecolor("none")
                body.set_alpha(0.32)
            for key in ("cbars", "cmins", "cmaxes"):
                parts[key].set_color(colors[k])
                parts[key].set_linewidth(1.1)

    with plt.rc_context(BASE_RC):
        fig, (ax_a, ax_b) = plt.subplots(
            2, 1, figsize=(5.8, 4.3), sharex=True, gridspec_kw={"hspace": 0.14}
        )
        draw_violins(ax_a, dense_vals)
        ax_a.text(
            0.03,
            0.89,
            "(a) Random observables",
            transform=ax_a.transAxes,
            va="top",
            fontsize=10.5,
        )
        ax_a.set_ylabel(r"$\|\mathfrak{O}_0\|_{\mathrm{sh}}^2$", fontsize=12)
        ax_a.set_ylim(0.5, 3.0)
        ax_a.set_yticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
        ax_a.yaxis.grid(True, color="#cccccc", lw=0.6)
        ax_a.set_axisbelow(True)
        patches = [
            Patch(facecolor=colors[k], alpha=0.35, label=rf"$k = {k}$")
            for k in range(3)
        ]
        ax_a.legend(handles=patches, loc="upper right", fontsize=9.5)

        draw_violins(ax_b, diag_vals)
        ax_b.text(
            0.03,
            0.89,
            "(b) Random diagonal observables",
            transform=ax_b.transAxes,
            va="top",
            fontsize=10.5,
        )
        ax_b.set_ylabel(r"$\|\mathfrak{O}_0\|_{\mathrm{sh}}^2$", fontsize=12)
        ax_b.set_xlabel(r"$d$", fontsize=12)
        ymax_b = max(30.0, float(np.max(diag_vals)) * 1.06)
        ax_b.set_ylim(0.0, ymax_b)
        ax_b.set_xticks(x_pos)
        ax_b.set_xticklabels([str(d) for d in primes])
        ax_b.yaxis.grid(True, color="#cccccc", lw=0.6)
        ax_b.set_axisbelow(True)
        fig.savefig(path, dpi=240, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)


def plot_figure6(path, data: dict) -> None:
    """Figure 6: GME detection via shadow fidelity estimation on depolarized GHZ."""
    primes = [int(d) for d in data["fig6_primes"]]
    ps = np.asarray(data["fig6_ps"], dtype=np.float64)
    n_qudits = int(data["fig6_n"])
    mean_f = np.asarray(data["fig6_mean_f"])  # (P, 3, len(ps))
    sd_f = np.asarray(data["fig6_sd_f"])  # (P, 3, len(ps))

    styles = [
        ("#1f3cff", "o", r"$k = 0$"),
        ("#ff9f1c", "^", r"$k = 1$"),
        ("#1b8a2f", "s", r"$k = 2$"),
    ]
    p_fine = np.linspace(0.0, 1.0, 50)

    with plt.rc_context(BASE_RC):
        fig, axes = plt.subplots(
            2,
            len(primes),
            figsize=(7.0, 4.3),
            sharex=True,
            sharey="row",
            gridspec_kw={"wspace": 0.1, "hspace": 0.07},
        )
        if len(primes) == 1:
            axes = axes[:, None]
        ymax_sd = max(0.055, float(np.max(sd_f)) * 1.12)
        for col, d in enumerate(primes):
            ax_u = axes[0, col]
            ax_l = axes[1, col]
            d_inv = 0.0 if n_qudits * np.log(d) > 700.0 else float(d) ** (-n_qudits)
            ax_u.axhspan(1.0 / d, 1.0, color="#c9ebff", alpha=0.6, zorder=0)
            ax_u.plot(
                p_fine,
                1.0 - p_fine + p_fine * d_inv,
                linestyle="--",
                color="#777777",
                lw=1.35,
                zorder=1,
            )
            for k, (color, marker, label) in enumerate(styles):
                kw = {
                    "linestyle": "none",
                    "marker": marker,
                    "markersize": 5.0,
                    "color": color,
                    "markerfacecolor": "none",
                    "markeredgewidth": 1.15,
                    "clip_on": False,
                }
                ax_u.plot(ps, mean_f[col, k], zorder=2 + k, **kw)
                ax_l.plot(ps, sd_f[col, k], label=label, **kw)
            ax_u.text(
                0.76,
                0.84,
                rf"$d = {d}$",
                transform=ax_u.transAxes,
                fontsize=10.5,
                ha="center",
            )
            ax_u.set_xlim(0.0, 1.0)
            ax_u.set_ylim(0.0, 1.0)
            ax_u.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            ax_l.set_ylim(0.0, ymax_sd)
            ax_l.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            ax_l.set_xticklabels(["0", "0.2", "0.4", "0.6", "0.8", "1"])
            ax_l.set_xlabel(r"$p$", fontsize=12)

        axes[0, 0].set_ylabel(r"$F$", fontsize=12)
        axes[1, 0].set_ylabel("SD", fontsize=12)
        axes[1, 0].legend(loc="upper right", fontsize=9.2)
        fig.savefig(path, dpi=240, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)
