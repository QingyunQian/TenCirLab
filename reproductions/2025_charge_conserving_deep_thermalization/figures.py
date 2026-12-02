"""Plot the angle sweep and the local-circuit dynamics of Figures 11 and 10."""

import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterSciNotation, LogLocator
import numpy as np


def size_fit(sizes, means):
    slope, intercept = np.polyfit(sizes, np.log2(means), 1)
    return slope, np.exp2(intercept + slope * np.asarray(sizes))


def plot_sweep(path, sizes, angles, samples):
    cols = len(sizes) // 2
    fig = plt.figure(figsize=(2 * cols + 1.2, 6.6))
    grid = fig.add_gridspec(
        2,
        cols + 1,
        left=0.13,
        right=0.88,
        bottom=0.4,
        top=0.93,
        width_ratios=[1] * cols + [0.11],
        wspace=0.16,
        hspace=0.20,
    )
    endpoint = float(angles[-1]) / np.pi
    half_cell = endpoint / (2 * (len(angles) - 1))
    maps = samples.mean(axis=1)
    for k, (n, values) in enumerate(zip(sizes, maps)):
        row, col = divmod(k, cols)
        ax = fig.add_subplot(grid[row, col])
        image = ax.imshow(
            np.log10(values.T),
            origin="lower",
            extent=(-half_cell, endpoint + half_cell, -half_cell, endpoint + half_cell),
            vmin=-2.5,
            vmax=-1,
            cmap="viridis",
            interpolation="nearest",
        )
        ax.set_title(f"N={n}", fontsize=11, pad=4)
        ax.set(
            xlim=(0, endpoint),
            ylim=(0, endpoint),
            xticks=[0, 0.2, 0.4],
            yticks=np.linspace(0, 0.5, 6),
        )
        ax.tick_params(labelbottom=row == 1, labelleft=col == 0)
        if row == 1:
            ax.set_xlabel(r"$\theta_{in}/\pi$", fontsize=12, labelpad=1)
        if col == 0:
            ax.set_ylabel(r"$\theta_{out}/\pi$", fontsize=12)
    colorbar = fig.colorbar(
        image, cax=fig.add_subplot(grid[:, -1]), ticks=np.linspace(-2.4, -1, 8)
    )
    colorbar.set_label(r"$\log_{10}(\Delta^{(2)})$", fontsize=12)
    fig.text(0.015, 0.975, "(a)", va="top", fontsize=16)
    ax = fig.add_axes([0.13, 0.085, 0.75, 0.205])
    means = maps.mean(axis=(1, 2))
    slope, fit = size_fit(sizes, means)
    ax.plot(sizes, means, "o", color="tab:blue", label="data")
    ax.plot(sizes, fit, "r--", label=rf"$2^{{{slope:.2f}N}}$")
    ax.set(xticks=sizes, yscale="log", xlabel="$N$", ylabel=r"average  $\Delta^{(2)}$")
    ax.legend(loc="upper right")
    fig.text(0.015, 0.35, "(b)", va="top", fontsize=16)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_dynamics(path, sizes, depths, samples):
    fig, (time, late) = plt.subplots(
        1, 2, figsize=(8.6, 3.65), width_ratios=(1.6, 1), layout="constrained"
    )
    fig.get_layout_engine().set(w_pad=0.11, h_pad=0.10, wspace=0.055)
    colors = ("y", "r", "k", "g", "b", "c", "m", "gray", "brown")
    for n, runs, color in zip(sizes, samples, colors):
        mean = runs.mean(axis=0)
        se = runs.std(axis=0, ddof=1) / np.sqrt(len(runs))
        time.fill_between(
            depths, mean - se, mean + se, color=color, alpha=0.12, linewidth=0
        )
        time.plot(depths, mean, color=color, lw=1.9, label=str(n))
    time.set(xscale="log", yscale="log", xlabel="$t$", ylabel=r"$\Delta^{(2)}(t)$")
    time.legend(
        title="$N$",
        ncol=min(5, len(sizes)),
        loc="upper right",
        frameon=False,
        fontsize=9,
        handlelength=1.6,
        handletextpad=0.4,
        columnspacing=0.9,
    )
    time.margins(x=0.035, y=0.08)
    means = samples[:, :, -3:].mean(axis=(1, 2))
    slope, fit = size_fit(sizes, means)
    late.plot(sizes, means, "ro", ms=6.5, label="Data", zorder=3)
    late.plot(sizes, fit, "k--", lw=1.4, label=rf"Fit: $2^{{{slope:.2f}N}}$")
    late.set(title="Late-time average", xlabel="$N$", xticks=sizes, yscale="log")
    late.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    late.yaxis.set_major_formatter(
        LogFormatterSciNotation(minor_thresholds=(np.inf, np.inf))
    )
    late.yaxis.set_minor_formatter("")
    late.margins(x=0.09, y=0.16)
    late.legend(loc="lower left", frameon=False, fontsize=9)
    for ax in (time, late):
        ax.xaxis.label.set_size(13)
        ax.yaxis.label.set_size(13)
        ax.tick_params(labelsize=10)
        for spine in ax.spines.values():
            spine.set(linewidth=0.7, color="0.25")
    fig.savefig(path, dpi=220)
    plt.close(fig)
