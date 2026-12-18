"""Shared eight-panel layout for the sampling-rate and window-length ablations."""

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


NODES = (
    ("RPMport", "#B33F46"),
    ("InjDurrationP", "#E6C200"),
    ("HirthFuelRateP", "#3568A6"),
    ("EGTp", "#337A4F"),
)
METRICS = (("RMSE", "masked_reconstruction_rmse"), ("CRPS", "crps"))


def plot_ablation(results, settings, ratio_dims, xlabel, destination):
    """Plot saved pooled scores with fixed d=8 and fixed L/d=2 curves."""
    assert len(settings) == len(ratio_dims)
    plt.style.use("default")
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.2), sharex=True)
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.13, top=0.94,
                        wspace=0.6, hspace=0.46)
    for index, (channel, color) in enumerate(NODES):
        row, column = divmod(index, 2)
        for metric_index, (metric, key) in enumerate(METRICS):
            # Each metric has N/D above F/Y in its own 2x2 block.
            ax = axes[row, column + 2 * metric_index]
            for dims, style, marker, fill in (
                ([8] * len(settings), "-", "o", color),
                (ratio_dims, ":", "s", "white"),
            ):
                values = [results[setting, dim]["metrics"][f"{channel}/{key}"]
                          for setting, dim in zip(settings, dims)]
                ax.plot(settings, values, color=color, linestyle=style,
                        marker=marker, linewidth=1.8, markersize=5,
                        markerfacecolor=fill)
            ax.set_xscale("log", base=2)
            ax.set_xticks(settings, [str(setting) for setting in settings])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.grid(color="black", alpha=0.12)
            ax.set_axisbelow(True)
            ax.margins(y=0.15)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("0.5")

    for first_column, metric in ((0, "RMSE"), (2, "CRPS")):
        left = axes[0, first_column].get_position().x0
        right = axes[0, first_column + 1].get_position().x1
        middle = (axes[0, first_column].get_position().y1
                  + axes[1, first_column].get_position().y0) / 2
        fig.text(left - 0.035, middle, metric, rotation=90,
                 ha="center", va="center", fontsize=11)
        fig.text((left + right) / 2, 0.035, xlabel, ha="center", fontsize=11)

    divider = (axes[0, 1].get_position().x1 + axes[0, 2].get_position().x0) / 2
    fig.add_artist(Line2D([divider, divider], [0.04, 0.98],
                          transform=fig.transFigure, color="0.65", alpha=0.65,
                          linestyle=":", linewidth=1.2))
    destination.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(destination.with_suffix(f".{extension}"), dpi=300)
    plt.close(fig)
