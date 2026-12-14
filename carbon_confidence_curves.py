"""Section 7.2: confidence curves and prediction regions (80 mm fibers).

The three samples are nested prefixes of the same random permutation.
All methods use the same data and candidate grid.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from carbon_model import load_carbon_data, fit_indirect_eb, carbon_pvalues, METHODS
from carbon_plot_style import COLORS, LINESTYLES, set_carbon_style
from paths import FIG_DIR, RESULTS_DIR, prepare_output

TARGET_LENGTH = 80
SAMPLE_SIZES = (9, 19, 49)
EPSILON = 0.10
SEED = 42
N_GRID = 6000


def prediction_segments(edges, p_values, epsilon):
    """
    Approximate the connected components of the
    prediction region using the candidate grid.
    """

    accepted = p_values > epsilon

    changes = np.diff(
        np.r_[False, accepted, False].astype(int)
    )

    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)

    return [
        (edges[start], edges[end])
        for start, end in zip(starts, ends)
    ]


def compute_curves(df, prior, sample_sizes=SAMPLE_SIZES,
                   epsilon=EPSILON, n_grid=N_GRID):
    data = df.loc[df["length"] == TARGET_LENGTH, "strength"].to_numpy()
    sequence = np.random.default_rng(SEED).permutation(data)
    if max(sample_sizes) > len(sequence):
        raise ValueError("Sample sizes exceed target group size")
    y_max = 2 * df["strength"].max()
    y_edges = np.linspace(0, y_max, n_grid + 1)
    y_grid = (y_edges[:-1] + y_edges[1:]) / 2
    confidence_results, rows = {}, []
    for n in sample_sizes:
        x = sequence[:n].copy()
        p_values = carbon_pvalues(x, y_grid, prior)
        regions = {}
        for method, p in p_values.items():
            if np.any(p[-5:] > epsilon):
                raise ValueError("Prediction region may extend beyond the grid")
            segments = prediction_segments(y_edges, p, epsilon)
            regions[method] = segments
            rows.append({"n": n, "method": method,
                         "prediction_region": [(round(l, 4), round(r, 4)) for l, r in segments],
                         "size": sum(r-l for l, r in segments),
                         "components": len(segments)})
        confidence_results[n] = {"x": x, "p_values": p_values,
                                 "cc": {m: 1-p for m, p in p_values.items()},
                                 "regions": regions}
    return confidence_results, y_edges, pd.DataFrame(rows)


def plot_curves(confidence_results, y_edges, sample_sizes=SAMPLE_SIZES,
                epsilon=EPSILON):
    set_carbon_style()
    y_grid = (y_edges[:-1] + y_edges[1:]) / 2
    y_max = y_edges[-1]
    # Common plotting range, including all observed
    # nontrivial parts of the confidence curves
    active_candidates = []

    for n in sample_sizes:

        result = confidence_results[n]

        active_candidates.append(result["x"])

        for p_values in result["p_values"].values():

            active_candidates.append(
                y_grid[p_values > 1 / (n + 1)]
            )

    active_candidates = np.concatenate(active_candidates)

    x_min = max(
        0,
        np.floor(2 * (active_candidates.min() - 0.3)) / 2
    )

    x_max = min(
        y_max,
        np.ceil(2 * (active_candidates.max() + 0.3)) / 2
    )

    # Figure layout
    fig, axes = plt.subplots(
        2, 3,
        figsize=(10.5, 4.2),
        sharex=True,
        sharey="row",
        gridspec_kw={
            "height_ratios": [4, 1.3],
            "hspace": 0.08,
            "wspace": 0.12
        }
    )

    for j, n in enumerate(sample_sizes):

        ax = axes[0, j]
        ax_regions = axes[1, j]

        result = confidence_results[n]
        x = result["x"]

        # ---------------------------------------------
        # Confidence curves
        # ---------------------------------------------

        for method, cc in result["cc"].items():

            ax.stairs(
                cc,
                y_edges,
                baseline=None,
                color=COLORS[method],
                linestyle=LINESTYLES[method],
                linewidth=1.6
            )

        # Confidence level defining the prediction region
            ax.axhline(
            1 - epsilon,
            color="black",
            linestyle=":",
            linewidth=1.3,
            alpha=0.9
        )

        ax.set_title(rf"$n={n}$")
        ax.set_ylim(-0.02, 1.03)
        ax.set_xlim(x_min, x_max)
        ax.set_yticks(np.arange(0, 1.01, 0.2))

        ax.grid(
            axis="y",
            alpha=0.15,
            linewidth=0.6
        )

        ax.tick_params(
            axis="x",
            bottom=False,
            labelbottom=False
        )

        # ---------------------------------------------
        # Observed data (rug plot)
        # ---------------------------------------------

        ax_regions.vlines(
            x,
            ymin=2.75,
            ymax=3.25,
            color="0.25",
            linewidth=0.9,
            alpha=0.8
        )

        # ---------------------------------------------
        # Corresponding prediction regions
        # ---------------------------------------------

        for method, position in zip(
            ["AD", "Weibull", "FAB"],
            [2, 1, 0]
        ):

            for left, right in result["regions"][method]:

                ax_regions.plot(
                    [left, right],
                    [position, position],
                    color=COLORS[method],
                    linewidth=3.0,
                    solid_capstyle="butt"
                )

        ax_regions.set_ylim(-0.5, 3.5)

        ax_regions.set_yticks(
            [3, 2, 1, 0],
            ["Data", "AD", "Weibull", "FAB"]
        )

        ax_regions.tick_params(
            axis="y",
            length=0,
            labelsize=9,
            labelleft=(j == 0)
        )

        ax_regions.spines["left"].set_visible(False)
        ax_regions.grid(False)

    # Common axis labels
    axes[0, 0].set_ylabel(
        r"Confidence curve $\mathrm{cc}_x(y)$"
    )

    fig.supxlabel(
        "Tensile strength [GPa]",
        y=0.025
    )

    # Shared legend
    handles = [
        Line2D(
            [0], [0],
            color=COLORS[method],
            linestyle=LINESTYLES[method],
            linewidth=1.8,
            label=method
        )
        for method in METHODS
    ]

    handles.append(
        Line2D(
            [0], [0],
            color="black",
            linestyle=":",
            linewidth=1.1,
            label=rf"$1-\epsilon={1-epsilon:g}$"
        )
    )

    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=4,
        frameon=False
    )

    fig.subplots_adjust(
        left=0.09,
        right=0.99,
        top=0.84,
        bottom=0.15
    )

    # Save publication-quality figure
    fig.savefig(
        FIG_DIR / "carbon_confidence_curves.pdf",
        bbox_inches="tight"
    )

    fig.savefig(
        FIG_DIR / "carbon_confidence_curves.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def main():
    prepare_output()
    df = load_carbon_data()
    prior, _ = fit_indirect_eb(df, TARGET_LENGTH)
    curves, edges, summary = compute_curves(df, prior)
    summary.to_csv(RESULTS_DIR / "carbon_confidence_regions.csv", index=False)
    print(summary.round(4).to_string(index=False))
    plot_curves(curves, edges)


if __name__ == "__main__":
    main()
