"""Section 7.4: mean region size, relative efficiency and coverage.

The expensive calculation uses paired random splits, a 600-point midpoint
candidate grid and exact integer rank thresholds. Held-out coverage is
computed at the actual remaining observations, not approximated on the grid.
Use --plot-only to regenerate figures and tables from a saved profile.
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from carbon_model import load_carbon_data, fit_all_priors, carbon_pvalues, METHODS
from carbon_plot_style import COLORS, LINESTYLES, set_carbon_style
from paths import FIG_DIR, RESULTS_DIR, prepare_output

EFF_SAMPLE_SIZES = list(range(9, 100, 10))
EFF_REPETITIONS = 200
EFF_SEED = 123
EFF_N_GRID = 600
EPSILONS = (0.05, 0.10, 0.20)
EPS_STYLES = {
    0.05: {"linestyle": "--", "marker": "s"},
    0.10: {"linestyle": "-", "marker": "o"},
    0.20: {"linestyle": ":", "marker": "^"},
}


def run_efficiency_profile(
    df,
    priors,
    sample_sizes=EFF_SAMPLE_SIZES,
    repetitions=EFF_REPETITIONS,
    n_grid=EFF_N_GRID,
    seed=EFF_SEED
):

    """Average lengths and held-out coverages over all attainable rank thresholds."""
    lengths = sorted(df["length"].unique())

    y_max = 2 * df["strength"].max()
    dy = y_max / n_grid
    grid = (np.arange(n_grid) + 0.5) * dy

    rows = []

    for L in lengths:

        data = df.loc[
            df["length"] == L, "strength"
        ].to_numpy()

        prior = priors[L]

        for n in sample_sizes:

            if n >= len(data):
                raise ValueError(f"n={n} too large for L={L}")
            N = n + 1

            # All nontrivial significance levels
            thresholds = np.arange(1, N)

            rng = np.random.default_rng(
                np.random.SeedSequence(
                    [seed, int(L), int(n)]
                )
            )

            size_sum = np.zeros((3, n))
            coverage_sum = np.zeros((3, n))
            boundary_count = np.zeros((3, n), dtype=int)

            print(
                f"L={L}, n={n}, B={repetitions}",
                flush=True
            )

            for rep in range(repetitions):

                sequence = rng.permutation(data)

                x = sequence[:n]
                test = sequence[n:]

                candidates = np.concatenate(
                    [grid, test]
                )

                curves = carbon_pvalues(x, candidates, prior)

                for j, method in enumerate(
                    METHODS
                ):

                    p = curves[method]

                    # Recover integer conformal ranks
                    ranks = np.rint(N * p).astype(int)

                    grid_ranks = ranks[:n_grid]
                    test_ranks = ranks[n_grid:]

                    # Number of candidates at each rank
                    grid_counts = np.bincount(
                        grid_ranks,
                        minlength=N + 1
                    )

                    test_counts = np.bincount(
                        test_ranks,
                        minlength=N + 1
                    )

                    # Number of candidates with rank > k
                    grid_survival = np.cumsum(
                        grid_counts[::-1]
                    )[::-1][2:N + 1]

                    test_survival = np.cumsum(
                        test_counts[::-1]
                    )[::-1][2:N + 1]

                    # Size and coverage at every epsilon
                    size_sum[j] += dy * grid_survival

                    coverage_sum[j] += (
                        test_survival / len(test)
                    )

                    # Check for possible domain truncation
                    boundary_count[j] += (
                        grid_ranks[-5:].max()
                        > thresholds
                    )

            for j, method in enumerate(METHODS):

                for i, k in enumerate(thresholds):

                    rows.append({
                        "length": L,
                        "n": n,
                        "method": method,
                        "rank_threshold": k,
                        "epsilon": k / N,
                        "confidence": 1 - k / N,
                        "mean_size":
                            size_sum[j, i] / repetitions,
                        "mean_coverage":
                            coverage_sum[j, i] / repetitions,
                        "boundary_count":
                            boundary_count[j, i]
                    })

    return pd.DataFrame(rows)


def aggregate_profile(efficiency_profile):
    overall = (
        efficiency_profile
        .groupby(
            ["n", "rank_threshold", "method"],
            as_index=False
        )
        .agg(
            mean_size=("mean_size", "mean"),
            mean_coverage=("mean_coverage", "mean"),
            boundary_count=("boundary_count", "sum")
        )
    )

    overall["epsilon"] = (
        overall["rank_threshold"]
        / (overall["n"] + 1)
    )

    overall["confidence"] = (
        1 - overall["epsilon"]
    )
    return overall


def plot_relative_efficiency(overall_profile):
    set_carbon_style()
    fig, axes = plt.subplots(
        1, 2,
        figsize=(10.5, 4.0),
        sharey=True
    )

    comparisons = [
        ("Weibull", "AD"),
        ("FAB", "Weibull")
    ]

    for ax, (method, baseline) in zip(
        axes, comparisons
    ):

        for epsilon in EPSILONS:

            subset = overall_profile[
                np.isclose(
                    overall_profile["epsilon"],
                    epsilon
                )
            ]

            sizes = subset.pivot(
                index="n",
                columns="method",
                values="mean_size"
            ).sort_index()

            reduction = 100 * (
                1 - sizes[method] / sizes[baseline]
            )

            ax.plot(
                reduction.index,
                reduction.values,
                color=COLORS[method],
                linewidth=1.7,
                markersize=4,
                **EPS_STYLES[epsilon]
            )

        ax.axhline(
            0,
            color="black",
            linestyle="--",
            linewidth=1.0
        )

        ax.set_title(f"{method} relative to {baseline}")
        ax.set_xlabel("Sample size")
        ax.set_xticks(EFF_SAMPLE_SIZES[::2])
        ax.set_xlim(6, 102)

        ax.yaxis.set_major_formatter(
            PercentFormatter(xmax=100, decimals=0)
        )

        ax.grid(axis="y", alpha=0.15)

    axes[0].set_ylabel(
        "Reduction in mean prediction region size"
    )

    handles = [
        Line2D(
            [0], [0],
            color="0.25",
            linewidth=1.7,
            markersize=4,
            label=rf"$\epsilon={epsilon:.2f}$",
            **EPS_STYLES[epsilon]
        )
        for epsilon in EPSILONS
    ]

    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        frameon=False
    )

    fig.subplots_adjust(
        left=0.11,
        right=0.98,
        top=0.81,
        bottom=0.15,
        wspace=0.12
    )

    fig.savefig(
        FIG_DIR / "carbon_relative_efficiency.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_size_vs_confidence(overall_profile):
    set_carbon_style()
    PLOT_SAMPLE_SIZES = [9, 19, 49]
    MIN_CONFIDENCE = 0.5

    plot_data = overall_profile[
        overall_profile["n"].isin(PLOT_SAMPLE_SIZES)
        & (overall_profile["confidence"] >= MIN_CONFIDENCE)
    ].copy()

    # Check for possible numerical truncation
    assert (plot_data["boundary_count"] == 0).all(), (
        "Some prediction regions may extend beyond the grid."
    )

    # Determine common y-axis limits from all panels
    y_max = 1.08 * plot_data["mean_size"].max()

    fig, axes = plt.subplots(
        1, 3,
        figsize=(10.5, 3.8),
        sharex=True,
        sharey=True
    )

    for ax, n in zip(axes, PLOT_SAMPLE_SIZES):

        for method in METHODS:

            subset = plot_data[
                (plot_data["n"] == n)
                & (plot_data["method"] == method)
            ].sort_values("confidence")

            ax.step(
                100 * subset["confidence"],
                subset["mean_size"],
                where="pre",
                color=COLORS[method],
                linestyle=LINESTYLES[method],
                linewidth=1.8,
                label=method
            )

        # Maximum confidence level before the prediction
        # region becomes the entire sample space
        max_confidence = 100 * (1 - 1 / (n + 1))

        ax.axvline(
            max_confidence,
            color="0.5",
            linestyle=":",
            linewidth=1.0
        )

        # Indicate the region with infinite prediction size
        ax.axvspan(
            max_confidence,
            100,
            color="0.5",
            alpha=0.07
        )

        ax.set_title(rf"$n={n}$")

        ax.set_xlim(50, 100)
        ax.set_ylim(0, y_max)

        # Avoid overlapping tick labels between panels
        ax.set_xticks([50, 60, 70, 80, 90])

        ax.xaxis.set_major_formatter(
            PercentFormatter(xmax=100, decimals=0)
        )

        ax.grid(
            axis="y",
            alpha=0.15
        )

    axes[0].set_ylabel(
        "Mean prediction region size [GPa]"
    )

    fig.supxlabel(
        "Confidence level",
        y=0.025
    )

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False
    )

    fig.subplots_adjust(
        left=0.09,
        right=0.99,
        top=0.81,
        bottom=0.18,
        wspace=0.12
    )

    fig.savefig(
        FIG_DIR / "carbon_size_vs_confidence.pdf",
        bbox_inches="tight"
    )

    fig.savefig(
        FIG_DIR / "carbon_size_vs_confidence.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def make_coverage_table(overall_profile):
    selected_n = [9, 19, 49]
    selected_eps = [0.05, 0.10, 0.20]

    coverage_data = overall_profile[
        overall_profile["n"].isin(selected_n)
        & np.isclose(
            overall_profile["epsilon"].to_numpy()[:, None],
            selected_eps
        ).any(axis=1)
    ].copy()

    coverage_data["epsilon"] = (
        coverage_data["epsilon"].round(2)
    )

    coverage_table = (
        coverage_data
        .pivot(
            index=["n", "epsilon"],
            columns="method",
            values="mean_coverage"
        )
        [["AD", "Weibull", "FAB"]]
        * 100
    ).reset_index()

    coverage_table.insert(
        2,
        "Nominal",
        100 * (1 - coverage_table["epsilon"])
    )

    coverage_table.columns.name = None
    return coverage_table


def main(plot_only=False):
    prepare_output()
    profile_path = RESULTS_DIR / "carbon_efficiency_profile.csv"
    if plot_only:
        efficiency_profile = pd.read_csv(profile_path)
    else:
        df = load_carbon_data()
        priors = fit_all_priors(df)
        efficiency_profile = run_efficiency_profile(df, priors)
        efficiency_profile.to_csv(profile_path, index=False)

    overall = aggregate_profile(efficiency_profile)
    overall.to_csv(RESULTS_DIR / "overall_profile.csv", index=False)
    flagged = overall[overall["boundary_count"] > 0]
    print("Number of settings with possible truncation:", len(flagged))
    if len(flagged):
        print(flagged.to_string(index=False))
        raise ValueError("Possible domain truncation; inspect the grid before plotting")

    plot_size_vs_confidence(overall)
    plot_relative_efficiency(overall)
    table = make_coverage_table(overall)
    table.to_csv(RESULTS_DIR / "coverage_table.csv", index=False)
    print(table.round(2).to_string(index=False))
    print(table.to_latex(index=False, float_format="%.2f", escape=False,
                         label="tab:carbon_coverage",
                         caption="Empirical coverage (\\%) for selected sample sizes and significance levels."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true", help="Use the saved efficiency profile")
    main(plot_only=parser.parse_args().plot_only)
