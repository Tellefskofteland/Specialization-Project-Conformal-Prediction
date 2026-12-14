"""Section 7.3: online prediction of randomly ordered 80 mm measurements.

The report shows the first 15 of 200 orderings. The prior is fixed within
all orderings, and the posterior updates through the reference sample.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

from carbon_model import load_carbon_data, fit_indirect_eb, carbon_pvalues, METHODS
from carbon_plot_style import COLORS, set_carbon_style
from paths import FIG_DIR, RESULTS_DIR, prepare_output

TARGET_LENGTH = 80
EPSILON = 0.10
INITIAL_SIZE = 10
REPETITIONS = 200
SEED = 42
N_SHOW = 15


def run_online(df, prior, repetitions=REPETITIONS, initial_size=INITIAL_SIZE):
    data = df.loc[df["length"] == TARGET_LENGTH, "strength"].to_numpy(dtype=float)
    if not 3 <= initial_size < len(data):
        raise ValueError("Invalid initial sample size")
    rng = np.random.default_rng(SEED)
    runs = np.empty((repetitions, len(data)-initial_size, len(METHODS)))
    for rep in range(repetitions):
        z = rng.permutation(data)
        for k, t in enumerate(range(initial_size, len(z))):
            p = carbon_pvalues(z[:t], z[t:t+1], prior)
            runs[rep, k] = [p[method][0] for method in METHODS]
        if (rep + 1) % 20 == 0:
            print(f"Completed {rep+1}/{repetitions}", flush=True)
    return runs


def cumulative_error_rates(p_values, epsilon=EPSILON):
    n_predictions = np.arange(1, p_values.shape[1]+1)
    rates = np.cumsum(p_values <= epsilon, axis=1) / n_predictions[None, :, None]
    return n_predictions, rates


def plot_online(n_predictions, cumulative_errors, epsilon=EPSILON, n_show=N_SHOW):
    set_carbon_style()
    n_show = min(n_show, len(cumulative_errors))
    # Figure layout
    fig, axes = plt.subplots(
        1, 3,
        figsize=(10.5, 4.0),
        sharex=True,
        sharey=True
    )

    for j, (ax, method) in enumerate(
        zip(axes, METHODS)
    ):

        # Individual prediction sequences
        for r in range(n_show):

            ax.plot(
                n_predictions,
                cumulative_errors[r, :, j],
                color=COLORS[method],
                linewidth=1.0,
                alpha=0.55
            )

        # Nominal error level
        ax.axhline(
            epsilon,
            color="black",
            linestyle="--",
            linewidth=1.4,
            zorder=3
        )

        ax.set_title(method)

        # Show the entire prediction sequence
        ax.set_xlim(1, n_predictions[-1])
        ax.set_ylim(0, 1.03)

        ax.xaxis.set_major_locator(
            MultipleLocator(25)
        )

        ax.yaxis.set_major_locator(
            MultipleLocator(0.1)
        )

        ax.grid(
            axis="y",
            alpha=0.15,
            linewidth=0.6
        )

    # Common axis labels
    axes[0].set_ylabel(
        "Empirical error rate"
    )

    fig.supxlabel(
        "Number of predictions",
        y=0.025
    )

    # Shared legend
    handles = [
        Line2D(
            [0], [0],
            color="0.45",
            linewidth=1.2,
            label="Individual prediction sequences"
        ),
        Line2D(
            [0], [0],
            color="black",
            linestyle="--",
            linewidth=1.4,
            label=rf"$\epsilon={epsilon:g}$"
        )
    ]

    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=2,
        frameon=False
    )

    fig.subplots_adjust(
        left=0.09,
        right=0.99,
        top=0.84,
        bottom=0.17,
        wspace=0.12
    )

    # Save figures
    fig.savefig(
        FIG_DIR / "carbon_online_validity.pdf",
        bbox_inches="tight"
    )

    fig.savefig(
        FIG_DIR / "carbon_online_validity.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def summarize_online(n_predictions, cumulative_errors, epsilon=EPSILON):
    rows = []
    steps = sorted(set(k for k in (10, 25, 50, 100, len(n_predictions))
                       if k <= len(n_predictions)))
    for j, method in enumerate(METHODS):
        for k in steps:
            rates = cumulative_errors[:, k-1, j]
            rows.append({"Method": method, "Predictions": k,
                         "Mean error rate": rates.mean(),
                         "5th percentile": np.quantile(rates, .05),
                         "Median": np.median(rates),
                         "95th percentile": np.quantile(rates, .95),
                         "Std": rates.std(ddof=1),
                         "Fraction above epsilon + 0.05": np.mean(rates > epsilon+.05)})
    return pd.DataFrame(rows)


def main():
    prepare_output()
    df = load_carbon_data()
    prior, _ = fit_indirect_eb(df, TARGET_LENGTH)
    p_values = run_online(df, prior)
    np.save(RESULTS_DIR / "online_p_values.npy", p_values)
    steps, rates = cumulative_error_rates(p_values)
    plot_online(steps, rates)
    summary = summarize_online(steps, rates)
    summary.to_csv(RESULTS_DIR / "online_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
