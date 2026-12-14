"""Sections 3 and 4: normal example and predictive confidence curves.

Produces the numerical endpoints in Examples 3.5/4.1 and Figures 1–3.
The regression plots use the same covariates for both noise distributions.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import t as student_t

from paths import FIG_DIR, prepare_output
from normal_conformal import (
    prediction_interval, univariate_cp_pvalues, univariate_normal_pvalues,
    design, full_cp_pvalues, normal_theory_pvalues,
)

N_TRAIN = 30
SIGMA = 1.5
EPSILON = 0.10
BETA = np.array([2.0, 1.5])


def plot_univariate_confidence():
    """Example 3.5 and Section 4.1; use full-precision simulated data."""
    n = 20
    z_train = np.random.default_rng(42).normal(2, 1.5, n)
    candidates = np.linspace(-5, 9, 2001)

    print("Normal example: observations (rounded for display)")
    print(np.round(z_train, 2))
    print(f"Sample mean: {z_train.mean():.6f}")
    for epsilon in (0.05, 0.10):
        lower, upper = prediction_interval(z_train, eps=epsilon)
        margin = (student_t.ppf(1 - epsilon / 2, n - 1)
                  * z_train.std(ddof=1) * np.sqrt(1 + 1/n))
        print(f"{1-epsilon:.0%}: CP [{lower:.6f}, {upper:.6f}], "
              f"normal-theory [{z_train.mean()-margin:.6f}, "
              f"{z_train.mean()+margin:.6f}]")

    # Confidence curves: cc = 1 - p
    cc_cp = 1 - univariate_cp_pvalues(z_train, candidates)
    cc_normal = 1 - univariate_normal_pvalues(z_train, candidates)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))

    ax.step(
        candidates, cc_cp,
        where="mid",
        linewidth=1.8,
        color="#2563A6",
        label="Full conformal"
    )

    ax.plot(
        candidates, cc_normal,
        linewidth=1.8,
        color="#E07830",
        label="Normal-theory"
    )

    # Nominal coverage levels
    for epsilon in [0.05, 0.10]:
        ax.axhline(
            1 - epsilon,
            linestyle="--",
            linewidth=1.2,
            color="gray" if epsilon == 0.05 else "#C44E52",
            label=f"{(1-epsilon)*100:.0f}% confidence level"
        )

    ax.set(
        title="Predictive confidence curves",
        xlabel="Candidate future observation $y$",
        ylabel="Confidence curve",
        xlim=(-4, 8),
        ylim=(0, 1.03)
    )

    ax.grid(alpha=0.15)
    ax.legend(loc="lower right", fontsize=9, frameon=True)

    plt.tight_layout()
    plt.savefig(
        FIG_DIR / "conformal_confidence_curve_comparison.png",
        dpi=250,
        bbox_inches="tight"
    )
    plt.close(fig)


def draw_errors(rng, n, kind):
    if kind == "normal":
        return rng.normal(0, SIGMA, n)
    if kind == "t3":
        return (SIGMA / np.sqrt(3)) * rng.standard_t(df=3, size=n)
    raise ValueError(f"Unknown error distribution: {kind}")


def plot_regression_confidence(u_train, v_train, u_test, filename):

    grid_u = np.linspace(0, 10, 121)
    grid_v = np.linspace(-3, 25, 321)
    slice_v = np.linspace(-3, 25, 2001)

    surface = 1 - np.column_stack([
        full_cp_pvalues(u_train, v_train, ui, grid_v)
        for ui in grid_u
    ])

    cc_cp = 1 - full_cp_pvalues(
        u_train, v_train, u_test, slice_v
    )
    cc_normal = 1 - normal_theory_pvalues(
        u_train, v_train, u_test, slice_v
    )

    fig, (ax0, ax1) = plt.subplots(
        1, 2,
        figsize=(13, 4.8),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.1, 1]}
    )

    # Left: confidence surface
    im = ax0.pcolormesh(
        grid_u, grid_v, surface,
        shading="auto",
        cmap="Blues_r",
        vmin=0, vmax=1,
        rasterized=True
    )

    
    ax0.contour(
        grid_u, grid_v, surface,
        levels=[1 - EPSILON],
        colors="#C44E52",
        linewidths=1.5
    )

    ax0.plot(
        [], [],
        color="#C44E52",
        linewidth=1.5,
        linestyle="-",
        label="90% confidence level (cc = 0.90)"
    )

    ax0.scatter(
        u_train, v_train,
        s=35,
        facecolors="black",
        edgecolors="white",
        linewidths=0.9,
        zorder=5,
        label="Training observations"
    )

    ax0.axvline(
        u_test,
        color="#C44E52",
        linestyle="--",
        linewidth=1.3,
        label=fr"$u_{{n+1}}={u_test:.2f}$"
    )

    ax0.set(
        title="Full conformal confidence surface",
        xlabel="Covariate $u$",
        ylabel="Candidate response $v$",
        xlim=(0, 10),
        ylim=(-3, 25)
    )

    ax0.legend(
        loc="upper left",
        fontsize=8,
        frameon=True
    )

    cbar = fig.colorbar(
        im, ax=ax0,
        shrink=0.9,
        pad=0.025
    )
    cbar.set_label("Confidence curve")
    cbar.set_ticks(np.linspace(0, 1, 6))

    # Right: confidence curves
    ax1.step(
        slice_v, cc_cp,
        where="mid",
        linewidth=1.8,
        color="#2563A6",
        label="Full conformal"
    )

    ax1.plot(
        slice_v, cc_normal,
        linewidth=1.8,
        color="#E07830",
        label="Normal-theory"
    )

    ax1.axhline(
        1 - EPSILON,
        color="#555555",
        linestyle="--",
        linewidth=1.2,
        label=f"Coverage level {1-EPSILON:.2f}"
    )

    center = slice_v[np.argmin(cc_normal)]

    ax1.set(
        title=fr"Confidence curves at $u_{{n+1}}={u_test:.2f}$",
        xlabel="Candidate response $v$",
        ylabel="Confidence curve",
        xlim=(center - 8, center + 8),
        ylim=(0, 1.03)
    )

    ax1.grid(alpha=0.15)

    # Legend outside plot
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=3,
        fontsize=8,
        frameon=False
    )

    fig.savefig(
        FIG_DIR / filename,
        dpi=250,
        bbox_inches="tight"
    )

    plt.close(fig)


def main():
    prepare_output()
    plot_univariate_confidence()

    # The test covariate is part of the same i.i.d. sample.
    u_all = np.random.default_rng(42).uniform(0, 10, N_TRAIN + 1)
    for kind, seed, filename in [
        ("normal", 2027, "regression_confidence_normal_exchangeable.png"),
        ("t3", 2028, "regression_confidence_t3_exchangeable.png"),
    ]:
        rng = np.random.default_rng(seed)
        v_all = design(u_all) @ BETA + draw_errors(rng, len(u_all), kind)
        plot_regression_confidence(u_all[:-1], v_all[:-1], u_all[-1], filename)


if __name__ == "__main__":
    main()
