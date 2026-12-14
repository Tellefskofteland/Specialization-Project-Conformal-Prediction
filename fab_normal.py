"""Section 6: FAB versus AD in the normal model.

Experiment 1: frequentist risk and empirical coverage for fixed true means.
Experiment 2: Bayes risk, averaging over the same prior used by FAB.
Both use paired datasets and exact full conformal interval endpoints.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from normal_conformal import prediction_interval
from paths import FIG_DIR, RESULTS_DIR, prepare_output

EPSILON = 0.10
MU0 = 0.5
PRIOR_VARIANCES = (0.1, 0.5, 2.0)
MUS = np.linspace(-0.5, 1.5, 21)
N_SIM = 10_000
N_FIXED = 19
BAYES_SAMPLE_SIZES = (9, 19)


def evaluate_intervals(x, y, tau2=np.inf):
    lower, upper = prediction_interval(x, mu0=MU0, tau2=tau2, eps=EPSILON)
    lengths = upper - lower
    covered = (lower <= y) & (y <= upper)
    return lengths, covered


def frequentist_experiment():
    """Reproduce the original fixed-mean simulation (seed 2027)."""
    rng = np.random.default_rng(2027)
    rows = []
    for mu in MUS:
        x = rng.normal(mu, 1.0, size=(N_SIM, N_FIXED))
        y = rng.normal(mu, 1.0, size=N_SIM)
        length_ad, cover_ad = evaluate_intervals(x, y)
        for tau2 in PRIOR_VARIANCES:
            length_fab, cover_fab = evaluate_intervals(x, y, tau2)
            rows.append({
                "mu": mu, "tau2": tau2,
                "risk_ad": length_ad.mean(), "risk_fab": length_fab.mean(),
                "length_ratio": length_fab.mean() / length_ad.mean(),
                "coverage_ad": cover_ad.mean(), "coverage_fab": cover_fab.mean(),
            })
    return pd.DataFrame(rows)


def plot_frequentist_results(results):
    fig, ax = plt.subplots(figsize=(9, 5))
    for tau2 in PRIOR_VARIANCES:
        sub = results[results["tau2"] == tau2]
        ax.plot(sub["mu"], sub["length_ratio"], marker="o",
                label=rf"FAB, $\tau^2 = {tau2}$")
    ax.axhline(1, linestyle="--", color="gray", label="Equal length")
    ax.axvline(MU0, linestyle=":", color="gray", label=rf"Prior mean $\mu_0 = {MU0}$")
    ax.set(xlabel=r"True mean $\mu$", ylabel="Mean interval length, FAB / AD")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "expected_interval_length_ratio.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    ad = results[results["tau2"] == PRIOR_VARIANCES[0]]
    ax.plot(ad["mu"], ad["coverage_ad"], marker="o", label="AD")
    for tau2 in PRIOR_VARIANCES:
        sub = results[results["tau2"] == tau2]
        ax.plot(sub["mu"], sub["coverage_fab"], marker="o",
                label=rf"FAB, $\tau^2 = {tau2}$")
    ax.axhline(1-EPSILON, linestyle="--", color="gray",
               label=rf"Nominal coverage $1-\epsilon = {1-EPSILON:.2f}$")
    ax.set(xlabel=r"True mean $\mu$", ylabel="Empirical coverage", ylim=(0.85, 0.95))
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "empirical_coverage.png", dpi=300)
    plt.close(fig)


def bayes_experiment():
    """Draw a new latent mean per replication. Reset seed for each n."""
    rows = []
    for n in BAYES_SAMPLE_SIZES:
        rng = np.random.default_rng(42)
        for tau2 in PRIOR_VARIANCES:
            means = rng.normal(MU0, np.sqrt(tau2), size=(N_SIM, 1))
            z = means + rng.normal(size=(N_SIM, n+1))
            x, y = z[:, :-1], z[:, -1]
            length_ad, cover_ad = evaluate_intervals(x, y)
            length_fab, cover_fab = evaluate_intervals(x, y, tau2)
            risk_ad, risk_fab = length_ad.mean(), length_fab.mean()
            ratio = risk_fab / risk_ad
            # Paired delta-method Monte Carlo SE of the percentage reduction.
            se = (100 * (length_fab - ratio*length_ad).std(ddof=1)
                  / (np.sqrt(N_SIM)*risk_ad))
            rows.append({
                "n": n, "tau2": tau2, "risk_ad": risk_ad, "risk_fab": risk_fab,
                "reduction_pct": 100*(1-ratio), "mc_se_pct": se,
                "coverage_ad": cover_ad.mean(), "coverage_fab": cover_fab.mean(),
            })
    return pd.DataFrame(rows)


def main():
    prepare_output()
    frequentist = frequentist_experiment()
    frequentist.to_csv(RESULTS_DIR / "normal_frequentist_risk.csv", index=False)
    plot_frequentist_results(frequentist)

    bayes = bayes_experiment()
    bayes.to_csv(RESULTS_DIR / "normal_bayes_risk.csv", index=False)
    print(bayes.round(6).to_string(index=False))
    table = bayes.pivot(index="tau2", columns="n", values="reduction_pct")
    print("\nPercentage reduction in Bayes risk (report table):")
    print(table.round(1).to_string())
    table.to_csv(RESULTS_DIR / "normal_bayes_risk_table.csv")


if __name__ == "__main__":
    main()
