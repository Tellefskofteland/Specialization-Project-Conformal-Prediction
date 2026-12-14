"""Section 7.1: reproduce data and empirical Bayes prior summaries."""
import pandas as pd

from carbon_model import load_carbon_data, fit_all_priors
from paths import RESULTS_DIR, prepare_output


def main():
    prepare_output()
    df = load_carbon_data()
    summary = df.groupby("length")["strength"].agg(["count", "mean", "std"])
    priors = pd.DataFrame(fit_all_priors(df)).T.rename_axis("length")
    summary.to_csv(RESULTS_DIR / "carbon_data_summary.csv")
    priors.to_csv(RESULTS_DIR / "prior_parameters.csv")
    print(summary.to_string())
    print("\nEmpirical Bayes priors:")
    print(priors[["m", "a", "b", "theta_mean", "prior_cv", "status"]].to_string())


if __name__ == "__main__":
    main()
