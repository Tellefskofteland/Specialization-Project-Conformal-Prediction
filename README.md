
# Conformal prediction — report code

Clean source files for the numerical examples and experiments in the report.
Only the final AD, Weibull and FAB methods are retained. All experiments
can be run separately; imports do not start simulations or write files.

## Setup

From this folder, install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Use a Python environment supported by NumPy, SciPy and Numba. The carbon
experiments additionally require the eight original Excel files in `data/`
(see `data/README.md`). They are not included in this archive.

## Files and report sections

| File | Purpose |
|---|---|
| `confidence_curves.py` | Sections 3–4: normal example, univariate confidence curve, and regression confidence surfaces with normal and Student-t noise. |
| `regression_coverage.py` | Section 4.2.3: marginal and conditional coverage of conformal and normal-theory prediction under normal, Student-t and heteroscedastic noise. |
| `fab_normal.py` | Section 5.5: both FAB versus AD simulations (frequentist risk and Bayes risk). |
| `carbon_prior.py` | Section 6.1: data summaries and empirical Bayes prior estimates. |
| `carbon_confidence_curves.py` | Section 6.2: confidence curves and prediction regions for three nested samples. |
| `carbon_online.py` | Section 6.3: sequential predictions and cumulative error rates. |
| `carbon_efficiency.py` | Section 6.4: repeated splits, expected region sizes, relative efficiency and empirical coverage. |
| `normal_conformal.py` | Shared normal-model AD/FAB interval and p-value functions and OLS regression p-values. |
| `carbon_model.py` | Data loading, weakest-link shape estimation, Gamma empirical Bayes fitting, and carbon AD/Weibull/FAB p-values. |
| `carbon_plot_style.py` | Shared figure styling for the carbon experiments. |
| `paths.py` | Output and data paths relative to the project folder. |

## Run

```bash
python confidence_curves.py
python regression_coverage.py
python fab_normal.py
python carbon_prior.py
python carbon_confidence_curves.py
python carbon_online.py
python carbon_efficiency.py
```

Or use `%run confidence_curves.py`, etc., in Jupyter/VS Code from this folder.
The figure-generating scripts save figures to `Images/` and numerical
summaries to `results/`; both folders are created automatically.
`regression_coverage.py` prints its coverage tables and corresponding
LaTeX rows directly to the terminal. The scripts do not depend on
running earlier scripts. To avoid repeating the expensive efficiency
experiment after changing a plot, run:

```bash
python carbon_efficiency.py --plot-only
```

## Reproduction settings

| Experiment | Settings |
|---|---|
| Normal example | n=20, mean 2, SD 1.5, seed 42; full-precision simulated observations |
| Regression | n=30; covariates seed 42; normal noise seed 2027, scaled t3 seed 2028 |
| Regression coverage | n=30, 20,000 replications, seed 2026; confidence levels 50%, 80%, 90%, 95%; conditional coverage at u=0.5, 2.5, 5.0, 7.5, 9.5 |
| Fixed-mean FAB | n=19, epsilon=.10, 10,000 replications per mean, seed 2027 |
| Bayes risk FAB | n=9 and 19, 10,000 replications per setting, seed 42 reset for each n |
| Carbon prior | L0=50 mm; seven external groups; Gamma shape cap 1e6 |
| Carbon confidence curves | 80 mm, nested n=9,19,49; epsilon=.10; 6,000 grid midpoints; seed 42 |
| Carbon online | 80 mm, initial n=10, 200 random orderings (first 15 plotted), epsilon=.10; seed 42 |
| Carbon efficiency | eight lengths; n=9,19,...,99; 200 splits per group and n; 600 grid midpoints; seed 123 with group-specific streams |

## Figure and table outputs

- `conformal_confidence_curve_comparison.png`
- `regression_confidence_normal_exchangeable.png`
- `regression_confidence_t3_exchangeable.png`
- `empirical_coverage.png`
- `expected_interval_length_ratio.png`
- `carbon_confidence_curves.pdf` and `.png`
- `carbon_online_validity.pdf` and `.png`
- `carbon_size_vs_confidence.pdf` and `.png`
- `carbon_relative_efficiency.pdf`

Tables and supporting summaries are saved as CSV in `results/`, including
`normal_bayes_risk_table.csv`, `prior_parameters.csv`, and `coverage_table.csv`.
The regression coverage tables from Section 4.2.3 are instead printed
directly by `regression_coverage.py`, together with LaTeX-formatted rows.

The original rank rule is p > epsilon. The carbon implementation retains
the original conservative floating-point comparison tolerance (1e-12).
