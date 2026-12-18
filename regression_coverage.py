"""
Coverage of full conformal prediction and classical normal-theory
prediction in simple linear regression (Section 4.2).

Model:  V_i = beta0 + beta1 * U_i + eps_i,  U_i ~ Uniform(0, 10),
with three noise distributions:
  * "normal": eps_i ~ N(0, 1.5^2)
  * "t3":     eps_i = 1.5 / sqrt(3) * T_i,  T_i ~ t_3  (variance 1.5^2)
  * "hetero": eps_i ~ N(0, (0.3 * U_i)^2)   (sd 1.5 at U_i = 5)

Full conformal prediction uses the absolute OLS residuals from a line
fitted to all n+1 points. Coverage only requires the conformal p-value at
the true target, p(X, Y) = #{i : c_i >= c_{n+1}} / (n+1), so no grid over
candidate values is needed: the procedure covers Y exactly when
p(X, Y) > eps.

Two experiments:
  1. Marginal coverage: U_{n+1} is random, as in Corollary 3.9.
  2. Coverage conditional on U_{n+1} = u: the training data are random,
     while the new covariate is fixed at u.

The script prints both tables and, at the end, the rows of the
corresponding LaTeX tables in Section 4.2.3.
"""

import numpy as np
from scipy import stats

BETA0, BETA1 = 2.0, 1.5
N = 30                       # number of observed pairs
R = 20_000                   # Monte Carlo replications
LEVELS = [0.50, 0.80, 0.90, 0.95]   # confidence levels 1 - eps
U_GRID = [0.5, 2.5, 5.0, 7.5, 9.5]  # covariate values for experiment 2
SEED = 2026


def noise(kind, u, rng):
    """Draw noise terms with the same shape as u."""
    if kind == "normal":
        return rng.normal(0.0, 1.5, size=u.shape)
    if kind == "t3":
        return 1.5 / np.sqrt(3.0) * rng.standard_t(3, size=u.shape)
    if kind == "hetero":
        return rng.normal(0.0, 0.3 * u)
    raise ValueError(kind)


def simulate(kind, rng, u_new=None):
    """Return (u, v) arrays of shape (R, N+1); the last column is the target.

    If u_new is given, the new covariate is fixed at that value.
    """
    u = rng.uniform(0.0, 10.0, size=(R, N + 1))
    if u_new is not None:
        u[:, -1] = u_new
    v = BETA0 + BETA1 * u + noise(kind, u, rng)
    return u, v


def ols(u, v):
    """Row-wise simple linear regression. Returns intercept and slope."""
    ubar = u.mean(axis=1, keepdims=True)
    vbar = v.mean(axis=1, keepdims=True)
    slope = ((u - ubar) * (v - vbar)).sum(axis=1, keepdims=True) / (
        (u - ubar) ** 2).sum(axis=1, keepdims=True)
    intercept = vbar - slope * ubar
    return intercept, slope


def conformal_pvalue(u, v):
    """Full conformal p-value at the true target, absolute OLS residuals."""
    a, b = ols(u, v)                      # fit to all n+1 points
    scores = np.abs(v - (a + b * u))
    return (scores >= scores[:, -1:]).mean(axis=1)


def normal_theory_stat(u, v):
    """|V_{n+1} - fitted value| / prediction standard error, fit on n points."""
    u_obs, v_obs = u[:, :-1], v[:, :-1]
    u_new, v_new = u[:, -1], v[:, -1]
    a, b = ols(u_obs, v_obs)
    a, b = a[:, 0], b[:, 0]
    resid = v_obs - (a[:, None] + b[:, None] * u_obs)
    s = np.sqrt((resid ** 2).sum(axis=1) / (N - 2))
    ubar = u_obs.mean(axis=1)
    sxx = ((u_obs - ubar[:, None]) ** 2).sum(axis=1)
    s_pred = s * np.sqrt(1.0 + 1.0 / N + (u_new - ubar) ** 2 / sxx)
    return np.abs(v_new - (a + b * u_new)) / s_pred


def coverage(u, v):
    """Coverage of both methods at each level in LEVELS."""
    p = conformal_pvalue(u, v)
    t = normal_theory_stat(u, v)
    out = {}
    for level in LEVELS:
        eps = 1.0 - level
        q = stats.t.ppf(1.0 - eps / 2.0, df=N - 2)
        out[level] = ((p > eps).mean(), (t < q).mean())
    return out


def theoretical_conformal(level):
    """Exact conformal coverage with distinct scores (Proposition 3.10)."""
    eps = 1.0 - level
    return 1.0 - np.floor(eps * (N + 1) + 1e-12) / (N + 1)


def mc_se(p):
    return np.sqrt(p * (1.0 - p) / R)


def main():
    rng = np.random.default_rng(SEED)
    kinds = ["normal", "t3", "hetero"]

    # Experiment 1: marginal coverage, new covariate drawn at random.
    # "CP (theory)" is the exact coverage of Proposition 3.10, computed from
    # the formula; "CP (simulated)" is the Monte Carlo estimate.
    marginal = {}
    print(f"Marginal coverage (%), n = {N}, R = {R}")
    print(f"{'noise':8s} {'level':>6s} {'CP (theory)':>12s} "
          f"{'CP (simulated)':>15s} {'NT':>7s}")
    for kind in kinds:
        u, v = simulate(kind, rng)
        marginal[kind] = coverage(u, v)
        for level in LEVELS:
            cp, nt = marginal[kind][level]
            print(f"{kind:8s} {100*level:6.0f} "
                  f"{100*theoretical_conformal(level):12.2f} "
                  f"{100*cp:15.2f} {100*nt:7.2f}")
    print(f"Monte Carlo standard error at 90%: "
          f"{100*mc_se(0.9):.2f} percentage points\n")

    # Experiment 2: coverage with the new covariate fixed at u. The last
    # row repeats the marginal coverage from experiment 1, which averages
    # the conditional coverage over the distribution of the new covariate.
    level = 0.90
    conditional = {kind: {} for kind in kinds}
    print(f"Coverage (%) at level {100*level:.0f}%, conditional on "
          f"U_(n+1) = u, and marginal")
    print(f"{'noise':8s} {'u':>8s} {'CP':>7s} {'NT':>7s}")
    for kind in kinds:
        for u_new in U_GRID:
            u, v = simulate(kind, rng, u_new=u_new)
            conditional[kind][u_new] = coverage(u, v)[level]
            cp, nt = conditional[kind][u_new]
            print(f"{kind:8s} {u_new:8.1f} {100*cp:7.2f} {100*nt:7.2f}")
        cp, nt = marginal[kind][level]
        print(f"{kind:8s} {'marginal':>8s} {100*cp:7.2f} {100*nt:7.2f}")

    # LaTeX table bodies, to be pasted between \midrule and \bottomrule.
    names = {"normal": "Normal", "t3": "$t_3$", "hetero": "Heteroscedastic"}
    print("\n% LaTeX rows for the marginal coverage table")
    for kind in kinds:
        for j, lev in enumerate(LEVELS):
            cp, nt = marginal[kind][lev]
            label = names[kind] if j == 0 else ""
            print(f"    {label} & {100*lev:.0f} & "
                  f"{100*theoretical_conformal(lev):.2f} & "
                  f"{100*cp:.2f} & {100*nt:.2f} \\\\")
        if kind != kinds[-1]:
            print("    \\midrule")

    print("\n% LaTeX rows for the conditional coverage table")
    for u_new in U_GRID:
        cells = " & ".join(f"{100*conditional[k][u_new][0]:.2f} & "
                           f"{100*conditional[k][u_new][1]:.2f}"
                           for k in kinds)
        print(f"    {u_new:.1f} & {cells} \\\\")
    print("    \\midrule")
    cells = " & ".join(f"{100*marginal[k][level][0]:.2f} & "
                       f"{100*marginal[k][level][1]:.2f}" for k in kinds)
    print(f"    Marginal & {cells} \\\\")


if __name__ == "__main__":
    main()
