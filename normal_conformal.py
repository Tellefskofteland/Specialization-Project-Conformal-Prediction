"""Full conformal scores and prediction regions for the normal examples.

The univariate AD and FAB procedures use leave-one-out means. In the
regression example, the score is the absolute residual from the OLS fit
on the entire augmented sample (not a leave-one-out OLS fit).
"""
import numpy as np
from scipy.stats import t as student_t


def comparison_intervals(x, mu0=0.0, tau2=np.inf):
    """
    Intervals in y where each training observation has
    a nonconformity score >= the candidate's score.

    x can have shape (n,) or (M, n).
    tau2=np.inf gives absolute deviation (AD).
    """
    x = np.asarray(x, dtype=float)
    n = x.shape[-1]
    m = n + 1
    if n < 2 and np.isinf(tau2):
        raise ValueError("The AD interval formula requires n >= 2")

    q = 0.0 if np.isinf(tau2) else 1.0 / tau2
    S = np.sum(x, axis=-1, keepdims=True)

    other = (
        2.0 * (S + q * mu0) - (m + q) * x
    ) / (m + q - 2.0)

    lower = np.minimum(x, other)
    upper = np.maximum(x, other)

    return lower, upper


def prediction_interval(x, mu0=0.0, tau2=np.inf, eps=0.10):
    """
    Exact full conformal interval endpoints.

    Supports a single dataset (n,) or
    multiple datasets (M, n).
    """
    x = np.asarray(x, dtype=float)
    n = x.shape[-1]

    k = int(np.floor((n + 1) * eps + 1e-12))

    if k == 0:
        shape = x.shape[:-1]
        return (
            np.full(shape, -np.inf),
            np.full(shape, np.inf)
        )

    lower, upper = comparison_intervals(x, mu0, tau2)

    left = np.partition(
        lower, k - 1, axis=-1
    )[..., k - 1]

    right = np.partition(
        upper, n - k, axis=-1
    )[..., n - k]

    return left, right


def univariate_cp_pvalues(z_train, candidates):
    n = len(z_train)
    candidates = np.asarray(candidates)

    candidate_scores = np.abs(candidates - z_train.mean())

    reference_means = (
        z_train.sum() - z_train[:, None] + candidates[None, :]
    ) / n

    train_scores = np.abs(z_train[:, None] - reference_means)

    return (
        1 + np.sum(train_scores >= candidate_scores[None, :], axis=0)
    ) / (n + 1)


def univariate_normal_pvalues(z_train, candidates):
    n = len(z_train)
    mean = z_train.mean()
    s = z_train.std(ddof=1)

    t_abs = np.abs(candidates - mean) / (
        s * np.sqrt(1 + 1/n)
    )

    return 2 * student_t.sf(t_abs, df=n - 1)


def design(u):
    return np.column_stack((np.ones_like(u), u))


def full_cp_pvalues(u_train, v_train, u_test, candidates):
    candidates = np.atleast_1d(np.asarray(candidates, dtype=float))

    u_all = np.r_[u_train, u_test]
    D = design(u_all)

    H = D @ np.linalg.solve(D.T @ D, D.T)
    M = np.eye(len(u_all)) - H

    base = M @ np.r_[v_train, 0.0]
    slope = M[:, -1]

    residuals = np.abs(
        base[:, None] + slope[:, None] * candidates[None, :]
    )

    return np.mean(
        residuals >= residuals[-1, :], axis=0
    )


def normal_theory_pvalues(u_train, v_train, u_test, candidates):
    candidates = np.asarray(candidates, dtype=float)

    D = design(u_train)
    beta_hat = np.linalg.lstsq(D, v_train, rcond=None)[0]

    df = len(v_train) - D.shape[1]
    residuals = v_train - D @ beta_hat
    s = np.sqrt(np.dot(residuals, residuals) / df)

    d_test = np.array([1.0, u_test])
    h_test = d_test @ np.linalg.solve(D.T @ D, d_test)

    t_abs = (
        np.abs(candidates - d_test @ beta_hat)
        / (s * np.sqrt(1 + h_test))
    )

    return 2 * student_t.sf(t_abs, df=df)
