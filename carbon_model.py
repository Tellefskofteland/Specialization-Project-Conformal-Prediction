"""Section 7.1: carbon data, indirect information and full conformal scores.

All strengths are in GPa. The Gamma prior uses the shape-rate convention.
The target group is excluded from every step of empirical Bayes fitting.
"""
import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar
from scipy.special import logsumexp
from numba import njit

from paths import DATA_DIR

LENGTHS = (20, 30, 40, 45, 50, 60, 65, 80)
METHODS = ("AD", "Weibull", "FAB")


def load_carbon_data(data_dir=DATA_DIR):
    """Load the eight original Excel workbooks, retaining specimen order."""
    from pathlib import Path
    data_dir = Path(data_dir)
    paths = [data_dir / f"Carbon {L} mm Results.xlsx" for L in LENGTHS]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing workbooks in {data_dir}: " + ", ".join(missing))
    groups = []
    for L, path in zip(LENGTHS, paths):
        df = pd.read_excel(path, header=4)
        df.columns = df.columns.str.replace(r"\s+", " ", regex=True).str.strip()
        df = df.loc[df["Specimen"].astype(str).str.fullmatch(r"T\d+_S\d+"),
                    ["Specimen", "Max stress [MPa]"]].copy()
        df = df.rename(columns={"Specimen": "specimen", "Max stress [MPa]": "strength"})
        df["strength"] /= 1000
        df["length"] = L
        groups.append(df)
    df = pd.concat(groups, ignore_index=True)
    if not np.isfinite(df["strength"]).all() or (df["strength"] <= 0).any():
        raise ValueError("All strengths must be positive and finite.")
    return df


def fit_weakest_link(df, target_length, L0=50.):
    """Joint profile MLE under weakest-link model, excluding target group."""
    w = df.loc[df['length'] != target_length]
    log_y = np.log(w['strength'].to_numpy(dtype=float))
    log_r = np.log(w['length'].to_numpy(dtype=float) / L0)
    N = len(log_y)
    def derivative(m):
        q = log_r + m * log_y
        weights = np.exp(q - logsumexp(q))
        return 1/m + log_y.mean() - np.dot(weights, log_y)
    hi = 1.
    while derivative(hi) > 0:
        hi *= 2
        if hi > 1e6:
            raise ValueError('No finite shape estimate found')
    m = brentq(derivative, 1e-8, hi)
    log_theta = np.log(N) - logsumexp(log_r + m * log_y)
    theta = np.exp(log_theta)
    r = target_length / L0
    return {'m': m, 'theta_mean': theta, 'r': r, 'L0': L0,
            'implied_scale': np.exp(-(np.log(r)+log_theta)/m), 'N_indirect': N}


def fit_gamma_hyperparameters(N, S):

    N = np.asarray(N, dtype=int)
    S = np.asarray(S, dtype=float)

    # Common-rate MLE, used for numerical scaling
    theta_pool = N.sum() / S.sum()
    H = theta_pool * S

    lo = np.min(N / H)
    hi = np.max(N / H)

    k = np.arange(N.max())
    counts = (k[None, :] < N[:, None]).sum(axis=0)

    def profile(q):

        # Limiting model: a -> infinity
        if q == 0:
            return -H.sum(), 1.0

        # Profile likelihood equation for prior mean
        def equation(u):
            return np.sum(
                (N - u * H) / (1 + q * u * H)
            )

        if hi - lo > 1e-12:
            u = brentq(equation, lo, hi)
        else:
            u = (lo + hi) / 2

        # Numerically stable marginal log-likelihood
        ll = (
            np.dot(counts, np.log1p(q * k))
            + np.sum(
                N * np.log(u)
                - (1 / q + N) * np.log1p(q * u * H)
            )
        )

        return ll, u

    # Search over q = 1/a
    log_q_grid = np.linspace(-np.log(1e6), -np.log(1e-3), 301)

    values = np.array([
        profile(np.exp(log_q))[0]
        for log_q in log_q_grid
    ])

    i = np.argmax(values)

    # Refine the optimum
    if 0 < i < len(log_q_grid) - 1:

        result = minimize_scalar(
            lambda log_q: -profile(np.exp(log_q))[0],
            bounds=(
                log_q_grid[i - 1],
                log_q_grid[i + 1]
            ),
            method="bounded"
        )

        q = np.exp(result.x)
        status = "Finite estimate"

    else:
        q = np.exp(log_q_grid[i])
        status = "Search boundary"

    ll, u = profile(q)

    # Compare with zero between-group variance
    ll_zero, _ = profile(0)

    if ll <= ll_zero + 1e-8:
        q = 1e-6
        ll, u = profile(q)
        status = "Upper shape cap (near point mass)"

    theta_mean = u * theta_pool

    a = 1 / q if q > 0 else np.inf
    b = a / theta_mean if q > 0 else np.inf

    return {
        "a": a,
        "b": b,
        "theta_mean": theta_mean,
        "theta_std": theta_mean * np.sqrt(q),
        "prior_cv": np.sqrt(q),
        "loglik_gain": ll - ll_zero,
        "status": status,
        "at_boundary": bool(q <= 1.01e-6 or q >= 990)
    }


def fit_indirect_eb(df, target_length, L0=50.):
    base = fit_weakest_link(df, target_length, L0)
    external = df.loc[df["length"] != target_length]
    m = base["m"]
    rows = []
    for L, group in external.groupby("length"):
        z = group["strength"].to_numpy(dtype=float)
        S = (L / L0) * np.sum(z**m)
        rows.append({"length": L, "n": len(z), "S": S, "psi_mle": len(z)/S})
    group_stats = pd.DataFrame(rows)
    prior = fit_gamma_hyperparameters(group_stats["n"], group_stats["S"])
    prior.update(m=m, r=target_length/L0, L0=L0,
                 N_indirect=len(external), relative_sd=prior["prior_cv"])
    return prior, group_stats


def fit_all_priors(df):
    """One empirical Bayes prior per target length, held fixed in experiments."""
    return {L: fit_indirect_eb(df, L)[0] for L in sorted(df["length"].unique())}


@njit
def _root_shape(logz, skip, initial):
    """Safeguarded Newton on profile score for ordinary two-parameter Weibull."""
    N = len(logz) - (1 if skip >= 0 else 0)
    shift = -np.inf
    mean = 0.
    for j in range(len(logz)):
        if j != skip:
            shift = max(shift, logz[j])
            mean += logz[j]
    mean = mean/N - shift
    if mean >= 0:
        raise ValueError('Constant reference sample')
    lo = 0.
    hi = np.inf
    m = max(initial, 1e-8)
    for _ in range(100):
        s0, s1, s2 = 0., 0., 0.
        for j in range(len(logz)):
            if j != skip:
                a = logz[j] - shift
                w = np.exp(m*a)
                s0 += w
                s1 += w*a
                s2 += w*a*a
        avg = s1/s0
        g = 1/m + mean - avg
        if abs(g) < 1e-12:
            return m, shift + np.log(s0/N)/m
        gp = -1/(m*m) - max(0., s2/s0 - avg*avg)
        if g > 0:
            lo = m
        else:
            hi = m
        new = m - g/gp
        if new <= lo or new >= hi or not np.isfinite(new):
            new = (lo+hi)/2 if np.isfinite(hi) else 2*m
        m = new
    raise ValueError('Weibull shape solver did not converge')


@njit
def _weibull_nll(log_y, m, log_scale):
    r = log_y-log_scale
    return -np.log(m)+log_scale-(m-1)*r+np.exp(m*r)


@njit
def _ad_weibull_curves(x, candidates):
    """AD and free-shape Weibull full CP."""
    n = len(x)
    N = n+1
    z = np.empty(N)
    z[:n] = x
    logz = np.empty(N)
    logz[:n] = np.log(x)
    m0, loglam0 = _root_shape(logz[:n], -1, 5.)
    out = np.empty((len(candidates), 2))
    for k in range(len(candidates)):
        y = candidates[k]
        z[n] = y
        logz[n] = np.log(y)
        mean = np.mean(z)
        # AD leave-one-out scores proportional to abs(z - mean(z)).
        ad_target = abs(y-mean)
        ad_count = 0
        for i in range(N):
            if abs(z[i]-mean) >= ad_target-1e-12:
                ad_count += 1
        out[k,0] = ad_count/N
        # Candidate score uses x alone, so reuse its MLE.
        target = _weibull_nll(logz[n], m0, loglam0)
        m_full, _ = _root_shape(logz, -1, m0)
        count = 1
        for i in range(n):
            m, lam = _root_shape(logz, i, m_full)
            s = _weibull_nll(logz[i], m, lam)
            if s >= target-1e-12:
                count += 1
        out[k,1] = count/N
    return out


def carbon_pvalues(x, candidates, prior):
    """Ordinary full conformal p-values for AD, Weibull and FAB.

    The Weibull shape and scale are fitted separately on each leave-one-out
    reference sample. FAB uses the Gamma prior from other length groups.
    The 1e-12 tie tolerance is inherited from the original implementation.
    """
    x = np.asarray(x, dtype=float)
    y = np.atleast_1d(candidates).astype(float)
    if len(x) < 3 or not np.isfinite(x).all() or not np.isfinite(y).all() or min(x.min(), y.min()) <= 0:
        raise ValueError("Require positive finite observations and candidates")
    base = _ad_weibull_curves(x, y)
    n = len(x)
    m, r, a, b = (prior[k] for k in ("m", "r", "a", "b"))
    z = np.column_stack((np.broadcast_to(x, (len(y), n)), y))
    v = r * z**m
    vx = r * x**m
    sx = vx.sum()
    S = np.column_stack(((sx-vx)[None, :] + v[:, -1, None], np.full(len(y), sx)))
    A = a + n
    B = b + S
    log_density = np.log(m*r) + (m-1)*np.log(z) + np.log(A) - np.log(B) - (A+1)*np.log1p(v/B)
    p_fab = np.mean(log_density <= log_density[:, -1:] + 1e-12, axis=1)
    return {"AD": base[:, 0], "Weibull": base[:, 1], "FAB": p_fab}
