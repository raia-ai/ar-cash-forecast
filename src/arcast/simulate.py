"""Monte Carlo simulation of weekly cash receipts.

For each simulation and each invoice we draw a payment time from the model's distribution,
conditioned on the invoice still being unpaid at the as-of date, move it to the next business
day in the customer's country, and add the amount to that week. Each simulation also draws one
shared timing shock that moves every invoice a little earlier or later together. Uniform random numbers are
drawn up front with NumPy's PCG64 generator, block by block, so results are identical however
many CPU threads Numba uses.
"""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
from numba import njit, prange

from .stats import dist_cdf, dist_ppf


def next_business_day_table(countries: list[str], holidays: dict[str, set[dt.date]], as_of: dt.date, n_days: int) -> np.ndarray:
    """table[c, k] = offset (days after as_of) of the first business day on or after offset k."""
    table = np.zeros((max(len(countries), 1), n_days + 1), dtype=np.int64)
    for ci, cc in enumerate(countries):
        hol = holidays.get(cc, set())
        nxt = n_days + 10
        for k in range(n_days + 10, -1, -1):
            d = as_of + dt.timedelta(days=k)
            if d.weekday() < 5 and d not in hol:
                nxt = k
            if k <= n_days:
                table[ci, k] = nxt
    return table


@njit(cache=True, parallel=True)
def _simulate_block(mu, sigma, dist, shock, vol, age, inv_offset, amount, p_issue, vol_flag, country_idx, nbd, U, V, n_weeks, out):
    n_sims, n_inv = U.shape
    max_off = nbd.shape[1] - 1
    horizon = n_weeks * 7
    for s in prange(n_sims):
        g = shock[s]
        for i in range(n_inv):
            if V[s, i] >= p_issue[i]:
                continue  # this projected invoice is not issued in this scenario
            m = mu[i] + g
            if age[i] > 0.0:
                pa = dist_cdf((math.log(age[i]) - m) / sigma, dist)
            else:
                pa = 0.0
            u = pa + U[s, i] * (1.0 - pa)
            if u >= 1.0 - 1e-12:
                continue
            t = math.exp(m + sigma * dist_ppf(u, dist))
            off = inv_offset[i] + int(math.ceil(t))
            if off < 1:
                off = 1
            if off > max_off:
                continue
            off = nbd[country_idx[i], off]
            if off > horizon:
                continue
            if vol_flag[i]:
                out[s, (off - 1) // 7] += amount[i] * vol[s]
            else:
                out[s, (off - 1) // 7] += amount[i]


def simulate(
    mu: np.ndarray,
    sigma: float,
    dist: int,
    tau: float,
    age: np.ndarray,
    inv_offset: np.ndarray,
    amount: np.ndarray,
    country_idx: np.ndarray,
    nbd: np.ndarray,
    n_weeks: int,
    n_sims: int,
    seed: int,
    shock_seed: int,
    p_issue: np.ndarray | None = None,
    vol_flag: np.ndarray | None = None,
    vol_tau: float = 0.0,
    block: int = 1000,
) -> np.ndarray:
    """Return an (n_sims, n_weeks) array of simulated receipts per week.

    `tau` is the spread of a timing shock shared by every invoice within one simulation
    (a slow month for everyone), which keeps the range for the total realistic.
    `shock_seed` lets several simulate() calls share the same shocks so their results can be added.
    `p_issue` is the chance each invoice exists at all (1 for real invoices, the renewal rate for
    projected renewals).
    `vol_flag` marks invoices whose total volume is uncertain (projected one-off work and new
    customers); in each scenario their amounts are scaled together by a lognormal factor with
    spread `vol_tau` and mean 1.
    """
    if p_issue is None:
        p_issue = np.ones(len(mu))
    if vol_flag is None:
        vol_flag = np.zeros(len(mu), dtype=np.bool_)
    rng = np.random.default_rng(seed)
    shock_rng = np.random.default_rng(shock_seed)
    shocks = shock_rng.standard_normal(n_sims) * tau
    vols = np.exp(shock_rng.standard_normal(n_sims) * vol_tau - vol_tau**2 / 2)
    out = np.zeros((n_sims, n_weeks))
    for start in range(0, n_sims, block):
        k = min(block, n_sims - start)
        U = rng.random((k, len(mu)))
        V = rng.random((k, len(mu)))
        _simulate_block(
            mu.astype(np.float64), float(sigma), int(dist), shocks[start : start + k], vols[start : start + k],
            age.astype(np.float64),
            inv_offset.astype(np.int64),
            amount.astype(np.float64), p_issue.astype(np.float64), vol_flag.astype(np.bool_),
            country_idx.astype(np.int64), nbd, U, V, n_weeks,
            out[start : start + k],
        )
    return out
