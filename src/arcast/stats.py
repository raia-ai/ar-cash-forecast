"""Normal-distribution helpers compiled with Numba, used by the model and the simulation."""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

SQRT2 = math.sqrt(2.0)


@njit(cache=True, fastmath=False)
def norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / SQRT2)


@njit(cache=True, fastmath=False)
def norm_ppf(p: float) -> float:
    """Inverse standard-normal CDF (Acklam's approximation plus one Halley refinement step)."""
    if p <= 0.0:
        return -np.inf
    if p >= 1.0:
        return np.inf
    a1, a2, a3 = -3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02
    a4, a5, a6 = 1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00
    b1, b2, b3 = -5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02
    b4, b5 = 6.680131188771972e01, -1.328068155288572e01
    c1, c2, c3 = -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00
    c4, c5, c6 = -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00
    d1, d2, d3, d4 = 7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00
    plow = 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        x = (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0)
    elif p <= 1.0 - plow:
        q = p - 0.5
        r = q * q
        x = (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q / (
            ((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        x = -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0)
    e = norm_cdf(x) - p
    u = e * math.sqrt(2.0 * math.pi) * math.exp(x * x / 2.0)
    return x - u / (1.0 + x * u / 2.0)


# Distribution codes shared with the model: 0 = normal, 1 = logistic.
NORMAL = 0
LOGISTIC = 1


@njit(cache=True)
def dist_cdf(z: float, dist: int) -> float:
    if dist == LOGISTIC:
        if z < -700.0:
            return 0.0
        return 1.0 / (1.0 + math.exp(-z))
    return norm_cdf(z)


@njit(cache=True)
def dist_ppf(p: float, dist: int) -> float:
    if dist == LOGISTIC:
        if p <= 0.0:
            return -np.inf
        if p >= 1.0:
            return np.inf
        return math.log(p / (1.0 - p))
    return norm_ppf(p)


@njit(cache=True, parallel=True)
def conditional_quantile(mu: np.ndarray, sigma: float, dist: int, age: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Days to pay at quantile q for log T = mu + sigma*Z, given T > age (age 0 = unconditional)."""
    n = mu.shape[0]
    out = np.empty(n)
    for i in prange(n):
        pa = dist_cdf((math.log(age[i]) - mu[i]) / sigma, dist) if age[i] > 0 else 0.0
        u = pa + q[i] * (1.0 - pa)
        if u >= 1.0 - 1e-12:
            out[i] = np.inf
        else:
            out[i] = math.exp(mu[i] + sigma * dist_ppf(u, dist))
    return out


@njit(cache=True, parallel=True)
def conditional_prob_paid_by(mu: np.ndarray, sigma: float, dist: int, age: np.ndarray, t: np.ndarray) -> np.ndarray:
    """P(T <= t | T > age) for log T = mu + sigma*Z."""
    n = mu.shape[0]
    out = np.empty(n)
    for i in prange(n):
        pa = dist_cdf((math.log(age[i]) - mu[i]) / sigma, dist) if age[i] > 0 else 0.0
        if t[i] <= age[i]:
            out[i] = 0.0
            continue
        pt = dist_cdf((math.log(t[i]) - mu[i]) / sigma, dist)
        out[i] = 0.0 if pa >= 1.0 else (pt - pa) / (1.0 - pa)
    return out
