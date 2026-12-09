import datetime as dt
import math

import numpy as np

from arcast.simulate import next_business_day_table, simulate
from arcast.stats import conditional_prob_paid_by, conditional_quantile, norm_ppf


def test_norm_ppf_accuracy():
    for p, z in [(0.5, 0.0), (0.975, 1.959963984540054), (0.001, -3.090232306167813), (0.9999, 3.719016485455709)]:
        assert abs(norm_ppf(p) - z) < 1e-9


def test_quantile_and_probability_agree():
    mu = np.array([math.log(40.0), math.log(60.0)])
    age = np.array([0.0, 50.0])
    for dist in (0, 1):
        q = conditional_quantile(mu, 0.5, dist, age, np.array([0.7, 0.7]))
        p = conditional_prob_paid_by(mu, 0.5, dist, age, q)
        assert np.allclose(p, 0.7, atol=1e-9)
        assert q[1] > 50.0  # conditioned on still being open at day 50


def test_business_day_table_skips_weekends_and_holidays():
    as_of = dt.date(2026, 6, 30)  # Tuesday
    hol = {"CA": {dt.date(2026, 7, 1)}}  # Canada Day, Wednesday
    t = next_business_day_table(["CA", "US"], hol, as_of, 14)
    assert t[0, 1] == 2  # Wed holiday -> Thu
    assert t[1, 1] == 1
    assert t[1, 4] == 6  # Sat -> Mon


def test_simulation_matches_analytic_expectation():
    """Expected receipts in the window equal amount x P(paid within the window)."""
    n = 50
    rng = np.random.default_rng(1)
    mu = np.log(rng.uniform(20, 80, n))
    age = rng.uniform(0, 60, n)
    off = -age.astype(np.int64)
    amt = rng.uniform(100, 1000, n)
    nbd = np.arange(92, dtype=np.int64)[None, :]  # no weekends: every day is a business day
    sims = simulate(mu, 0.5, 0, 0.0, age, off, amt, np.zeros(n, np.int64), nbd, 13, 20000, seed=3, shock_seed=4)
    days_left = 91 + np.floor(age)  # paid by day 91 after as-of
    p = conditional_prob_paid_by(mu, 0.5, 0, age, days_left)
    assert abs(sims.sum(axis=1).mean() / (amt * p).sum() - 1) < 0.01


def test_simulation_does_not_depend_on_thread_count():
    import numba

    mu = np.log(np.array([30.0, 45.0, 60.0]))
    args = (mu, 0.5, 0, 0.05, np.zeros(3), np.array([1, 5, 10]), np.ones(3), np.zeros(3, np.int64), np.arange(92)[None, :], 13, 3000)
    a = simulate(*args, seed=9, shock_seed=10)
    before = numba.get_num_threads()
    numba.set_num_threads(1)
    try:
        b = simulate(*args, seed=9, shock_seed=10)
    finally:
        numba.set_num_threads(before)
    assert np.array_equal(a, b)
