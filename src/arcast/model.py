"""Payment-timing model.

Each invoice's days-to-pay T is modelled as log T = f(x) + sigma * Z with Z standard normal
(an accelerated-failure-time survival model, XGBoost `survival:aft`). Invoices still open at
the as-of date are right-censored: we only know T > age. That lets the model learn from open
invoices instead of discarding them, which matters because the slowest payers are the ones
most likely to still be open.

Customer-history features are computed with a compiled Numba kernel and only ever look at
payments that had happened before the cutoff, so backtests do not see the future.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import xgboost as xgb
from numba import njit

FEATURES = [
    "log_amount",
    "terms_days",
    "invoice_month",
    "is_services",
    "segment",
    "country",
    "hist_n",
    "hist_mean_late",
    "hist_sd_late",
    "hist_share_30",
    "recent_mean_late",
    "trend_late",
    "open_overdue_n",
    "max_overdue_days",
    "tenure_days",
    "days_since_last_payment",
]
CATEGORICAL = ["segment", "country", "invoice_month"]
SCALE_GRID = [0.25, 0.35, 0.5, 0.7, 1.0]
DISTRIBUTIONS = {"normal": 0, "logistic": 1}  # codes match arcast.stats
HALF_LIFE_DAYS = 365.0
EPOCH = np.datetime64("1970-01-01", "D")


def _days(s: pd.Series) -> np.ndarray:
    """Dates to int days since 1970; NaT becomes -1."""
    v = s.values.astype("datetime64[D]")
    out = (v - EPOCH).astype(np.int64)
    out[np.isnat(v)] = -1
    return out


@njit(cache=True)
def _customer_history(grp_start, inv_day, cutoff, paid_day, due_day, out):
    """For every invoice, summarise that customer's payment record up to its cutoff day.

    out columns: hist_n, hist_mean_late, hist_sd_late, hist_share_30, recent_mean_late,
    trend_late, open_overdue_n, max_overdue_days, tenure_days, days_since_last_payment
    """
    n_groups = grp_start.shape[0] - 1
    for g in range(n_groups):
        a, b = grp_start[g], grp_start[g + 1]
        first_day = inv_day[a]
        for j in range(a, b):
            if inv_day[j] < first_day:
                first_day = inv_day[j]
        for i in range(a, b):
            c = cutoff[i]
            n = 0
            s = 0.0
            ss = 0.0
            n30 = 0
            rn = 0
            rs = 0.0
            bn = 0
            bs = 0.0
            open_od = 0
            max_od = 0.0
            last_pay = -1
            for j in range(a, b):
                if j == i or inv_day[j] >= c:
                    continue
                pj = paid_day[j]
                if pj >= 0 and pj < c:
                    late = float(pj - due_day[j])
                    n += 1
                    s += late
                    ss += late * late
                    if late > 30.0:
                        n30 += 1
                    if pj >= c - 90:
                        rn += 1
                        rs += late
                    elif pj >= c - 455:
                        bn += 1
                        bs += late
                    if pj > last_pay:
                        last_pay = pj
                elif due_day[j] < c:
                    open_od += 1
                    od = float(c - due_day[j])
                    if od > max_od:
                        max_od = od
            if n > 0:
                mean = s / n
                out[i, 0] = n
                out[i, 1] = mean
                out[i, 2] = math.sqrt(max(ss / n - mean * mean, 0.0)) if n > 1 else np.nan
                out[i, 3] = n30 / n
            else:
                out[i, 0] = 0.0
                out[i, 1] = np.nan
                out[i, 2] = np.nan
                out[i, 3] = np.nan
            out[i, 4] = rs / rn if rn > 0 else np.nan
            out[i, 5] = (rs / rn - bs / bn) if (rn > 0 and bn > 0) else np.nan
            out[i, 6] = open_od
            out[i, 7] = max_od
            out[i, 8] = float(c - first_day) if c >= first_day else 0.0
            out[i, 9] = float(c - last_pay) if last_pay >= 0 else np.nan


def build_features(inv: pd.DataFrame, as_of: pd.Timestamp, categories: dict[str, list[str]]) -> pd.DataFrame:
    """Feature table for every row of `inv`.

    `inv` must have: customer_id, invoice_date, due_date, paid_known (paid date as known at
    as_of, NaT otherwise), amount_rpt, invoice_type, segment, country.
    """
    d = inv.reset_index(drop=True).copy()
    order = np.lexsort((_days(d["invoice_date"]), d["customer_id"].values))
    d = d.iloc[order].reset_index(drop=True)
    cust = d["customer_id"].values
    starts = np.flatnonzero(np.r_[True, cust[1:] != cust[:-1]])
    grp_start = np.r_[starts, len(d)].astype(np.int64)
    inv_day = _days(d["invoice_date"])
    as_of_day = int((np.datetime64(as_of.date(), "D") - EPOCH).astype(np.int64))
    cutoff = np.minimum(inv_day, as_of_day).astype(np.int64)
    hist = np.zeros((len(d), 10))
    _customer_history(grp_start, inv_day, cutoff, _days(d["paid_known"]), _days(d["due_date"]), hist)

    f = pd.DataFrame(index=d.index)
    f["log_amount"] = np.log(np.maximum(d["amount_rpt"].values, 1.0))
    f["terms_days"] = (d["due_date"] - d["invoice_date"]).dt.days.astype(float)
    d["invoice_month"] = d["invoice_date"].dt.month.astype(str).str.zfill(2)
    f["is_services"] = d["invoice_type"].str.lower().str.contains("service").astype(float)
    for c in CATEGORICAL:
        cats = categories.get(c) or [f"{m:02d}" for m in range(1, 13)]
        f[c] = pd.Categorical(d[c].values, categories=cats)
    cols = [
        "hist_n", "hist_mean_late", "hist_sd_late", "hist_share_30", "recent_mean_late",
        "trend_late", "open_overdue_n", "max_overdue_days", "tenure_days", "days_since_last_payment",
    ]
    for k, c in enumerate(cols):
        f[c] = hist[:, k]
    # Cap the features that otherwise grow with calendar time. Uncapped, they let the model pick
    # out the newest invoices (which are mostly still unpaid, i.e. censored) and push their
    # predicted payment times up with nothing to pull them back.
    f["tenure_days"] = np.minimum(f["tenure_days"], 365.0)
    f["hist_n"] = np.minimum(f["hist_n"], 12.0)
    f["_row"] = d["_row"].values
    return f.sort_values("_row").set_index("_row")[FEATURES]


@dataclass
class PaymentModel:
    booster: xgb.Booster
    sigma: float
    dist_name: str
    dist: int
    tau: float
    best_rounds: int
    validation: dict
    importance: dict[str, float] = field(default_factory=dict)

    def predict_mu(self, X: pd.DataFrame) -> np.ndarray:
        dm = xgb.DMatrix(X, enable_categorical=True)
        return self.booster.predict(dm, output_margin=True).astype(np.float64)


def _params(sigma: float, dist: str) -> dict:
    return {
        "objective": "survival:aft",
        "eval_metric": "aft-nloglik",
        "aft_loss_distribution": dist,
        "aft_loss_distribution_scale": sigma,
        "tree_method": "hist",
        "max_depth": 4,
        "learning_rate": 0.05,
        "min_child_weight": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "lambda": 1.0,
        "max_cat_to_onehot": 16,
        "nthread": 1,  # single thread keeps results bit-for-bit repeatable
        "seed": 0,
        "verbosity": 0,
    }


def _dmatrix(X, lower, upper, w) -> xgb.DMatrix:
    dm = xgb.DMatrix(X, enable_categorical=True, weight=w)
    dm.set_float_info("label_lower_bound", lower)
    dm.set_float_info("label_upper_bound", upper)
    return dm


def train(X: pd.DataFrame, lower: np.ndarray, upper: np.ndarray, inv_dates: pd.Series, as_of: pd.Timestamp) -> PaymentModel:
    """Pick the noise scale on a time-ordered validation split, then refit on everything."""
    age_days = (as_of - inv_dates).dt.days.values.astype(float)
    w = np.power(0.5, age_days / HALF_LIFE_DAYS)
    order = np.argsort(inv_dates.values, kind="stable")
    n_val = max(int(len(order) * 0.2), 1)
    tr, va = order[:-n_val], order[-n_val:]
    d_tr = _dmatrix(X.iloc[tr], lower[tr], upper[tr], w[tr])
    d_va = _dmatrix(X.iloc[va], lower[va], upper[va], w[va])

    results = []
    for dist in DISTRIBUTIONS:
        for s in SCALE_GRID:
            b = xgb.train(
                _params(s, dist), d_tr, num_boost_round=1500, evals=[(d_va, "val")],
                early_stopping_rounds=60, verbose_eval=False,
            )
            results.append((round(float(b.best_score), 6), dist, s, b.best_iteration + 1, b))
    best_score, dist, sigma, rounds, b_val = min(results, key=lambda r: (r[0], r[1], r[2]))

    # how good is the chosen model on validation invoices that were actually paid?
    mu_va = b_val.predict(d_va, output_margin=True, iteration_range=(0, rounds))
    paid_va = np.isfinite(upper[va])
    med_err = float(np.median(np.abs(np.exp(mu_va[paid_va]) - lower[va][paid_va]))) if paid_va.any() else float("nan")
    baseline = float(np.median(np.abs(np.median(lower[tr][np.isfinite(upper[tr])]) - lower[va][paid_va]))) if paid_va.any() else float("nan")

    d_all = _dmatrix(X, lower, upper, w)
    booster = xgb.train(_params(sigma, dist), d_all, num_boost_round=rounds, verbose_eval=False)
    tau = _common_shock(booster, X, lower, upper, inv_dates, as_of)
    gain = booster.get_score(importance_type="total_gain")
    tot = sum(gain.values()) or 1.0
    importance = {k: round(v / tot, 4) for k, v in sorted(gain.items(), key=lambda kv: -kv[1])}
    validation = {
        "grid_val_nloglik": {f"{r[1]}@{r[2]}": round(r[0], 5) for r in results},
        "chosen_distribution": dist,
        "chosen_sigma": sigma,
        "monthly_timing_shock_tau": round(tau, 4),
        "boost_rounds": rounds,
        "val_nloglik": round(float(best_score), 5),
        "val_paid_invoices": int(paid_va.sum()),
        "val_median_abs_error_days": round(med_err, 2),
        "naive_median_abs_error_days": round(baseline, 2),
        "train_rows": int(len(X)),
        "censored_rows": int((~np.isfinite(upper)).sum()),
    }
    return PaymentModel(
        booster=booster, sigma=float(sigma), dist_name=dist, dist=DISTRIBUTIONS[dist], tau=tau,
        best_rounds=rounds, validation=validation, importance=importance,
    )


def _common_shock(booster, X, lower, upper, inv_dates, as_of) -> float:
    """Estimate how much payment timing moves together from one invoice month to the next.

    Uses paid invoices old enough to be (nearly) fully resolved. The spread of each month's
    average residual, minus what sampling noise alone would give, is the shared shock.
    """
    mu = booster.predict(xgb.DMatrix(X, enable_categorical=True), output_margin=True)
    paid = np.isfinite(upper) & ((as_of - inv_dates).dt.days.values > 150)
    if paid.sum() < 100:
        return 0.0
    r = pd.DataFrame({"res": np.log(lower[paid]) - mu[paid], "m": inv_dates.values[paid].astype("datetime64[M]")})
    g = r.groupby("m")["res"].agg(["mean", "var", "count"])
    g = g[g["count"] >= 20]
    if len(g) < 6:
        return 0.0
    between = float(g["mean"].var(ddof=1) - (g["var"] / g["count"]).mean())
    return float(np.sqrt(max(between, 0.0)))
