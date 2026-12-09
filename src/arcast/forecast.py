"""End-to-end pipeline: load -> convert currencies -> learn payment behaviour -> simulate -> report."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import __version__
from .external import get_fx, get_holidays
from .ingest import IngestError, data_hash, load_invoices
from .model import FEATURES, build_features, train
from .simulate import next_business_day_table, simulate
from .stats import conditional_prob_paid_by, conditional_quantile

SIGNATURE_SALT = "arcast-testbed-salt-v1"
RECURRING_HINTS = ("subscr", "recurr", "maint", "licen", "saas", "support", "renewal")


@dataclass
class RunConfig:
    input: str
    mode: str = "forecast"  # forecast | backtest
    as_of: dt.date | None = None
    currency: str = "USD"
    weeks: int = 13
    sims: int = 10_000
    seed: int = 7
    offline: bool = False
    include_recurring: bool = True
    top: int = 20


@dataclass
class RunResult:
    summary: dict
    weekly: pd.DataFrame
    priority: pd.DataFrame
    trends: pd.DataFrame
    aging: pd.DataFrame
    concentration: pd.DataFrame
    importance: dict
    ingest: dict
    notes: list[str] = field(default_factory=list)


# ------------------------------------------------------------------ helpers


def _shift_bd(d: dt.date, hol: set[dt.date]) -> dt.date:
    while d.weekday() >= 5 or d in hol:
        d += dt.timedelta(days=1)
    return d


def _cadence(g: pd.DataFrame) -> int | None:
    """Billing rhythm in months from a customer's subscription invoice dates, or None."""
    if len(g) < 2:
        return None
    med = float(g["invoice_date"].diff().dt.days.dropna().tail(6).median())
    return 1 if 26 <= med <= 35 else 3 if 84 <= med <= 98 else 12 if 350 <= med <= 380 else None


def _annual_renewal_rate(sub: pd.DataFrame, as_of: pd.Timestamp) -> tuple[float, int]:
    """Share of yearly subscription invoices that were followed by a renewal about 12 months later."""
    renewed = total = 0
    for _, g in sub.groupby("customer_id", sort=True):
        dates = g["invoice_date"].sort_values().tolist()
        for i, d in enumerate(dates):
            nxt = dates[i + 1] if i + 1 < len(dates) else None
            if nxt is not None and (nxt - d).days < 300:
                continue  # not an annual customer
            due_renewal = d + pd.DateOffset(months=12)
            if due_renewal + pd.Timedelta(days=45) > as_of:
                continue  # too early to know
            total += 1
            renewed += nxt is not None and abs((nxt - due_renewal).days) <= 45
    return (renewed / total, total) if total >= 10 else (0.9, total)


def _oneoff_volume_spread(known, rec_mask, first_inv, as_of, horizon_days) -> tuple[float, int]:
    """How far one-off and new-customer billings in a window drift from the same window a year earlier.

    Standard deviation of log(window / same window 52 weeks before) over windows ending every
    4 weeks. Falls back to 0.3 with too little history.
    """
    oneoff = known[~rec_mask | (known["invoice_date"] <= first_inv + pd.Timedelta(days=horizon_days))]
    s = oneoff.groupby("invoice_date")["amount"].sum()
    if s.empty:
        return 0.3, 0
    daily = s.reindex(pd.date_range(known["invoice_date"].min(), as_of), fill_value=0.0)
    roll = daily.rolling(horizon_days).sum()
    ratios = []
    end = as_of
    first_ok = known["invoice_date"].min() + pd.Timedelta(days=horizon_days + 364)
    while end >= first_ok:
        now, before = roll.get(end), roll.get(end - pd.Timedelta(weeks=52))
        if now and before and now > 0 and before > 0:
            ratios.append(np.log(now / before))
        end -= pd.Timedelta(weeks=4)
    if len(ratios) < 4:
        return 0.3, len(ratios)
    return float(np.std(ratios, ddof=1)), len(ratios)


def _mad(x: pd.Series) -> float:
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def customer_trends(known: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Which customers are paying later than they used to, compared with their peers.

    Invoices are grouped by when they fell due: the last 150 days (excluding the final 30, so
    each invoice has had a chance to be paid) against the 12 months before that. An invoice that
    is still open counts with its days overdue so far, so slow payers are not hidden just because
    their recent invoices are unpaid. The change is measured against the typical change across
    all customers, which takes out seasonal effects, and must be large relative to the customer's
    own usual variability. A customer is flagged when the peer-adjusted median rises by 15+ days.
    """
    k = known.copy()
    paid = k["paid_known"]
    k["days_late"] = np.where(paid.notna(), (paid - k["due_date"]).dt.days, (as_of - k["due_date"]).dt.days)
    d = lambda n: as_of - pd.Timedelta(days=n)  # noqa: E731
    rec = k[(k["due_date"] > d(150)) & (k["due_date"] <= d(30))]
    base = k[(k["due_date"] > d(515)) & (k["due_date"] <= d(150))]
    t = base.groupby("customer_id")["days_late"].agg(base_n="count", base_median_days_late="median", base_spread=_mad).join(
        rec.groupby("customer_id")["days_late"].agg(recent_n="count", recent_median_days_late="median", recent_open=lambda s: 0),
        how="inner",
    )
    open_recent = rec[rec["paid_known"].isna()].groupby("customer_id").size()
    t["recent_still_open"] = open_recent.reindex(t.index).fillna(0).astype(int)
    t = t.drop(columns="recent_open")
    t = t[(t["recent_n"] >= 3) & (t["base_n"] >= 3)]
    cols = ["customer_id", "customer_name", "segment", "country", "base_n", "base_median_days_late", "recent_n",
            "recent_median_days_late", "recent_still_open", "change_days", "change_vs_peers", "z", "slowing"]
    if t.empty:
        return pd.DataFrame(columns=cols)
    t["change_days"] = t["recent_median_days_late"] - t["base_median_days_late"]
    t["change_vs_peers"] = t["change_days"] - t["change_days"].median()
    t["z"] = t["change_vs_peers"] / np.maximum(t["base_spread"], 5.0) / np.sqrt(1 / t["recent_n"] + 1 / t["base_n"])
    t["slowing"] = (t["change_vs_peers"] >= 15) & (t["z"] >= 2.5)
    names = known.groupby("customer_id")[["customer_name", "segment", "country"]].last()
    t = t.join(names).reset_index()
    return t.sort_values(["slowing", "change_vs_peers"], ascending=[False, False])[cols].reset_index(drop=True)


def project_new_billings(known: pd.DataFrame, as_of: pd.Timestamp, horizon_days: int) -> tuple[pd.DataFrame, dict]:
    """Invoices expected to be issued during the forecast window, with the chance each is issued.

    * recurring: customers billed at a steady monthly, quarterly or yearly rhythm, whose next
      invoice is not overdue to be issued (which would suggest they left)
    * renewal: yearly customers with a single invoice so far, weighted by the renewal rate
      measured in the file
    * services and new customers: same window one year earlier (52 weeks, so weekdays line up),
      because one-off work and new logos are not predictable customer by customer
    """
    types = known["invoice_type"].str.lower()
    has_types = (types != "unknown").any()
    rec_mask = types.str.contains("|".join(RECURRING_HINTS)) if has_types else pd.Series(True, index=known.index)
    sub = known[rec_mask]
    end = as_of + pd.Timedelta(days=horizon_days)
    renewal_rate, renewal_obs = _annual_renewal_rate(sub, as_of)
    rows = []

    def add(last, d, amount, source, p, cust=None, inv_id=None, terms=None):
        rows.append(
            {
                "invoice_id": inv_id or f"PROJ-{last['customer_id']}-{d:%Y%m%d}",
                "customer_id": cust or last["customer_id"],
                "customer_name": last["customer_name"],
                "segment": last["segment"],
                "country": last["country"],
                "currency": last["currency"],
                "invoice_type": last["invoice_type"],
                "invoice_date": d,
                "due_date": d + (terms if terms is not None else last["due_date"] - last["invoice_date"]),
                "amount": float(amount),
                "paid_date": pd.NaT,
                "source": source,
                "p_issue": p,
            }
        )

    for cust, g in sub.groupby("customer_id", sort=True):
        g = g.sort_values("invoice_date")
        last = g.iloc[-1]
        months = _cadence(g)
        if months is None:
            # a single yearly invoice: expect a renewal 12 months on, if it falls in the window
            if len(g) == 1 and as_of - pd.Timedelta(days=400) <= last["invoice_date"]:
                d = last["invoice_date"] + pd.DateOffset(months=12)
                if as_of < d <= end:
                    add(last, d, last["amount"], "renewal", renewal_rate)
            continue
        gap_days = {1: 31, 3: 92, 12: 366}[months]
        if (as_of - last["invoice_date"]).days > gap_days * 1.5:
            continue
        amts = g["amount"].tail(3)
        if months != 12 and len(amts) >= 2 and amts.std(ddof=0) / amts.mean() > 0.15:
            continue
        d = last["invoice_date"]
        while True:
            d = d + pd.DateOffset(months=months)
            if d > end:
                break
            if d > as_of:
                add(last, d, last["amount"], "recurring" if months != 12 else "renewal", 1.0 if months != 12 else renewal_rate)

    # one-off work and brand-new customers: repeat the same window from 52 weeks earlier
    shift = pd.Timedelta(weeks=52)
    lo, hi = as_of - shift, end - shift
    first_inv = known.groupby("customer_id")["invoice_date"].transform("min")
    new_cust = (first_inv > lo) & (first_inv <= hi) & (known["invoice_date"] <= first_inv + pd.Timedelta(days=horizon_days))
    window = (known["invoice_date"] > lo) & (known["invoice_date"] <= hi)
    for _, r in known[window & new_cust].iterrows():
        d = r["invoice_date"] + shift
        add(r, d, r["amount"], "new_customers", 1.0, cust=f"NEW-{r['customer_id']}", inv_id=f"PROJ-NEW-{r['invoice_id']}")
    for _, r in known[window & ~rec_mask & ~new_cust].iterrows():
        d = r["invoice_date"] + shift
        add(r, d, r["amount"], "services", 1.0, inv_id=f"PROJ-SVC-{r['invoice_id']}")

    cols = list(known.columns) + ["source", "p_issue"]
    out = pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)
    vol_tau, vol_obs = _oneoff_volume_spread(known, rec_mask, first_inv, as_of, horizon_days)
    info = {
        "annual_renewal_rate": round(renewal_rate, 4),
        "annual_renewal_observations": renewal_obs,
        "oneoff_volume_spread": round(vol_tau, 4),
        "oneoff_volume_observations": vol_obs,
        "projected_by_source": out.groupby("source").size().to_dict() if len(out) else {},
    }
    return out, info


def _pct(a: np.ndarray, q: float) -> np.ndarray:
    return np.percentile(a, q, axis=0)


def _r(x: float, nd: int = 2) -> float:
    return float(round(float(x), nd))


# ------------------------------------------------------------------ main


def run(cfg: RunConfig, progress=lambda msg: None) -> RunResult:
    t0 = time.time()
    rpt = cfg.currency.upper()
    progress("Reading invoices")
    df, ing = load_invoices(cfg.input)
    data_end = max(df["invoice_date"].max(), df["paid_date"].max())
    horizon_days = cfg.weeks * 7

    if cfg.mode == "backtest":
        if cfg.as_of is None:
            raise IngestError("AS_OF_REQUIRED", "A backtest needs --as-of, e.g. --as-of 2026-06-30.")
        as_of = pd.Timestamp(cfg.as_of)
        if as_of + pd.Timedelta(days=horizon_days) > data_end:
            raise IngestError(
                "BACKTEST_WINDOW",
                f"The backtest window {as_of:%Y-%m-%d} + {cfg.weeks} weeks ends after the latest date in the file "
                f"({data_end:%Y-%m-%d}), so actual collections are incomplete. Use an earlier --as-of.",
            )
    else:
        as_of = pd.Timestamp(cfg.as_of) if cfg.as_of else data_end.normalize()
    if (as_of - df["invoice_date"].min()).days < 180:
        raise IngestError("TOO_LITTLE_HISTORY", "Need at least 6 months of invoice history before the as-of date.")

    known = df[df["invoice_date"] <= as_of].copy()
    known["paid_known"] = known["paid_date"].where(known["paid_date"] <= as_of)
    is_open = known["paid_known"].isna()
    if is_open.sum() == 0:
        raise IngestError("NO_OPEN_INVOICES", f"No invoices were open on {as_of:%Y-%m-%d}; nothing to forecast.")

    # ---- external data
    progress("Fetching exchange rates and public holidays")
    notes: list[str] = []
    fx, fx_notes = get_fx(set(df["currency"]) | {rpt}, df["invoice_date"].min().date(), as_of.date(), cfg.offline)
    notes += fx_notes
    countries = sorted(c for c in df["country"].unique() if c)
    years = range(df["invoice_date"].min().year, (as_of + pd.Timedelta(days=horizon_days + 30)).year + 1)
    holidays, hol_notes, hol_hash = get_holidays(set(countries), years, cfg.offline)
    notes += hol_notes

    known["amount_rpt"] = fx.convert(known["amount"], known["currency"], known["invoice_date"], rpt)
    spot = {c: fx.rate(c, rpt, as_of) for c in df["currency"].unique()}

    # ---- future subscription invoices
    if cfg.include_recurring:
        projected, proj_info = project_new_billings(known.drop(columns=["paid_known", "amount_rpt"]), as_of, horizon_days)
    else:
        projected, proj_info = pd.DataFrame(columns=list(known.columns) + ["source", "p_issue"]), {}
    if len(projected):
        projected["paid_known"] = pd.NaT
        projected["amount_rpt"] = projected["amount"] * projected["currency"].map(spot)

    # ---- features and model
    progress(f"Training payment model on {len(known):,} invoices")
    allrows = pd.concat([known.assign(_src="known"), projected.assign(_src="projected")], ignore_index=True)
    allrows["_row"] = np.arange(len(allrows))
    categories = {c: sorted(allrows[c].astype(str).unique()) for c in ("segment", "country")}
    for c in ("segment", "country"):
        allrows[c] = allrows[c].astype(str)
    X = build_features(allrows, as_of, categories)
    k_mask = (allrows["_src"] == "known").values
    kn = allrows[k_mask]
    paid_m = kn["paid_known"].notna().values
    dtp = (kn["paid_known"] - kn["invoice_date"]).dt.days.values.astype(float)
    age = (as_of - kn["invoice_date"]).dt.days.values.astype(float)
    lower = np.where(paid_m, np.maximum(dtp, 0.5), np.maximum(age, 0.5))
    upper = np.where(paid_m, np.maximum(dtp, 0.5), np.inf)
    model = train(X[k_mask], lower, upper, kn["invoice_date"], as_of)
    mu_all = model.predict_mu(X)

    # ---- simulation inputs
    open_rows = allrows[k_mask & allrows["paid_known"].isna().values]
    proj_rows = allrows[~k_mask]
    c_index = {c: i for i, c in enumerate(countries)}
    nbd = next_business_day_table(countries, holidays, as_of.date(), horizon_days)

    def sim_inputs(rows: pd.DataFrame):
        mu = mu_all[rows["_row"].values]
        a = np.maximum((as_of - rows["invoice_date"]).dt.days.values.astype(float), 0.0)
        off = (rows["invoice_date"] - as_of).dt.days.values.astype(np.int64)
        amt = (rows["amount"] * rows["currency"].map(spot)).values.astype(float)
        ci = rows["country"].map(lambda c: c_index.get(c, 0)).values.astype(np.int64)
        p = rows["p_issue"].fillna(1.0).values.astype(float) if "p_issue" in rows else np.ones(len(rows))
        return mu, a, off, amt, ci, p

    progress(f"Simulating {cfg.sims:,} scenarios for {len(open_rows):,} open and {len(proj_rows):,} projected invoices")
    mu_o, age_o, off_o, amt_o, ci_o, _ = sim_inputs(open_rows)
    sims_open = simulate(mu_o, model.sigma, model.dist, model.tau, age_o, off_o, amt_o, ci_o, nbd, cfg.weeks, cfg.sims, cfg.seed, cfg.seed + 100)
    if len(proj_rows):
        mu_p, age_p, off_p, amt_p, ci_p, p_p = sim_inputs(proj_rows)
        sims_proj = simulate(
            mu_p, model.sigma, model.dist, model.tau, age_p, off_p, amt_p, ci_p, nbd, cfg.weeks, cfg.sims,
            cfg.seed + 1, cfg.seed + 100, p_issue=p_p,
            vol_flag=proj_rows["source"].isin(["services", "new_customers"]).values,
            vol_tau=proj_info.get("oneoff_volume_spread", 0.0),
        )
    else:
        sims_proj = np.zeros_like(sims_open)
    sims_total = sims_open + sims_proj
    cum = np.cumsum(sims_total, axis=1)

    week_start = [as_of + pd.Timedelta(days=1 + 7 * w) for w in range(cfg.weeks)]
    weekly = pd.DataFrame(
        {
            "week": np.arange(1, cfg.weeks + 1),
            "week_start": [d.date() for d in week_start],
            "week_end": [(d + pd.Timedelta(days=6)).date() for d in week_start],
            "p10": _pct(sims_total, 10),
            "p50": _pct(sims_total, 50),
            "p90": _pct(sims_total, 90),
            "mean": sims_total.mean(axis=0),
            "mean_open_ar": sims_open.mean(axis=0),
            "mean_new_billings": sims_proj.mean(axis=0),
            "cum_p10": _pct(cum, 10),
            "cum_p50": _pct(cum, 50),
            "cum_p90": _pct(cum, 90),
        }
    )
    total = sims_total.sum(axis=1)

    # ---- per-invoice view of open AR
    progress("Scoring open invoices and checking customer risk")
    oi = open_rows.copy()
    oi["amount_rpt_spot"] = amt_o
    oi["age_days"] = age_o
    oi["days_past_due"] = (as_of - oi["due_date"]).dt.days
    a_pos = np.maximum(age_o, 0.0)
    q50 = conditional_quantile(mu_o, model.sigma, model.dist, a_pos, np.full(len(mu_o), 0.5))
    oi["p_paid_30d"] = conditional_prob_paid_by(mu_o, model.sigma, model.dist, a_pos, a_pos + 30)
    oi["p_paid_in_window"] = conditional_prob_paid_by(mu_o, model.sigma, model.dist, a_pos, a_pos + horizon_days)
    terms = (oi["due_date"] - oi["invoice_date"]).dt.days.values.astype(float)
    oi["p_90plus_late"] = 1.0 - conditional_prob_paid_by(mu_o, model.sigma, model.dist, a_pos, terms + 90)
    exp_dates = []
    for inv_d, q, cc in zip(oi["invoice_date"], q50, oi["country"]):
        if not np.isfinite(q) or q > 3650:
            exp_dates.append(None)
        else:
            exp_dates.append(_shift_bd((inv_d + pd.Timedelta(days=int(np.ceil(q)))).date(), holidays.get(cc, set())))
    oi["expected_pay_date"] = exp_dates
    # Collections priority: the amount we expect to end up 90+ days past due. Already-90+ invoices
    # score their full amount; invoices not yet due from reliable payers score close to zero.
    oi["at_risk_90plus"] = oi["amount_rpt_spot"] * oi["p_90plus_late"]

    # ---- customer trends (as of as_of)
    trends = customer_trends(known, as_of)
    open_by_c = oi.groupby("customer_id")["amount_rpt_spot"].sum()
    trends["open_ar"] = trends["customer_id"].map(open_by_c).fillna(0.0)
    slowing_ids = set(trends.loc[trends["slowing"], "customer_id"])

    oi["customer_slowing"] = oi["customer_id"].isin(slowing_ids)
    priority = oi.sort_values(["at_risk_90plus", "invoice_id"], ascending=[False, True])[
        [
            "invoice_id", "customer_id", "customer_name", "segment", "country", "currency", "amount",
            "amount_rpt_spot", "invoice_date", "due_date", "days_past_due", "expected_pay_date", "p_paid_30d",
            "p_paid_in_window", "p_90plus_late", "at_risk_90plus", "customer_slowing",
        ]
    ].reset_index(drop=True)
    priority.insert(0, "rank", np.arange(1, len(priority) + 1))
    for c in ("invoice_date", "due_date"):
        priority[c] = priority[c].dt.date

    # ---- aging, concentration, DSO
    bins = [-10**6, 0, 30, 60, 90, 10**6]
    labels = ["Current", "1-30", "31-60", "61-90", "90+"]
    oi["bucket"] = pd.cut(oi["days_past_due"], bins=bins, labels=labels)
    aging = oi.groupby("bucket", observed=False).agg(invoices=("invoice_id", "count"), amount=("amount_rpt_spot", "sum")).reset_index()
    open_ar = float(oi["amount_rpt_spot"].sum())
    aging["share"] = aging["amount"] / open_ar if open_ar else 0.0
    conc = (
        oi.groupby("customer_id").agg(customer_name=("customer_name", "first"), open_ar=("amount_rpt_spot", "sum"), invoices=("invoice_id", "count"))
        .sort_values("open_ar", ascending=False).reset_index()
    )
    conc["share"] = conc["open_ar"] / open_ar
    conc["cumulative_share"] = conc["share"].cumsum()
    hhi = float((conc["share"] ** 2).sum() * 10000)
    billed_90 = float(known.loc[known["invoice_date"] > as_of - pd.Timedelta(days=90), "amount"].mul(
        known.loc[known["invoice_date"] > as_of - pd.Timedelta(days=90), "currency"].map(spot)).sum())
    dso = open_ar / billed_90 * 90 if billed_90 else float("nan")

    # ---- backtest actuals
    backtest = None
    if cfg.mode == "backtest":
        win_end = as_of + pd.Timedelta(days=horizon_days)
        paid_in = df[(df["paid_date"] > as_of) & (df["paid_date"] <= win_end)].copy()
        paid_in["amt"] = paid_in["amount"] * paid_in["currency"].map(spot)
        paid_in["week"] = ((paid_in["paid_date"] - as_of).dt.days - 1) // 7 + 1
        paid_in["component"] = np.where(paid_in["invoice_date"] <= as_of, "open_ar", "new_billings")
        act = paid_in.pivot_table(index="week", columns="component", values="amt", aggfunc="sum").reindex(range(1, cfg.weeks + 1)).fillna(0.0)
        for c in ("open_ar", "new_billings"):
            if c not in act:
                act[c] = 0.0
        weekly["actual"] = (act["open_ar"] + act["new_billings"]).values
        weekly["actual_open_ar"] = act["open_ar"].values
        weekly["actual_new_billings"] = act["new_billings"].values
        weekly["actual_cum"] = weekly["actual"].cumsum()
        weekly["in_p10_p90"] = (weekly["actual"] >= weekly["p10"]) & (weekly["actual"] <= weekly["p90"])
        actual_total = float(weekly["actual"].sum())
        nz = weekly["actual"] > 0
        mape = float((np.abs(weekly.loc[nz, "p50"] - weekly.loc[nz, "actual"]) / weekly.loc[nz, "actual"]).mean())
        p10_t, p50_t, p90_t = np.percentile(total, [10, 50, 90])
        backtest = {
            "actual_total": _r(actual_total),
            "actual_from_open_ar": _r(act["open_ar"].sum()),
            "actual_from_new_billings": _r(act["new_billings"].sum()),
            "forecast_total_p50": _r(p50_t),
            "total_error_pct": _r((p50_t - actual_total) / actual_total * 100, 2),
            "total_within_p10_p90": bool(p10_t <= actual_total <= p90_t),
            "weekly_mape": _r(mape, 4),
            "weeks_within_p10_p90": int(weekly["in_p10_p90"].sum()),
            "open_ar_runoff_error_pct": _r((sims_open.sum(axis=1).mean() - act["open_ar"].sum()) / max(act["open_ar"].sum(), 1) * 100, 2),
        }

    # ---- summary and signature
    p10_t, p50_t, p90_t = np.percentile(total, [10, 50, 90])
    weekly_round = [[int(round(x)) for x in weekly[c]] for c in ("p10", "p50", "p90")]
    inputs_hash = data_hash(df)
    fx_hash = fx.used_hash()
    sig_payload = {
        "salt": SIGNATURE_SALT,
        "input_sha256": inputs_hash,
        "fx_rates_sha256": fx_hash,
        "holidays_sha256": hol_hash,
        "as_of": f"{as_of:%Y-%m-%d}",
        "currency": rpt,
        "weeks": cfg.weeks,
        "sims": cfg.sims,
        "seed": cfg.seed,
        "weekly_p10_p50_p90": weekly_round,
        "top_invoices": priority["invoice_id"].head(cfg.top).tolist(),
    }
    signature = hashlib.sha256(json.dumps(sig_payload, sort_keys=True).encode()).hexdigest()[:12]

    top = priority.head(cfg.top)
    summary = {
        "tool": "ar-cash-forecast",
        "version": __version__,
        "mode": cfg.mode,
        "input_file": str(cfg.input),
        "as_of": f"{as_of:%Y-%m-%d}",
        "reporting_currency": rpt,
        "horizon_weeks": cfg.weeks,
        "simulations": cfg.sims,
        "seed": cfg.seed,
        "invoices_loaded": int(len(df)),
        "customers": int(df["customer_id"].nunique()),
        "currencies": sorted(df["currency"].unique().tolist()),
        "open_invoices": int(len(oi)),
        "open_ar": _r(open_ar),
        "projected_new_invoices": int(len(proj_rows)),
        "new_billings_projection": proj_info,
        "dso_days": _r(dso, 1),
        "forecast_total_p10": _r(p10_t),
        "forecast_total_p50": _r(p50_t),
        "forecast_total_p90": _r(p90_t),
        "forecast_from_open_ar_mean": _r(sims_open.sum(axis=1).mean()),
        "forecast_from_new_billings_mean": _r(sims_proj.sum(axis=1).mean()),
        "weekly": [
            {
                "week": int(r.week), "week_start": r.week_start.isoformat(), "p10": _r(r.p10), "p50": _r(r.p50), "p90": _r(r.p90),
                **({"actual": _r(r.actual)} if "actual" in weekly else {}),
            }
            for r in weekly.itertuples()
        ],
        "aging": {str(r.bucket): _r(r.amount) for r in aging.itertuples()},
        "top10_customer_share": _r(conc["share"].head(10).sum(), 4),
        "hhi": _r(hhi, 1),
        "slowing_customers": [
            {
                "customer_id": r.customer_id, "customer_name": r.customer_name, "median_days_late_before": _r(r.base_median_days_late, 1),
                "median_days_late_recent": _r(r.recent_median_days_late, 1), "change_vs_peers_days": _r(r.change_vs_peers, 1),
                "recent_invoices_still_open": int(r.recent_still_open), "open_ar": _r(r.open_ar),
            }
            for r in trends[trends["slowing"]].itertuples()
        ],
        "collections_top": [
            {
                "rank": int(r.rank), "invoice_id": r.invoice_id, "customer_name": r.customer_name, "amount_rpt": _r(r.amount_rpt_spot),
                "days_past_due": int(r.days_past_due), "p_paid_30d": _r(r.p_paid_30d, 3), "p_90plus_late": _r(r.p_90plus_late, 3), "at_risk_90plus": _r(r.at_risk_90plus),
            }
            for r in top.itertuples()
        ],
        "model": model.validation,
        "backtest": backtest,
        "input_sha256": inputs_hash,
        "fx_rates_sha256": fx_hash,
        "holidays_sha256": hol_hash,
        "run_signature": signature,
        "data_notes": ing.warnings,
        "source_notes": notes,
        "runtime_seconds": _r(time.time() - t0, 1),
        "artifacts": [],
    }
    return RunResult(
        summary=summary, weekly=weekly, priority=priority, trends=trends, aging=aging,
        concentration=conc, importance=model.importance, ingest=ing.to_dict(), notes=notes,
    )
