"""Public APIs: exchange rates (Frankfurter, ECB data) and public holidays (Nager.Date).

Neither needs a key. Only currency codes, dates, years and country codes are
sent; no invoice or customer data leaves the machine.

Responses are cached in ~/.cache/arcast (or $ARCAST_CACHE_DIR). With
offline=True the bundled fixtures are used instead, which cover the sample
data in examples/.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from importlib import resources
from pathlib import Path

import pandas as pd
import requests

FX_API = "https://api.frankfurter.dev/v1"
HOLIDAY_API = "https://date.nager.at/api/v3"
TIMEOUT = 20


class NetworkError(Exception):
    def __init__(self, host: str, detail: str):
        super().__init__(f"Could not reach {host}: {detail}")
        self.host = host
        self.detail = detail


def cache_dir() -> Path:
    d = Path(os.environ.get("ARCAST_CACHE_DIR", Path.home() / ".cache" / "arcast"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _fixture(name: str) -> dict:
    return json.loads(resources.files("arcast.fixtures").joinpath(name).read_text())


def _get_json(url: str, host: str):
    try:
        r = requests.get(url, timeout=TIMEOUT)
    except requests.RequestException as e:
        raise NetworkError(host, str(e)) from e
    if r.status_code == 204 or r.status_code == 404:
        return None
    if r.status_code != 200:
        raise NetworkError(host, f"HTTP {r.status_code}: {r.text[:200]}")
    return r.json()


def _canonical_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# ----------------------------------------------------------------- FX


class FxTable:
    """Daily EUR-based ECB reference rates, forward-filled over weekends and holidays."""

    def __init__(self, eur_rates: pd.DataFrame):
        self.eur = eur_rates  # index: calendar dates, columns: currency, values: units per 1 EUR

    def rate(self, base: str, quote: str, day: pd.Timestamp) -> float:
        """Units of `quote` per 1 unit of `base` on `day`."""
        row = self.eur.loc[pd.Timestamp(day).normalize()]
        return float(row[quote] / row[base])

    def convert(self, amounts: pd.Series, currencies: pd.Series, days: pd.Series, to: str) -> pd.Series:
        """Convert each amount from its currency into `to` at that day's rate."""
        idx = pd.to_datetime(days).dt.normalize()
        out = []
        for amt, ccy, d in zip(amounts, currencies, idx):
            row = self.eur.loc[d]
            out.append(amt * row[to] / row[ccy])
        return pd.Series(out, index=amounts.index)

    def used_hash(self) -> str:
        """Hash of exactly the rates used, so the online and offline paths agree."""
        payload = {
            d.strftime("%Y-%m-%d"): {c: round(float(v), 6) for c, v in row.items()}
            for d, row in self.eur.iterrows()
        }
        return _canonical_hash(payload)


def get_fx(currencies: set[str], start: dt.date, end: dt.date, offline: bool = False) -> tuple[FxTable, list[str]]:
    """Fetch ECB rates for `currencies` (plus EUR) covering start..end."""
    notes: list[str] = []
    ccys = sorted(set(currencies) | {"EUR"})
    fetch_start = start - dt.timedelta(days=10)  # make sure there is a rate before the first weekend
    symbols = [c for c in ccys if c != "EUR"]
    if offline:
        fx = _fixture("fx_eur.json")["rates"]
        raw = {d: r for d, r in fx.items() if fetch_start.isoformat() <= d <= end.isoformat()}
        missing = [c for c in symbols if not raw or c not in next(iter(raw.values()))]
        if missing:
            raise NetworkError("api.frankfurter.dev", f"offline fixtures have no rates for {missing}")
        if not raw or max(raw) < (end - dt.timedelta(days=5)).isoformat() or min(raw) > start.isoformat():
            raise NetworkError(
                "api.frankfurter.dev",
                f"offline fixtures cover {min(fx)}..{max(fx)}, which does not include {start}..{end}",
            )
        notes.append("Exchange rates: bundled offline fixture (ECB reference rates).")
    else:
        key = f"fx_EUR_{'-'.join(symbols)}_{fetch_start}_{end}.json"
        path = cache_dir() / key
        if path.exists():
            raw = json.loads(path.read_text())
            notes.append("Exchange rates: Frankfurter API (ECB reference rates), from local cache.")
        else:
            raw = {}
            if symbols:
                url = f"{FX_API}/{fetch_start}..{end}?base=EUR&symbols={','.join(symbols)}"
                data = _get_json(url, "api.frankfurter.dev")
                if not data or "rates" not in data:
                    raise NetworkError("api.frankfurter.dev", "no rates returned")
                raw = data["rates"]
                unknown = [c for c in symbols if c not in next(iter(raw.values()), {})]
                if unknown:
                    raise NetworkError(
                        "api.frankfurter.dev",
                        f"ECB publishes no reference rate for {unknown}; convert those invoices before running",
                    )
            path.write_text(json.dumps(raw))
            notes.append("Exchange rates: Frankfurter API (ECB reference rates), fetched live.")
    if symbols:
        df = pd.DataFrame.from_dict(raw, orient="index")[symbols].astype(float)
    else:
        df = pd.DataFrame(index=[fetch_start.isoformat()])
    df.index = pd.to_datetime(df.index)
    df["EUR"] = 1.0
    full = pd.date_range(fetch_start, end, freq="D")
    df = df.sort_index().reindex(full).ffill().bfill()
    df = df.loc[pd.Timestamp(start) : pd.Timestamp(end), ccys]
    return FxTable(df), notes


# ----------------------------------------------------------------- holidays


def get_holidays(countries: set[str], years: range, offline: bool = False) -> tuple[dict[str, set[dt.date]], list[str], str]:
    """National public holidays per country. Returns (holidays, notes, hash)."""
    notes: list[str] = []
    out: dict[str, set[dt.date]] = {}
    fixture = _fixture("holidays.json") if offline else None
    unsupported = []
    for cc in sorted(c for c in countries if c):
        days: set[dt.date] = set()
        for y in years:
            if offline:
                vals = fixture.get(cc, {}).get(str(y))
                if vals is None:
                    unsupported.append(f"{cc} {y}")
                    continue
            else:
                path = cache_dir() / f"holidays_{cc}_{y}.json"
                if path.exists():
                    vals = json.loads(path.read_text())
                else:
                    data = _get_json(f"{HOLIDAY_API}/PublicHolidays/{y}/{cc}", "date.nager.at")
                    if data is None:
                        unsupported.append(f"{cc} {y}")
                        vals = []
                    else:
                        vals = sorted(
                            {h["date"] for h in data if h.get("global") and "Public" in (h.get("types") or ["Public"])}
                        )
                    path.write_text(json.dumps(vals))
            days.update(dt.date.fromisoformat(v) for v in vals)
        out[cc] = days
    if unsupported:
        notes.append(f"No public-holiday data for: {', '.join(unsupported)}; only weekends are skipped there.")
    notes.append(
        "Public holidays: " + ("bundled offline fixture." if offline else "Nager.Date API (national holidays only).")
    )
    h = _canonical_hash({cc: sorted(d.isoformat() for d in s) for cc, s in out.items()})
    return out, notes, h
