"""Rebuild the offline fixtures in src/arcast/fixtures from the live APIs.

They cover the currencies and countries in examples/sample_ar.csv, so `--offline` runs give
the same numbers (and hashes) as online runs on that file.

Usage: uv run python scripts/refresh_fixtures.py
"""

import json
from pathlib import Path

import requests

OUT = Path(__file__).resolve().parent.parent / "src" / "arcast" / "fixtures"
CURRENCIES = ["AUD", "CAD", "GBP", "NZD", "SEK", "USD", "CHF", "DKK", "NOK", "JPY"]
COUNTRIES = ["AU", "CA", "DE", "GB", "NL", "NZ", "SE", "US"]
START, END = "2023-12-01", "2026-12-08"
YEARS = range(2023, 2028)

fx = requests.get(f"https://api.frankfurter.dev/v1/{START}..{END}?base=EUR&symbols={','.join(CURRENCIES)}", timeout=60).json()
(OUT / "fx_eur.json").write_text(json.dumps({"source": "Frankfurter API (ECB reference rates), base EUR", "start": START, "end": END, "rates": fx["rates"]}, separators=(",", ":")))
print(f"fx_eur.json: {len(fx['rates'])} days")

hol = {}
for cc in COUNTRIES:
    hol[cc] = {}
    for y in YEARS:
        data = requests.get(f"https://date.nager.at/api/v3/PublicHolidays/{y}/{cc}", timeout=30).json()
        hol[cc][str(y)] = sorted({h["date"] for h in data if h.get("global") and "Public" in (h.get("types") or ["Public"])})
(OUT / "holidays.json").write_text(json.dumps(hol, indent=1))
print(f"holidays.json: {len(COUNTRIES)} countries x {len(YEARS)} years")
