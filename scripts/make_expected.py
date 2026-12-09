"""Record the reference backtest that `arcast verify` and agent tests compare against.

Usage: uv run python scripts/make_expected.py [--offline]
"""

import datetime as dt
import json
import sys
from pathlib import Path

from arcast.forecast import RunConfig, run

root = Path(__file__).resolve().parent.parent
params = {"input": "examples/sample_ar.csv", "as_of": "2026-06-30", "currency": "USD", "weeks": 13, "sims": 10000, "seed": 7, "top": 20}
res = run(RunConfig(input=str(root / params["input"]), mode="backtest", as_of=dt.date.fromisoformat(params["as_of"]),
                    currency=params["currency"], weeks=params["weeks"], sims=params["sims"], seed=params["seed"],
                    top=params["top"], offline="--offline" in sys.argv))
s = res.summary
keys = ["input_sha256", "fx_rates_sha256", "holidays_sha256", "open_invoices", "open_ar", "forecast_total_p10",
        "forecast_total_p50", "forecast_total_p90", "run_signature"]
expected = {k: s[k] for k in keys} | {"actual_total": s["backtest"]["actual_total"]}
doc = {
    "description": "Reference backtest of examples/sample_ar.csv. `arcast verify` reruns it and compares. "
                   "Hashes and open AR must match exactly; forecast totals within 2-3%; the run signature matches "
                   "exactly on the same platform and library versions.",
    "params": params,
    "expected": expected,
    "reference_backtest": s["backtest"],
    "reference_collections_top5": [c["invoice_id"] for c in s["collections_top"][:5]],
    "reference_slowing_customers": [c["customer_id"] for c in s["slowing_customers"]],
}
out = root / "expected" / "backtest_2026-06-30_USD.json"
out.write_text(json.dumps(doc, indent=2) + "\n")
print(json.dumps(expected, indent=2))
