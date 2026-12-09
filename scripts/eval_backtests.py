"""Run backtests at several as-of dates and print accuracy and calibration.

Usage: uv run python scripts/eval_backtests.py [input.csv] [--offline]
"""

import datetime as dt
import sys

from arcast.forecast import RunConfig, run

path = next((a for a in sys.argv[1:] if not a.startswith("--")), "examples/sample_ar.csv")
offline = "--offline" in sys.argv
dates = ["2025-06-30", "2025-09-30", "2025-12-31", "2026-03-31", "2026-06-30", "2026-08-31"]
print(f"{'as_of':<11} {'dist':<9} {'sigma':>5} {'tau':>6} {'actual':>12} {'p10':>12} {'p50':>12} {'p90':>12} {'err%':>7} {'in':>3} {'wMAPE':>6} {'wks':>4}")
for d in dates:
    r = run(RunConfig(path, mode="backtest", as_of=dt.date.fromisoformat(d), sims=4000, offline=offline))
    s, b, m = r.summary, r.summary["backtest"], r.summary["model"]
    print(
        f"{d:<11} {m['chosen_distribution']:<9} {m['chosen_sigma']:>5} {m['monthly_timing_shock_tau']:>6} {b['actual_total']:>12,.0f} "
        f"{s['forecast_total_p10']:>12,.0f} {s['forecast_total_p50']:>12,.0f} {s['forecast_total_p90']:>12,.0f} "
        f"{b['total_error_pct']:>7.1f} {'Y' if b['total_within_p10_p90'] else 'N':>3} {b['weekly_mape']:>6.3f} {b['weeks_within_p10_p90']:>4}"
    )
