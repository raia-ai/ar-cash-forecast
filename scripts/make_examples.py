"""Regenerate everything in examples/ from the synthetic generator (seed 42).

Usage: uv run python scripts/make_examples.py
"""

from pathlib import Path

from arcast.generate import generate, write_csv, write_messy_xlsx

ex = Path(__file__).resolve().parent.parent / "examples"
df = generate(seed=42)
write_csv(df, ex / "sample_ar.csv")
write_messy_xlsx(df, ex / "sample_ar_messy.xlsx", seed=42)
# An open-items-only export: no payment history, so the tool must refuse to forecast.
write_csv(df[df["paid_date"] == ""].drop(columns="paid_date"), ex / "sample_ar_open_items_only.csv")
print(f"{len(df):,} invoices written to {ex}")
