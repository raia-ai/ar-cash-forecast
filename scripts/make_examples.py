"""Regenerate everything in examples/ from the synthetic generator.

Two different fictional companies:
  sample_ar.csv / sample_ar_messy.xlsx  Maple Ridge Software Group, seed 42, a clean export
                                        and the same data as a messy Excel file
  sample_ar_messy.csv                   Northgate Vertical Software, seed 2026, a messy
                                        European ERP export (semicolons, dd.mm.yyyy, 1.234,56)

Usage: uv run python scripts/make_examples.py
"""

import json
from pathlib import Path

from arcast.generate import generate, write_csv, write_messy_csv, write_messy_xlsx

ex = Path(__file__).resolve().parent.parent / "examples"
df = generate(seed=42)
write_csv(df, ex / "sample_ar.csv")
write_messy_xlsx(df, ex / "sample_ar_messy.xlsx", seed=42)
# An open-items-only export: no payment history, so the tool must refuse to forecast.
write_csv(df[df["paid_date"] == ""].drop(columns="paid_date"), ex / "sample_ar_open_items_only.csv")
print(f"Maple Ridge: {len(df):,} invoices")

df2 = generate(seed=2026, n_customers=190)
planted = write_messy_csv(df2, ex / "sample_ar_messy.csv", seed=2026)
print("Northgate (messy CSV):", json.dumps(planted))
