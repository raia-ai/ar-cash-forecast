import datetime as dt
from pathlib import Path

import pytest

from arcast.generate import generate, write_csv, write_messy_xlsx

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def small_ledger(tmp_path_factory):
    """A smaller synthetic ledger (fast to model) as clean CSV and messy Excel."""
    d = tmp_path_factory.mktemp("ledger")
    df = generate(seed=7, n_customers=90)
    write_csv(df, d / "small.csv")
    write_messy_xlsx(df, d / "small.xlsx", seed=7)
    return {"df": df, "csv": d / "small.csv", "xlsx": d / "small.xlsx", "dir": d}


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("ARCAST_CACHE_DIR", str(tmp_path / "cache"))


AS_OF = dt.date(2026, 6, 30)
