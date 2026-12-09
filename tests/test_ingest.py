import datetime as dt

import pandas as pd
import pytest

from arcast.ingest import IngestError, data_hash, load_invoices, map_header, parse_amount, parse_date


def test_messy_excel_reads_the_same_as_clean_csv(small_ledger):
    clean, _ = load_invoices(small_ledger["csv"])
    messy, rep = load_invoices(small_ledger["xlsx"])
    assert len(clean) == len(messy) == len(small_ledger["df"])
    assert data_hash(clean) == data_hash(messy)
    assert rep.sheets_used == ["Paid History", "Open Items"]
    assert rep.sheets_skipped == ["Notes"]
    assert any("totals" in w for w in rep.warnings)


def test_header_aliases():
    m = map_header(["Inv #", "Cust ID", "Customer Name", "CCY", "Inv Date", "Due", "Amount (Local)", "Date Paid", "Vertical", "Ctry"])
    assert m == {
        0: "invoice_id", 1: "customer_id", 2: "customer_name", 3: "currency", 4: "invoice_date",
        5: "due_date", 6: "amount", 7: "paid_date", 8: "segment", 9: "country",
    }


@pytest.mark.parametrize(
    "raw,order,expected",
    [
        ("2025-03-04", "month-first", dt.date(2025, 3, 4)),
        ("04-Mar-2025", "month-first", dt.date(2025, 3, 4)),
        ("03/04/2025", "month-first", dt.date(2025, 3, 4)),
        ("04/03/2025", "day-first", dt.date(2025, 3, 4)),
        ("45720", "month-first", dt.date(2025, 3, 4)),  # Excel serial
        ("2025-03-04 00:00:00", "month-first", dt.date(2025, 3, 4)),
        ("", "month-first", None),
    ],
)
def test_parse_date(raw, order, expected):
    assert parse_date(raw, order) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [("$1,234.56", 1234.56), ("(250.00)", -250.0), ("1.234,56", 1234.56), ("€99", 99.0), ("kr 1 200,50", 1200.5),
     ("CAD -708,08", -708.08), ("250.00-", -250.0), ("", None)],
)
def test_parse_amount(raw, expected):
    assert parse_amount(raw) == expected


def test_open_items_only_export_is_refused(small_ledger, tmp_path):
    df = small_ledger["df"]
    p = tmp_path / "open_only.csv"
    df[df["paid_date"] == ""].drop(columns="paid_date").to_csv(p, index=False)
    with pytest.raises(IngestError) as e:
        load_invoices(p)
    assert e.value.code == "NO_PAID_DATE"


def test_day_first_file_and_cleanup(tmp_path):
    p = tmp_path / "eu.csv"
    p.write_text(
        "Report title\n\n"
        "Invoice No;Client;Currency;Document Date;Due Date;Amount;Clearing Date\n"
        "A1;Acme;EUR;15/01/2025;14/02/2025;1.000,00;20/02/2025\n"
        "A2;Acme;EUR;15/02/2025;;500,00;\n"
        "A2;Acme;EUR;15/02/2025;;500,00;\n"
        "A3;Acme;EUR;15/03/2025;14/04/2025;(100,00);\n"
        "Grand total;;;;;1.400,00;\n"
    )
    df, rep = load_invoices(p)
    assert rep.date_order == "day-first"
    assert list(df["invoice_id"]) == ["A1", "A2"]  # duplicate and credit note removed, totals dropped
    assert df.loc[0, "amount"] == 1000.0
    assert df.loc[1, "due_date"] == pd.Timestamp("2025-03-17")  # assumed net 30
    assert df.loc[0, "country"] == ""  # EUR does not identify a country
    assert any("duplicate" in w for w in rep.warnings)


def test_messy_european_csv_recovers_every_invoice(tmp_path):
    """Semicolons, cp1252, dd.mm.yyyy, 1.234,56, duplicates, credit notes, totals rows."""
    from arcast.generate import generate, write_messy_csv

    src = generate(seed=11, n_customers=60)
    p = tmp_path / "messy.csv"
    planted = write_messy_csv(src, p, seed=11)
    df, rep = load_invoices(p)
    assert rep.date_order == "day-first"
    assert set(df["invoice_id"]) == set(src["invoice_id"])  # credit notes and duplicates gone
    merged = df.merge(src, on="invoice_id", suffixes=("", "_src"))
    assert (merged["amount"].round(2) == merged["amount_src"].astype(float).round(2)).all()
    assert (merged["country"] == merged["country_src"]).all()
    text = " ".join(rep.warnings)
    assert f"Removed {planted['duplicates']} duplicate" in text
    assert f"Excluded {planted['credit_notes']} credit note" in text
    assert f"{planted['missing_due_dates']} invoice(s) had no due date" in text
