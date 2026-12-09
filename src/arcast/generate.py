"""Synthetic accounts-receivable ledger for a fictional group of vertical-SaaS companies.

Every name, amount and date here is made up. The generator plants realistic
behaviour so the model has something to learn and the risk checks have
something to find:

* segment-specific payment terms and lateness (municipal and K-12 pay slowly,
  utilities and card-on-file customers pay fast)
* larger invoices take longer (more approvals)
* December and summer slowdowns
* about 6% of customers start paying much later during 2026
* a few invoices are never paid (write-offs)
* monthly, quarterly and annual subscription billing with yearly price uplifts,
  plus occasional professional-services invoices

The output is deterministic for a given seed.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = [
    "invoice_id",
    "customer_id",
    "customer_name",
    "segment",
    "country",
    "currency",
    "invoice_type",
    "invoice_date",
    "due_date",
    "amount",
    "paid_date",
]

# segment: (terms options, terms probabilities, mean days late, spread, relative contract size)
SEGMENTS = {
    "Municipal Government": ([30, 45, 60], [0.35, 0.40, 0.25], 16.0, 9.0, 1.6),
    "Public Transit": ([30, 45], [0.6, 0.4], 12.0, 8.0, 2.2),
    "Healthcare Clinics": ([30], [1.0], 7.0, 12.0, 0.7),
    "Utilities": ([30], [1.0], 3.0, 5.0, 1.8),
    "K-12 Education": ([30, 45], [0.5, 0.5], 20.0, 12.0, 1.0),
    "Hospitality": ([15, 30], [0.4, 0.6], 9.0, 14.0, 0.5),
    "Legal Services": ([30], [1.0], 11.0, 10.0, 0.6),
    "Construction": ([30, 60], [0.6, 0.4], 24.0, 16.0, 0.9),
    "Non-profit": ([30], [1.0], 14.0, 10.0, 0.4),
}
SEGMENT_WEIGHTS = [0.17, 0.06, 0.16, 0.07, 0.12, 0.11, 0.10, 0.11, 0.10]

# country, currency, share of customers, price level vs USD
COUNTRIES = [
    ("US", "USD", 0.38, 1.00),
    ("CA", "CAD", 0.26, 1.36),
    ("GB", "GBP", 0.10, 0.79),
    ("NL", "EUR", 0.07, 0.92),
    ("DE", "EUR", 0.06, 0.92),
    ("AU", "AUD", 0.07, 1.52),
    ("NZ", "NZD", 0.03, 1.68),
    ("SE", "SEK", 0.03, 10.6),
]

TOWNS = [
    "Ashbrook", "Brindlewood", "Corrowmere", "Dunhaven", "Eastmarch", "Fernleigh", "Glenmoor",
    "Hollin Ridge", "Ironvale", "Juniper Bay", "Kestrel Point", "Larkhaven", "Marrowfield",
    "Northcliff", "Oakhurst Vale", "Pinecrest Hollow", "Quarry Bend", "Rookwood", "Silverholm",
    "Thornbury Cross", "Umberlee", "Valewood", "Westerfold", "Yarrowdale", "Zephyr Lake",
    "Alderbank", "Bramblegate", "Coldspring Fen", "Drystone", "Emberfield", "Foxmeadow",
    "Greywater", "Hartwell Downs", "Ivywick", "Kingsfold", "Lowmarsh", "Mistlecombe",
]
ADJ = [
    "Bright", "Cedar", "Summit", "Harbor", "Prairie", "Blue Heron", "Granite", "Meadow", "Riverbend",
    "Lakeside", "Northstar", "Evergreen", "Copper", "Silver Birch", "Redwood", "Tidewater", "Highland",
    "Willow", "Sterling", "Aspen", "Bayview", "Crescent", "Falcon", "Golden Field", "Ironwood",
]
SEG_NOUNS = {
    "Municipal Government": ["{pre} of {town}"],
    "Public Transit": ["{town} Transit Authority", "{town} Regional Transit", "{adj} Valley Transit"],
    "Healthcare Clinics": ["{adj} Family Clinic", "{adj} Dental Group", "{town} Physiotherapy", "{adj} Eye Care"],
    "Utilities": ["{town} Water Utility", "{adj} Electric Co-op", "{town} Public Utilities"],
    "K-12 Education": ["{town} School District", "{adj} Academy", "{town} Unified Schools"],
    "Hospitality": ["{adj} Hotel Group", "{adj} Inns", "{town} Resort & Spa"],
    "Legal Services": ["{adj} Law LLP", "{adj} & Partners Legal", "{town} Legal Aid"],
    "Construction": ["{adj} Builders", "{adj} Construction Ltd", "{town} Contracting"],
    "Non-profit": ["{town} Community Foundation", "{adj} Youth Trust", "{adj} Food Bank"],
}
MUNI_PRE = ["City", "Town", "County", "Township", "Village", "District"]


@dataclass
class Customer:
    cid: str
    name: str
    segment: str
    country: str
    currency: str
    price_level: float
    terms: int
    late_mean: float
    late_sd: float
    autopay: bool
    billing: str  # monthly | quarterly | annual
    base_amount: float  # in local currency, per invoice
    start: dt.date
    end: dt.date | None
    slowdown_start: dt.date | None
    slowdown_days: float
    services_rate: float  # expected services invoices per month
    anniversary_month: int


def _add_months(d: dt.date, months: int) -> dt.date:
    y, m = divmod(d.month - 1 + months, 12)
    y += d.year
    m += 1
    day = min(d.day, [31, 29 if y % 4 == 0 else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][m - 1])
    return dt.date(y, m, day)


def _next_business_day(d: dt.date) -> dt.date:
    while d.weekday() >= 5:
        d += dt.timedelta(days=1)
    return d


def _make_customers(rng: np.random.Generator, n: int, start: dt.date, export: dt.date) -> list[Customer]:
    seg_names = list(SEGMENTS)
    c_share = np.array([c[2] for c in COUNTRIES])
    c_share = c_share / c_share.sum()
    used_names: set[str] = set()
    customers = []
    for i in range(n):
        seg = seg_names[rng.choice(len(seg_names), p=SEGMENT_WEIGHTS)]
        country, ccy, _, price = COUNTRIES[rng.choice(len(COUNTRIES), p=c_share)]
        terms_opts, terms_p, late_mu, late_sd, size = SEGMENTS[seg]
        terms = int(rng.choice(terms_opts, p=terms_p))
        autopay = seg in ("Healthcare Clinics", "Hospitality", "Legal Services") and rng.random() < 0.3
        billing = rng.choice(["monthly", "quarterly", "annual"], p=[0.62, 0.13, 0.25])
        monthly_value_usd = float(np.exp(rng.normal(np.log(2200 * size), 0.7)))
        periods = {"monthly": 1, "quarterly": 3, "annual": 12}[billing]
        base_amount = round(monthly_value_usd * periods * price, -1 if billing == "monthly" else -2)

        for _ in range(50):
            tmpl = SEG_NOUNS[seg][rng.integers(len(SEG_NOUNS[seg]))]
            name = tmpl.format(
                pre=MUNI_PRE[rng.integers(len(MUNI_PRE))],
                town=TOWNS[rng.integers(len(TOWNS))],
                adj=ADJ[rng.integers(len(ADJ))],
            )
            if name not in used_names:
                break
        else:
            name = f"{name} {i}"
        used_names.add(name)

        # 72% were already customers before the ledger starts; the rest join later.
        if rng.random() < 0.72:
            c_start = start
        else:
            c_start = start + dt.timedelta(days=int(rng.integers(30, (export - start).days - 60)))
        c_end = None
        if rng.random() < 0.06:
            c_end = c_start + dt.timedelta(days=int(rng.integers(200, 700)))
            if c_end >= export:
                c_end = None
        slowdown_start, slowdown_days = None, 0.0
        if not autopay and rng.random() < 0.06:
            slowdown_start = dt.date(2026, 1, 1) + dt.timedelta(days=int(rng.integers(0, 260)))
            slowdown_days = float(rng.uniform(25, 50))

        customers.append(
            Customer(
                cid=f"C{10000 + i * 7:05d}",
                name=name,
                segment=seg,
                country=country,
                currency=ccy,
                price_level=price,
                terms=terms,
                late_mean=0.0 if autopay else float(late_mu + rng.normal(0, 8)),
                late_sd=1.0 if autopay else late_sd,
                autopay=autopay,
                billing=billing,
                base_amount=base_amount,
                start=c_start,
                end=c_end,
                slowdown_start=slowdown_start,
                slowdown_days=slowdown_days,
                services_rate=float(rng.uniform(0.0, 0.12)),
                anniversary_month=int(rng.integers(1, 13)),
            )
        )
    return customers


def _days_to_pay(rng: np.random.Generator, c: Customer, inv_date: dt.date, amount_usd: float) -> float | None:
    """Days from invoice date to payment, or None if the invoice is never paid."""
    if rng.random() < (0.002 if c.autopay else 0.012):
        return None
    if c.autopay:
        return float(max(1, rng.normal(3, 1.2)))
    late = c.late_mean
    late += 4.0 * math.log(max(amount_usd, 200) / 2500.0)  # bigger invoices need more approvals
    if inv_date.month == 12:
        late += 9
    if inv_date.month in (7, 8) and (c.country in ("NL", "DE", "SE", "GB") or c.segment == "K-12 Education"):
        late += 7
    if c.segment == "Municipal Government" and inv_date.month in (3, 4):  # fiscal year-end crunch
        late += 6
    if c.slowdown_start and inv_date >= c.slowdown_start - dt.timedelta(days=c.terms):
        late += c.slowdown_days
    noise = (rng.gamma(2.0, 1.0) - 2.0) / math.sqrt(2.0)  # right-skewed, mean 0, sd 1
    late += c.late_sd * noise
    if rng.random() < 0.08:  # occasional disputes
        late += rng.uniform(20, 70)
    return float(max(1.0, c.terms + late))


def generate(
    seed: int = 42,
    n_customers: int = 260,
    start: dt.date = dt.date(2024, 1, 1),
    export_date: dt.date = dt.date(2026, 11, 30),
) -> pd.DataFrame:
    """Return a clean invoice ledger as it would look in an export taken on `export_date`."""
    rng = np.random.default_rng(seed)
    customers = _make_customers(rng, n_customers, start, export_date)
    rows = []
    usd_price = {c[1]: c[3] for c in COUNTRIES}
    for c in customers:
        last = c.end or export_date
        step = {"monthly": 1, "quarterly": 3, "annual": 12}[c.billing]
        # first billing date on the first of a month at or after the start
        if c.billing == "annual":
            d = dt.date(c.start.year, c.anniversary_month, 1)
            while d < c.start:
                d = _add_months(d, 12)
            if c.start == start:  # existing customer: show the previous renewal too
                d = _add_months(d, -12) if _add_months(d, -12) >= start else d
        else:
            d = dt.date(c.start.year, c.start.month, 1)
            if d < c.start:
                d = _add_months(d, 1)
        sub_dates = []
        while d <= last:
            sub_dates.append(d)
            d = _add_months(d, step)
        for d in sub_dates:
            years_in = (d - c.start).days // 365
            amount = round(c.base_amount * (1.04 ** years_in), 2)
            rows.append((c, d, amount, "Subscription"))
        # professional services: random, roughly Poisson by month
        m = dt.date(c.start.year, c.start.month, 1)
        while m <= last:
            if rng.random() < c.services_rate:
                day = int(rng.integers(1, 28))
                amt = round(float(np.exp(rng.normal(np.log(4500), 0.6))) * c.price_level, 2)
                inv_d = m.replace(day=day)
                if c.start <= inv_d <= last:
                    rows.append((c, inv_d, amt, "Professional Services"))
            m = _add_months(m, 1)

    rows.sort(key=lambda r: (r[1], r[0].cid))
    out = []
    for n, (c, inv_d, amount, itype) in enumerate(rows):
        amount_usd = amount / usd_price[c.currency]
        dtp = _days_to_pay(rng, c, inv_d, amount_usd)
        paid = None
        if dtp is not None:
            paid = _next_business_day(inv_d + dt.timedelta(days=int(round(dtp))))
            if paid > export_date:
                paid = None
        out.append(
            {
                "invoice_id": f"INV-{100000 + n}",
                "customer_id": c.cid,
                "customer_name": c.name,
                "segment": c.segment,
                "country": c.country,
                "currency": c.currency,
                "invoice_type": itype,
                "invoice_date": inv_d.isoformat(),
                "due_date": (inv_d + dt.timedelta(days=c.terms)).isoformat(),
                "amount": f"{amount:.2f}",
                "paid_date": paid.isoformat() if paid else "",
            }
        )
    return pd.DataFrame(out, columns=COLUMNS)


def write_csv(df: pd.DataFrame, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def write_messy_xlsx(df: pd.DataFrame, path: str | Path, seed: int = 42) -> None:
    """Write the same ledger the way real ERP exports often look.

    Title rows above the header, non-standard column names, two data sheets
    (paid history and open items), dates as Excel dates on one sheet and as
    text on the other, some amounts as formatted text, blank rows, a totals
    row and a notes sheet.
    """
    import xlsxwriter

    rng = np.random.default_rng(seed + 1)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    wb = xlsxwriter.Workbook(str(path))
    bold = wb.add_format({"bold": True})
    datef = wb.add_format({"num_format": "dd/mm/yyyy"})
    money = wb.add_format({"num_format": "#,##0.00"})
    headers = [
        "Inv #", "Cust ID", "Customer Name", "Vertical", "Ctry", "CCY", "Type",
        "Inv Date", "Due", "Amount (Local)", "Date Paid",
    ]
    paid = df[df["paid_date"] != ""]
    open_ = df[df["paid_date"] == ""]
    symbols = {"USD": "$", "CAD": "$", "AUD": "$", "NZD": "$", "GBP": "£", "EUR": "€", "SEK": "kr "}

    for sheet_name, part, text_dates in (("Paid History", paid, False), ("Open Items", open_, True)):
        ws = wb.add_worksheet(sheet_name)
        ws.write(0, 0, "Maple Ridge Software Group - AR Invoice Register (SYNTHETIC TEST DATA)", bold)
        ws.write(1, 0, f"Report run: 30-Nov-2026   Sheet: {sheet_name}")
        hr = 3
        ws.write_row(hr, 0, headers, bold)
        r = hr + 1
        total = 0.0
        for rec in part.itertuples(index=False):
            if rng.random() < 0.01:
                r += 1  # stray blank row
            ws.write(r, 0, rec.invoice_id)
            ws.write(r, 1, rec.customer_id)
            ws.write(r, 2, rec.customer_name)
            ws.write(r, 3, rec.segment)
            ws.write(r, 4, rec.country)
            ws.write(r, 5, rec.currency)
            ws.write(r, 6, rec.invoice_type)
            for col, val in ((7, rec.invoice_date), (8, rec.due_date), (10, rec.paid_date)):
                if not val:
                    continue
                d = dt.date.fromisoformat(val)
                if text_dates:
                    ws.write(r, col, d.strftime("%d-%b-%Y"))
                else:
                    ws.write_datetime(r, col, dt.datetime(d.year, d.month, d.day), datef)
            amt = float(rec.amount)
            total += amt
            if rng.random() < 0.15:
                ws.write(r, 9, f"{symbols[rec.currency]}{amt:,.2f}")
            else:
                ws.write_number(r, 9, amt, money)
            r += 1
        r += 1
        ws.write(r, 0, "TOTAL (mixed currencies)", bold)
        ws.write_number(r, 9, round(total, 2), money)
    notes = wb.add_worksheet("Notes")
    notes.write(0, 0, "Exported from the billing system. Amounts are in each invoice's own currency.")
    notes.write(1, 0, "Blank 'Date Paid' means the invoice was still open on the report date.")
    wb.close()


COUNTRY_LONG = {
    "US": "United States", "CA": "Canada", "GB": "United Kingdom", "NL": "Netherlands",
    "DE": "Germany", "AU": "Australia", "NZ": "New Zealand", "SE": "Sweden",
}


def _eu_number(x: float) -> str:
    """1234.5 -> '1.234,50'"""
    s = f"{abs(x):,.2f}".replace(",", "_").replace(".", ",").replace("_", ".")
    return f"-{s}" if x < 0 else s


def write_messy_csv(df: pd.DataFrame, path: str | Path, seed: int = 2026) -> dict:
    """Write a ledger the way a European ERP's 'debtor items' export often looks.

    Semicolon separators, Windows-1252 encoding, day-first dates (dd.mm.yyyy), comma decimals,
    two title rows, ERP-style column names, countries spelled out, a few accented and quoted
    customer names, some amounts with a currency prefix, re-exported duplicate rows, credit notes,
    missing due dates, blank lines, a subtotal and a grand-total row. Returns counts of each
    problem planted, so tests can check the reader catches them all.
    """
    rng = np.random.default_rng(seed)
    out = df.copy()
    # accented and delimiter-containing names, to test encoding and quoting
    renames = {}
    for cid in sorted(out["customer_id"].unique())[:: max(len(out["customer_id"].unique()) // 6, 1)][:6]:
        name = out.loc[out["customer_id"] == cid, "customer_name"].iloc[0]
        renames[cid] = name.replace("Hotel", "Hôtel").replace("Group", "Groupe; Holdings") if rng.random() < 0.5 else name + " (Zürich branch)"
    out["customer_name"] = [renames.get(c, n) for c, n in zip(out["customer_id"], out["customer_name"])]

    records = out.to_dict("records")
    # credit notes against random paid invoices
    credit_notes = []
    for i, r in enumerate(rng.choice(len(records), size=40, replace=False)):
        src = records[int(r)]
        cn = dict(src)
        cn["invoice_id"] = f"CN-{70000 + i}"
        cn["invoice_type"] = "Credit Note"
        cn["amount"] = f"{-round(float(src['amount']) * rng.uniform(0.1, 1.0), 2):.2f}"
        credit_notes.append(cn)
    records += credit_notes
    records.sort(key=lambda r: (r["invoice_date"], r["invoice_id"]))
    missing_due = 0
    for r in records:
        if rng.random() < 0.03:
            r["due_date"] = ""
            missing_due += 1
    dup_idx = set(int(i) for i in rng.choice(len(records), size=25, replace=False))

    def fmt_date(s: str) -> str:
        return "" if not s else dt.date.fromisoformat(s).strftime("%d.%m.%Y")

    header = ["Document No", "Debtor ID", "Debtor Name", "Industry", "Country", "Curr.", "Category",
              "Doc. Date", "Net Due Date", "Amount LC", "Clearing Date"]
    lines: list[list[str]] = [
        ["Northgate Vertical Software B.V. - Debiteurenposten / Debtor items export (SYNTHETIC TEST DATA)"],
        ["Run date: 30.11.2026", "", "User: FINANCE01"],
        [],
        header,
    ]
    blank_rows = 0
    for k, r in enumerate(records):
        amt = float(r["amount"])
        amount_txt = _eu_number(amt)
        if rng.random() < 0.05:
            amount_txt = f"{r['currency']} {amount_txt}"
        row = [
            r["invoice_id"], r["customer_id"], r["customer_name"], r["segment"], COUNTRY_LONG[r["country"]],
            r["currency"], r["invoice_type"], fmt_date(r["invoice_date"]), fmt_date(r["due_date"]), amount_txt,
            fmt_date(r["paid_date"]),
        ]
        lines.append(row)
        if k in dup_idx:
            lines.append(list(row))
        if rng.random() < 0.004:
            lines.append([])
            blank_rows += 1
        if k == len(records) // 2:
            lines.append(["Subtotal", "", "", "", "", "", "", "", "", _eu_number(sum(float(x["amount"]) for x in records[: k + 1])), ""])
    lines.append([])
    lines.append(["Grand total (mixed currencies)", "", "", "", "", "", "", "", "", _eu_number(sum(float(x["amount"]) for x in records)), ""])

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="cp1252", newline="") as f:
        import csv

        w = csv.writer(f, delimiter=";", lineterminator="\r\n")
        w.writerows(lines)
    return {
        "invoices": len(df),
        "credit_notes": len(credit_notes),
        "duplicates": len(dup_idx),
        "missing_due_dates": missing_due,
        "blank_lines": blank_rows + 2,
        "renamed_customers": len(renames),
    }
