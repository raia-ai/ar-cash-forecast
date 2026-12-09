"""Read an invoice export (CSV or Excel) into a clean, typed table.

Real exports are messy, so this module:

* finds the header row even when there are title rows above it
* maps column names loosely ("Inv #", "Date Paid", "CCY" ...)
* reads every sheet that has a recognisable header and combines them
* parses Excel dates, ISO dates, "15-Jan-2026" and day-first or month-first dates
* parses amounts like "$1,234.56", "(250.00)" and "1.234,56"
* drops blank rows, totals rows and duplicates, and reports what it dropped
"""

from __future__ import annotations

import csv
import datetime as dt
import difflib
import hashlib
import io
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd


class IngestError(Exception):
    """The file cannot be used. `code` is stable so agents and scripts can branch on it."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


ALIASES: dict[str, list[str]] = {
    "invoice_id": [
        "invoice id", "invoice", "inv", "inv #", "inv no", "invoice no", "invoice number", "invoice num",
        "document number", "doc no", "document no", "reference", "invoice ref", "bill number",
    ],
    "customer_id": [
        "customer id", "cust id", "account id", "customer number", "cust no", "account number",
        "customer code", "cust code", "account code", "debtor id", "client id",
    ],
    "customer_name": [
        "customer", "customer name", "cust name", "client", "client name", "account name", "bill to",
        "bill to name", "debtor", "debtor name", "company", "company name",
    ],
    "segment": ["segment", "customer segment", "vertical", "industry", "cust segment", "market", "sector"],
    "country": ["country", "ctry", "country code", "bill to country", "nation"],
    "currency": ["currency", "ccy", "curr", "currency code", "cur", "invoice currency", "doc currency"],
    "invoice_type": ["type", "invoice type", "category", "revenue type", "line type", "billing type"],
    "invoice_date": [
        "invoice date", "inv date", "document date", "doc date", "billing date", "posting date",
        "issue date", "date issued", "bill date",
    ],
    "due_date": ["due date", "due", "date due", "net due date", "payment due", "payment due date"],
    "amount": [
        "amount", "invoice amount", "amount local", "amt", "original amount", "invoice total", "gross amount",
        "total amount", "amount lc", "amount doc", "inv amount", "invoice value", "total",
    ],
    "paid_date": [
        "paid date", "date paid", "payment date", "cleared date", "clearing date", "settled date",
        "receipt date", "paid on", "date received", "settlement date",
    ],
}
REQUIRED = ["invoice_id", "currency", "invoice_date", "amount"]

CURRENCY_TO_COUNTRY = {
    "USD": "US", "CAD": "CA", "GBP": "GB", "AUD": "AU", "NZD": "NZ", "SEK": "SE", "NOK": "NO",
    "DKK": "DK", "CHF": "CH", "JPY": "JP", "ZAR": "ZA", "SGD": "SG", "HKD": "HK", "INR": "IN",
    "MXN": "MX", "BRL": "BR", "PLN": "PL", "CZK": "CZ", "HUF": "HU", "ILS": "IL", "KRW": "KR",
}
COUNTRY_NAMES = {
    "united states": "US", "usa": "US", "canada": "CA", "united kingdom": "GB", "uk": "GB",
    "netherlands": "NL", "germany": "DE", "australia": "AU", "new zealand": "NZ", "sweden": "SE",
    "ireland": "IE", "france": "FR", "denmark": "DK", "norway": "NO", "switzerland": "CH",
}


def _norm(s: object) -> str:
    return re.sub(r"[^a-z0-9#]+", " ", str(s).lower()).strip()


_ALIAS_LOOKUP = {_norm(a): f for f, aliases in ALIASES.items() for a in aliases}
_ALIAS_LOOKUP.update({_norm(f): f for f in ALIASES})


def map_header(cells: list[object]) -> dict[int, str]:
    """Map column positions to canonical field names. Exact alias first, then close matches."""
    mapping: dict[int, str] = {}
    used: set[str] = set()
    pending = []
    for i, c in enumerate(cells):
        if c is None or str(c).strip() == "":
            continue
        n = _norm(c)
        f = _ALIAS_LOOKUP.get(n)
        if f and f not in used:
            mapping[i] = f
            used.add(f)
        else:
            pending.append((i, n))
    for i, n in pending:
        match = difflib.get_close_matches(n, list(_ALIAS_LOOKUP), n=1, cutoff=0.86)
        if match and _ALIAS_LOOKUP[match[0]] not in used:
            mapping[i] = _ALIAS_LOOKUP[match[0]]
            used.add(mapping[i])
    return mapping


@dataclass
class IngestReport:
    source: str
    sheets_used: list[str] = field(default_factory=list)
    sheets_skipped: list[str] = field(default_factory=list)
    column_mapping: dict[str, dict[str, str]] = field(default_factory=dict)
    rows_read: int = 0
    rows_kept: int = 0
    warnings: list[str] = field(default_factory=list)
    date_order: str = "unknown"

    def to_dict(self) -> dict:
        return self.__dict__.copy()


# ---------------------------------------------------------------- raw grids


def _read_grids(path: Path) -> list[tuple[str, list[list[object]]]]:
    suffix = path.suffix.lower()
    if suffix in (".csv", ".txt", ".tsv"):
        raw = path.read_bytes()
        for enc in ("utf-8-sig", "cp1252", "latin-1"):
            try:
                text = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        delim = _guess_delimiter(text, default="\t" if suffix == ".tsv" else ",")
        rows = [list(r) for r in csv.reader(io.StringIO(text), delimiter=delim)]
        return [(path.name, rows)]
    if suffix in (".xlsx", ".xlsm", ".xls", ".xlsb", ".ods"):
        import fastexcel

        reader = fastexcel.read_excel(str(path))
        grids = []
        for name in reader.sheet_names:
            sheet = reader.load_sheet(name, header_row=None, dtypes="string")
            grids.append((name, [list(r) for r in sheet.to_polars().rows()]))
        return grids
    raise IngestError("UNSUPPORTED_FILE", f"Unsupported file type '{suffix}'. Use .csv, .xlsx, .xls or .ods.")


def _guess_delimiter(text: str, default: str) -> str:
    """Pick the delimiter that splits the most lines into the same number of fields.

    More robust than csv.Sniffer on exports with title rows, and handles ';' files where
    ',' is the decimal separator.
    """
    lines = [ln for ln in text.splitlines()[:200] if ln.strip()]
    best, best_score = default, 0
    for d in [",", ";", "\t", "|"]:
        counts = [len(next(csv.reader([ln], delimiter=d))) - 1 for ln in lines]
        nonzero = [c for c in counts if c > 0]
        if not nonzero:
            continue
        mode = max(set(nonzero), key=nonzero.count)
        score = nonzero.count(mode) * mode
        if score > best_score:
            best, best_score = d, score
    return best


def _find_header(rows: list[list[object]], scan: int = 30) -> tuple[int, dict[int, str]] | None:
    best: tuple[int, dict[int, str]] | None = None
    for i, row in enumerate(rows[:scan]):
        m = map_header(row)
        if len(m) >= 4 and (best is None or len(m) > len(best[1])):
            best = (i, m)
    return best


# ---------------------------------------------------------------- value parsing

_DATE_FORMATS_FIXED = [
    "%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y/%m/%d", "%d-%b-%Y", "%d %b %Y",
    "%d-%b-%y", "%b %d, %Y", "%B %d, %Y", "%d %B %Y", "%Y%m%d",
]
_EXCEL_EPOCH = dt.date(1899, 12, 30)


def _detect_date_order(values: list[str]) -> str:
    """Look at slash/dot dates like 03/04/2025 and decide day-first or month-first."""
    first_gt12 = second_gt12 = 0
    for v in values:
        m = re.fullmatch(r"\s*(\d{1,2})[/.](\d{1,2})[/.](\d{2,4})\s*", v or "")
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            first_gt12 += a > 12
            second_gt12 += b > 12
    if first_gt12 and not second_gt12:
        return "day-first"
    if second_gt12 and not first_gt12:
        return "month-first"
    return "month-first" if (first_gt12 == second_gt12 == 0) else "ambiguous"


def parse_date(v: object, order: str = "month-first") -> dt.date | None:
    if v is None:
        return None
    if isinstance(v, dt.datetime):
        return v.date()
    if isinstance(v, dt.date):
        return v
    s = str(v).strip()
    if not s or s.lower() in ("nan", "nat", "none", "null", "-", "n/a"):
        return None
    if re.fullmatch(r"\d{5}(\.\d+)?", s):  # Excel serial number
        n = float(s)
        if 20000 < n < 80000:
            return _EXCEL_EPOCH + dt.timedelta(days=int(n))
    for fmt in _DATE_FORMATS_FIXED:
        try:
            return dt.datetime.strptime(s, fmt).date()
        except ValueError:
            pass
    m = re.fullmatch(r"(\d{1,2})[/.](\d{1,2})[/.](\d{2,4})", s)
    if m:
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if y < 100:
            y += 2000
        day, month = (a, b) if order == "day-first" else (b, a)
        try:
            return dt.date(y, month, day)
        except ValueError:
            return None
    return None


def parse_amount(v: object) -> float | None:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    if not s or s.lower() in ("nan", "none", "null", "-"):
        return None
    neg = (s.startswith("(") and s.endswith(")")) or s.endswith("-") or re.search(r"(^|[^\d])-\s*\d", s) is not None
    s = re.sub(r"[^\d.,]", "", s)
    if not s:
        return None
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):  # 1.234,56
            s = s.replace(".", "").replace(",", ".")
        else:  # 1,234.56
            s = s.replace(",", "")
    elif "," in s:
        parts = s.split(",")
        s = s.replace(",", ".") if len(parts) == 2 and len(parts[1]) == 2 else s.replace(",", "")
    try:
        x = float(s)
    except ValueError:
        return None
    return -x if neg else x


def _clean_str(v: object) -> str:
    if v is None:
        return ""
    s = str(v).strip()
    return "" if s.lower() in ("nan", "none", "null") else s


def _country_code(v: str, currency: str) -> str:
    s = v.strip()
    if len(s) == 2 and s.isalpha():
        return s.upper()
    if s.lower() in COUNTRY_NAMES:
        return COUNTRY_NAMES[s.lower()]
    return CURRENCY_TO_COUNTRY.get(currency, "")


# ---------------------------------------------------------------- main entry


def load_invoices(path: str | Path, require_paid_date: bool = True) -> tuple[pd.DataFrame, IngestReport]:
    """Load and clean an invoice export. Returns a typed DataFrame and a report of what happened."""
    path = Path(path)
    if not path.exists():
        raise IngestError("FILE_NOT_FOUND", f"File not found: {path}")
    report = IngestReport(source=str(path))
    records: list[dict] = []
    for sheet, rows in _read_grids(path):
        found = _find_header(rows)
        if not found:
            report.sheets_skipped.append(sheet)
            continue
        hr, mapping = found
        if not any(f in mapping.values() for f in ("invoice_id", "amount")):
            report.sheets_skipped.append(sheet)
            continue
        report.sheets_used.append(sheet)
        report.column_mapping[sheet] = {str(rows[hr][i]).strip(): f for i, f in mapping.items()}
        for r in rows[hr + 1 :]:
            rec = {f: (r[i] if i < len(r) else None) for i, f in mapping.items()}
            rec["_sheet"] = sheet
            records.append(rec)

    if not report.sheets_used:
        raise IngestError(
            "NO_HEADER_FOUND",
            "Could not find a header row with invoice columns in any sheet. Expected columns such as "
            "invoice_id, customer, currency, invoice_date, due_date, amount, paid_date.",
        )
    fields = set().union(*(set(m.values()) for m in report.column_mapping.values()))
    missing = [f for f in REQUIRED if f not in fields]
    if "customer_id" not in fields and "customer_name" not in fields:
        missing.append("customer_id or customer_name")
    if missing:
        raise IngestError("MISSING_COLUMNS", f"Required column(s) not found: {', '.join(missing)}.")
    if "paid_date" not in fields and require_paid_date:
        raise IngestError(
            "NO_PAID_DATE",
            "The file has no paid-date column (e.g. 'paid_date', 'Date Paid', 'Clearing Date'). The model "
            "learns how long each customer takes to pay from invoices that have been paid, so it cannot "
            "forecast without it. Export the invoice register including paid (cleared) invoices and their "
            "payment dates, not just the open-items aging.",
        )

    report.rows_read = len(records)
    # decide date order from every date-like value in the file
    date_vals = [str(rec.get(f) or "") for rec in records for f in ("invoice_date", "due_date", "paid_date")]
    order = _detect_date_order(date_vals)
    report.date_order = order
    if order == "ambiguous":
        report.warnings.append(
            "Slash dates such as 03/04/2025 appear in both day-first and month-first form; read as month-first."
        )
        order = "month-first"

    clean = []
    dropped = {"blank or totals row": 0, "bad invoice date": 0, "bad amount": 0, "missing currency": 0}
    for rec in records:
        inv_id = _clean_str(rec.get("invoice_id"))
        if not inv_id or re.search(r"\btotal\b|^sub ?total|^grand", inv_id.lower()):
            dropped["blank or totals row"] += 1
            continue
        inv_date = parse_date(rec.get("invoice_date"), order)
        if inv_date is None:
            dropped["bad invoice date"] += 1
            continue
        amount = parse_amount(rec.get("amount"))
        if amount is None:
            dropped["bad amount"] += 1
            continue
        currency = _clean_str(rec.get("currency")).upper()[:3]
        if not re.fullmatch(r"[A-Z]{3}", currency):
            dropped["missing currency"] += 1
            continue
        cust_id = _clean_str(rec.get("customer_id"))
        cust_name = _clean_str(rec.get("customer_name"))
        clean.append(
            {
                "invoice_id": inv_id,
                "customer_id": cust_id or cust_name,
                "customer_name": cust_name or cust_id,
                "segment": _clean_str(rec.get("segment")) or "Unknown",
                "country": _country_code(_clean_str(rec.get("country")), currency),
                "currency": currency,
                "invoice_type": _clean_str(rec.get("invoice_type")) or "Unknown",
                "invoice_date": inv_date,
                "due_date": parse_date(rec.get("due_date"), order),
                "amount": amount,
                "paid_date": parse_date(rec.get("paid_date"), order),
                "_sheet": rec["_sheet"],
            }
        )
    for why, n in dropped.items():
        if n:
            report.warnings.append(f"Dropped {n} row(s): {why}.")
    if not clean:
        raise IngestError("NO_ROWS", "No usable invoice rows were found after cleaning.")

    df = pd.DataFrame(clean)
    dups = df.duplicated("invoice_id", keep="last")
    if dups.any():
        report.warnings.append(f"Removed {int(dups.sum())} duplicate invoice ID(s), keeping the last occurrence.")
        df = df[~dups]
    no_due = df["due_date"].isna()
    if no_due.any():
        report.warnings.append(f"{int(no_due.sum())} invoice(s) had no due date; assumed net 30.")
        df.loc[no_due, "due_date"] = df.loc[no_due, "invoice_date"] + dt.timedelta(days=30)
    bad_paid = df["paid_date"].notna() & (df["paid_date"] < df["invoice_date"])
    if bad_paid.any():
        report.warnings.append(
            f"{int(bad_paid.sum())} invoice(s) were paid before their invoice date; treated as paid on the invoice date."
        )
        df.loc[bad_paid, "paid_date"] = df.loc[bad_paid, "invoice_date"]
    credits = df["amount"] <= 0
    if credits.any():
        report.warnings.append(
            f"Excluded {int(credits.sum())} credit note(s) or zero-value invoice(s) from the model and forecast."
        )
        df = df[~credits]
    no_country = df["country"] == ""
    if no_country.any():
        report.warnings.append(
            f"{int(no_country.sum())} invoice(s) have no country; their payment dates skip weekends only."
        )
    if df["paid_date"].notna().sum() == 0 and require_paid_date:
        raise IngestError(
            "NO_PAID_INVOICES",
            "The paid-date column is empty for every invoice, so there is no payment history to learn from.",
        )

    for c in ("invoice_date", "due_date", "paid_date"):
        df[c] = pd.to_datetime(df[c])
    df = df.drop(columns="_sheet").sort_values(["invoice_date", "invoice_id"]).reset_index(drop=True)
    report.rows_kept = len(df)
    return df, report


def data_hash(df: pd.DataFrame) -> str:
    """SHA-256 of the cleaned invoices, independent of file format and row order."""
    cols = ["invoice_id", "customer_id", "currency", "country", "invoice_date", "due_date", "amount", "paid_date"]
    d = df[cols].sort_values("invoice_id").copy()
    for c in ("invoice_date", "due_date", "paid_date"):
        d[c] = d[c].dt.strftime("%Y-%m-%d").fillna("")
    d["amount"] = d["amount"].map(lambda x: f"{x:.2f}")
    return hashlib.sha256(d.to_csv(index=False).encode()).hexdigest()
