"""Command line: arcast doctor | inspect | generate | forecast | backtest | verify.

Human-readable progress and tables go to stderr. With --json, stdout carries exactly one JSON
document, so agents and scripts can parse it.

Exit codes: 0 ok, 1 unexpected error, 2 input problem, 3 cannot model this data,
4 network problem, 5 verification mismatch, 6 environment unhealthy.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import traceback
from pathlib import Path

from rich.console import Console
from rich.table import Table

from . import __version__

err = Console(stderr=True, highlight=False)

EXIT_OK, EXIT_ERROR, EXIT_INPUT, EXIT_MODEL, EXIT_NETWORK, EXIT_VERIFY, EXIT_ENV = 0, 1, 2, 3, 4, 5, 6
MODEL_CODES = {"NO_PAID_DATE", "NO_PAID_INVOICES", "TOO_LITTLE_HISTORY", "NO_OPEN_INVOICES", "BACKTEST_WINDOW"}


def _date(s: str) -> dt.date:
    try:
        return dt.date.fromisoformat(s)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"expected a date like 2026-06-30, got {s!r}") from e


def _emit(obj: dict, as_json: bool) -> None:
    if as_json:
        sys.stdout.write(json.dumps(obj, indent=2, default=str) + "\n")


def _fail(code: int, kind: str, message: str, as_json: bool, **extra) -> int:
    err.print(f"[bold red]Error ({kind}):[/] {message}")
    _emit({"ok": False, "error": kind, "message": message, **extra}, as_json)
    return code


# ------------------------------------------------------------------ commands


def cmd_doctor(a) -> int:
    from .doctor import run_doctor

    res = run_doctor(offline=a.offline)
    t = Table(title=f"arcast doctor — {res['platform']}", title_justify="left")
    for c in ("check", "status", "detail"):
        t.add_column(c)
    for c in res["checks"]:
        status = "[green]ok[/]" if c["ok"] else ("[red]FAIL[/]" if c["level"] == "critical" else "[yellow]missing[/]")
        t.add_row(c["check"], status, c["detail"])
    err.print(t)
    err.print("[bold green]Environment is ready.[/]" if res["healthy"] else "[bold red]Environment is NOT ready; fix the FAIL rows.[/]")
    _emit(res, a.json)
    return EXIT_OK if res["healthy"] else EXIT_ENV


def cmd_inspect(a) -> int:
    from .ingest import IngestError, data_hash, load_invoices

    try:
        df, rep = load_invoices(a.input, require_paid_date=False)
    except IngestError as e:
        return _fail(EXIT_INPUT if e.code not in MODEL_CODES else EXIT_MODEL, e.code, e.message, a.json)
    has_paid = df["paid_date"].notna().any()
    info = {
        "ok": True,
        "file": a.input,
        "invoices": len(df),
        "customers": int(df["customer_id"].nunique()),
        "currencies": df["currency"].value_counts().to_dict(),
        "countries": df["country"].value_counts().to_dict(),
        "invoice_dates": [str(df["invoice_date"].min().date()), str(df["invoice_date"].max().date())],
        "paid_invoices": int(df["paid_date"].notna().sum()),
        "open_invoices": int(df["paid_date"].isna().sum()),
        "latest_date_in_file": str(max(df["invoice_date"].max(), df["paid_date"].max() if has_paid else df["invoice_date"].max()).date()),
        "can_forecast": bool(has_paid),
        "input_sha256": data_hash(df),
        **rep.to_dict(),
    }
    t = Table(title=f"Inspect {a.input}", title_justify="left", show_header=False)
    for k in ("invoices", "customers", "currencies", "invoice_dates", "paid_invoices", "open_invoices", "latest_date_in_file", "sheets_used", "date_order", "warnings"):
        t.add_row(k, str(info[k]))
    err.print(t)
    for sheet, m in rep.column_mapping.items():
        err.print(f"[dim]{sheet}:[/] " + ", ".join(f"{k} → {v}" for k, v in m.items()))
    _emit(info, a.json)
    return EXIT_OK


def cmd_generate(a) -> int:
    from .generate import generate, write_csv, write_messy_xlsx

    df = generate(seed=a.seed, n_customers=a.customers, export_date=a.export_date)
    write_csv(df, a.out)
    out = {"ok": True, "csv": a.out, "rows": len(df), "open_invoices": int((df["paid_date"] == "").sum())}
    if a.messy_xlsx:
        write_messy_xlsx(df, a.messy_xlsx, seed=a.seed)
        out["messy_xlsx"] = a.messy_xlsx
    err.print(f"Wrote {len(df):,} synthetic invoices to {a.out}" + (f" and {a.messy_xlsx}" if a.messy_xlsx else ""))
    _emit(out, a.json)
    return EXIT_OK


def _run(a, mode: str) -> tuple[int, dict | None]:
    from .external import NetworkError
    from .forecast import RunConfig, run
    from .ingest import IngestError
    from .report import write_all

    cfg = RunConfig(
        input=a.input, mode=mode, as_of=a.as_of, currency=a.currency.upper(), weeks=a.weeks, sims=a.sims,
        seed=a.seed, offline=a.offline, include_recurring=not a.open_ar_only, top=a.top,
    )
    try:
        with err.status("Starting…") as st:
            res = run(cfg, progress=lambda m: st.update(m + "…"))
            st.update("Writing reports…")
            write_all(res, a.out, pdf=not a.no_pdf)
    except IngestError as e:
        return _fail(EXIT_MODEL if e.code in MODEL_CODES else EXIT_INPUT, e.code, e.message, a.json), None
    except NetworkError as e:
        hint = "" if a.offline else " Check network access to that host, or rerun with --offline (bundled data covers the sample file only)."
        return _fail(EXIT_NETWORK, "NETWORK", str(e) + hint, a.json, host=e.host), None
    s = res.summary
    ccy = s["reporting_currency"]
    t = Table(title=f"{s['horizon_weeks']}-week cash forecast from {s['as_of']} ({ccy})", title_justify="left")
    for c in ["week", "starts", "low P10", "median", "high P90"] + (["actual"] if s.get("backtest") else []):
        t.add_column(c, justify="right")
    for w in s["weekly"]:
        row = [str(w["week"]), w["week_start"], f"{w['p10']:,.0f}", f"{w['p50']:,.0f}", f"{w['p90']:,.0f}"]
        if "actual" in w:
            row.append(f"{w['actual']:,.0f}")
        t.add_row(*row)
    t.add_section()
    t.add_row("total", "", f"{s['forecast_total_p10']:,.0f}", f"{s['forecast_total_p50']:,.0f}", f"{s['forecast_total_p90']:,.0f}", *([f"{s['backtest']['actual_total']:,.0f}"] if s.get("backtest") else []))
    err.print(t)
    err.print(f"Open AR {s['open_ar']:,.0f} {ccy} across {s['open_invoices']} invoices · DSO {s['dso_days']} days · {len(s['slowing_customers'])} customers slowing")
    if s.get("backtest"):
        b = s["backtest"]
        err.print(f"Backtest: forecast {b['forecast_total_p50']:,.0f} vs actual {b['actual_total']:,.0f} ({b['total_error_pct']:+.1f}%), {b['weeks_within_p10_p90']}/{s['horizon_weeks']} weeks inside P10–P90")
    for w in s.get("warnings", []):
        err.print(f"[yellow]Warning:[/] {w}")
    err.print(f"Run signature [bold]{s['run_signature']}[/] · files in {a.out}/")
    for p in s["artifacts"]:
        err.print(f"  [dim]{p}[/]")
    _emit({"ok": True, **s}, a.json)
    return EXIT_OK, s


def cmd_forecast(a) -> int:
    return _run(a, "forecast")[0]


def cmd_backtest(a) -> int:
    return _run(a, "backtest")[0]


def cmd_verify(a) -> int:
    exp_path = Path(a.expected)
    if not exp_path.exists():
        return _fail(EXIT_INPUT, "FILE_NOT_FOUND", f"Expected-results file not found: {exp_path}", a.json)
    exp = json.loads(exp_path.read_text())
    p = exp["params"]
    root = exp_path.resolve().parent.parent
    ns = argparse.Namespace(
        input=str(root / p["input"]), as_of=_date(p["as_of"]), currency=p["currency"], weeks=p["weeks"], sims=p["sims"],
        seed=p["seed"], offline=a.offline, open_ar_only=False, top=p["top"], out=a.out, no_pdf=True, json=False,
    )
    code, s = _run(ns, "backtest")
    if s is None:
        return _fail(code, "RUN_FAILED", "The reference backtest did not run; see the error above.", a.json)
    checks = []

    def same(name, got, want):
        checks.append({"check": name, "ok": got == want, "got": got, "expected": want})

    def close(name, got, want, rel):
        ok = abs(got - want) <= rel * max(abs(want), 1.0)
        checks.append({"check": name, "ok": ok, "got": got, "expected": want, "tolerance": f"{rel:.1%}"})

    e = exp["expected"]
    same("input_sha256", s["input_sha256"], e["input_sha256"])
    same("fx_rates_sha256", s["fx_rates_sha256"], e["fx_rates_sha256"])
    same("holidays_sha256", s["holidays_sha256"], e["holidays_sha256"])
    same("open_invoices", s["open_invoices"], e["open_invoices"])
    close("open_ar", s["open_ar"], e["open_ar"], 0.0001)
    close("backtest actual_total", s["backtest"]["actual_total"], e["actual_total"], 0.0001)
    close("forecast_total_p50", s["forecast_total_p50"], e["forecast_total_p50"], 0.02)
    close("forecast_total_p10", s["forecast_total_p10"], e["forecast_total_p10"], 0.03)
    close("forecast_total_p90", s["forecast_total_p90"], e["forecast_total_p90"], 0.03)
    exact = s["run_signature"] == e["run_signature"]
    numbers_ok = all(c["ok"] for c in checks)
    t = Table(title="arcast verify", title_justify="left")
    for c in ("check", "result", "got", "expected"):
        t.add_column(c)
    for c in checks:
        t.add_row(c["check"], "[green]ok[/]" if c["ok"] else "[red]MISMATCH[/]", str(c["got"])[:24], str(c["expected"])[:24])
    t.add_row("run_signature (exact)", "[green]ok[/]" if exact else "[yellow]differs[/]", s["run_signature"], e["run_signature"])
    err.print(t)
    if numbers_ok and exact:
        err.print("[bold green]PASS: identical results.[/]")
    elif numbers_ok:
        err.print("[bold yellow]PASS (within tolerance):[/] numbers match but the signature differs, which happens across CPU types or library builds.")
    else:
        err.print("[bold red]FAIL: results differ from the reference run.[/]")
    out = {"ok": numbers_ok, "exact_signature_match": exact, "checks": checks, "run_signature": s["run_signature"], "expected_signature": e["run_signature"]}
    _emit(out, a.json)
    return EXIT_OK if numbers_ok else EXIT_VERIFY


# ------------------------------------------------------------------ parser


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="arcast", description="13-week cash forecast and collections priorities from an AR invoice export.")
    p.add_argument("--version", action="version", version=f"arcast {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp, json_only=False):
        sp.add_argument("--json", action="store_true", help="print one JSON document to stdout")
        if not json_only:
            sp.add_argument("--offline", action="store_true", help="use bundled exchange rates and holidays (sample data only)")

    sp = sub.add_parser("doctor", help="check that this machine can run the forecaster")
    common(sp)
    sp.set_defaults(fn=cmd_doctor)

    sp = sub.add_parser("inspect", help="show how a file is read: columns, dates, warnings; no modelling")
    sp.add_argument("input")
    common(sp, json_only=True)
    sp.set_defaults(fn=cmd_inspect)

    sp = sub.add_parser("generate", help="write synthetic test data")
    sp.add_argument("--out", default="examples/sample_ar.csv")
    sp.add_argument("--messy-xlsx", default=None, help="also write a deliberately messy Excel version")
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--customers", type=int, default=260)
    sp.add_argument("--export-date", type=_date, default=dt.date(2026, 11, 30))
    common(sp, json_only=True)
    sp.set_defaults(fn=cmd_generate)

    def run_args(sp, as_of_required=False):
        sp.add_argument("input", help="CSV or Excel invoice export")
        sp.add_argument("--as-of", type=_date, required=as_of_required, help="forecast start date (default: latest date in the file)")
        sp.add_argument("--currency", default="USD", help="reporting currency (default USD)")
        sp.add_argument("--weeks", type=int, default=13)
        sp.add_argument("--sims", type=int, default=10_000)
        sp.add_argument("--seed", type=int, default=7)
        sp.add_argument("--top", type=int, default=20, help="invoices to list in the collections summary")
        sp.add_argument("--out", default="reports", help="output folder")
        sp.add_argument("--no-pdf", action="store_true", help="skip the LibreOffice PDF")
        sp.add_argument("--open-ar-only", action="store_true", help="forecast collections of today's open invoices only")
        common(sp)

    sp = sub.add_parser("forecast", help="forecast cash receipts from the as-of date")
    run_args(sp)
    sp.set_defaults(fn=cmd_forecast)

    sp = sub.add_parser("backtest", help="forecast from a past date and compare with what was actually collected")
    run_args(sp, as_of_required=True)
    sp.set_defaults(fn=cmd_backtest)

    sp = sub.add_parser("verify", help="rerun the reference backtest and compare with the stored expected results")
    sp.add_argument("--expected", default="expected/backtest_2026-06-30_USD.json")
    sp.add_argument("--out", default="reports/verify")
    common(sp)
    sp.set_defaults(fn=cmd_verify)
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return a.fn(a)
    except KeyboardInterrupt:
        return 130
    except Exception as e:  # noqa: BLE001
        err.print(traceback.format_exc())
        return _fail(EXIT_ERROR, "UNEXPECTED", f"{type(e).__name__}: {e}", getattr(a, "json", False))


if __name__ == "__main__":
    sys.exit(main())
