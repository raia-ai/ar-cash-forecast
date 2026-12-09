"""Write the outputs: summary JSON, Excel workbook, fan chart PNG and a PDF of the workbook."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import pandas as pd  # noqa: E402

from .forecast import RunResult  # noqa: E402

INK = "#1f2933"
MUTED = "#6b7785"
BAND = "#9cc3e6"
LINE = "#1f5f99"
ACTUAL = "#c2410c"


def _money(x, _pos=None):
    if abs(x) >= 1e6:
        return f"{x / 1e6:.1f}M"
    if abs(x) >= 1e3:
        return f"{x / 1e3:.0f}k"
    return f"{x:.0f}"


def fan_chart(res: RunResult, path: Path) -> Path:
    w = res.weekly
    s = res.summary
    ccy = s["reporting_currency"]
    labels = [d.strftime("%d %b") for d in w["week_start"]]
    x = range(len(w))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_money))
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
        ax.set_axisbelow(True)

    ax1.bar(x, w["p50"], color=BAND, label="Forecast (median)")
    ax1.errorbar(x, w["p50"], yerr=[w["p50"] - w["p10"], w["p90"] - w["p50"]], fmt="none", ecolor=LINE, capsize=3, lw=1, label="10th–90th percentile")
    if "actual" in w:
        ax1.plot(x, w["actual"], "o", color=ACTUAL, ms=5, label="Actual")
    ax1.set_title(f"Weekly cash receipts ({ccy})", loc="left", color=INK, fontsize=11)
    ax1.legend(frameon=False, fontsize=8, loc="upper right")

    ax2.fill_between(x, w["cum_p10"], w["cum_p90"], color=BAND, alpha=0.6, label="10th–90th percentile")
    ax2.plot(x, w["cum_p50"], color=LINE, lw=2, label="Forecast (median)")
    if "actual_cum" in w:
        ax2.plot(x, w["actual_cum"], "o-", color=ACTUAL, ms=4, lw=1.2, label="Actual")
    ax2.set_title(f"Cumulative receipts ({ccy})", loc="left", color=INK, fontsize=11)
    ax2.legend(frameon=False, fontsize=8, loc="upper left")

    title = f"{s['horizon_weeks']}-week cash forecast from {s['as_of']}" + (" (backtest)" if s["mode"] == "backtest" else "")
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def workbook(res: RunResult, path: Path, chart_png: Path | None) -> Path:
    import xlsxwriter

    s = res.summary
    ccy = s["reporting_currency"]
    wb = xlsxwriter.Workbook(str(path), {"nan_inf_to_errors": True})
    title = wb.add_format({"bold": True, "font_size": 14, "font_color": INK})
    h = wb.add_format({"bold": True, "bg_color": "#e8eef5", "border": 1, "border_color": "#c9d3df", "text_wrap": True, "valign": "top"})
    money = wb.add_format({"num_format": "#,##0", "border": 1, "border_color": "#e5e7eb"})
    money2 = wb.add_format({"num_format": "#,##0.00", "border": 1, "border_color": "#e5e7eb"})
    pct = wb.add_format({"num_format": "0.0%", "border": 1, "border_color": "#e5e7eb"})
    cell = wb.add_format({"border": 1, "border_color": "#e5e7eb"})
    datef = wb.add_format({"num_format": "yyyy-mm-dd", "border": 1, "border_color": "#e5e7eb"})
    note = wb.add_format({"font_color": MUTED, "italic": True, "text_wrap": True, "valign": "top"})
    label = wb.add_format({"bold": True})
    flag = wb.add_format({"bg_color": "#fde8e1", "border": 1, "border_color": "#e5e7eb"})

    def setup(ws, landscape=True):
        if landscape:
            ws.set_landscape()
        ws.set_paper(9)  # A4; LibreOffice scales to Letter fine
        ws.fit_to_pages(1, 0)
        ws.set_margins(0.4, 0.4, 0.5, 0.5)
        ws.hide_gridlines(2)

    def table(ws, row, df, formats, widths=None):
        for c, name in enumerate(df.columns):
            ws.write(row, c, name, h)
        for r, rec in enumerate(df.itertuples(index=False), start=row + 1):
            for c, v in enumerate(rec):
                fmt = formats.get(df.columns[c], cell)
                if v is None or (isinstance(v, float) and pd.isna(v)):
                    ws.write_blank(r, c, None, fmt)
                elif isinstance(v, pd.Timestamp):
                    ws.write_datetime(r, c, v.to_pydatetime(), fmt)
                elif hasattr(v, "isoformat") and not isinstance(v, str):
                    ws.write_datetime(r, c, pd.Timestamp(v).to_pydatetime(), datef)
                else:
                    ws.write(r, c, v.item() if hasattr(v, "item") else v, fmt)
        if widths:
            for c, wdt in enumerate(widths):
                ws.set_column(c, c, wdt)
        ws.repeat_rows(row)
        return row + len(df) + 1

    # ---- Summary
    ws = wb.add_worksheet("Summary")
    setup(ws)
    ws.fit_to_pages(1, 1)
    ws.set_column(0, 0, 40)
    ws.set_column(1, 1, 18)
    ws.set_column(2, 2, 82)
    note = wb.add_format({"font_color": MUTED, "italic": True})
    ws.write(0, 0, f"AR cash forecast — {ccy}", title)
    ws.write(1, 0, f"As of {s['as_of']} · {s['horizon_weeks']} weeks · {s['simulations']:,} simulations · mode: {s['mode']}", note)
    kpis = [
        ("Open AR", s["open_ar"], money, f"{s['open_invoices']:,} open invoices, converted at the as-of exchange rate"),
        ("DSO (days)", s["dso_days"], money2, "Open AR ÷ last 90 days of billings × 90"),
        (f"Expected receipts, {s['horizon_weeks']} weeks (median)", s["forecast_total_p50"], money, "Half the simulations collect more than this, half less"),
        ("Low case (10th percentile)", s["forecast_total_p10"], money, "9 in 10 simulations collect at least this"),
        ("High case (90th percentile)", s["forecast_total_p90"], money, "1 in 10 simulations collect more than this"),
        ("  of which from today's open AR (mean)", s["forecast_from_open_ar_mean"], money, ""),
        ("  of which from invoices not yet issued (mean)", s["forecast_from_new_billings_mean"], money, f"{s['projected_new_invoices']:,} projected invoices (subscriptions, renewals, services, new customers)"),
        ("Top-10 customers' share of open AR", s["top10_customer_share"], pct, f"HHI {s['hhi']:,.0f} (above 1,500 means concentrated)"),
        ("Customers paying slower than last year", len(s["slowing_customers"]), cell, "Median days late up 15+ days more than peers (recent 150 days vs the 12 months before)"),
    ]
    r = 3
    for k, v, fmt, n in kpis:
        ws.write(r, 0, k, label)
        ws.write(r, 1, v, fmt)
        ws.write(r, 2, n, note)
        r += 1
    if s.get("backtest"):
        b = s["backtest"]
        r += 1
        ws.write(r, 0, "Backtest: forecast vs what actually happened", title)
        r += 1
        for k, v, fmt in [
            ("Actual receipts in window", b["actual_total"], money),
            ("Forecast median", b["forecast_total_p50"], money),
            ("Error", b["total_error_pct"] / 100, pct),
            ("Actual inside 10th–90th percentile range?", "Yes" if b["total_within_p10_p90"] else "No", cell),
            ("Weekly mean absolute % error", b["weekly_mape"], pct),
            (f"Weeks inside their 10th–90th range (of {s['horizon_weeks']})", b["weeks_within_p10_p90"], cell),
        ]:
            ws.write(r, 0, k, label)
            ws.write(r, 1, v, fmt)
            r += 1
    r += 1
    ws.write(r, 0, "Run signature", label)
    ws.write(r, 1, s["run_signature"], cell)
    ws.write(r, 2, "Changes if the input, exchange rates, holidays or results change", note)
    r += 1
    for k in ("input_sha256", "fx_rates_sha256", "holidays_sha256"):
        ws.write(r, 0, k, label)
        ws.write(r, 1, s[k][:16] + "…", cell)
        r += 1
    if chart_png and chart_png.exists():
        # 1950 x 720 px chart; 0.5 keeps it inside columns A-C
        ws.insert_image(r + 1, 0, str(chart_png), {"x_scale": 0.5, "y_scale": 0.5})
        r += 20
    ws.print_area(0, 0, r, 2)
    note = wb.add_format({"font_color": MUTED, "italic": True, "text_wrap": True, "valign": "top"})

    # ---- Weekly forecast
    ws = wb.add_worksheet("13-Week Forecast")
    setup(ws)
    ws.write(0, 0, f"Weekly cash receipts ({ccy})", title)
    cols = ["week", "week_start", "week_end", "p10", "p50", "p90", "mean_open_ar", "mean_new_billings", "cum_p50"]
    if "actual" in res.weekly:
        cols += ["actual", "actual_open_ar", "actual_new_billings", "actual_cum"]
    wk = res.weekly[cols].rename(
        columns={
            "p10": "Low (P10)", "p50": "Median (P50)", "p90": "High (P90)", "mean_open_ar": "From open AR (mean)",
            "mean_new_billings": "From new invoices (mean)", "cum_p50": "Cumulative median", "actual": "Actual",
            "actual_open_ar": "Actual from open AR", "actual_new_billings": "Actual from new invoices", "actual_cum": "Actual cumulative",
        }
    )
    end = table(ws, 2, wk, {c: money for c in wk.columns if c not in ("week", "week_start", "week_end")}, [6, 12, 12] + [16] * (len(wk.columns) - 3))
    ch = wb.add_chart({"type": "line"})
    n = len(wk)
    for col_name, color, dash in (("Low (P10)", BAND, "dash"), ("Median (P50)", LINE, "solid"), ("High (P90)", BAND, "dash")):
        ci = list(wk.columns).index(col_name)
        ch.add_series({"name": col_name, "categories": ["13-Week Forecast", 3, 1, 2 + n, 1], "values": ["13-Week Forecast", 3, ci, 2 + n, ci], "line": {"color": color, "dash_type": dash, "width": 2}})
    if "Actual" in wk:
        ci = list(wk.columns).index("Actual")
        ch.add_series({"name": "Actual", "categories": ["13-Week Forecast", 3, 1, 2 + n, 1], "values": ["13-Week Forecast", 3, ci, 2 + n, ci], "line": {"none": True}, "marker": {"type": "circle", "size": 6, "fill": {"color": ACTUAL}, "border": {"color": ACTUAL}}})
    ch.set_title({"name": f"Weekly receipts ({ccy})"})
    ch.set_x_axis({"num_format": "dd mmm", "date_axis": False})
    ch.set_y_axis({"num_format": "#,##0", "major_gridlines": {"visible": True, "line": {"color": "#e5e7eb"}}})
    ch.set_legend({"position": "bottom"})
    ch.set_size({"width": 900, "height": 340})
    ws.insert_chart(end + 2, 0, ch)

    # ---- Collections priority
    ws = wb.add_worksheet("Collections Priority")
    setup(ws)
    ws.write(0, 0, "Open invoices ranked by the amount expected to end up 90+ days past due (amount × chance)", title)
    pr = res.priority.rename(
        columns={
            "amount": "amount (local)", "amount_rpt_spot": f"amount ({ccy})", "p_paid_30d": "chance paid in 30 days",
            "p_paid_in_window": f"chance paid in {s['horizon_weeks']} weeks", "p_90plus_late": "chance 90+ days late",
            "at_risk_90plus": f"expected 90+ days late ({ccy})", "customer_slowing": "customer slowing?",
        }
    )
    pr["customer slowing?"] = pr["customer slowing?"].map({True: "Yes", False: ""})
    fm = {f"amount ({ccy})": money, "amount (local)": money2, f"expected 90+ days late ({ccy})": money,
          "chance paid in 30 days": pct, f"chance paid in {s['horizon_weeks']} weeks": pct, "chance 90+ days late": pct,
          "invoice_date": datef, "due_date": datef, "expected_pay_date": datef}
    end = table(ws, 2, pr, fm, [6, 14, 10, 30, 20, 7, 7, 13, 13, 11, 11, 10, 13, 11, 11, 11, 14, 10])
    ws.autofilter(2, 0, end - 1, len(pr.columns) - 1)
    ws.freeze_panes(3, 4)
    ws.conditional_format(3, len(pr.columns) - 1, end - 1, len(pr.columns) - 1, {"type": "cell", "criteria": "==", "value": '"Yes"', "format": flag})

    # ---- Customer trends
    ws = wb.add_worksheet("Customer Trends")
    setup(ws)
    ws.write(0, 0, "Median days late: invoices due in the last 150 days vs the 12 months before (open invoices count with days overdue so far)", title)
    tr = res.trends[["customer_id", "customer_name", "segment", "country", "base_n", "base_median_days_late", "recent_n",
                     "recent_median_days_late", "recent_still_open", "change_days", "change_vs_peers", "open_ar", "slowing"]].copy()
    tr["slowing"] = tr["slowing"].map({True: "Yes", False: ""})
    tr = tr.rename(columns={
        "base_n": "invoices (before)", "base_median_days_late": "median days late (before)", "recent_n": "invoices (recent)",
        "recent_median_days_late": "median days late (recent)", "recent_still_open": "recent still open",
        "change_days": "change (days)", "change_vs_peers": "change vs peers (days)", "open_ar": f"open AR ({ccy})", "slowing": "slowing?",
    })
    one = wb.add_format({"num_format": "0.0", "border": 1, "border_color": "#e5e7eb"})
    end = table(ws, 2, tr, {"median days late (before)": one, "median days late (recent)": one, "change (days)": one, "change vs peers (days)": one, f"open AR ({ccy})": money}, [11, 30, 20, 7, 10, 12, 10, 12, 9, 9, 11, 13, 9])
    ws.autofilter(2, 0, end - 1, len(tr.columns) - 1)
    ws.conditional_format(3, len(tr.columns) - 1, end - 1, len(tr.columns) - 1, {"type": "cell", "criteria": "==", "value": '"Yes"', "format": flag})

    # ---- Aging and concentration
    ws = wb.add_worksheet("AR Aging & Concentration")
    setup(ws, landscape=False)
    ws.write(0, 0, f"AR aging by days past due ({ccy})", title)
    ag = res.aging.rename(columns={"bucket": "days past due"})
    ag["days past due"] = ag["days past due"].astype(str)
    end = table(ws, 2, ag, {"amount": money, "share": pct}, [16, 10, 14, 10])
    ws.write(end + 1, 0, "Largest open balances by customer", title)
    cc = res.concentration.head(25)
    table(ws, end + 3, cc, {"open_ar": money, "share": pct, "cumulative_share": pct}, [12, 32, 14, 10, 10, 14])

    # ---- Model and data quality
    ws = wb.add_worksheet("Model & Data")
    setup(ws, landscape=False)
    ws.set_column(0, 0, 42)
    ws.set_column(1, 1, 60)
    ws.write(0, 0, "How the forecast was made", title)
    m = s["model"]
    rows = [
        ("Payment-timing model", "XGBoost accelerated-failure-time survival model; open invoices are treated as 'not paid yet' (censored)"),
        ("Distribution / spread chosen", f"{m['chosen_distribution']} / {m['chosen_sigma']} (picked on a time-ordered validation set)"),
        ("Shared monthly timing shock", f"{m['monthly_timing_shock_tau']}"),
        ("Invoices used for training", f"{m['train_rows']:,} ({m['censored_rows']:,} still open)"),
        ("Typical error predicting pay date (validation)", f"{m['val_median_abs_error_days']} days (naive guess: {m['naive_median_abs_error_days']} days)"),
        ("Annual renewal rate used", f"{s['new_billings_projection'].get('annual_renewal_rate', '-')}"),
        ("One-off billing volume spread", f"{s['new_billings_projection'].get('oneoff_volume_spread', '-')}"),
    ]
    rr = 2
    for k, v in rows:
        ws.write(rr, 0, k, label)
        ws.write(rr, 1, str(v), note)
        rr += 1
    rr += 1
    ws.write(rr, 0, "What drives the predictions (share of model gain)", title)
    rr += 1
    for k, v in list(res.importance.items())[:12]:
        ws.write(rr, 0, k, cell)
        ws.write(rr, 1, v, pct)
        rr += 1
    rr += 1
    ws.write(rr, 0, "Data quality and sources", title)
    rr += 1
    msgs = list(s["data_notes"]) + list(s["source_notes"])
    ing = res.ingest
    msgs.insert(0, f"Read {ing['rows_kept']:,} invoices from sheet(s): {', '.join(ing['sheets_used'])}" + (f" (skipped: {', '.join(ing['sheets_skipped'])})" if ing["sheets_skipped"] else ""))
    for sheet, mp in ing["column_mapping"].items():
        msgs.append(f"Columns in '{sheet}': " + ", ".join(f"{k} → {v}" for k, v in mp.items()))
    for msg in msgs:
        ws.write(rr, 0, "•", label)
        ws.write(rr, 1, msg, note)
        ws.set_row(rr, 30 if len(msg) > 70 else None)
        rr += 1
    wb.close()
    return path


def find_soffice() -> str | None:
    for name in ("soffice", "libreoffice"):
        p = shutil.which(name)
        if p:
            return p
    mac = "/Applications/LibreOffice.app/Contents/MacOS/soffice"
    return mac if os.path.exists(mac) else None


def to_pdf(xlsx: Path, timeout: int = 180) -> Path:
    """Convert the workbook to PDF with LibreOffice running without a display."""
    soffice = find_soffice()
    if not soffice:
        raise RuntimeError("LibreOffice (soffice) is not installed; install libreoffice-calc or pass --no-pdf.")
    with tempfile.TemporaryDirectory() as profile:
        cmd = [
            soffice, f"-env:UserInstallation=file://{profile}", "--headless", "--norestore",
            "--convert-to", "pdf", "--outdir", str(xlsx.parent), str(xlsx),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    pdf = xlsx.with_suffix(".pdf")
    if proc.returncode != 0 or not pdf.exists():
        raise RuntimeError(f"LibreOffice could not convert the workbook: {proc.stderr.strip() or proc.stdout.strip()}")
    return pdf


def write_all(res: RunResult, out_dir: str | Path, pdf: bool = True) -> list[str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{'backtest' if res.summary['mode'] == 'backtest' else 'forecast'}_{res.summary['as_of']}_{res.summary['reporting_currency']}"
    artifacts = []
    png = fan_chart(res, out / f"{stem}_chart.png")
    artifacts.append(str(png))
    xlsx = workbook(res, out / f"{stem}.xlsx", png)
    artifacts.append(str(xlsx))
    res.priority.to_csv(out / f"{stem}_collections.csv", index=False)
    artifacts.append(str(out / f"{stem}_collections.csv"))
    if pdf:
        try:
            artifacts.append(str(to_pdf(xlsx)))
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            res.summary.setdefault("warnings", []).append(f"PDF not created: {e}")
    summary_path = out / f"{stem}_summary.json"
    artifacts.append(str(summary_path))
    res.summary["artifacts"] = artifacts
    summary_path.write_text(json.dumps(res.summary, indent=2, default=str))
    return artifacts
