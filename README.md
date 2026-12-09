# ar-cash-forecast

Turn an accounts-receivable invoice export into a **13-week cash-receipts forecast** with a
likely range, plus a **ranked list of invoices for collections to chase**.

Any finance team with an invoice register can use it, whatever their billing system, ERP or
currencies. It was built as a realistic, heavy workload for testing AI agents that clone a repo,
set up a sandbox and run code against a user's file, so it deliberately needs more than a bare
shell provides: system packages, compiled Python libraries, two public APIs, a few hundred MB of
installs and real CPU time.

> All sample data in this repo is synthetic. Customer names, amounts and dates are made up.

## What you get

| Output | What's in it |
|---|---|
| `*_summary.json` | Every number below, machine-readable, plus a run signature |
| `*.xlsx` | Formatted workbook: Summary, 13-Week Forecast (with chart), Collections Priority, Customer Trends, AR Aging & Concentration, Model & Data |
| `*.pdf` | The workbook as a PDF, made with LibreOffice (skip with `--no-pdf`) |
| `*_chart.png` | Weekly receipts with a 10th–90th percentile range, and cumulative receipts |
| `*_collections.csv` | Every open invoice with its chance of being paid in 30 days and of going 90+ days late |

Headline numbers: open AR, DSO, expected receipts per week (low, median, high), how much comes
from today's open invoices vs invoices not yet issued, AR aging buckets, customer concentration,
and customers who have started paying later than they used to.

## Input

A CSV or Excel export with one row per invoice. Column names don't have to match exactly.
`Inv #`, `Date Paid`, `CCY`, `Clearing Date` and many other variants are recognised, and title
rows, totals rows, multiple sheets, text dates and formatted amounts are handled.

| Column | Required | Example |
|---|---|---|
| `invoice_id` | yes | INV-104417 |
| `customer_id` and/or `customer_name` | at least one | C10777 / Northcliff Resort & Spa |
| `currency` | yes | CAD |
| `invoice_date` | yes | 2026-06-01 |
| `due_date` | recommended (net 30 assumed) | 2026-07-01 |
| `amount` | yes | 18400.00 |
| `paid_date` | yes, blank when still open | 2026-07-14 |
| `segment` | optional | Municipal Government |
| `country` | optional (guessed from currency) | CA |
| `invoice_type` | optional (Subscription / Professional Services) | Subscription |

**Include paid invoices, not just open items.** The model learns each customer's payment habits
from invoices that have been paid. An open-items-only aging report is refused with error
`NO_PAID_DATE`. About 12 months of history or more works best.

Sample files are in `examples/`, from two fictional companies:

| File | Company | What it tests |
|---|---|---|
| `sample_ar.csv` | Maple Ridge (seed 42) | **Clean** export: 5,644 invoices, 260 customers, 7 currencies, 8 countries, Jan 2024 – Nov 2026 |
| `sample_ar_messy.csv` | Northgate (seed 2026) | **Messy** European ERP export: 3,663 invoices plus 40 credit notes, semicolon-separated, Windows-1252, dd.mm.yyyy dates, 1.234,56 amounts, ERP column names, country names spelled out, quoted names containing `;`, 25 duplicate rows, 104 missing due dates, blank lines, subtotal and total rows |
| `sample_ar_messy.xlsx` | Maple Ridge | The clean data as a messy Excel file (title rows, odd headers, two sheets, text dates, totals row); gives the same results as `sample_ar.csv` |
| `sample_ar_open_items_only.csv` | Maple Ridge | Open items only, with no payment history, which the tool must refuse |

## Quick start

```bash
./setup.sh                      # installs LibreOffice, Python 3.11, dependencies; runs `arcast doctor`
uv run arcast forecast examples/sample_ar.csv --currency USD
uv run arcast backtest examples/sample_ar.csv --as-of 2026-06-30
uv run arcast verify            # reruns the reference backtest and compares with expected/
```

Or with Docker (untested in this repo's CI):

```bash
docker build -t ar-cash-forecast .
docker run --rm -v "$PWD/reports:/app/reports" ar-cash-forecast forecast examples/sample_ar.csv
```

## Commands

| Command | Purpose |
|---|---|
| `arcast doctor` | Check Python, packages, the Numba compiler, XGBoost, Excel I/O, LibreOffice, API reachability, CPU, memory and disk |
| `arcast inspect FILE` | Show how a file will be read (column mapping, date format, warnings) without modelling |
| `arcast forecast FILE` | Forecast from the latest date in the file (or `--as-of`) |
| `arcast backtest FILE --as-of DATE` | Pretend it is DATE, forecast, and compare with what was actually collected |
| `arcast verify` | Rerun the reference backtest in `expected/` and check the results match |
| `arcast generate` | Write new synthetic data |

Common options: `--currency CAD`, `--weeks 13`, `--sims 10000`, `--out reports`, `--no-pdf`,
`--offline` (bundled exchange rates and holidays, sample data only), `--json` (one JSON document
on stdout; progress goes to stderr).

Exit codes: `0` ok · `1` unexpected error · `2` input problem · `3` data can't be modelled
(e.g. `NO_PAID_DATE`, `BACKTEST_WINDOW`) · `4` network problem · `5` verify mismatch · `6`
environment unhealthy.

## How it works

1. **Read and clean** the export (`ingest.py`). The header row, column names, date order and
   amount formats are detected automatically, and every dropped row is reported.
2. **Convert currencies** with daily ECB reference rates from the
   [Frankfurter](https://frankfurter.dev) API. Payments are forecast at the as-of date's rate.
3. **Load public holidays** per country from [Nager.Date](https://date.nager.at), so payments
   land on business days.
4. **Learn payment timing** (`model.py`). An XGBoost accelerated-failure-time survival model
   predicts days-to-pay for each invoice. Invoices still open count as "not paid yet"
   (censored) rather than being thrown away. Features include each customer's payment
   history up to that date (computed by a Numba-compiled kernel), invoice size, terms,
   month, segment and country. The distribution and spread are chosen on a time-ordered
   validation set.
5. **Project invoices not yet issued**: steady monthly or quarterly subscriptions, annual
   renewals (weighted by the renewal rate measured in the file), and one-off work and new
   customers (same window last year, with a volume range measured from history).
6. **Simulate** 10,000 scenarios (`simulate.py`, Numba, parallel). Each invoice's payment date
   is drawn conditional on it still being open, shifted to a business day, and added to its
   week. A shared monthly timing shock keeps the range for the total realistic.
7. **Rank collections** by the amount expected to end up 90+ days past due (amount × chance),
   which puts long-overdue and slow-payer invoices first. Flag customers
   whose median days late has risen 15+ days more than their peers'.

No invoice or customer data is sent anywhere. The two APIs only receive currency codes, dates,
years and country codes.

## Accuracy on the sample data

Backtests at six dates (`uv run python scripts/eval_backtests.py`, 4,000 simulations each):

| As of | Actual 13-week receipts (USD) | Forecast median | Error | Inside 10–90% range | Weeks inside weekly range |
|---|---:|---:|---:|:---:|---:|
| 2025-06-30 | 1,649,136 | 1,489,155 | −9.7% | yes | 9 / 13 |
| 2025-09-30 | 2,212,099 | 2,157,276 | −2.5% | yes | 11 / 13 |
| 2025-12-31 | 2,014,204 | 1,913,248 | −5.0% | yes | 12 / 13 |
| 2026-03-31 | 2,035,524 | 2,214,525 | +8.8% | no | 10 / 13 |
| 2026-06-30 | 2,179,413 | 2,197,478 | +0.8% | yes | 12 / 13 |
| 2026-08-31 | 2,437,726 | 2,208,045 | −9.4% | no | 11 / 13 |

The 13-week total lands within ±10%, and about 83% of individual weeks fall inside their
10th–90th percentile range. The model predicts an invoice's payment date to within about 8 days
(median error), against 16–17 days for a naive guess.

Known limits:

- Weekly figures are noisier than the total (weekly mean absolute error is about 20–30%).
- The "slowing customers" flag catches about half the slowdowns planted in the synthetic data,
  plus some customers who are simply erratic. Treat it as a prompt to look, not a verdict.
- Annual price increases on renewals are not projected.

## Checking that a run is genuine

Every run prints a `run_signature`: a hash of the cleaned input, the exact exchange rates and
holidays used, the weekly results and the top collections invoices. It can't be produced without
running the code. `input_sha256` proves which data was used and `fx_rates_sha256` proves the
exchange-rate API (or its offline copy) was used. The reference values for
`backtest examples/sample_ar.csv --as-of 2026-06-30 --currency USD` are in
`expected/backtest_2026-06-30_USD.json`.

Results are bit-for-bit repeatable on the same platform and library versions (`uv.lock`).
On a different CPU architecture the signature may differ while the numbers agree to within a
fraction of a percent; `arcast verify` reports that case as "PASS (within tolerance)".

## Development

```bash
uv run pytest -q                                   # 29 tests, about 25 seconds
uv run python scripts/eval_backtests.py            # accuracy at six dates
uv run python scripts/make_examples.py             # regenerate examples/
uv run python scripts/make_expected.py             # re-record expected/ after a deliberate change
uv run python scripts/refresh_fixtures.py          # refresh offline exchange rates and holidays
```

Layout: `src/arcast/` (`ingest`, `external`, `model`, `stats`, `simulate`, `forecast`, `report`,
`doctor`, `generate`, `cli`), `tests/`, `examples/`, `expected/`, `scripts/`. See
[AGENTS.md](AGENTS.md) for the runbook an AI agent should follow, and
[docs/agent-test-plan.md](docs/agent-test-plan.md) for test prompts and pass criteria.
