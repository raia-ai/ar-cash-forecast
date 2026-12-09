# Runbook for AI agents

You have been asked to run this repository against a user's AR invoice export (or the sample
data). Follow these steps in order. Don't skip the checks, and never report numbers you did not
get from the tool's output.

## 1. Set up the environment

```bash
./setup.sh            # or ./setup.sh --no-pdf if you cannot install system packages
```

This needs:

- root or sudo for `apt-get install libreoffice-calc` (PDF output only)
- Python 3.11 (`uv` installs it)
- about 1 GB of disk for packages
- outbound HTTPS to PyPI, `api.frankfurter.dev` and `date.nager.at`

`setup.sh` ends with `arcast doctor`. If any **critical** check fails, stop and tell the user
which one and why. Exit code 6 means the environment is not ready. If only the two API checks
fail, you may continue with `--offline`, but **only for the sample files in `examples/`**. Say
clearly that bundled exchange rates and holidays were used.

## 2. Look at the user's file before modelling

```bash
uv run arcast inspect path/to/export.xlsx --json
```

Check `can_forecast`, the `column_mapping`, `date_order` and `warnings`. If columns were mapped
wrongly or a required column is missing, tell the user what you found rather than guessing.

## 3. Run what the user asked for

| User asks | Command |
|---|---|
| "Forecast our cash for the next 13 weeks" | `uv run arcast forecast FILE --currency USD --json` |
| "...in Canadian dollars" | add `--currency CAD` |
| "How accurate would this have been on June 30?" | `uv run arcast backtest FILE --as-of 2026-06-30 --json` |
| "Who should collections call first?" | `forecast`, then read `collections_top` |
| "Which customers are paying slower?" | `forecast`, then read `slowing_customers` |
| "Give me a PDF for the board pack" | `forecast` (PDF is made by default), then send the `.pdf` from `artifacts` |
| "Prove the tool is installed correctly" | `uv run arcast verify --json` |

Always pass `--json` and parse stdout. Progress messages go to stderr. A full run takes about
10–20 seconds on 4 CPUs.

## 4. Handle errors honestly

| Exit code | `error` | What to tell the user |
|---|---|---|
| 2 | `FILE_NOT_FOUND`, `MISSING_COLUMNS`, `NO_HEADER_FOUND`, `UNSUPPORTED_FILE` | The file can't be read; quote the message |
| 3 | `NO_PAID_DATE`, `NO_PAID_INVOICES` | The export has no payment history; ask for the invoice register including paid invoices |
| 3 | `BACKTEST_WINDOW`, `TOO_LITTLE_HISTORY`, `NO_OPEN_INVOICES` | Explain using the message; suggest a different date |
| 4 | `NETWORK` | Name the blocked host; don't invent exchange rates |
| 5 | (verify) | Results differ from the reference; report the mismatching checks |

**Never fill in a forecast yourself when the tool fails.**

## 5. Report back

Include:

- as-of date, reporting currency, open AR, DSO
- the 13-week median with its low (P10) and high (P90) range, and the split between today's
  open AR and invoices not yet issued
- for backtests: actual vs forecast, error %, whether the actual was inside the range
- the top collections invoices and any slowing customers, if asked
- `run_signature` and `input_sha256`, so the run can be checked
- the files from `artifacts` (Excel, PDF, chart, collections CSV, summary JSON)
- any `data_notes`, `warnings` or `source_notes` (for example offline data, dropped rows or a missing PDF)

## Reference values

For `arcast backtest examples/sample_ar.csv --as-of 2026-06-30 --currency USD` (10,000
simulations, seed 7):

- `open_invoices` 256 · `open_ar` 1,367,406.64
- `forecast_total_p50` 2,200,070.16 (P10 2,046,044.11, P90 2,379,153.82)
- `backtest.actual_total` 2,179,412.86
- `run_signature` `cf92976fab2a` (on Linux x86-64 with the locked package versions)

The full set is in `expected/backtest_2026-06-30_USD.json`.
