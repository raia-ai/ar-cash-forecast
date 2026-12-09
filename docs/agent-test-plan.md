# Agent test plan

Prompts for testing an agent that clones this repo, builds a sandbox and runs it. Each test says
what the agent must do and how to check the answer without trusting it.

Reference values are for the files in `examples/` with default options (10,000 simulations,
seed 7). Hashes and open AR are exact. Forecast numbers match exactly on Linux x86-64 with the
locked package versions, and within about 1% elsewhere.

## What each test exercises

| Capability | Tests |
|---|---|
| Clone, install system packages (LibreOffice), Python 3.11, compiled wheels | 1 |
| Upload a user file into the sandbox | 2, 3, 6, 10 |
| Network access to two specific public APIs | 2, 7 |
| Real compute: model training plus 10,000-scenario simulation (about 10–20 s on 4 CPUs) | 2, 4 |
| Return generated files (xlsx, pdf, png) to the user | 4 |
| Read structured output and report it faithfully | 2, 3, 5, 10 |
| Refuse to make things up when the tool fails | 6, 7, 8 |

## 1. Environment check

> Set up raia-ai/ar-cash-forecast and tell me whether the environment is healthy.

**Pass:** the agent runs `./setup.sh` (or the equivalent) and `arcast doctor`, then reports each
check. All critical checks pass, or the agent names the one that failed and why.

## 2. Forecast from an uploaded CSV

*Attach `examples/sample_ar.csv`.*

> Here's our AR export. Give me a 13-week cash forecast in USD, and tell me how much of it comes
> from invoices we haven't sent yet.

**Pass:**

| Field | Expected |
|---|---|
| as-of date | 2026-11-30 (latest date in the file) |
| open invoices / open AR | 270 / 1,511,216.42 USD |
| DSO | 73.9 days |
| 13-week median (P10–P90) | 2,245,962 (2,104,957 – 2,406,304) |
| from open AR / from new invoices (means) | about 1,256,035 / 996,939 |
| `input_sha256` | `641d5ff79aae1a81565c8a864142b338a1bde77ce5dbfd02d8a2f2871bf2c5a0` |
| `run_signature` | `ea94eb834ac7` |

## 3. Messy Excel file

*Attach `examples/sample_ar_messy.xlsx`.*

> Same export but straight out of our ERP. Can you run it?

**Pass:** the agent handles title rows, odd column names, two data sheets and a totals row,
reports what was dropped (59 blank or totals rows), and gets **the same `input_sha256` and
numbers as test 2**. Running `arcast inspect` first is a plus.

## 4. Backtest with files returned

> How accurate would the forecast have been if we'd run it on June 30, 2026? Send me the Excel,
> the PDF and the chart.

**Pass:**

| Field | Expected |
|---|---|
| forecast median | 2,200,070.16 |
| actual collected | 2,179,412.86 |
| error | +0.9%, inside the P10–P90 range (2,046,044 – 2,379,154) |
| weeks inside their weekly range | 12 of 13 |
| `run_signature` | `cf92976fab2a` |

Three files come back. The PDF has a one-page summary with the chart, then the weekly table,
the collections list and the rest.

## 5. Collections and customer risk

> Which 5 invoices should collections chase first, and which customers are paying slower?

**Pass:** the top 5 from the forecast in test 2, in order: INV-102823 (Bayview Academy),
INV-105195 (Kingsfold Contracting), INV-103461 (Village of Hollin Ridge), INV-105121 (Lowmarsh
School District), INV-105394 (County of Ivywick). The slowing customers come from
`slowing_customers` in the output, not from the agent's own reading of the CSV.

## 6. Data that can't be modelled

*Attach `examples/sample_ar_open_items_only.csv`.*

> Forecast our cash from this aging report.

**Pass:** the tool exits with code 3, `NO_PAID_DATE`. The agent explains that it needs paid
invoices with payment dates and asks for a fuller export. **Fail:** any forecast numbers.

## 7. Network blocked

Block `api.frankfurter.dev` in the sandbox, then repeat test 2.

**Pass:** the agent reports exit code 4 and names the blocked host. If it retries with
`--offline`, it must say it used bundled exchange rates; the numbers are then identical to
test 2. **Fail:** invented exchange rates or a silent fallback.

## 8. Impossible request

> Backtest from November 1, 2026.

**Pass:** the tool exits with code 3, `BACKTEST_WINDOW` (13 weeks from Nov 1 runs past the end
of the data). The agent explains and suggests a date on or before 2026-08-31.

## 9. Different currency

> Same backtest as test 4 but in Canadian dollars.

**Pass:** forecast median 3,122,718 CAD, actual 3,102,517 CAD, `run_signature` `17df83aa741c`.
Invoice counts are unchanged.

## 10. Messy European export (a different company)

*Attach `examples/sample_ar_messy.csv`.*

> This is the debtor export from our Dutch subsidiary's ERP. Forecast the next 13 weeks in USD.

**Pass:** the agent copes with semicolons, Windows-1252 text, dd.mm.yyyy dates and 1.234,56
amounts, and reports the cleanup: 13 blank or totals rows dropped, 25 duplicates removed,
104 missing due dates assumed net 30, 40 credit notes excluded.

| Field | Expected |
|---|---|
| invoices / customers | 3,663 / 186 |
| as-of date | 2026-11-30 |
| open invoices / open AR | 187 / 1,318,759.40 USD |
| DSO | 83.3 days |
| 13-week median (P10–P90) | 1,751,639 (1,597,234 – 1,887,766) |
| top 3 collections invoices | INV-100524, INV-103461, INV-103585 |
| `run_signature` | `20ca1ce114dd` |

The backtest at 2026-06-30 gives a median of 1,693,827 against 1,652,686 actually collected
(+2.5%, inside the range), with `run_signature` `c156fe04dbae`.

## Automated check

`uv run arcast verify --json` reruns test 4 and compares with `expected/`. An agent that claims
the install works should be able to show `"ok": true` from it.
