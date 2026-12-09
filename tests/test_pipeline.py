import json

from arcast.cli import main
from arcast.forecast import RunConfig, run

from .conftest import AS_OF, ROOT


def _cfg(path, **kw):
    base = dict(input=str(path), mode="backtest", as_of=AS_OF, sims=1500, offline=True)
    return RunConfig(**(base | kw))


def test_backtest_runs_and_is_repeatable(small_ledger):
    a = run(_cfg(small_ledger["csv"]))
    b = run(_cfg(small_ledger["xlsx"]))  # same data, messy format
    s = a.summary
    assert s["run_signature"] == b.summary["run_signature"]
    assert s["open_invoices"] > 0 and s["projected_new_invoices"] > 0
    assert s["forecast_total_p10"] <= s["forecast_total_p50"] <= s["forecast_total_p90"]
    bt = s["backtest"]
    assert bt["actual_total"] > 0
    assert abs(bt["total_error_pct"]) < 30  # small data, few sims: loose sanity bound
    assert len(s["weekly"]) == 13
    assert s["model"]["val_median_abs_error_days"] < s["model"]["naive_median_abs_error_days"]


def test_reporting_currency_changes_amounts_not_counts(small_ledger):
    usd = run(_cfg(small_ledger["csv"])).summary
    cad = run(_cfg(small_ledger["csv"], currency="CAD")).summary
    assert usd["open_invoices"] == cad["open_invoices"]
    assert cad["open_ar"] > usd["open_ar"]  # CAD is worth less than USD


def test_cli_outputs_and_exit_codes(small_ledger, tmp_path, capsys):
    out = tmp_path / "out"
    code = main(["backtest", str(small_ledger["csv"]), "--as-of", "2026-06-30", "--sims", "1000", "--offline", "--no-pdf", "--out", str(out), "--json"])
    assert code == 0
    s = json.loads(capsys.readouterr().out)
    assert s["ok"] and s["run_signature"]
    for p in s["artifacts"]:
        assert (tmp_path / p).exists() or __import__("pathlib").Path(p).exists()

    code = main(["forecast", str(ROOT / "examples" / "sample_ar_open_items_only.csv"), "--offline", "--json"])
    assert code == 3
    assert json.loads(capsys.readouterr().out)["error"] == "NO_PAID_DATE"

    code = main(["backtest", str(small_ledger["csv"]), "--as-of", "2026-11-01", "--offline", "--json"])
    assert code == 3
    assert json.loads(capsys.readouterr().out)["error"] == "BACKTEST_WINDOW"

    code = main(["forecast", str(tmp_path / "missing.csv"), "--json"])
    assert code == 2


def test_verify_against_reference(capsys):
    code = main(["verify", "--expected", str(ROOT / "expected" / "backtest_2026-06-30_USD.json"), "--offline", "--json"])
    res = json.loads(capsys.readouterr().out)
    assert code == 0, res
    assert res["ok"]
