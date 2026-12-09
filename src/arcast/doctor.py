"""Environment health check: everything the forecaster needs, tested for real."""

from __future__ import annotations

import importlib.metadata as md
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time

CRITICAL = "critical"
OPTIONAL = "optional"


def _check(name, level, fn):
    t = time.time()
    try:
        ok, detail = fn()
    except Exception as e:  # noqa: BLE001 - doctor reports every failure
        ok, detail = False, f"{type(e).__name__}: {e}"
    return {"check": name, "level": level, "ok": bool(ok), "detail": detail, "seconds": round(time.time() - t, 2)}


def _python():
    v = sys.version_info
    return (v.major, v.minor) == (3, 11), f"{platform.python_version()} ({sys.executable})"


def _packages():
    names = ["numpy", "pandas", "polars", "fastexcel", "pyarrow", "numba", "llvmlite", "xlsxwriter", "matplotlib", "requests"]
    xgb = "xgboost-cpu" if sys.platform.startswith("linux") else "xgboost"
    out = []
    for n in names + [xgb]:
        try:
            out.append(f"{n} {md.version(n)}")
        except md.PackageNotFoundError:
            try:
                out.append(f"xgboost {md.version('xgboost')}") if n.startswith("xgboost") else None
            except md.PackageNotFoundError:
                return False, f"missing: {n}"
    return True, ", ".join(x for x in out if x)


def _numba():
    import numpy as np

    from .stats import conditional_quantile

    t = time.time()
    q = conditional_quantile(np.array([np.log(40.0)]), 0.5, 0, np.array([0.0]), np.array([0.5]))
    ok = abs(q[0] - 40.0) < 1e-6
    import numba

    return ok, f"compiled and ran in {time.time() - t:.1f}s, {numba.config.NUMBA_NUM_THREADS} threads"


def _xgboost():
    import numpy as np
    import xgboost as xgb

    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 3))
    y = np.exp(1 + 0.3 * X[:, 0] + rng.normal(scale=0.2, size=500))
    d = xgb.DMatrix(X)
    d.set_float_info("label_lower_bound", y)
    d.set_float_info("label_upper_bound", y)
    b = xgb.train({"objective": "survival:aft", "nthread": 1, "verbosity": 0}, d, 20)
    return b.num_boosted_rounds() == 20, f"survival:aft trained ({xgb.__version__})"


def _excel():
    import fastexcel
    import xlsxwriter

    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "t.xlsx")
        wb = xlsxwriter.Workbook(p)
        wb.add_worksheet("S").write_row(0, 0, ["a", 1])
        wb.close()
        rows = fastexcel.read_excel(p).load_sheet(0, header_row=None, dtypes="string").to_polars().rows()
    return rows == [("a", "1")] or rows == [("a", "1.0")], "write (xlsxwriter) and read (fastexcel/calamine) OK"


def _soffice():
    from .report import find_soffice

    p = find_soffice()
    if not p:
        return False, "LibreOffice not found (needed only for PDF output; install libreoffice-calc)"
    out = subprocess.run([p, "--version"], capture_output=True, text=True, timeout=60)
    return out.returncode == 0, out.stdout.strip() or out.stderr.strip()


def _host(url, host):
    def fn():
        import requests

        r = requests.get(url, timeout=15)
        return r.status_code == 200, f"{host} HTTP {r.status_code}"

    return fn


def _resources():
    cpus = os.cpu_count() or 0
    mem = None
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable"):
                    mem = int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    disk = shutil.disk_usage(tempfile.gettempdir()).free / 1024**3
    ok = cpus >= 1 and (mem is None or mem >= 1.0) and disk >= 1.0
    return ok, f"{cpus} CPUs, " + (f"{mem:.1f} GB memory free, " if mem else "") + f"{disk:.1f} GB disk free"


def _cache():
    from .external import cache_dir

    d = cache_dir()
    p = d / ".write_test"
    p.write_text("ok")
    p.unlink()
    return True, str(d)


def _gpu():
    if shutil.which("nvidia-smi"):
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20)
        return True, out.stdout.strip() or "nvidia-smi present"
    return True, "none (not needed; CPU only)"


def run_doctor(offline: bool = False) -> dict:
    checks = [
        ("Python 3.11", CRITICAL, _python),
        ("Python packages", CRITICAL, _packages),
        ("Numba JIT compile", CRITICAL, _numba),
        ("XGBoost survival model", CRITICAL, _xgboost),
        ("Excel read/write", CRITICAL, _excel),
        ("Cache directory writable", CRITICAL, _cache),
        ("CPU, memory, disk", CRITICAL, _resources),
        ("LibreOffice (PDF output)", OPTIONAL, _soffice),
        ("GPU", OPTIONAL, _gpu),
    ]
    if not offline:
        checks += [
            ("Exchange-rate API", CRITICAL, _host("https://api.frankfurter.dev/v1/latest?symbols=USD", "api.frankfurter.dev")),
            ("Holiday API", CRITICAL, _host("https://date.nager.at/api/v3/AvailableCountries", "date.nager.at")),
        ]
    results = [_check(n, lvl, fn) for n, lvl, fn in checks]
    healthy = all(r["ok"] for r in results if r["level"] == CRITICAL)
    return {
        "healthy": healthy,
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
        "hostname": platform.node(),
        "checks": results,
    }
