#!/usr/bin/env bash
# One-shot environment setup for ar-cash-forecast on Debian/Ubuntu (or macOS with Homebrew).
#
#   ./setup.sh               full setup, including LibreOffice for PDF output
#   ./setup.sh --no-pdf      skip LibreOffice (about 500 MB); everything else still works
#
# Safe to run more than once. Ends by running `arcast doctor`.
set -euo pipefail
cd "$(dirname "$0")"

WANT_PDF=1
[[ "${1:-}" == "--no-pdf" ]] && WANT_PDF=0

say() { printf '\n==> %s\n' "$*"; }

SUDO=""
if [[ $(id -u) -ne 0 ]] && command -v sudo >/dev/null 2>&1; then SUDO="sudo"; fi

# 1. System packages: a C compiler is not needed (all wheels are prebuilt) but LibreOffice is
#    needed to turn the Excel report into a PDF.
if [[ $WANT_PDF -eq 1 ]] && ! command -v soffice >/dev/null 2>&1; then
  if command -v apt-get >/dev/null 2>&1; then
    say "Installing LibreOffice Calc (headless PDF export)"
    $SUDO apt-get update -y
    DEBIAN_FRONTEND=noninteractive $SUDO apt-get install -y --no-install-recommends libreoffice-calc fonts-dejavu-core
  elif command -v brew >/dev/null 2>&1; then
    say "Installing LibreOffice with Homebrew"
    brew install --cask libreoffice
  else
    say "WARNING: install LibreOffice yourself for PDF output, or run with --no-pdf"
  fi
fi

# 2. uv (Python package and interpreter manager)
if ! command -v uv >/dev/null 2>&1; then
  say "Installing uv"
  if command -v pip3 >/dev/null 2>&1; then
    pip3 install --user --quiet uv || pip3 install --user --quiet --break-system-packages uv
    export PATH="$HOME/.local/bin:$PATH"
  else
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
  fi
fi

# 3. Python 3.11 and the locked dependencies (numpy, pandas, polars, fastexcel, pyarrow,
#    xgboost, numba/llvmlite, xlsxwriter, matplotlib, requests, rich)
say "Installing Python 3.11 and locked dependencies"
uv python install 3.11
uv sync --frozen

# 4. Warm the Numba compile cache and check everything
say "Checking the environment"
uv run arcast doctor
