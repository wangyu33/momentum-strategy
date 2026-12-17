#!/bin/bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
    printf '%s\n' 'Usage: fetch_candidate_etfs.command <output_csv_in_tmp> <sina_symbol:code> [sina_symbol:code ...]' >&2
    exit 2
fi

OUT_CSV="$1"
shift
case "$OUT_CSV" in
    /private/tmp/*|/tmp/*) ;;
    *)
        printf '%s\n' 'Error: output path must be under /tmp or /private/tmp' >&2
        exit 2
        ;;
esac

SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
exec env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${SCRIPT_DIR}:${SCRIPT_DIR}/.tools/python_packages" python3 - "$OUT_CSV" "$@" <<'PY'
import sys
import warnings
warnings.filterwarnings("ignore")

import akshare as ak
import pandas as pd
from momentum_backtest.core.config import DEFAULT_HISTORY_START
from momentum_backtest.core.data import (
    apply_sina_cash_dividend_total_return,
    filter_history_to_confirmed_closes,
    repair_split_like_discontinuities,
)

out_csv = sys.argv[1]
pairs = sys.argv[2:]
base_prices = pd.read_csv("momentum_backtest/output/core/prices.csv", parse_dates=["date"]).set_index("date")
today = base_prices.index[-1].date()

series_list = []
for spec in pairs:
    sina, code = spec.split(":", 1)
    try:
        hist = ak.fund_etf_hist_sina(symbol=sina)
        if hist.empty:
            print(f"EMPTY {code} ({sina})", file=sys.stderr)
            continue
        hist["date"] = pd.to_datetime(hist["date"])
        hist["close"] = pd.to_numeric(hist["close"], errors="coerce")
        hist = hist[hist["date"] >= DEFAULT_HISTORY_START].copy()
        hist = filter_history_to_confirmed_closes(hist, today=today, allow_same_day_close=True)
        hist = hist[["date", "close"]].dropna()
        if hist.empty:
            print(f"NO_DATA {code} ({sina})", file=sys.stderr)
            continue
        hist = apply_sina_cash_dividend_total_return(hist, symbol=sina)
        s = hist.set_index("date")["close"].rename(code)
        s = s[~s.index.duplicated(keep="last")].reindex(base_prices.index)
        series_list.append(s)
        fv = s.first_valid_index()
        print(f"OK {code} ({sina}): first={fv.date() if fv is not None else None}, valid={int(s.notna().sum())}")
    except Exception as exc:
        print(f"FAIL {code} ({sina}): {exc}", file=sys.stderr)

merged = pd.concat([base_prices] + series_list, axis=1)
merged = repair_split_like_discontinuities(merged)
merged.to_csv(out_csv)
print(f"SAVED {out_csv} shape={merged.shape}")
PY
