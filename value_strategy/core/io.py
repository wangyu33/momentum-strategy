"""A 股价值/超预期策略通用 I/O、原子落盘与交易日历工具。"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import date
from pathlib import Path

import akshare as ak
import pandas as pd

from .config import MONITOR_DIR, TRADE_CALENDAR_CACHE


def write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            prefix=f"{path.stem}_",
            suffix=".json",
            dir=str(path.parent),
            delete=False,
            encoding="utf-8",
        ) as fh:
            tmp = Path(fh.name)
            json.dump(payload, fh, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    finally:
        if tmp is not None and tmp.exists():
            tmp.unlink(missing_ok=True)


def write_pickle_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f"{path.stem}_",
            suffix=".pkl",
            dir=str(path.parent),
            delete=False,
        ) as fh:
            tmp = Path(fh.name)
        df.to_pickle(tmp)
        os.replace(tmp, path)
    finally:
        if tmp is not None and tmp.exists():
            tmp.unlink(missing_ok=True)


def write_csv_gz_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f"{path.stem}_",
            suffix=".csv.gz",
            dir=str(path.parent),
            delete=False,
        ) as fh:
            tmp = Path(fh.name)
        df.to_csv(tmp, index=False, compression="gzip")
        os.replace(tmp, path)
    finally:
        if tmp is not None and tmp.exists():
            tmp.unlink(missing_ok=True)


def load_json_file(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def fetch_trade_calendar() -> pd.DataFrame:
    try:
        cal = ak.tool_trade_date_hist_sina().copy()
        cal["trade_date"] = pd.to_datetime(cal["trade_date"]).dt.date
        MONITOR_DIR.mkdir(parents=True, exist_ok=True)
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".csv",
                prefix="trade_calendar_",
                dir=str(TRADE_CALENDAR_CACHE.parent),
                delete=False,
                encoding="utf-8",
            ) as fh:
                tmp = Path(fh.name)
            cal.to_csv(tmp, index=False)
            os.replace(tmp, TRADE_CALENDAR_CACHE)
        finally:
            if tmp is not None and tmp.exists():
                tmp.unlink(missing_ok=True)
        return cal
    except Exception:
        if TRADE_CALENDAR_CACHE.exists():
            cached = pd.read_csv(TRADE_CALENDAR_CACHE)
            cached["trade_date"] = pd.to_datetime(cached["trade_date"]).dt.date
            return cached
        raise


def is_trading_day(today: date) -> bool:
    try:
        cal = fetch_trade_calendar()
        return today in set(cal["trade_date"].tolist())
    except Exception:
        return today.weekday() < 5
