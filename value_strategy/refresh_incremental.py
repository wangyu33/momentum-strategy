#!/usr/bin/env python3
"""中证 800 股票数据增量刷新（价格 / 后复权 / 成交量 / 流通股本 / 近期财报）+ 触发三合一 M20 变动通知。

设计原则：
1. 月初交易日门控：配合 launchd 在每月 1-10 日定时触发，仅在该月首个交易日（或补跑）真正执行一次，
   已完成的月份直接秒退；可用 --force 随时手动刷新。
2. 真增量更新：价格与股本只拉取缓存末日附近至今的新增片段（后复权按重叠日比例无缝拼接），
   财报只拉取近两年（避免全历史重拉），全部采用临时文件 + os.replace 原子落盘。
3. 自动联动通知：刷新完成后自动调用 value_strategy/stock_monitor.py，
   仅在 20 只持仓名单发生实际变动时发送飞书卡片。
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from pathlib import Path

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[1]
VAL_ROOT = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(VAL_ROOT), str(REPO_ROOT / ".tools" / "python_packages")):
    if _p not in sys.path:
        sys.path.append(_p)

import akshare as ak
import numpy as np
import pandas as pd

from value_strategy.core import config as cfg
from value_strategy.core.data import fetch_pool_codes, to_sina_symbol
from value_strategy.core.io import (
    is_trading_day,
    load_json_file,
    write_csv_gz_atomic,
    write_json_atomic,
    write_pickle_atomic,
)

REFRESH_STATE_FILE = cfg.MONITOR_DIR / "stock_surprise_monthly_refresh_state.json"
REFRESH_LOG_FILE = cfg.MONITOR_DIR / "stock_surprise_refresh.run.log"


def log(msg: str) -> None:
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [stock_refresh] {msg}"
    print(line, flush=True)
    try:
        REFRESH_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with REFRESH_LOG_FILE.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except Exception:
        pass


def _load_refresh_state() -> dict[str, object]:
    return load_json_file(REFRESH_STATE_FILE)


def _fetch_one_incremental_price(code: str, start_ymd: str, end_ymd: str, is_new_code: bool):
    sym = to_sina_symbol(code)
    kwargs = {} if is_new_code else {"start_date": start_ymd, "end_date": end_ymd}
    for attempt in range(2):
        try:
            raw = ak.stock_zh_a_daily(symbol=sym, adjust="", **kwargs)
            hfq = ak.stock_zh_a_daily(symbol=sym, adjust="hfq", **kwargs)
            if raw is None or raw.empty or hfq is None or hfq.empty:
                return code, None, None, None, None

            def _pick(df: pd.DataFrame, col: str) -> pd.Series | None:
                if col not in df.columns:
                    return None
                s = pd.to_numeric(df.set_index("date")[col], errors="coerce")
                s.index = pd.to_datetime(s.index)
                s = s[~s.index.duplicated(keep="last")].sort_index()
                s.name = code
                return s

            return (
                code,
                _pick(raw, "close"),
                _pick(hfq, "close"),
                _pick(raw, "volume"),
                _pick(raw, "outstanding_share"),
            )
        except Exception:
            if attempt == 0:
                time.sleep(0.4)
    return code, None, None, None, None


def _stitch_series(old_s: pd.Series | None, new_s: pd.Series | None, *, ratio_stitch: bool = False) -> pd.Series | None:
    if new_s is None or new_s.dropna().empty:
        return old_s
    if old_s is None or old_s.dropna().empty:
        return new_s.sort_index()
    old_clean = old_s.dropna()
    new_clean = new_s.dropna()
    if ratio_stitch:
        overlap = old_clean.index.intersection(new_clean.index)
        if len(overlap) > 0:
            anchor = overlap[-1]
            old_val = float(old_clean.loc[anchor])
            new_val = float(new_clean.loc[anchor])
            if old_val > 0 and new_val > 0:
                new_s = new_s * (old_val / new_val)
    combined = pd.concat([old_s, new_s])
    combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    combined.name = old_s.name
    return combined


def refresh_prices_and_shares(
    codes: list[str],
    *,
    today: date,
    max_workers: int = 10,
    dry_run: bool = False,
) -> dict[str, object]:
    raw_p = cfg.DATA_DIR / "close_raw.pkl"
    hfq_p = cfg.DATA_DIR / "close_hfq.pkl"
    vol_p = cfg.DATA_DIR / "volume.pkl"
    shr_p = cfg.DATA_DIR / "share.pkl"

    close_raw = pd.read_pickle(raw_p) if raw_p.exists() else pd.DataFrame()
    close_hfq = pd.read_pickle(hfq_p) if hfq_p.exists() else pd.DataFrame()
    volume = pd.read_pickle(vol_p) if vol_p.exists() else pd.DataFrame()
    share = pd.read_pickle(shr_p) if shr_p.exists() else pd.DataFrame()

    last_cached = pd.Timestamp(close_raw.index.max()).date() if not close_raw.empty else date(2012, 1, 1)
    # 回退 10 个自然日作为重叠锚点，确保后复权无缝拼接且不漏交易日
    start_date = max(date(2012, 1, 1), last_cached - timedelta(days=10))
    start_ymd = start_date.strftime("%Y%m%d")
    end_ymd = today.strftime("%Y%m%d")
    existing_cols = set(close_raw.columns) if not close_raw.empty else set()
    log(f"price refresh start: codes={len(codes)}, cache_end={last_cached}, fetch={start_ymd}..{end_ymd}")

    raw_updates: dict[str, pd.Series] = {}
    hfq_updates: dict[str, pd.Series] = {}
    vol_updates: dict[str, pd.Series] = {}
    shr_updates: dict[str, pd.Series] = {}
    ok_count = 0
    fail_count = 0

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_fetch_one_incremental_price, c, start_ymd, end_ymd, c not in existing_cols): c
            for c in codes
        }
        for idx, fut in enumerate(as_completed(futures), 1):
            code = futures[fut]
            try:
                _, r_s, h_s, v_s, sh_s = fut.result()
            except Exception:
                r_s = h_s = v_s = sh_s = None
            if r_s is not None and not r_s.dropna().empty and h_s is not None and not h_s.dropna().empty:
                ok_count += 1
                raw_updates[code] = _stitch_series(close_raw[code] if code in close_raw.columns else None, r_s, ratio_stitch=False)
                hfq_updates[code] = _stitch_series(close_hfq[code] if code in close_hfq.columns else None, h_s, ratio_stitch=True)
                if v_s is not None:
                    vol_updates[code] = _stitch_series(volume[code] if code in volume.columns else None, v_s, ratio_stitch=False)
                if sh_s is not None:
                    shr_updates[code] = _stitch_series(share[code] if code in share.columns else None, sh_s, ratio_stitch=False)
            else:
                fail_count += 1
            if idx % 100 == 0 or idx == len(codes):
                log(f"price refresh progress: {idx}/{len(codes)} (ok={ok_count}, fail={fail_count})")

    if ok_count == 0:
        raise RuntimeError("price incremental refresh failed for all stocks")

    def _merge_frame(base_df: pd.DataFrame, updates: dict[str, pd.Series]) -> pd.DataFrame:
        cols = {c: base_df[c] for c in base_df.columns}
        for c, s in updates.items():
            if s is not None:
                cols[c] = s
        merged = pd.DataFrame(cols).sort_index()
        merged.index.name = "date"
        return merged

    new_raw = _merge_frame(close_raw, raw_updates)
    new_hfq = _merge_frame(close_hfq, hfq_updates)
    new_vol = _merge_frame(volume, vol_updates)
    new_shr = _merge_frame(share, shr_updates)
    new_max = str(pd.Timestamp(new_raw.index.max()).date())

    if not dry_run:
        write_pickle_atomic(new_raw, raw_p)
        write_pickle_atomic(new_hfq, hfq_p)
        write_pickle_atomic(new_vol, vol_p)
        write_pickle_atomic(new_shr, shr_p)
        log(f"price/share caches saved atomically: max_date={new_max}, shape={new_raw.shape}")
    else:
        log(f"dry-run price refresh complete: new_max={new_max}, ok={ok_count}, fail={fail_count}")
    return {"ok": ok_count, "fail": fail_count, "max_date": new_max, "shape": list(new_raw.shape)}


def _fetch_one_recent_finance(code: str, start_years: tuple[int, ...]):
    for idx, sy in enumerate(start_years):
        try:
            df = ak.stock_financial_analysis_indicator(symbol=code, start_year=str(sy))
            if df is not None and not df.empty:
                df = df.copy()
                df["code"] = code
                return code, df
        except Exception:
            pass
        if idx < len(start_years) - 1:
            time.sleep(0.25)
    return code, None


def refresh_recent_financials(
    codes: list[str],
    *,
    today: date,
    max_workers: int = 8,
    dry_run: bool = False,
) -> dict[str, object]:
    path = cfg.DATA_DIR / "financials.csv.gz"
    existing = pd.read_csv(path) if path.exists() else None
    if existing is not None and "code" in existing.columns:
        existing["code"] = existing["code"].astype(str).str.zfill(6)
    existing_codes = set(existing["code"].unique()) if existing is not None else set()
    old_max = str(existing["日期"].max())[:10] if existing is not None and "日期" in existing.columns else "N/A"

    recent_years = (today.year - 1, today.year)
    full_years = tuple(cfg.FINANCE_START_YEARS)
    log(f"financial refresh start: codes={len(codes)}, old_max={old_max}, recent_years={recent_years}")

    out: list[pd.DataFrame] = []
    ok_count = 0
    fail_count = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_fetch_one_recent_finance, c, recent_years if c in existing_codes else full_years): c
            for c in codes
        }
        for idx, fut in enumerate(as_completed(futures), 1):
            try:
                _, df = fut.result()
            except Exception:
                df = None
            if df is not None and not df.empty:
                ok_count += 1
                out.append(df)
            else:
                fail_count += 1
            if idx % 100 == 0 or idx == len(codes):
                log(f"financial refresh progress: {idx}/{len(codes)} (ok={ok_count}, fail={fail_count})")

    if not out:
        log("financial refresh returned no new rows; existing cache kept unchanged")
        return {"ok": 0, "fail": fail_count, "max_date": old_max}

    combined = pd.concat(([existing] if existing is not None else []) + out, ignore_index=True)
    combined["code"] = combined["code"].astype(str).str.zfill(6)
    if "日期" in combined.columns:
        combined["日期"] = pd.to_datetime(combined["日期"], errors="coerce").dt.strftime("%Y-%m-%d")
        combined = combined.dropna(subset=["日期"]).copy()
    combined = combined.drop_duplicates(subset=["code", "日期"], keep="last")
    new_max = str(combined["日期"].max())[:10] if "日期" in combined.columns else old_max

    if not dry_run:
        write_csv_gz_atomic(combined, path)
        log(f"financial cache saved atomically: rows={len(combined)}, codes={combined['code'].nunique()}, max_date={new_max}")
    else:
        log(f"dry-run financial refresh complete: new_max={new_max}, ok={ok_count}, fail={fail_count}")
    return {"ok": ok_count, "fail": fail_count, "max_date": new_max, "rows": len(combined)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="中证 800 月初自动增量更新并触发三合一 M20 持仓变动通知。")
    parser.add_argument("--force", action="store_true", help="忽略本月已完成标记与非交易日门控，强制执行刷新。")
    parser.add_argument("--limit", type=int, default=0, help="仅测试前 N 只股票（调试用）。")
    parser.add_argument("--skip-financials", action="store_true", help="跳过财报增量更新。")
    parser.add_argument("--skip-notify", action="store_true", help="刷新后不触发飞书变动通知。")
    parser.add_argument("--dry-run", action="store_true", help="仅拉取测试，不写缓存、不写状态、不发通知。")
    parser.add_argument("--max-workers", type=int, default=10, help="并发下载线程数。")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    today = date.today()
    month_key = today.strftime("%Y-%m")
    state = _load_refresh_state()

    if not args.force and not args.dry_run:
        if not is_trading_day(today):
            log(f"skip non-trading day: {today}")
            return 0
        if state.get("last_completed_month") == month_key:
            log(f"skip already refreshed for month {month_key} (last_date={state.get('last_completed_date')})")
            return 0

    # 获取最新中证 800 成分股；接口异常时回退到已有缓存股票池
    codes: list[str] = []
    try:
        pool_df = fetch_pool_codes()
        codes = [str(c).zfill(6) for c in pool_df["code"].tolist()]
        log(f"fetched latest CSI 800 pool: {len(codes)} codes")
    except Exception as exc:
        raw_p = cfg.DATA_DIR / "close_raw.pkl"
        if raw_p.exists():
            codes = [str(c).zfill(6) for c in pd.read_pickle(raw_p).columns.tolist()]
            log(f"pool fetch failed ({exc}), fallback to cached pool: {len(codes)} codes")
        else:
            raise

    if args.limit > 0:
        codes = codes[: args.limit]
        log(f"limit mode active: {len(codes)} codes")

    price_info = refresh_prices_and_shares(
        codes,
        today=today,
        max_workers=max(1, args.max_workers),
        dry_run=args.dry_run,
    )
    fin_info = {"skipped": True}
    if not args.skip_financials:
        fin_info = refresh_recent_financials(
            codes,
            today=today,
            max_workers=max(1, min(args.max_workers, 8)),
            dry_run=args.dry_run,
        )

    if not args.dry_run and args.limit == 0:
        write_json_atomic(
            REFRESH_STATE_FILE,
            {
                "last_completed_month": month_key,
                "last_completed_date": today.isoformat(),
                "updated_at": datetime.now().isoformat(timespec="seconds"),
                "pool_size": len(codes),
                "price_info": price_info,
                "financial_info": fin_info,
            },
        )
        log(f"refresh state saved to {REFRESH_STATE_FILE}")

    if not args.dry_run and not args.skip_notify and args.limit == 0:
        cmd = [
            sys.executable,
            str(VAL_ROOT / "stock_monitor.py"),
            "--disable-direct-feishu",
        ]
        log("triggering standalone stock_monitor change-detection delivery...")
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{REPO_ROOT}:{REPO_ROOT / '.tools' / 'python_packages'}"
        env.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".mplconfig"))
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            log(f"stock_surprise notification failed (rc={proc.returncode}): {proc.stderr.strip()}")
            return proc.returncode
        log("stock_surprise change-detection delivery finished cleanly")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
