"""正式策略核心的市场代理与 HS300 状态模块。"""

from __future__ import annotations

import akshare as ak
import pandas as pd

from .config import DEFAULT_YEARS, MONITOR_OUTPUT_DIR
from .io import write_dataframe_csv_atomic


MARKET_VOLUME_CACHE_PATH = MONITOR_OUTPUT_DIR / "market_volume_proxy.csv"


def fetch_market_volume_proxy(years: int) -> pd.DataFrame:
    end_date = pd.Timestamp.today().normalize()
    start_date = (end_date - pd.DateOffset(years=years + 1)).strftime("%Y%m%d")
    end_date_str = end_date.strftime("%Y%m%d")

    def load_one(symbol: str, prefix: str) -> pd.DataFrame:
        errors: list[str] = []
        loaders = [
            ("tx", lambda: ak.stock_zh_index_daily_tx(symbol=symbol, start_date=start_date, end_date=end_date_str)),
            ("em", lambda: ak.stock_zh_index_daily_em(symbol=symbol, start_date=start_date, end_date=end_date_str)),
        ]
        for source_name, loader in loaders:
            try:
                df = loader()
                if df is None or df.empty:
                    errors.append(f"{source_name}: empty")
                    continue
                df = df.rename(columns={"close": f"{prefix}_close", "amount": f"{prefix}_amount"})[
                    ["date", f"{prefix}_close", f"{prefix}_amount"]
                ].copy()
                df["date"] = pd.to_datetime(df["date"])
                df[f"{prefix}_close"] = pd.to_numeric(df[f"{prefix}_close"], errors="coerce")
                df[f"{prefix}_amount"] = pd.to_numeric(df[f"{prefix}_amount"], errors="coerce")
                return df
            except Exception as exc:
                errors.append(f"{source_name}: {exc}")
        raise RuntimeError(f"failed to load {symbol}: {' | '.join(errors)}")

    sh = load_one("sh000001", "sh")
    sz = load_one("sz399106", "sz")

    proxy = sh.merge(sz, on="date", how="inner").dropna().sort_values("date")
    proxy["market_amount"] = proxy["sh_amount"] + proxy["sz_amount"]
    proxy["market_amount_ma20"] = proxy["market_amount"].rolling(20).mean()
    proxy["market_amount_ma60"] = proxy["market_amount"].rolling(60).mean()
    proxy["market_amount_ratio_20_60"] = proxy["market_amount_ma20"] / proxy["market_amount_ma60"]
    proxy["market_amount_ratio_5_20"] = proxy["market_amount"].rolling(5).mean() / proxy["market_amount_ma20"]
    proxy["market_breadth_proxy"] = (
        proxy["sh_close"] / proxy["sh_close"].shift(20) - 1
        + proxy["sz_close"] / proxy["sz_close"].shift(20) - 1
    ) / 2
    return proxy.set_index("date")


def load_market_volume_proxy(years: int, refresh: bool) -> pd.DataFrame:
    required_cols = {
        "date",
        "market_amount",
        "market_amount_ma20",
        "market_amount_ma60",
        "market_amount_ratio_20_60",
        "market_amount_ratio_5_20",
        "market_breadth_proxy",
    }
    end_date = pd.Timestamp.today().normalize()
    required_start = end_date - pd.DateOffset(years=max(years, DEFAULT_YEARS) + 1)
    stale_cutoff = end_date - pd.Timedelta(days=7)

    if not refresh and MARKET_VOLUME_CACHE_PATH.exists():
        try:
            proxy = pd.read_csv(MARKET_VOLUME_CACHE_PATH, parse_dates=["date"])
            if not required_cols.issubset(proxy.columns):
                raise ValueError("market volume cache missing required columns")
            if proxy.empty:
                raise ValueError("market volume cache is empty")
            if pd.Timestamp(proxy["date"].min()).normalize() > required_start.normalize():
                raise ValueError("market volume cache coverage is too short")
            if pd.Timestamp(proxy["date"].max()).normalize() < stale_cutoff.normalize():
                raise ValueError("market volume cache is stale")
            return proxy.set_index("date")
        except Exception:
            pass

    proxy = fetch_market_volume_proxy(years=years)
    write_dataframe_csv_atomic(proxy.reset_index(), MARKET_VOLUME_CACHE_PATH, index=False)
    return proxy
