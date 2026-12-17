#!/usr/bin/env python3
"""A 股三合一（SUR + SUE_neu + 市值中性低换手）纯股票 M20 独立巡检与变动通知入口。"""

from __future__ import annotations

import argparse
import re
import sys
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from urllib.request import Request, urlopen

warnings.filterwarnings("ignore")

VAL_ROOT = Path(__file__).resolve().parent
REPO_ROOT = VAL_ROOT.parent
for _p in (str(REPO_ROOT), str(VAL_ROOT), str(REPO_ROOT / ".tools" / "python_packages")):
    if _p not in sys.path:
        sys.path.append(_p)

import numpy as np
import pandas as pd

from value_strategy.core import backtest as vbt
from value_strategy.core import config as vcfg
from value_strategy.core import factors as vf
from value_strategy.core import strategies as vs
from value_strategy.core.feishu import (
    build_channel_plan,
    normalize_delivery_progress,
    progress_is_complete,
    resolve_webhook_url,
    send_interactive_card,
)
from value_strategy.core.io import is_trading_day, load_json_file, write_json_atomic

STRATEGY_ID = "stock_surprise_triple"
STRATEGY_LABEL = "surprise_triple_M20"
DEFAULT_TOP_N = 20
STATE_FILE = vcfg.MONITOR_DIR / "stock_surprise_monitor_state.json"
NAMES_CACHE_FILE = vcfg.MONITOR_DIR / "stock_names_cache.json"
MONITOR_LOG_FILE = vcfg.MONITOR_DIR / "stock_monitor.run.log"


@dataclass
class StockHoldingItem:
    rank: int
    code: str
    name: str
    price: float | None
    daily_change_pct: float | None
    sur: float | None
    sue_neu: float | None
    turnover_1m_pct: float | None
    is_new: bool


@dataclass
class StockSurpriseSnapshot:
    strategy_id: str
    strategy_label: str
    trade_date: str
    market_session_label: str
    rebalance_date: str
    prev_rebalance_date: str | None
    financial_max_date: str
    price_cache_max_date: str
    top_n: int
    equal_weight_pct: float
    holdings: list[dict[str, object]]
    added: list[str]
    removed: list[str]
    live_equal_weight_change_pct: float | None
    live_quote_coverage: int
    backtest_cagr: float
    backtest_max_drawdown: float
    backtest_sharpe: float
    backtest_latest_nav: float


def classify_market_session(now: datetime) -> str:
    hhmm = now.hour * 100 + now.minute
    if hhmm < 930:
        return "盘前"
    if 1130 <= hhmm < 1300:
        return "午间休市"
    if hhmm >= 1500:
        return "收盘后"
    return "盘中"


def _make_logger(*, debug: bool):
    def _log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [stock_monitor] {msg}"
        MONITOR_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with MONITOR_LOG_FILE.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        if debug:
            print(line, file=sys.stderr, flush=True)

    return _log


def _to_tencent_symbol(code: str) -> str:
    code = str(code).zfill(6)
    return f"sh{code}" if code.startswith(("5", "6", "9")) else f"sz{code}"


def fetch_tencent_stock_quotes(codes: list[str], *, timeout: int = 10) -> dict[str, dict[str, object]]:
    """通过腾讯批量行情接口拉取 A 股中文简称、最新价、当日涨跌幅。"""
    quotes: dict[str, dict[str, object]] = {}
    unique_codes = sorted({str(c).zfill(6) for c in codes if c})
    for start in range(0, len(unique_codes), 60):
        batch = unique_codes[start : start + 60]
        symbols = ",".join(_to_tencent_symbol(c) for c in batch)
        req = Request(f"https://qt.gtimg.cn/q={symbols}", headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("gb18030", errors="replace")
        for code in batch:
            sym = _to_tencent_symbol(code)
            m = re.search(rf'v_{sym}="([^"]+)"', body)
            if not m:
                continue
            parts = m.group(1).split("~")
            if len(parts) < 33:
                continue
            name = parts[1].strip()
            try:
                price = float(parts[3]) if parts[3] else None
                prev_close = float(parts[4]) if parts[4] else None
                chg_pct = float(parts[32]) if parts[32] else None
            except ValueError:
                price, prev_close, chg_pct = None, None, None
            if price is not None and price <= 0:
                price = prev_close if (prev_close is not None and prev_close > 0) else None
            quotes[code] = {"name": name, "price": price, "daily_change_pct": chg_pct}
    return quotes


def build_stock_surprise_snapshot(
    *,
    now: datetime | None = None,
    market_session_label: str = "收盘后",
    top_n: int = DEFAULT_TOP_N,
    log_fn=None,
) -> StockSurpriseSnapshot:
    now = now or datetime.now()
    close_raw = pd.read_pickle(vcfg.DATA_DIR / "close_raw.pkl")
    close_hfq = pd.read_pickle(vcfg.DATA_DIR / "close_hfq.pkl")
    share = pd.read_pickle(vcfg.DATA_DIR / "share.pkl")
    volume = pd.read_pickle(vcfg.DATA_DIR / "volume.pkl")
    fin_raw = pd.read_csv(vcfg.DATA_DIR / "financials.csv.gz")
    dividends = pd.read_csv(vcfg.DATA_DIR / "dividends.csv.gz")

    financial_max_date = str(fin_raw["日期"].max())[:10] if "日期" in fin_raw.columns else "N/A"
    price_cache_max_date = str(pd.Timestamp(close_raw.index.max()).date())

    fin = vf.prepare_financials(fin_raw)
    fin = vf.add_f_score(fin)
    fin = vf.add_sue(fin)
    fin = vf.add_revenue_and_sur(fin)
    fin = vf.add_stability(fin)

    m_dates = vbt.make_rebalance_dates(close_hfq.index, tuple(range(1, 13)), start="2012-01-01", end=None)
    m_snap = vf.build_snapshots(fin, m_dates, close_raw, share, dividends, close_hfq=close_hfq, volume=volume)
    avail_dates = set(m_snap.index.get_level_values(0))

    meta = vs.STRATEGIES["surprise_triple"]
    params = dict(meta["params"])
    picks: dict[pd.Timestamp, list[str]] = {}
    for d in m_dates:
        if d not in avail_dates:
            continue
        sel = vs.select(meta["fn"](m_snap.loc[d], params), top_n)
        if sel:
            picks[d] = [str(c).zfill(6) for c in sel]
    if not picks:
        raise RuntimeError("surprise_triple produced no valid holdings")

    sorted_dates = sorted(picks)
    latest_rebal = sorted_dates[-1]
    prev_rebal = sorted_dates[-2] if len(sorted_dates) >= 2 else None
    latest_codes = picks[latest_rebal]
    prev_codes = picks[prev_rebal] if prev_rebal is not None else []
    prev_set, latest_set = set(prev_codes), set(latest_codes)

    bt_res = vbt.run_portfolio(
        close_hfq,
        picks,
        buy_cost=vcfg.BUY_COST_RATE,
        sell_cost=vcfg.SELL_COST_RATE,
        start="2012-05-28",
        initial_nav=1.0,
    )
    nav = bt_res["nav"]
    rets = nav.pct_change().dropna()
    years = (nav.index[-1] - nav.index[0]).days / 365.25
    cagr = float(nav.iloc[-1] ** (1.0 / years) - 1.0)
    max_dd = float((nav / nav.cummax() - 1.0).min())
    sharpe = float(rets.mean() / rets.std() * np.sqrt(252)) if rets.std() > 0 else 0.0
    latest_nav = float(nav.iloc[-1])

    name_cache = {str(k).zfill(6): str(v) for k, v in load_json_file(NAMES_CACHE_FILE).items() if v}
    quotes: dict[str, dict[str, object]] = {}
    try:
        quotes = fetch_tencent_stock_quotes(sorted(latest_set | prev_set))
        updated = dict(name_cache)
        for code, info in quotes.items():
            if info.get("name"):
                updated[code] = str(info["name"])
        if updated != name_cache:
            write_json_atomic(NAMES_CACHE_FILE, updated)
            name_cache = updated
    except Exception as exc:
        if log_fn is not None:
            log_fn(f"quote fetch failed, fallback to cached names/prices: {exc}")

    snap_latest = m_snap.loc[latest_rebal]
    items: list[StockHoldingItem] = []
    live_changes: list[float] = []
    for rank, code in enumerate(latest_codes, 1):
        q = quotes.get(code, {})
        name = str(q.get("name") or name_cache.get(code) or code)
        price = q.get("price")
        if price is None and code in close_raw.columns:
            s = close_raw[code].dropna()
            price = float(s.iloc[-1]) if not s.empty else None
        chg_pct = q.get("daily_change_pct")
        if chg_pct is not None:
            live_changes.append(float(chg_pct))
        row_s = snap_latest.loc[code] if code in snap_latest.index else None
        sur_val = float(row_s["sur"]) if row_s is not None and "sur" in row_s and pd.notna(row_s["sur"]) else None
        sue_val = float(row_s["sue_neu"]) if row_s is not None and "sue_neu" in row_s and pd.notna(row_s["sue_neu"]) else None
        to_val = float(row_s["turnover_1m"]) * 100.0 if row_s is not None and "turnover_1m" in row_s and pd.notna(row_s["turnover_1m"]) else None
        items.append(
            StockHoldingItem(
                rank=rank,
                code=code,
                name=name,
                price=float(price) if price is not None else None,
                daily_change_pct=float(chg_pct) if chg_pct is not None else None,
                sur=sur_val,
                sue_neu=sue_val,
                turnover_1m_pct=to_val,
                is_new=(code not in prev_set) if prev_rebal is not None else False,
            )
        )

    fmt = lambda c: f"{name_cache.get(c, c)}({c})"
    added = [fmt(c) for c in latest_codes if c not in prev_set] if prev_rebal is not None else []
    removed = [fmt(c) for c in prev_codes if c not in latest_set] if prev_rebal is not None else []
    return StockSurpriseSnapshot(
        strategy_id=STRATEGY_ID,
        strategy_label=STRATEGY_LABEL,
        trade_date=now.date().isoformat(),
        market_session_label=market_session_label,
        rebalance_date=str(pd.Timestamp(latest_rebal).date()),
        prev_rebalance_date=str(pd.Timestamp(prev_rebal).date()) if prev_rebal is not None else None,
        financial_max_date=financial_max_date,
        price_cache_max_date=price_cache_max_date,
        top_n=len(items),
        equal_weight_pct=round(100.0 / max(len(items), 1), 2),
        holdings=[asdict(item) for item in items],
        added=added,
        removed=removed,
        live_equal_weight_change_pct=float(np.mean(live_changes)) if live_changes else None,
        live_quote_coverage=len(live_changes),
        backtest_cagr=cagr,
        backtest_max_drawdown=max_dd,
        backtest_sharpe=sharpe,
        backtest_latest_nav=latest_nav,
    )


def _format_holding_line(item: dict[str, object]) -> str:
    new_tag = " [新]" if item.get("is_new") else ""
    price_txt = f"{float(item['price']):.2f}" if item.get("price") is not None else "N/A"
    chg_txt = f"{float(item['daily_change_pct']):+.2f}%" if item.get("daily_change_pct") is not None else "N/A"
    sur_txt = f"{float(item['sur']):+.2f}" if item.get("sur") is not None else "-"
    sue_txt = f"{float(item['sue_neu']):+.2f}" if item.get("sue_neu") is not None else "-"
    return f"{int(item['rank']):02d}. {item['name']}({item['code']}){new_tag}  {price_txt} ({chg_txt}) | SUR {sur_txt} / SUE {sue_txt}"


def format_stock_message(snapshot: StockSurpriseSnapshot) -> str:
    avg_chg = f"{snapshot.live_equal_weight_change_pct:+.2f}%" if snapshot.live_equal_weight_change_pct is not None else "N/A"
    lines = [
        f"A股三合一(SUR+SUE+低换手) M{snapshot.top_n} 持仓 {snapshot.trade_date}（{snapshot.market_session_label}）",
        f"策略口径: 中证800 月度调仓等权 {snapshot.top_n} 只（每只 {snapshot.equal_weight_pct:.1f}%）",
        f"今日等权涨跌: {avg_chg}（覆盖 {snapshot.live_quote_coverage}/{snapshot.top_n}）",
        f"历史回测(T+1实盘费税): 年化 {snapshot.backtest_cagr:.2%} / MDD {snapshot.backtest_max_drawdown:.2%} / 夏普 {snapshot.backtest_sharpe:.2f} / 净值 {snapshot.backtest_latest_nav:.2f}",
        f"最近调仓日: {snapshot.rebalance_date}（财报缓存截至 {snapshot.financial_max_date}，行情缓存截至 {snapshot.price_cache_max_date}）",
        "",
        f"当前 {snapshot.top_n} 只持仓明细:",
        *[_format_holding_line(item) for item in snapshot.holdings],
    ]
    if snapshot.prev_rebalance_date:
        lines.append("")
        lines.append(f"相对上期({snapshot.prev_rebalance_date}) 新进({len(snapshot.added)}): " + ("、".join(snapshot.added) if snapshot.added else "无"))
        lines.append(f"相对上期({snapshot.prev_rebalance_date}) 调出({len(snapshot.removed)}): " + ("、".join(snapshot.removed) if snapshot.removed else "无"))
    return "\n".join(lines)


def build_stock_card(snapshot: StockSurpriseSnapshot) -> dict[str, object]:
    avg_chg = f"{snapshot.live_equal_weight_change_pct:+.2f}%" if snapshot.live_equal_weight_change_pct is not None else "N/A"
    lines = [_format_holding_line(item) for item in snapshot.holdings]
    diff_header = f"相对上期（{snapshot.prev_rebalance_date}）调仓变化" if snapshot.prev_rebalance_date else "调仓变化"
    elements: list[dict[str, object]] = [
        {
            "tag": "div",
            "fields": [
                {"is_short": True, "text": {"tag": "lark_md", "content": f"**持仓组合**\n中证800 等权 {snapshot.top_n} 只（各 {snapshot.equal_weight_pct:.0f}%）"}},
                {"is_short": True, "text": {"tag": "lark_md", "content": f"**今日等权涨跌**\n{avg_chg}（{snapshot.live_quote_coverage}/{snapshot.top_n} 实时价）"}},
                {"is_short": True, "text": {"tag": "lark_md", "content": f"**历史回测(T+1)**\n年化 {snapshot.backtest_cagr:.1%} / 夏普 {snapshot.backtest_sharpe:.2f}"}},
                {"is_short": True, "text": {"tag": "lark_md", "content": f"**历史回撤 / 净值**\n{snapshot.backtest_max_drawdown:.1%} / {snapshot.backtest_latest_nav:.2f}"}},
            ],
        },
        {"tag": "hr"},
        {"tag": "markdown", "content": "**当前持仓 1-10（标 [新] 为本期新进）**\n" + "\n".join(lines[:10])},
    ]
    if lines[10:]:
        elements.append({"tag": "markdown", "content": f"**当前持仓 11-{snapshot.top_n}**\n" + "\n".join(lines[10:])})
    elements.extend(
        [
            {"tag": "hr"},
            {
                "tag": "markdown",
                "content": f"**{diff_header}**\n新进（{len(snapshot.added)}）：{'、'.join(snapshot.added) if snapshot.added else '无'}\n调出（{len(snapshot.removed)}）：{'、'.join(snapshot.removed) if snapshot.removed else '无'}",
            },
            {
                "tag": "note",
                "elements": [
                    {
                        "tag": "plain_text",
                        "content": f"选股信号日: {snapshot.rebalance_date} | 财报缓存截至: {snapshot.financial_max_date} | 历史价缓存截至: {snapshot.price_cache_max_date} | 报价为当日最新价",
                    }
                ],
            },
        ]
    )
    return {
        "config": {"wide_screen_mode": True},
        "header": {
            "template": "indigo",
            "title": {"tag": "plain_text", "content": f"A股三合一(SUR+SUE+低换手) M{snapshot.top_n} {snapshot.trade_date}（{snapshot.market_session_label}）"},
        },
        "elements": elements,
    }


def _save_state(snapshot: StockSurpriseSnapshot, message: str, progress: list[dict[str, bool]] | None) -> None:
    payload = asdict(snapshot)
    payload["holding_codes"] = [str(item["code"]).zfill(6) for item in snapshot.holdings]
    payload["_message"] = message
    payload["_delivery_progress_schema"] = "v2"
    if progress is not None:
        payload["_delivery_progress"] = progress
    write_json_atomic(STATE_FILE, payload)


def _holdings_unchanged_and_delivered(state: dict[str, object], snapshot: StockSurpriseSnapshot, channels: list[str]) -> bool:
    if state.get("strategy_label") != snapshot.strategy_label or state.get("rebalance_date") != snapshot.rebalance_date:
        return False
    prev_codes = state.get("holding_codes")
    if not isinstance(prev_codes, list) or not prev_codes:
        return False
    curr_codes = [str(item["code"]).zfill(6) for item in snapshot.holdings]
    if sorted(str(c).zfill(6) for c in prev_codes) != sorted(curr_codes):
        return False
    return progress_is_complete(normalize_delivery_progress(state.get("_delivery_progress"), channels), channels)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="A 股三合一超预期 M20 独立持仓巡检与变动通知。")
    parser.add_argument("--force", action="store_true", help="忽略持仓未变动去重并写入最新状态。")
    parser.add_argument("--preview-send", action="store_true", help="预览发送当前卡片但不改写状态。")
    parser.add_argument("--dry-run", action="store_true", help="仅打印持仓与回测摘要，不发送不落盘。")
    parser.add_argument("--webhook-url", type=str, default="", help="临时指定飞书 Webhook URL。")
    parser.add_argument("--debug", action="store_true", help="输出调试日志到 stderr。")
    parser.set_defaults(disable_direct_feishu=True)
    parser.add_argument("--disable-direct-feishu", dest="disable_direct_feishu", action="store_true", help="仅发送飞书 Webhook（默认）。")
    parser.add_argument("--enable-direct-feishu", dest="disable_direct_feishu", action="store_false", help="同时发送直连飞书私信与 Webhook。")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    log = _make_logger(debug=args.debug)
    now = datetime.now()
    today = now.date()
    if not (args.force or args.preview_send or args.dry_run) and not is_trading_day(today):
        log(f"skip non-trading day: {today}")
        return 0

    session_label = classify_market_session(now)
    snapshot = build_stock_surprise_snapshot(now=now, market_session_label=session_label, log_fn=log)
    message = format_stock_message(snapshot)
    card = build_stock_card(snapshot)
    log(
        f"snapshot ready: trade_date={snapshot.trade_date}, rebal={snapshot.rebalance_date}, "
        f"top_n={snapshot.top_n}, quotes={snapshot.live_quote_coverage}/{snapshot.top_n}"
    )
    if args.dry_run:
        print("=" * 60)
        print(message)
        print("=" * 60)
        return 0

    webhook_url = resolve_webhook_url(args.webhook_url)
    channels = build_channel_plan(disable_direct_feishu=args.disable_direct_feishu, webhook_url=webhook_url)
    state = {} if args.preview_send else load_json_file(STATE_FILE)
    if not args.force and not args.preview_send and _holdings_unchanged_and_delivered(state, snapshot, channels):
        log(f"skip unchanged holdings: rebal={snapshot.rebalance_date}, top_n={snapshot.top_n}")
        return 0

    progress_cb = None if args.preview_send else (lambda p: _save_state(snapshot, message, p))
    final_progress = send_interactive_card(
        card,
        disable_direct_feishu=args.disable_direct_feishu,
        webhook_url=webhook_url,
        repo_root=REPO_ROOT,
        progress_callback=progress_cb,
        log_fn=log,
    )
    if not args.preview_send:
        _save_state(snapshot, message, final_progress)
        log(f"state saved to {STATE_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
