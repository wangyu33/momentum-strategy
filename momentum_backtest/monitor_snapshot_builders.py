#!/usr/bin/env python3
"""`compute_snapshot()` 的装配辅助函数。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

try:
    from .monitor_render import (
        build_confirmed_trade_reason,
        build_trade_details_from_allocations,
        extract_weight_allocations,
        format_portfolio_allocations,
        format_signed_ratio_percent,
    )
    from .monitor_snapshot import (
        build_asset_price_context,
        build_entry_risk_context,
        classify_market_session,
        estimate_live_nav,
        load_backtest_reference_context,
        should_include_realtime_snapshot,
    )
    from .core.config import DEFAULT_LOOKBACK
    from .core.signals import build_quality_momentum_single_asset_signal
    from .core.io import normalize_code
except ImportError:
    from monitor_render import (
        build_confirmed_trade_reason,
        build_trade_details_from_allocations,
        extract_weight_allocations,
        format_portfolio_allocations,
        format_signed_ratio_percent,
    )
    from monitor_snapshot import (
        build_asset_price_context,
        build_entry_risk_context,
        classify_market_session,
        estimate_live_nav,
        load_backtest_reference_context,
        should_include_realtime_snapshot,
    )
    from core.config import DEFAULT_LOOKBACK
    from core.signals import build_quality_momentum_single_asset_signal
    from core.io import normalize_code


def build_leader_context(
    *,
    latest_idx: pd.Timestamp,
    prices: pd.DataFrame,
    strategy_id: str,
    theme_map: dict[str, str],
    name_map: dict[str, str],
) -> dict[str, object]:
    if strategy_id != 'default':
        return {
            'risk_leader': None,
            'risk_leader_name': None,
            'risk_leader_theme': None,
            'risk_leader_momentum': None,
            'defensive_leader': None,
            'defensive_leader_name': None,
            'defensive_leader_theme': None,
            'defensive_leader_momentum': None,
        }

    signal, _, current_momentum, _ = build_quality_momentum_single_asset_signal(
        prices,
        lookback=DEFAULT_LOOKBACK,
        signal_quality_method="raw",
        slope_penalty=0.0,
        volatility_penalty=0.0,
        downside_volatility_penalty=0.0,
        r2_penalty=0.0,
        volatility_state_lookback=252,
        volatility_percentile_penalty=0.0,
        downside_volatility_percentile_penalty=0.0,
        volatility_percentile_divisor=0.0,
        leader_margin=0.0,
        candidate_codes=[str(code) for code in prices.columns],
    )
    risk_code = normalize_code(signal.loc[latest_idx]) if latest_idx in signal.index else None
    risk_mom = None
    if risk_code and latest_idx in current_momentum.index and pd.notna(current_momentum.loc[latest_idx]):
        risk_mom = float(current_momentum.loc[latest_idx])
    return {
        'risk_leader': risk_code,
        'risk_leader_name': name_map.get(risk_code) if risk_code else None,
        'risk_leader_theme': theme_map.get(risk_code) if risk_code else None,
        'risk_leader_momentum': risk_mom,
        'defensive_leader': None,
        'defensive_leader_name': None,
        'defensive_leader_theme': None,
        'defensive_leader_momentum': None,
    }


def build_reference_and_risk_context(
    *,
    latest_idx: pd.Timestamp,
    result: pd.DataFrame,
    close_result: pd.DataFrame,
    backtest_nav_file: Path,
    prices: pd.DataFrame,
    spot_prices: dict[str, float],
    raw_closes: dict[str, float],
    now: datetime,
) -> dict[str, object]:
    current_momentum = result["current_momentum"]
    current_mom = None
    if pd.notna(current_momentum.loc[latest_idx]):
        current_mom = float(current_momentum.loc[latest_idx])
    effective_mom = None
    if "effective_momentum" in result.columns and pd.notna(result.loc[latest_idx, "effective_momentum"]):
        effective_mom = float(result.loc[latest_idx, "effective_momentum"])

    reference_context = load_backtest_reference_context(backtest_nav_file, close_result)
    max_drawdown = reference_context["max_drawdown"]
    current_drawdown = reference_context["current_drawdown"]
    current_nav = reference_context["current_nav"]
    nav_date = reference_context["nav_date"]
    peak_nav_date = reference_context["peak_nav_date"]
    peak_nav_value = reference_context["peak_nav_value"]
    hist_momentum = reference_context["hist_momentum"]
    regime_stats = reference_context["regime_stats"]

    market_session_label = classify_market_session(now)
    estimated_live_nav = None
    coverage = None
    live_nav_date = None
    live_nav = None
    live_nav_coverage = None
    if should_include_realtime_snapshot(market_session_label):
        estimated_live_nav, coverage = estimate_live_nav(close_result, current_nav, spot_prices, raw_closes)
    if estimated_live_nav is not None and estimated_live_nav > 0:
        live_nav = estimated_live_nav
        live_nav_date = str(prices.index[-1].date())
        live_nav_coverage = coverage
    elif spot_prices:
        live_nav = current_nav
        live_nav_date = nav_date
        live_nav_coverage = coverage
    elif "nav" in result.columns and not result["nav"].dropna().empty:
        candidate_nav = float(result["nav"].dropna().iloc[-1])
        # 净值 <= 0 只可能是脏数据（如停牌标的被填成 0 价），不能用来算回撤
        if candidate_nav > 0:
            live_nav = candidate_nav
            live_nav_date = str(pd.Timestamp(result["nav"].dropna().index[-1]).date())

    can_promote_live_nav = (
        live_nav is not None
        and live_nav > 0
        and (live_nav_coverage is None or live_nav_coverage >= 0.999)
    )
    if can_promote_live_nav:
        reference_peak = peak_nav_value if peak_nav_value is not None else live_nav
        effective_peak = max(reference_peak, live_nav)
        if effective_peak > 0:
            current_drawdown = live_nav / effective_peak - 1.0
        if peak_nav_value is None or live_nav >= peak_nav_value - 1e-12:
            peak_nav_value = live_nav
            peak_nav_date = live_nav_date

    risk_context = build_entry_risk_context(
        current_mom=current_mom,
        current_drawdown=current_drawdown,
        max_drawdown=max_drawdown,
        hist_momentum=hist_momentum,
        regime_stats=regime_stats,
    )

    momentum_lookback_days = DEFAULT_LOOKBACK
    momentum_start_date = None
    momentum_end_date = str(pd.Timestamp(latest_idx).date())
    latest_position = result.index.get_loc(latest_idx)
    if isinstance(latest_position, slice):
        latest_position = latest_position.stop - 1
    if isinstance(latest_position, int) and latest_position >= DEFAULT_LOOKBACK:
        momentum_start_date = str(pd.Timestamp(result.index[latest_position - DEFAULT_LOOKBACK]).date())

    return {
        "current_mom": current_mom,
        "effective_mom": effective_mom,
        "max_drawdown": max_drawdown,
        "current_drawdown": current_drawdown,
        "current_nav": current_nav,
        "nav_date": nav_date,
        "peak_nav_date": peak_nav_date,
        "peak_nav_value": peak_nav_value,
        "market_session_label": market_session_label,
        "live_nav": live_nav,
        "live_nav_date": live_nav_date,
        "live_nav_coverage": live_nav_coverage,
        "risk_context": risk_context,
        "momentum_lookback_days": momentum_lookback_days,
        "momentum_start_date": momentum_start_date,
        "momentum_end_date": momentum_end_date,
    }


def compute_today_holding_return(
    *,
    latest_idx: pd.Timestamp,
    confirmed_latest_idx: pd.Timestamp,
    confirmed_prev_idx: pd.Timestamp,
    result: pd.DataFrame,
    close_result: pd.DataFrame,
    prices: pd.DataFrame,
    spot_prices: dict[str, float],
    raw_closes: dict[str, float],
    market_session_label: str,
    theme_map: dict[str, str],
    name_map: dict[str, str],
) -> tuple[float | None, str | None]:
    return_allocations = (
        extract_weight_allocations(result.loc[latest_idx], prefix="return_weight_")
        if latest_idx in result.index
        else []
    )
    if not return_allocations:
        fallback_idx = confirmed_latest_idx if confirmed_latest_idx < latest_idx else confirmed_prev_idx
        if fallback_idx in close_result.index:
            return_allocations = extract_weight_allocations(close_result.loc[fallback_idx], prefix="weight_")
    if not return_allocations:
        return 0.0, "空仓"

    is_intraday = market_session_label in {"盘中", "午间休市"}
    total_return = 0.0
    detail_parts: list[str] = []
    valid_legs = 0
    for code, weight in return_allocations:
        short_name = (theme_map.get(code) or name_map.get(code) or code).strip()
        leg_ret: float | None = None
        leg_note: str | None = None
        if is_intraday:
            spot = spot_prices.get(code)
            prev_raw = raw_closes.get(code)
            if (
                spot is not None
                and pd.notna(spot)
                and float(spot) > 0
                and prev_raw is not None
                and pd.notna(prev_raw)
                and abs(float(prev_raw)) > 1e-12
            ):
                candidate = float(spot) / float(prev_raw) - 1.0
                if -0.9 < candidate < 10.0:
                    leg_ret = candidate
            if leg_ret is None:
                leg_ret = 0.0
                leg_note = f"{short_name} 0.00%(沿用收盘)"
        else:
            if code in prices.columns:
                series = pd.to_numeric(prices.loc[:latest_idx, code], errors="coerce").dropna()
                if len(series) > 1 and series.index[-1] == latest_idx and abs(float(series.iloc[-2])) > 1e-12:
                    leg_ret = float(series.iloc[-1]) / float(series.iloc[-2]) - 1.0
            if leg_ret is None:
                leg_ret = 0.0

        total_return += float(weight) * leg_ret
        valid_legs += 1
        detail_parts.append(leg_note or f"{short_name} {format_signed_ratio_percent(leg_ret, digits=2)}")

    if valid_legs == 0:
        return None, None
    return total_return, " · ".join(detail_parts)


def build_position_and_trade_context(
    *,
    latest_idx: pd.Timestamp,
    confirmed_latest_idx: pd.Timestamp,
    confirmed_prev_idx: pd.Timestamp,
    result: pd.DataFrame,
    close_result: pd.DataFrame,
    close_trades: pd.DataFrame,
    confirmed_holding: pd.Series,
    confirmed_exposure_series: pd.Series,
    current_signal_code_norm: str | None,
    current_code_norm: str | None,
    previous_code_norm: str | None,
    desired_exposure: float,
    theme_map: dict[str, str],
    name_map: dict[str, str],
    prices: pd.DataFrame,
    spot_prices: dict[str, float],
    raw_closes: dict[str, float],
    market_session_label: str,
    base_target_exposure: pd.Series,
) -> dict[str, object]:
    current_allocations = extract_weight_allocations(close_result.loc[confirmed_latest_idx], prefix="weight_")
    previous_allocations = extract_weight_allocations(close_result.loc[confirmed_prev_idx], prefix="weight_")
    desired_allocations = extract_weight_allocations(result.loc[latest_idx], prefix="target_weight_")
    current_holding_date = str(pd.Timestamp(confirmed_latest_idx).date())
    previous_holding_date = str(pd.Timestamp(confirmed_prev_idx).date())
    current_exposure = float(confirmed_exposure_series.loc[confirmed_latest_idx]) if pd.notna(confirmed_exposure_series.loc[confirmed_latest_idx]) else None
    previous_exposure = float(confirmed_exposure_series.loc[confirmed_prev_idx]) if pd.notna(confirmed_exposure_series.loc[confirmed_prev_idx]) else None
    if not current_allocations and current_exposure not in (None, 0.0) and current_code_norm is not None:
        current_allocations = [(current_code_norm, float(current_exposure))]
    if not previous_allocations and previous_exposure not in (None, 0.0) and previous_code_norm is not None:
        previous_allocations = [(previous_code_norm, float(previous_exposure))]
    if not desired_allocations and desired_exposure > 0 and current_signal_code_norm is not None:
        desired_allocations = [(current_signal_code_norm, desired_exposure)]

    previous_portfolio = format_portfolio_allocations(previous_allocations, theme_map, name_map)
    current_portfolio = format_portfolio_allocations(current_allocations, theme_map, name_map)
    desired_portfolio = format_portfolio_allocations(desired_allocations, theme_map, name_map)
    desired_code_norm = desired_allocations[0][0] if desired_allocations else None
    price_context = build_asset_price_context(current_code_norm, prices, spot_prices, raw_closes, market_session_label)
    current_price = price_context["current_price"]
    previous_close_price = price_context["previous_close_price"]
    intraday_price_return = price_context["intraday_price_return"]
    price_source = price_context.get("price_source")
    base_exposure = float(base_target_exposure.loc[latest_idx]) if pd.notna(base_target_exposure.loc[latest_idx]) else None
    selected_momentum_percentile = None
    if (
        "selected_momentum_percentile" in result.columns
        and latest_idx in result.index
        and pd.notna(result.loc[latest_idx, "selected_momentum_percentile"])
    ):
        selected_momentum_percentile = float(result.loc[latest_idx, "selected_momentum_percentile"])
    selected_momentum_pct_cap_triggered = False
    if "selected_momentum_pct_cap_triggered" in result.columns and latest_idx in result.index:
        selected_momentum_pct_cap_triggered = bool(result.loc[latest_idx, "selected_momentum_pct_cap_triggered"])

    top2_close_cap_triggered = False
    top2_close_gap = None
    top2_close_risk_cap = None
    if "top2_close_risk_cap_triggered" in result.columns and latest_idx in result.index:
        top2_close_cap_triggered = bool(result.loc[latest_idx, "top2_close_risk_cap_triggered"])
        if "top2_close_gap" in result.columns and pd.notna(result.loc[latest_idx, "top2_close_gap"]):
            top2_close_gap = float(result.loc[latest_idx, "top2_close_gap"])
        if "top2_close_risk_cap" in result.columns and pd.notna(result.loc[latest_idx, "top2_close_risk_cap"]):
            top2_close_risk_cap = float(result.loc[latest_idx, "top2_close_risk_cap"])

    extra_cap_triggered = False
    extra_cap_reason = None
    if "extra_cap_reason" in result.columns and latest_idx in result.index and pd.notna(result.loc[latest_idx, "extra_cap_reason"]):
        extra_cap_reason = str(result.loc[latest_idx, "extra_cap_reason"])
    if "extra_cap_triggered" in result.columns and latest_idx in result.index:
        extra_cap_triggered = bool(result.loc[latest_idx, "extra_cap_triggered"])
    elif extra_cap_reason is not None:
        extra_cap_triggered = True
    elif base_exposure is not None and desired_exposure is not None and base_exposure - desired_exposure > 1e-12:
        # 兼容旧基线：历史结果未单独落 extra_cap 字段时，仍可从“基础目标仓位 > 当前目标仓位”推断发生了附加压仓。
        extra_cap_triggered = True

    trade_rows = pd.DataFrame()
    confirmed_trade_date = None
    trade_previous_allocations = previous_allocations
    trade_current_allocations = current_allocations
    if not close_trades.empty and "date" in close_trades.columns:
        trade_dates = pd.to_datetime(close_trades["date"]).dt.date
        eligible_dates = sorted({d for d in trade_dates if d <= pd.Timestamp(confirmed_latest_idx).date()})
        if eligible_dates:
            latest_trade_date = eligible_dates[-1]
            confirmed_trade_date = str(latest_trade_date)
            trade_rows = close_trades.loc[trade_dates == latest_trade_date].copy()
            trade_idx = pd.Timestamp(latest_trade_date)
            if trade_idx in close_result.index:
                trade_current_allocations = extract_weight_allocations(close_result.loc[trade_idx], prefix="weight_")
                trade_position = close_result.index.get_loc(trade_idx)
                if isinstance(trade_position, slice):
                    trade_position = trade_position.stop - 1
                if isinstance(trade_position, int) and trade_position > 0:
                    prev_trade_idx = close_result.index[trade_position - 1]
                    trade_previous_allocations = extract_weight_allocations(close_result.loc[prev_trade_idx], prefix="weight_")
                    prev_trade_code = normalize_code(confirmed_holding.loc[prev_trade_idx])
                    prev_trade_exposure = float(confirmed_exposure_series.loc[prev_trade_idx]) if pd.notna(confirmed_exposure_series.loc[prev_trade_idx]) else None
                    if not trade_previous_allocations and prev_trade_exposure not in (None, 0.0) and prev_trade_code is not None:
                        trade_previous_allocations = [(prev_trade_code, float(prev_trade_exposure))]
                trade_code = normalize_code(confirmed_holding.loc[trade_idx])
                trade_exposure = float(confirmed_exposure_series.loc[trade_idx]) if pd.notna(confirmed_exposure_series.loc[trade_idx]) else None
                if not trade_current_allocations and trade_exposure not in (None, 0.0) and trade_code is not None:
                    trade_current_allocations = [(trade_code, float(trade_exposure))]

    confirmed_trade_parts: list[str] = []
    action_map = {"BUY": "买入", "SELL": "卖出", "ADD": "加仓", "REDUCE": "减仓"}
    for row in trade_rows.itertuples(index=False):
        action_text = action_map.get(str(row.action), str(row.action))
        from_exposure = getattr(row, "from_exposure", None)
        to_exposure = getattr(row, "to_exposure", None)
        exposure_text = ""
        if from_exposure is not None and to_exposure is not None and pd.notna(from_exposure) and pd.notna(to_exposure):
            from monitor_render import format_exposure_transition_for_display
            display_transition = format_exposure_transition_for_display(float(from_exposure), float(to_exposure))
            if display_transition is None:
                continue
            exposure_text = f" {display_transition}"
        confirmed_trade_parts.append(f"{action_text} {row.theme} / {row.name} ({row.code}){exposure_text}")
    confirmed_trade_details = "；".join(confirmed_trade_parts) if confirmed_trade_parts else "无"

    return {
        "current_allocations": current_allocations,
        "previous_allocations": previous_allocations,
        "desired_allocations": desired_allocations,
        "current_holding_date": current_holding_date,
        "previous_holding_date": previous_holding_date,
        "current_exposure": current_exposure,
        "previous_exposure": previous_exposure,
        "previous_portfolio": previous_portfolio,
        "current_portfolio": current_portfolio,
        "desired_portfolio": desired_portfolio,
        "desired_code_norm": desired_code_norm,
        "current_price": current_price,
        "previous_close_price": previous_close_price,
        "intraday_price_return": intraday_price_return,
        "price_source": price_source,
        "base_exposure": base_exposure,
        "selected_momentum_percentile": selected_momentum_percentile,
        "selected_momentum_pct_cap_triggered": selected_momentum_pct_cap_triggered,
        "top2_close_cap_triggered": top2_close_cap_triggered,
        "top2_close_gap": top2_close_gap,
        "top2_close_risk_cap": top2_close_risk_cap,
        "extra_cap_triggered": extra_cap_triggered,
        "extra_cap_reason": extra_cap_reason,
        "confirmed_trade_date": confirmed_trade_date,
        "trade_previous_allocations": trade_previous_allocations,
        "trade_current_allocations": trade_current_allocations,
        "confirmed_trade_details": confirmed_trade_details,
    }



def build_signal_snapshot(
    snapshot_cls,
    *,
    prices: pd.DataFrame,
    strategy_config: dict[str, object],
    result: pd.DataFrame,
    close_result: pd.DataFrame,
    close_trades: pd.DataFrame,
    base_target_exposure: pd.Series,
    market_proxy_context: dict[str, float | str | None],
    spot_prices: dict[str, float],
    raw_closes: dict[str, float],
    now: datetime,
):
    selected_pool = strategy_config["selected_pool"]
    signal = result["signal"]
    confirmed_holding = close_result["holding"] if "holding" in close_result.columns else close_result["signal"]
    confirmed_exposure_series = close_result["exposure"] if "exposure" in close_result.columns else close_result["target_exposure"]
    desired_target_exposure = result["target_exposure"]

    latest_idx = signal.index[-1]
    prev_idx = signal.index[-2]
    current_signal_code = signal.loc[latest_idx]
    previous_signal_code = signal.loc[prev_idx]
    confirmed_latest_idx = confirmed_holding.index[-1]
    confirmed_prev_idx = confirmed_holding.index[-2]
    current_code = confirmed_holding.loc[confirmed_latest_idx]
    previous_code = confirmed_holding.loc[confirmed_prev_idx]

    name_map = {item["code"]: item["name"] for item in selected_pool}
    theme_map = {item["code"]: item["theme"] for item in selected_pool}

    leader_context = build_leader_context(
        latest_idx=latest_idx,
        prices=prices,
        strategy_id=str(strategy_config['strategy_id']),
        theme_map=theme_map,
        name_map=name_map,
    )
    reference_and_risk = build_reference_and_risk_context(
        latest_idx=latest_idx,
        result=result,
        close_result=close_result,
        backtest_nav_file=Path(strategy_config["backtest_nav_file"]),
        prices=prices,
        spot_prices=spot_prices,
        raw_closes=raw_closes,
        now=now,
    )
    current_mom = reference_and_risk["current_mom"]
    effective_mom = reference_and_risk["effective_mom"]
    max_drawdown = reference_and_risk["max_drawdown"]
    current_drawdown = reference_and_risk["current_drawdown"]
    current_nav = reference_and_risk["current_nav"]
    nav_date = reference_and_risk["nav_date"]
    peak_nav_date = reference_and_risk["peak_nav_date"]
    peak_nav_value = reference_and_risk["peak_nav_value"]
    market_session_label = reference_and_risk["market_session_label"]
    live_nav = reference_and_risk["live_nav"]
    live_nav_date = reference_and_risk["live_nav_date"]
    live_nav_coverage = reference_and_risk["live_nav_coverage"]
    risk_context = reference_and_risk["risk_context"]
    momentum_lookback_days = reference_and_risk["momentum_lookback_days"]
    momentum_start_date = reference_and_risk["momentum_start_date"]
    momentum_end_date = reference_and_risk["momentum_end_date"]

    current_signal_code_norm = normalize_code(current_signal_code)
    previous_signal_code_norm = normalize_code(previous_signal_code)
    current_code_norm = normalize_code(current_code)
    previous_code_norm = normalize_code(previous_code)
    desired_exposure = float(desired_target_exposure.loc[latest_idx]) if pd.notna(desired_target_exposure.loc[latest_idx]) else 0.0

    position_and_trade = build_position_and_trade_context(
        latest_idx=latest_idx,
        confirmed_latest_idx=confirmed_latest_idx,
        confirmed_prev_idx=confirmed_prev_idx,
        result=result,
        close_result=close_result,
        close_trades=close_trades,
        confirmed_holding=confirmed_holding,
        confirmed_exposure_series=confirmed_exposure_series,
        current_signal_code_norm=current_signal_code_norm,
        current_code_norm=current_code_norm,
        previous_code_norm=previous_code_norm,
        desired_exposure=desired_exposure,
        theme_map=theme_map,
        name_map=name_map,
        prices=prices,
        spot_prices=spot_prices,
        raw_closes=raw_closes,
        market_session_label=market_session_label,
        base_target_exposure=base_target_exposure,
    )
    current_allocations = position_and_trade["current_allocations"]
    previous_allocations = position_and_trade["previous_allocations"]
    desired_allocations = position_and_trade["desired_allocations"]
    current_holding_date = position_and_trade["current_holding_date"]
    previous_holding_date = position_and_trade["previous_holding_date"]
    current_exposure = position_and_trade["current_exposure"]
    previous_exposure = position_and_trade["previous_exposure"]
    previous_portfolio = position_and_trade["previous_portfolio"]
    current_portfolio = position_and_trade["current_portfolio"]
    desired_portfolio = position_and_trade["desired_portfolio"]
    desired_code_norm = position_and_trade["desired_code_norm"]
    current_price = position_and_trade["current_price"]
    previous_close_price = position_and_trade["previous_close_price"]
    intraday_price_return = position_and_trade["intraday_price_return"]
    price_source = position_and_trade.get("price_source")
    base_exposure = position_and_trade["base_exposure"]
    selected_momentum_percentile = position_and_trade["selected_momentum_percentile"]
    selected_momentum_pct_cap_triggered = position_and_trade["selected_momentum_pct_cap_triggered"]
    top2_close_cap_triggered = position_and_trade["top2_close_cap_triggered"]
    top2_close_gap = position_and_trade["top2_close_gap"]
    top2_close_risk_cap = position_and_trade["top2_close_risk_cap"]
    extra_cap_triggered = position_and_trade["extra_cap_triggered"]
    extra_cap_reason = position_and_trade["extra_cap_reason"]
    confirmed_trade_date = position_and_trade["confirmed_trade_date"]
    trade_previous_allocations = position_and_trade["trade_previous_allocations"]
    trade_current_allocations = position_and_trade["trade_current_allocations"]
    confirmed_trade_details = position_and_trade["confirmed_trade_details"]
    today_holding_return, today_holding_return_detail = compute_today_holding_return(
        latest_idx=latest_idx,
        confirmed_latest_idx=confirmed_latest_idx,
        confirmed_prev_idx=confirmed_prev_idx,
        result=result,
        close_result=close_result,
        prices=prices,
        spot_prices=spot_prices,
        raw_closes=raw_closes,
        market_session_label=market_session_label,
        theme_map=theme_map,
        name_map=name_map,
    )
    confirmed_trade_reason = build_confirmed_trade_reason(
        trade_previous_allocations=trade_previous_allocations,
        trade_current_allocations=trade_current_allocations,
        strategy_id=str(strategy_config["strategy_id"]),
        current_momentum=current_mom,
        effective_momentum=effective_mom,
        current_drawdown=current_drawdown,
        base_exposure=base_exposure,
        desired_exposure=desired_exposure,
        selected_momentum_percentile=selected_momentum_percentile,
        selected_momentum_pct_cap_triggered=selected_momentum_pct_cap_triggered,
        extra_cap_triggered=extra_cap_triggered,
        extra_cap_reason=extra_cap_reason,
        top2_close_cap_triggered=top2_close_cap_triggered,
        top2_close_gap=top2_close_gap,
        top2_close_risk_cap=top2_close_risk_cap,
        theme_map=theme_map,
        name_map=name_map,
        risk_leader=leader_context['risk_leader'],
        risk_leader_name=leader_context['risk_leader_name'],
        risk_leader_theme=leader_context['risk_leader_theme'],
        risk_leader_momentum=leader_context['risk_leader_momentum'],
        defensive_leader=leader_context['defensive_leader'],
        defensive_leader_name=leader_context['defensive_leader_name'],
        defensive_leader_theme=leader_context['defensive_leader_theme'],
        defensive_leader_momentum=leader_context['defensive_leader_momentum'],
    )

    trade_details, changed = build_trade_details_from_allocations(
        current_allocations=current_allocations,
        desired_allocations=desired_allocations,
        theme_map=theme_map,
        name_map=name_map,
    )
    pending_trade_reason = build_confirmed_trade_reason(
        trade_previous_allocations=current_allocations,
        trade_current_allocations=desired_allocations,
        strategy_id=str(strategy_config["strategy_id"]),
        current_momentum=current_mom,
        effective_momentum=effective_mom,
        current_drawdown=current_drawdown,
        base_exposure=base_exposure,
        desired_exposure=desired_exposure,
        selected_momentum_percentile=selected_momentum_percentile,
        selected_momentum_pct_cap_triggered=selected_momentum_pct_cap_triggered,
        extra_cap_triggered=extra_cap_triggered,
        extra_cap_reason=extra_cap_reason,
        top2_close_cap_triggered=top2_close_cap_triggered,
        top2_close_gap=top2_close_gap,
        top2_close_risk_cap=top2_close_risk_cap,
        theme_map=theme_map,
        name_map=name_map,
        risk_leader=leader_context['risk_leader'],
        risk_leader_name=leader_context['risk_leader_name'],
        risk_leader_theme=leader_context['risk_leader_theme'],
        risk_leader_momentum=leader_context['risk_leader_momentum'],
        defensive_leader=leader_context['defensive_leader'],
        defensive_leader_name=leader_context['defensive_leader_name'],
        defensive_leader_theme=leader_context['defensive_leader_theme'],
        defensive_leader_momentum=leader_context['defensive_leader_momentum'],
    )

    return snapshot_cls(
        strategy_id=str(strategy_config["strategy_id"]),
        strategy_label=str(strategy_config["strategy_label"]),
        trade_date=str(latest_idx.date()),
        previous_signal=previous_signal_code_norm,
        previous_signal_name=name_map.get(previous_signal_code_norm) if previous_signal_code_norm else None,
        previous_signal_theme=theme_map.get(previous_signal_code_norm) if previous_signal_code_norm else None,
        current_signal=current_signal_code_norm,
        current_signal_name=name_map.get(current_signal_code_norm) if current_signal_code_norm else None,
        current_signal_theme=theme_map.get(current_signal_code_norm) if current_signal_code_norm else None,
        previous_holding_date=previous_holding_date,
        current_holding_date=current_holding_date,
        previous_holding=previous_code_norm,
        previous_name=name_map.get(previous_code_norm) if previous_code_norm else None,
        previous_theme=theme_map.get(previous_code_norm) if previous_code_norm else None,
        previous_exposure=previous_exposure,
        previous_portfolio=previous_portfolio,
        current_holding=current_code_norm,
        current_name=name_map.get(current_code_norm) if current_code_norm else None,
        current_theme=theme_map.get(current_code_norm) if current_code_norm else None,
        current_portfolio=current_portfolio,
        desired_holding=desired_code_norm,
        desired_name=name_map.get(desired_code_norm) if desired_code_norm else None,
        desired_theme=theme_map.get(desired_code_norm) if desired_code_norm else None,
        desired_exposure=desired_exposure,
        desired_portfolio=desired_portfolio,
        risk_leader=leader_context['risk_leader'],
        risk_leader_name=leader_context['risk_leader_name'],
        risk_leader_theme=leader_context['risk_leader_theme'],
        risk_leader_momentum=leader_context['risk_leader_momentum'],
        defensive_leader=leader_context['defensive_leader'],
        defensive_leader_name=leader_context['defensive_leader_name'],
        defensive_leader_theme=leader_context['defensive_leader_theme'],
        defensive_leader_momentum=leader_context['defensive_leader_momentum'],
        momentum_lookback_days=momentum_lookback_days,
        momentum_start_date=momentum_start_date,
        momentum_end_date=momentum_end_date,
        current_momentum=current_mom,
        effective_momentum=effective_mom,
        current_exposure=current_exposure,
        current_price=current_price,
        previous_close_price=previous_close_price,
        intraday_price_return=intraday_price_return,
        price_source=price_source,
        market_session_label=market_session_label,
        live_nav_coverage=live_nav_coverage,
        market_volume_mode=str(market_proxy_context.get("mode")) if market_proxy_context.get("mode") is not None else None,
        market_volume_progress=float(market_proxy_context["progress"]) if market_proxy_context.get("progress") is not None else None,
        market_amount_ratio_20_60=(float(market_proxy_context["market_amount_ratio_20_60"]) if market_proxy_context.get("market_amount_ratio_20_60") is not None else None),
        market_amount_ratio_5_20=(float(market_proxy_context["market_amount_ratio_5_20"]) if market_proxy_context.get("market_amount_ratio_5_20") is not None else None),
        market_breadth_proxy=(float(market_proxy_context["market_breadth_proxy"]) if market_proxy_context.get("market_breadth_proxy") is not None else None),
        max_drawdown=max_drawdown,
        nav_date=nav_date,
        current_nav=current_nav,
        live_nav_date=live_nav_date,
        live_nav=live_nav,
        current_drawdown=current_drawdown,
        peak_nav_date=peak_nav_date,
        peak_nav_value=peak_nav_value,
        entry_risk_score=risk_context["entry_risk_score"],
        entry_risk_level=risk_context["entry_risk_level"],
        historical_regime_label=risk_context["historical_regime_label"],
        historical_regime_count=risk_context["historical_regime_count"],
        historical_win_rate_60=risk_context["historical_win_rate_60"],
        historical_win_rate_60_percentile=risk_context["historical_win_rate_60_percentile"],
        historical_avg_ret_60=risk_context["historical_avg_ret_60"],
        historical_avg_mdd_60=risk_context["historical_avg_mdd_60"],
        historical_avg_ret_60_percentile=risk_context["historical_avg_ret_60_percentile"],
        momentum_percentile=risk_context["momentum_percentile"],
        selected_momentum_percentile=selected_momentum_percentile,
        drawdown_buffer_ratio=risk_context["drawdown_buffer_ratio"],
        entry_advice=risk_context["entry_advice"],
        extra_cap_triggered=extra_cap_triggered,
        extra_cap_label=str(strategy_config["extra_cap_label"]),
        extra_cap_reason=extra_cap_reason,
        selected_momentum_pct_cap_triggered=selected_momentum_pct_cap_triggered,
        top2_close_cap_triggered=top2_close_cap_triggered,
        top2_close_gap=top2_close_gap,
        top2_close_risk_cap=top2_close_risk_cap,
        base_exposure=base_exposure,
        confirmed_trade_date=confirmed_trade_date,
        confirmed_trade_details=confirmed_trade_details,
        confirmed_trade_reason=confirmed_trade_reason,
        trade_details=trade_details,
        pending_trade_reason=pending_trade_reason,
        changed=changed,
        today_holding_return=today_holding_return,
        today_holding_return_detail=today_holding_return_detail,
    )
