#!/usr/bin/env python3
"""daily_monitor 的渲染与格式化层。"""

from __future__ import annotations

import html
from typing import Any

import pandas as pd

try:
    from .core.config import (
        DEFAULT_ABSOLUTE_MOMENTUM_THRESHOLD,
        DEFAULT_WEAK_TREND_DEFENSIVE_WEIGHT,
        RISK_CODES,
        DEFENSIVE_CODES,
    )
except ImportError:
    from core.config import (
        DEFAULT_ABSOLUTE_MOMENTUM_THRESHOLD,
        DEFAULT_WEAK_TREND_DEFENSIVE_WEIGHT,
        RISK_CODES,
        DEFENSIVE_CODES,
    )

ALLOCATION_DISPLAY_DIGITS = 1
DEFAULT_CLOSE_TOP2_GAP = 0.005
DEFAULT_CLOSE_TOP2_RISK_CAP = 0.70


def momentum_bucket(value: float | None) -> str | None:
    if value is None:
        return None
    if value <= 0:
        return "<=0%"
    if value <= 0.05:
        return "0-5%"
    if value <= 0.10:
        return "5-10%"
    if value <= 0.15:
        return "10-15%"
    if value <= 0.20:
        return "15-20%"
    return ">20%"


def drawdown_bucket(value: float | None) -> str | None:
    if value is None:
        return None
    if value <= -0.20:
        return "<=-20%"
    if value <= -0.10:
        return "-20~-10%"
    if value <= -0.05:
        return "-10~-5%"
    if value <= -0.02:
        return "-5~-2%"
    return "-2~0%"


def format_allocation_percent(value: float) -> str:
    text = f"{float(value):.{ALLOCATION_DISPLAY_DIGITS}%}"
    if text.endswith(".0%"):
        text = text[:-3] + "%"
    return text


def format_asset_label(code: str | None, theme: str | None, name: str | None) -> str:
    if not code:
        return "空仓"
    theme_text = (theme or "").strip()
    name_text = (name or "").strip()
    if theme_text and name_text:
        if theme_text == name_text or theme_text in name_text:
            return f"{name_text} ({code})"
        if name_text in theme_text:
            return f"{theme_text} ({code})"
        return f"{theme_text}/{name_text} ({code})"
    display = name_text or theme_text
    return f"{display} ({code})" if display else str(code)


def format_short_date(date_text: str | None) -> str:
    if not date_text:
        return "N/A"
    text = str(date_text).strip()
    if len(text) == 10 and text[4] == "-" and text[7] == "-":
        return text[5:]
    return text


def format_signed_ratio_percent(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "N/A"
    normalized = 0.0 if abs(float(value)) < 5e-6 else float(value)
    if normalized == 0.0:
        return f"{0.0:.{digits}%}"
    return f"{normalized:+.{digits}%}"


def format_colored_ratio_percent(value: float | None, digits: int = 2, *, signed: bool = True) -> str:
    text = format_signed_ratio_percent(value, digits=digits) if signed else format_ratio_percent(value, digits=digits)
    if value is None or text == "N/A":
        return f"<font color='grey'>{text}</font>"
    normalized = 0.0 if abs(float(value)) < 5e-6 else float(value)
    if normalized == 0.0:
        return f"<font color='grey'>{text}</font>"
    color = "red" if normalized > 0 else "green"
    return f"<font color='{color}'>{text}</font>"


def _style_portfolio_lines(portfolio_text: str) -> str:
    styled: list[str] = []
    for raw_part in str(portfolio_text).split("；"):
        part = raw_part.strip()
        if not part:
            continue
        if part == "空仓":
            styled.append("<font color='grey'>空仓</font>")
            continue
        tokens = part.rsplit(" ", 1)
        if len(tokens) == 2 and tokens[1].endswith("%"):
            name_and_code, weight = tokens
            if "(" in name_and_code and name_and_code.endswith(")"):
                idx = name_and_code.rfind("(")
                name_part = name_and_code[:idx].strip()
                code_part = name_and_code[idx:].strip()
                styled.append(f"{name_part} <font color='grey'>{code_part}</font> **{weight}**")
            else:
                styled.append(f"{name_and_code} **{weight}**")
        else:
            styled.append(part)
    return "\n".join(styled) if styled else "<font color='grey'>空仓</font>"


def _style_trade_line(raw_item: str) -> str:
    item = raw_item.strip()
    if item.startswith("买入 "):
        prefix, rest = "<font color='red'>▲ 买入</font>", item[3:].strip()
    elif item.startswith("加仓 "):
        prefix, rest = "<font color='red'>▲ 加仓</font>", item[3:].strip()
    elif item.startswith("卖出 "):
        prefix, rest = "<font color='green'>▼ 卖出</font>", item[3:].strip()
    elif item.startswith("减仓 "):
        prefix, rest = "<font color='green'>▼ 减仓</font>", item[3:].strip()
    else:
        return f"• {item}"
    tokens = rest.rsplit(" ", 1)
    if len(tokens) == 2 and ("→" in tokens[1] or "->" in tokens[1]):
        asset_part, transition = tokens
        transition = transition.replace("->", "→")
        if "(" in asset_part and asset_part.endswith(")"):
            idx = asset_part.rfind("(")
            name_part = asset_part[:idx].strip()
            code_part = asset_part[idx:].strip()
            return f"{prefix} {name_part} <font color='grey'>{code_part}</font> **{transition}**"
        return f"{prefix} {asset_part} **{transition}**"
    return f"{prefix} {rest}"


def allocation_hidden_by_display(value: float) -> bool:
    return abs(float(value)) < 0.005 or format_allocation_percent(value) == format_allocation_percent(0.0)


def allocations_equal_for_display(left: float, right: float) -> bool:
    return abs(float(left) - float(right)) < 0.01 or format_allocation_percent(left) == format_allocation_percent(right)


def format_exposure_transition_for_display(from_value: float, to_value: float) -> str | None:
    if allocations_equal_for_display(from_value, to_value):
        return None
    return f"{format_allocation_percent(from_value)}->{format_allocation_percent(to_value)}"


def extract_weight_allocations(row: pd.Series, prefix: str) -> list[tuple[str, float]]:
    allocations: list[tuple[str, float]] = []
    for column, value in row.items():
        if not str(column).startswith(prefix) or pd.isna(value):
            continue
        weight = float(value)
        if abs(weight) < 1e-8 or allocation_hidden_by_display(weight):
            continue
        code = str(column).removeprefix(prefix)
        allocations.append((code, weight))
    allocations.sort(key=lambda item: (-item[1], item[0]))
    return allocations


def format_portfolio_allocations(
    allocations: list[tuple[str, float]],
    theme_map: dict[str, str],
    name_map: dict[str, str],
    risk_leader: str | None = None,
    risk_leader_name: str | None = None,
    risk_leader_theme: str | None = None,
    risk_leader_momentum: float | None = None,
    defensive_leader: str | None = None,
    defensive_leader_name: str | None = None,
    defensive_leader_theme: str | None = None,
    defensive_leader_momentum: float | None = None,
) -> str:
    if not allocations:
        return "空仓"
    parts = []
    for code, weight in allocations:
        theme = theme_map.get(code, "")
        name = name_map.get(code, "")
        parts.append(f"{format_asset_label(code, theme, name)} {format_allocation_percent(weight)}")
    return "；".join(parts)


def build_trade_details_from_allocations(
    current_allocations: list[tuple[str, float]],
    desired_allocations: list[tuple[str, float]],
    theme_map: dict[str, str],
    name_map: dict[str, str],
) -> tuple[str, bool]:
    current_map = {code: weight for code, weight in current_allocations}
    desired_map = {code: weight for code, weight in desired_allocations}
    parts: list[str] = []

    all_codes = sorted(set(current_map) | set(desired_map))
    for code in all_codes:
        current_weight = float(current_map.get(code, 0.0))
        desired_weight = float(desired_map.get(code, 0.0))
        if abs(current_weight - desired_weight) < 1e-8 or allocations_equal_for_display(current_weight, desired_weight):
            continue
        theme = theme_map.get(code, "")
        name = name_map.get(code, "")
        label = format_asset_label(code, theme, name)
        current_hidden = allocation_hidden_by_display(current_weight)
        desired_hidden = allocation_hidden_by_display(desired_weight)
        current_display = format_allocation_percent(current_weight)
        desired_display = format_allocation_percent(desired_weight)
        if current_hidden and not desired_hidden:
            parts.append(f"买入 {label} {current_display}→{desired_display}")
        elif not current_hidden and desired_hidden:
            parts.append(f"卖出 {label} {current_display}→{desired_display}")
        elif desired_weight > current_weight:
            parts.append(f"加仓 {label} {current_display}→{desired_display}")
        else:
            parts.append(f"减仓 {label} {current_display}→{desired_display}")

    trade_details = "；".join(parts) if parts else "无"
    return trade_details, trade_details != "无"


def build_confirmed_trade_reason(
    *,
    trade_previous_allocations: list[tuple[str, float]],
    trade_current_allocations: list[tuple[str, float]],
    strategy_id: str,
    current_momentum: float | None,
    effective_momentum: float | None,
    current_drawdown: float | None,
    base_exposure: float | None,
    desired_exposure: float | None,
    selected_momentum_percentile: float | None,
    selected_momentum_pct_cap_triggered: bool,
    extra_cap_triggered: bool,
    extra_cap_reason: str | None,
    top2_close_cap_triggered: bool,
    top2_close_gap: float | None,
    top2_close_risk_cap: float | None,
    theme_map: dict[str, str],
    name_map: dict[str, str],
    risk_leader: str | None = None,
    risk_leader_name: str | None = None,
    risk_leader_theme: str | None = None,
    risk_leader_momentum: float | None = None,
    defensive_leader: str | None = None,
    defensive_leader_name: str | None = None,
    defensive_leader_theme: str | None = None,
    defensive_leader_momentum: float | None = None,
) -> str:
    parts: list[str] = []

    if trade_current_allocations:
        lead_code, lead_weight = trade_current_allocations[0]
        lead_theme = theme_map.get(lead_code, "")
        lead_name = name_map.get(lead_code, "")
        lead_label = format_asset_label(lead_code, lead_theme, lead_name)
        if len(trade_current_allocations) == 1:
            if strategy_id == "default":
                parts.append(f"主信号 {lead_label}（25日信号质量第1）")
            else:
                parts.append(f"主信号 {lead_label}")
        else:
            support_labels = []
            support_code, support_weight = trade_current_allocations[1]
            for code, weight in trade_current_allocations[1:]:
                theme = theme_map.get(code, "")
                name = name_map.get(code, "")
                label = format_asset_label(code, theme, name)
                support_labels.append(f"{label} {format_allocation_percent(weight)}")
            if strategy_id == "default":
                parts.append(f"主信号 {lead_label} {format_allocation_percent(lead_weight)}（25日信号质量第1）")
                if support_code == "510300":
                    parts.append(f"保留核心仓 {'、'.join(support_labels)}")
                else:
                    parts.append(f"保留辅助仓 {'、'.join(support_labels)}")
            else:
                parts.append(f"主信号 {lead_label} {format_allocation_percent(lead_weight)}")
                parts.append(f"保留辅助仓 {'、'.join(support_labels)}")

    weak_trend_defensive_switch = (
        strategy_id == "default"
        and risk_leader is not None
        and defensive_leader is not None
        and any(code == defensive_leader for code, _ in trade_current_allocations)
        and all(code in DEFENSIVE_CODES for code, _ in trade_current_allocations)
        and risk_leader != defensive_leader
        and risk_leader_momentum is not None
        and 0 < float(risk_leader_momentum) <= DEFAULT_ABSOLUTE_MOMENTUM_THRESHOLD + 1e-12
    )
    if weak_trend_defensive_switch:
        risk_label = describe_signal(risk_leader, risk_leader_theme, risk_leader_name)
        defensive_label = describe_signal(defensive_leader, defensive_leader_theme, defensive_leader_name)
        parts = [
            f"风险第一 {risk_label} ({format_ratio_percent(risk_leader_momentum, digits=2)}) 未超 {format_ratio_percent(DEFAULT_ABSOLUTE_MOMENTUM_THRESHOLD, digits=0)} 阈值",
            f"弱趋势切换防守 {defensive_label} ({format_ratio_percent(defensive_leader_momentum, digits=2)})，目标仓位 {format_allocation_percent(desired_exposure if desired_exposure is not None else DEFAULT_WEAK_TREND_DEFENSIVE_WEIGHT)}",
        ]
        if effective_momentum is not None:
            parts.append(f"策略热度 {format_ratio_percent(effective_momentum, digits=2)}")
        return "；".join(parts)

    if current_momentum is not None:
        parts.append(f"信号动量 {format_ratio_percent(current_momentum, digits=2)}")
    if effective_momentum is not None and (
        current_momentum is None or abs(float(effective_momentum) - float(current_momentum)) >= 1e-6
    ):
        parts.append(f"策略热度 {format_ratio_percent(effective_momentum, digits=2)}")
    if selected_momentum_percentile is not None:
        parts.append(f"主信号历史动量分位 {format_ratio_percent(selected_momentum_percentile, digits=1)}")

    if (
        selected_momentum_pct_cap_triggered
        and base_exposure is not None
        and desired_exposure is not None
        and base_exposure - desired_exposure > 1e-12
    ):
        parts.append(
            f"高分位控仓 {format_allocation_percent(base_exposure)}→{format_allocation_percent(desired_exposure)}"
        )

    if top2_close_cap_triggered:
        close_gap = top2_close_gap if top2_close_gap is not None else DEFAULT_CLOSE_TOP2_GAP
        close_cap = top2_close_risk_cap if top2_close_risk_cap is not None else DEFAULT_CLOSE_TOP2_RISK_CAP
        parts.append(
            f"前二信号接近(差<={format_ratio_percent(close_gap, digits=1)})，风险仓上限 {format_allocation_percent(close_cap)}"
        )

    if extra_cap_triggered and base_exposure is not None and desired_exposure is not None:
        parts.append(
            describe_extra_cap_reason(
                extra_cap_reason,
                base_exposure=base_exposure,
                desired_exposure=desired_exposure,
            )
        )

    return "；".join(parts) if parts else "沿用最新确认收盘组合，无额外说明"


def format_ratio_percent(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "N/A"
    normalized = 0.0 if abs(float(value)) < 5e-6 else float(value)
    return f"{normalized:.{digits}%}"


def format_historical_regime_summary(snapshot: Any) -> str:
    regime = snapshot.historical_regime_label if snapshot.historical_regime_label is not None else "N/A"
    regime_display_map = {
        "低": "风险低",
        "中": "风险中",
        "高": "风险高",
        "样本少": "样本少",
    }
    regime = regime_display_map.get(regime, regime)
    sample_text = str(snapshot.historical_regime_count) if snapshot.historical_regime_count is not None else "N/A"
    win_rate = format_ratio_percent(snapshot.historical_win_rate_60, digits=0)
    if getattr(snapshot, "historical_win_rate_60_percentile", None) is not None:
        win_rate += f"（百分位 {format_ratio_percent(snapshot.historical_win_rate_60_percentile, digits=1)}）"
    avg_ret = format_ratio_percent(snapshot.historical_avg_ret_60, digits=2)
    avg_mdd = format_ratio_percent(snapshot.historical_avg_mdd_60, digits=2)
    return f"同类60日: {regime}, 样本 {sample_text}, 胜率 {win_rate}, 收益 {avg_ret}, 回撤 {avg_mdd}"


def describe_signal(code: str | None, theme: str | None, name: str | None) -> str:
    return format_asset_label(code, theme, name)


def format_exposure(value: float | None) -> str:
    return f"{value:.0%}" if value is not None else "0%"


def describe_extra_cap_reason(
    reason: str | None,
    *,
    base_exposure: float | None,
    desired_exposure: float | None,
) -> str:
    transition = ""
    if base_exposure is not None and desired_exposure is not None:
        transition = f" {format_allocation_percent(base_exposure)} -> {format_allocation_percent(desired_exposure)}"
    mapping = {
        "asset_momentum_percentile_cap": f"标的高分位控仓{transition}".strip(),
        "pre_overheat_cap": f"预减仓缩放{transition}".strip(),
        "mid_overheat_cap": f"过热连续缩放{transition}".strip(),
        "overheat_cap": f"过热压仓{transition}".strip(),
        "overheat_high_cap": f"极热压仓{transition}".strip(),
        "stability_cap": f"稳定性附加压仓{transition}".strip(),
    }
    if reason in mapping:
        return mapping[reason]
    if transition:
        return f"附加风险仓缩放{transition}"
    return "附加风险仓缩放"


def format_market_volume_summary(snapshot: Any) -> tuple[str, str]:
    mode = snapshot.market_volume_mode or "N/A"
    if snapshot.market_volume_progress is not None and 0 < snapshot.market_volume_progress < 1:
        mode += f" ({format_ratio_percent(snapshot.market_volume_progress, digits=0)})"
    ratio_20_60 = format_ratio_percent(snapshot.market_amount_ratio_20_60, digits=2)
    ratio_5_20 = format_ratio_percent(snapshot.market_amount_ratio_5_20, digits=2)
    breadth = format_ratio_percent(snapshot.market_breadth_proxy, digits=2)
    summary = f"市场量能: 20/60={ratio_20_60}, 5/20={ratio_5_20}, 广度={breadth}"
    return mode, summary


def format_suspension_note(snapshot: Any) -> str | None:
    """停牌 / 取不到实时价时的说明。

    停牌标的的接口价是 0 或缺失，此时价格与净值只能沿用最近收盘，
    必须显式告知，否则「盘中收益 -100%」这类数字会被误读成真的暴跌。
    """
    price_source = getattr(snapshot, "price_source", None)
    suspended = price_source == "停牌沿用收盘"
    coverage = getattr(snapshot, "live_nav_coverage", None)
    low_coverage = coverage is not None and coverage < 0.999
    if not suspended and not low_coverage:
        return None
    holding_label = describe_signal(
        getattr(snapshot, "current_holding", None),
        getattr(snapshot, "current_theme", None),
        getattr(snapshot, "current_name", None),
    )
    if suspended:
        text = f"停牌提示: 当前持仓 {holding_label} 今日停牌/无实时价，价格与净值沿用最近收盘价"
        if low_coverage:
            text += f"，实时净值覆盖 {coverage:.0%}"
        return text
    return f"数据提示: 实时价覆盖仅 {coverage:.0%}，净值沿用最近收盘价"


def build_snapshot_title(base_title: str, snapshot: Any) -> str:
    if snapshot.current_holding_date and snapshot.trade_date != snapshot.current_holding_date:
        if getattr(snapshot, "market_session_label", None) in {"盘中", "午间休市"}:
            return f"{base_title} {snapshot.trade_date}（盘中实时快照；持仓确认截至 {snapshot.current_holding_date}）"
        return f"{base_title} {snapshot.trade_date}（持仓确认截至 {snapshot.current_holding_date}）"
    return f"{base_title} {snapshot.trade_date}"


def build_target_portfolio_label(snapshot: Any) -> str:
    if getattr(snapshot, "market_session_label", None) in {"盘中", "午间休市"}:
        return "今日目标组合(按当前盘中信号推演)"
    return "今日目标组合(按今日收盘信号推演)"


def format_market_message(snapshot: Any) -> str:
    momentum_text = format_ratio_percent(snapshot.current_momentum, digits=2)
    if snapshot.momentum_lookback_days is not None and snapshot.momentum_start_date and snapshot.momentum_end_date:
        momentum_text = f"{momentum_text}（{snapshot.momentum_lookback_days}交易日回看：{snapshot.momentum_start_date} -> {snapshot.momentum_end_date}）"
    effective_momentum_text = format_ratio_percent(snapshot.effective_momentum, digits=2)
    risk_text = (
        f"{snapshot.entry_risk_score:.1f}/100 ({snapshot.entry_risk_level})"
        if snapshot.entry_risk_score is not None and snapshot.entry_risk_level is not None
        else "N/A"
    )
    advice_text = snapshot.entry_advice if snapshot.entry_advice is not None else "N/A"
    risk_scorecard = None
    scorecard_parts: list[str] = []
    if snapshot.momentum_percentile is not None:
        scorecard_parts.append(f"动量分位 {format_ratio_percent(snapshot.momentum_percentile, digits=1)}")
    if getattr(snapshot, "selected_momentum_percentile", None) is not None:
        scorecard_parts.append(f"主信号分位 {format_ratio_percent(snapshot.selected_momentum_percentile, digits=1)}")
    if snapshot.drawdown_buffer_ratio is not None:
        scorecard_parts.append(f"回撤进度 {format_ratio_percent(snapshot.drawdown_buffer_ratio, digits=1)}")
    if snapshot.historical_avg_ret_60 is not None:
        expectation_text = f"60日期望 {format_ratio_percent(snapshot.historical_avg_ret_60, digits=2)}"
        if snapshot.historical_avg_ret_60_percentile is not None:
            expectation_text += f" / 分位 {format_ratio_percent(snapshot.historical_avg_ret_60_percentile, digits=1)}"
        scorecard_parts.append(expectation_text)
    if scorecard_parts:
        risk_scorecard = "风险评分卡: " + "，".join(scorecard_parts)
    extra_cap_detail = (
        f"{snapshot.base_exposure:.0%} -> {snapshot.desired_exposure:.0%}"
        if snapshot.extra_cap_triggered and snapshot.base_exposure is not None and snapshot.desired_exposure is not None
        else "无"
    )
    _, market_volume_summary = format_market_volume_summary(snapshot)
    historical_regime_summary = format_historical_regime_summary(snapshot)
    suspension_note = format_suspension_note(snapshot)
    title_text = build_snapshot_title("ETF市场热度", snapshot)
    lines = [
        title_text,
        f"交易时段: {snapshot.market_session_label or 'N/A'}",
        f"信号动量: {momentum_text} / 策略热度: {effective_momentum_text}",
        market_volume_summary,
        f"建仓风险: {risk_text}, 建议 {advice_text}",
        historical_regime_summary,
    ]
    if suspension_note is not None:
        lines.append(suspension_note)
    if risk_scorecard is not None:
        lines.append(risk_scorecard)
    weak_trend_switch_line = None
    if (
        getattr(snapshot, 'risk_leader', None)
        and getattr(snapshot, 'defensive_leader', None)
        and getattr(snapshot, 'current_signal', None) == getattr(snapshot, 'defensive_leader', None)
        and getattr(snapshot, 'risk_leader', None) != getattr(snapshot, 'current_signal', None)
        and getattr(snapshot, 'risk_leader_momentum', None) is not None
        and 0 < float(getattr(snapshot, 'risk_leader_momentum')) <= DEFAULT_ABSOLUTE_MOMENTUM_THRESHOLD + 1e-12
    ):
        risk_label = describe_signal(snapshot.risk_leader, snapshot.risk_leader_theme, snapshot.risk_leader_name)
        defensive_label = describe_signal(snapshot.defensive_leader, snapshot.defensive_leader_theme, snapshot.defensive_leader_name)
        weak_trend_switch_line = (
            f"切换说明: 风险池第一名 {risk_label} 动量 {format_ratio_percent(snapshot.risk_leader_momentum, digits=2)}，"
            f"但未超过 {format_ratio_percent(DEFAULT_ABSOLUTE_MOMENTUM_THRESHOLD, digits=0)}；"
            f"按弱趋势规则转向防守池第一名 {defensive_label} {format_ratio_percent(snapshot.defensive_leader_momentum, digits=2)}，"
            f"目标仓位 {format_allocation_percent(snapshot.desired_exposure or DEFAULT_WEAK_TREND_DEFENSIVE_WEIGHT)}"
        )
    if weak_trend_switch_line is not None:
        lines.append(weak_trend_switch_line)
    if snapshot.top2_close_cap_triggered:
        close_gap = snapshot.top2_close_gap if snapshot.top2_close_gap is not None else DEFAULT_CLOSE_TOP2_GAP
        close_cap = snapshot.top2_close_risk_cap if snapshot.top2_close_risk_cap is not None else DEFAULT_CLOSE_TOP2_RISK_CAP
        lines.append(f"命中接近降仓: 是 (前二信号质量差<={format_ratio_percent(close_gap, digits=1)}, 总风险仓上限 {format_allocation_percent(close_cap)})")
    if (
        getattr(snapshot, "selected_momentum_pct_cap_triggered", False)
        and snapshot.base_exposure is not None
        and snapshot.desired_exposure is not None
    ):
        lines.append(
            "命中历史分位控仓: 是 "
            f"(主信号分位 {format_ratio_percent(snapshot.selected_momentum_percentile, digits=1)}, "
            f"总仓位 {format_allocation_percent(snapshot.base_exposure)} -> {format_allocation_percent(snapshot.desired_exposure)})"
        )
    if snapshot.extra_cap_triggered:
        lines.append(f"{snapshot.extra_cap_label}: 是 ({extra_cap_detail})")
    return "\n".join(lines)


def format_trade_message(snapshot: Any) -> str:
    current_drawdown_text = format_ratio_percent(snapshot.current_drawdown, digits=2)
    max_drawdown_text = format_ratio_percent(snapshot.max_drawdown, digits=2)
    current_nav_text = f"{snapshot.current_nav:.4f}" if snapshot.current_nav is not None else "N/A"
    live_nav_text = f"{snapshot.live_nav:.4f}" if snapshot.live_nav is not None else "N/A"
    nav_date_text = snapshot.nav_date or "N/A"
    live_nav_date_text = snapshot.live_nav_date or snapshot.trade_date
    live_nav_suffix = (
        f" (覆盖 {snapshot.live_nav_coverage:.0%})"
        if snapshot.live_nav_coverage is not None and snapshot.live_nav_coverage < 0.999
        else ""
    )
    peak_nav_text = (
        f"{snapshot.peak_nav_value:.4f} ({snapshot.peak_nav_date})"
        if snapshot.peak_nav_value is not None and snapshot.peak_nav_date is not None
        else "N/A"
    )
    current_holding_date_text = snapshot.current_holding_date or "N/A"
    today_trade_happened = (
        snapshot.confirmed_trade_date is not None
        and snapshot.confirmed_trade_date == snapshot.trade_date
        and snapshot.confirmed_trade_details != "无"
    )
    today_trade_date_text = snapshot.trade_date
    if today_trade_happened:
        today_trade_text = snapshot.confirmed_trade_details
        today_trade_reason_text = snapshot.confirmed_trade_reason
    elif snapshot.market_session_label != "收盘后" and snapshot.changed:
        today_trade_text = snapshot.trade_details
        today_trade_reason_text = snapshot.pending_trade_reason
    else:
        today_trade_text = "无"
        today_trade_reason_text = "无"
    title_text = build_snapshot_title("ETF交易与回撤", snapshot)
    return "\n".join(
        [
            title_text,
            f"当前确认持仓({current_holding_date_text}): {snapshot.current_portfolio}",
            f"{build_target_portfolio_label(snapshot)}: {snapshot.desired_portfolio}",
            f"今日交易({today_trade_date_text}): {today_trade_text}",
            f"本次操作原因: {today_trade_reason_text}",
            f"净值: 上收({nav_date_text}) {current_nav_text} / 当前({live_nav_date_text}) {live_nav_text}{live_nav_suffix}",
            f"当前回撤: {current_drawdown_text}",
            f"历史最大回撤: {max_drawdown_text}",
            f"历史最高净值: {peak_nav_text}",
        ]
    )


def build_market_card(snapshot: Any) -> dict[str, Any]:
    _, market_volume_summary = format_market_volume_summary(snapshot)
    historical_regime_summary = format_historical_regime_summary(snapshot)
    risk_text = (
        f"{snapshot.entry_risk_score:.1f}/100 ({snapshot.entry_risk_level})"
        if snapshot.entry_risk_score is not None and snapshot.entry_risk_level is not None
        else "N/A"
    )
    advice_text = snapshot.entry_advice if snapshot.entry_advice is not None else "N/A"
    signal_label = describe_signal(snapshot.current_signal, snapshot.current_signal_theme, snapshot.current_signal_name)
    current_holding_label = describe_signal(
        getattr(snapshot, "current_holding", None),
        getattr(snapshot, "current_theme", None),
        getattr(snapshot, "current_name", None),
    )
    momentum_percentile_text = format_ratio_percent(snapshot.momentum_percentile, digits=1)
    drawdown_buffer_text = format_ratio_percent(snapshot.drawdown_buffer_ratio, digits=1)
    expectation_text = format_ratio_percent(snapshot.historical_avg_ret_60, digits=2)
    expectation_percentile_text = format_ratio_percent(snapshot.historical_avg_ret_60_percentile, digits=1)
    risk_scorecard_parts = [
        f"动量分位 {momentum_percentile_text}",
        f"回撤进度 {drawdown_buffer_text}",
        f"60日期望 {expectation_text}",
    ]
    if getattr(snapshot, "selected_momentum_percentile", None) is not None:
        risk_scorecard_parts.insert(1, f"主信号分位 {format_ratio_percent(snapshot.selected_momentum_percentile, digits=1)}")
    if snapshot.historical_avg_ret_60_percentile is not None:
        risk_scorecard_parts[-1] += f" / 分位 {expectation_percentile_text}"
    risk_scorecard = "，".join(risk_scorecard_parts)
    title_text = build_snapshot_title("ETF市场热度", snapshot)
    template_map = {"低": "green", "中": "yellow", "高": "red"}
    template = template_map.get(snapshot.entry_risk_level, "blue")
    elements: list[dict[str, Any]] = [
        {
            "tag": "div",
            "fields": [
                {"is_short": True, "text": {"tag": "lark_md", "content": f"**今日目标信号**（按当前盘中信号推演）\n{signal_label}" if getattr(snapshot, 'market_session_label', None) in {'盘中', '午间休市'} else f"**今日目标信号**（按今日收盘推演）\n{signal_label}"}},
                {"is_short": True, "text": {"tag": "lark_md", "content": f"**当前确认持仓**（截至 {getattr(snapshot, 'current_holding_date', 'N/A')}）\n{current_holding_label}" if snapshot.current_holding_date and snapshot.trade_date != snapshot.current_holding_date else f"**当前确认持仓**\n{current_holding_label}"}},
            ],
        },
        {"tag": "markdown", "content": f"**25日主信号动量：{format_ratio_percent(snapshot.current_momentum, digits=2)}**"},
        {
            "tag": "div",
            "fields": [
                {"is_short": True, "text": {"tag": "lark_md", "content": f"**策略热度**\n{format_ratio_percent(snapshot.effective_momentum, digits=2)}"}},
                {"is_short": True, "text": {"tag": "lark_md", "content": f"**建仓风险**\n{risk_text}"}},
                {"is_short": True, "text": {"tag": "lark_md", "content": f"**建议**\n{advice_text}"}},
            ],
        },
        {"tag": "hr"},
        {"tag": "markdown", "content": f"**风险评分卡：{risk_scorecard}**"},
        {"tag": "markdown", "content": f"**历史同类区间**\n{historical_regime_summary}"},
    ]
    suspension_note = format_suspension_note(snapshot)
    if suspension_note is not None:
        elements.append({"tag": "markdown", "content": f"**{suspension_note}**"})
    elements.append({"tag": "markdown", "content": f"**市场量能**\n{market_volume_summary}"})
    weak_trend_switch_line = None
    if (
        getattr(snapshot, "risk_leader", None)
        and getattr(snapshot, "defensive_leader", None)
        and getattr(snapshot, "current_signal", None) == getattr(snapshot, "defensive_leader", None)
        and getattr(snapshot, "risk_leader", None) != getattr(snapshot, "current_signal", None)
        and getattr(snapshot, "risk_leader_momentum", None) is not None
        and 0 < float(getattr(snapshot, "risk_leader_momentum")) <= DEFAULT_ABSOLUTE_MOMENTUM_THRESHOLD + 1e-12
    ):
        risk_label = describe_signal(snapshot.risk_leader, snapshot.risk_leader_theme, snapshot.risk_leader_name)
        defensive_label = describe_signal(snapshot.defensive_leader, snapshot.defensive_leader_theme, snapshot.defensive_leader_name)
        weak_trend_switch_line = (
            f"风险池第一名 {risk_label} 动量 {format_ratio_percent(snapshot.risk_leader_momentum, digits=2)}，"
            f"未超过 {format_ratio_percent(DEFAULT_ABSOLUTE_MOMENTUM_THRESHOLD, digits=0)} 的风险持有阈值；"
            f"因此按弱趋势规则转向防守池第一名 {defensive_label} {format_ratio_percent(snapshot.defensive_leader_momentum, digits=2)}，"
            f"目标仓位 {format_allocation_percent(snapshot.desired_exposure or DEFAULT_WEAK_TREND_DEFENSIVE_WEIGHT)}"
        )
    if weak_trend_switch_line is not None:
        elements.extend([
            {"tag": "hr"},
            {"tag": "markdown", "content": f"**弱趋势切换**\n{weak_trend_switch_line}"},
        ])
    if snapshot.top2_close_cap_triggered or getattr(snapshot, "selected_momentum_pct_cap_triggered", False) or snapshot.extra_cap_triggered:
        cap_parts: list[str] = []
        if (
            getattr(snapshot, "selected_momentum_pct_cap_triggered", False)
            and snapshot.base_exposure is not None
            and snapshot.desired_exposure is not None
        ):
            cap_parts.append(
                f"历史动量分位控仓：主信号分位 {format_ratio_percent(snapshot.selected_momentum_percentile, digits=1)}，"
                f"总仓位 {format_allocation_percent(snapshot.base_exposure)} -> {format_allocation_percent(snapshot.desired_exposure)}"
            )
        if snapshot.top2_close_cap_triggered:
            close_gap = snapshot.top2_close_gap if snapshot.top2_close_gap is not None else DEFAULT_CLOSE_TOP2_GAP
            close_cap = snapshot.top2_close_risk_cap if snapshot.top2_close_risk_cap is not None else DEFAULT_CLOSE_TOP2_RISK_CAP
            cap_parts.append(
                f"前二信号接近，质量差<={format_ratio_percent(close_gap, digits=1)}，风险仓上限 {format_allocation_percent(close_cap)}"
            )
        if snapshot.extra_cap_triggered and snapshot.base_exposure is not None and snapshot.desired_exposure is not None:
            cap_parts.append(
                f"{snapshot.extra_cap_label}: "
                f"{describe_extra_cap_reason(snapshot.extra_cap_reason, base_exposure=snapshot.base_exposure, desired_exposure=snapshot.desired_exposure)}"
            )
        if cap_parts:
            elements.extend([
                {"tag": "hr"},
                {"tag": "markdown", "content": f"**风控动作**\n" + "\n".join(f"- {part}" for part in cap_parts)},
            ])
    return {
        "config": {"wide_screen_mode": True},
        "header": {
            "template": template,
            "title": {"tag": "plain_text", "content": title_text},
        },
        "elements": elements,
    }


def build_trade_card(snapshot: Any) -> dict[str, Any]:
    current_drawdown_text = format_ratio_percent(snapshot.current_drawdown, digits=2)
    max_drawdown_text = format_ratio_percent(snapshot.max_drawdown, digits=2)
    current_nav_text = f"{snapshot.current_nav:.4f}" if snapshot.current_nav is not None else "N/A"
    live_nav_text = f"{snapshot.live_nav:.4f}" if snapshot.live_nav is not None else "N/A"
    nav_date_text = snapshot.nav_date or "N/A"
    live_nav_date_text = snapshot.live_nav_date or snapshot.trade_date
    peak_nav_text = (
        f"{snapshot.peak_nav_value:.4f} ({snapshot.peak_nav_date})"
        if snapshot.peak_nav_value is not None and snapshot.peak_nav_date is not None
        else "N/A"
    )
    today_trade_happened = (
        snapshot.confirmed_trade_date is not None
        and snapshot.confirmed_trade_date == snapshot.trade_date
        and snapshot.confirmed_trade_details != "无"
    )
    if today_trade_happened:
        today_trade_text = snapshot.confirmed_trade_details
        today_trade_reason_text = snapshot.confirmed_trade_reason
    elif snapshot.market_session_label != "收盘后" and snapshot.changed:
        today_trade_text = snapshot.trade_details
        today_trade_reason_text = snapshot.pending_trade_reason
    else:
        today_trade_text = "无"
        today_trade_reason_text = "无"
    title_text = build_snapshot_title("ETF交易与回撤", snapshot)
    return {
        "config": {"wide_screen_mode": True},
        "header": {
            "template": "wathet",
            "title": {"tag": "plain_text", "content": title_text},
        },
        "elements": [
            {"tag": "markdown", "content": f"**当前确认持仓**（截至 {snapshot.current_holding_date}）\n{snapshot.current_portfolio}" if snapshot.current_holding_date and snapshot.trade_date != snapshot.current_holding_date else f"**当前确认持仓**\n{snapshot.current_portfolio}"},
            {"tag": "markdown", "content": f"**{build_target_portfolio_label(snapshot)}**\n{snapshot.desired_portfolio}"},
            {"tag": "hr"},
            {"tag": "markdown", "content": f"**今日交易**\n{today_trade_text}"},
            {"tag": "markdown", "content": f"**本次操作原因**\n{today_trade_reason_text}"},
            {"tag": "hr"},
            {
                "tag": "div",
                "fields": [
                    {"is_short": True, "text": {"tag": "lark_md", "content": f"**上收净值**\n{nav_date_text} / {current_nav_text}"}},
                    {"is_short": True, "text": {"tag": "lark_md", "content": f"**当前盘中净值**\n{live_nav_date_text} / {live_nav_text}" if getattr(snapshot, 'market_session_label', None) in {'盘中', '午间休市'} else f"**当前净值**\n{live_nav_date_text} / {live_nav_text}"}},
                    {"is_short": True, "text": {"tag": "lark_md", "content": f"**当前回撤**\n{current_drawdown_text}"}},
                    {"is_short": True, "text": {"tag": "lark_md", "content": f"**历史最大回撤**\n{max_drawdown_text}"}},
                ],
            },
            {"tag": "markdown", "content": f"**历史最高净值**\n{peak_nav_text}"},
        ],
    }


def _resolve_today_trade(snapshot: Any) -> tuple[str, str]:
    today_trade_happened = (
        snapshot.confirmed_trade_date is not None
        and snapshot.confirmed_trade_date == snapshot.trade_date
        and snapshot.confirmed_trade_details != "无"
    )
    if today_trade_happened:
        return snapshot.confirmed_trade_details, snapshot.confirmed_trade_reason
    if snapshot.market_session_label != "收盘后" and snapshot.changed:
        return snapshot.trade_details, snapshot.pending_trade_reason
    return "无", "无"


def _collect_risk_cap_notes(snapshot: Any) -> list[str]:
    cap_parts: list[str] = []
    if (
        getattr(snapshot, "selected_momentum_pct_cap_triggered", False)
        and snapshot.base_exposure is not None
        and snapshot.desired_exposure is not None
    ):
        cap_parts.append(
            f"历史分位控仓（主信号分位 {format_ratio_percent(snapshot.selected_momentum_percentile, digits=1)}）："
            f"{format_allocation_percent(snapshot.base_exposure)}→{format_allocation_percent(snapshot.desired_exposure)}"
        )
    if snapshot.top2_close_cap_triggered:
        close_gap = snapshot.top2_close_gap if snapshot.top2_close_gap is not None else DEFAULT_CLOSE_TOP2_GAP
        close_cap = snapshot.top2_close_risk_cap if snapshot.top2_close_risk_cap is not None else DEFAULT_CLOSE_TOP2_RISK_CAP
        cap_parts.append(
            f"前二信号接近（差<={format_ratio_percent(close_gap, digits=1)}），风险仓上限 {format_allocation_percent(close_cap)}"
        )
    if snapshot.extra_cap_triggered and snapshot.base_exposure is not None and snapshot.desired_exposure is not None:
        cap_parts.append(
            f"{snapshot.extra_cap_label}："
            f"{describe_extra_cap_reason(snapshot.extra_cap_reason, base_exposure=snapshot.base_exposure, desired_exposure=snapshot.desired_exposure)}"
        )
    return cap_parts


def _build_weak_trend_note(snapshot: Any) -> str | None:
    if not (
        getattr(snapshot, "risk_leader", None)
        and getattr(snapshot, "defensive_leader", None)
        and getattr(snapshot, "current_signal", None) == getattr(snapshot, "defensive_leader", None)
        and getattr(snapshot, "risk_leader", None) != getattr(snapshot, "current_signal", None)
        and getattr(snapshot, "risk_leader_momentum", None) is not None
        and 0 < float(getattr(snapshot, "risk_leader_momentum")) <= DEFAULT_ABSOLUTE_MOMENTUM_THRESHOLD + 1e-12
    ):
        return None
    risk_label = describe_signal(snapshot.risk_leader, snapshot.risk_leader_theme, snapshot.risk_leader_name)
    defensive_label = describe_signal(snapshot.defensive_leader, snapshot.defensive_leader_theme, snapshot.defensive_leader_name)
    return (
        f"风险第一 {risk_label} ({format_ratio_percent(snapshot.risk_leader_momentum, digits=2)}) "
        f"未超 {format_ratio_percent(DEFAULT_ABSOLUTE_MOMENTUM_THRESHOLD, digits=0)} 阈值，"
        f"切换防守 {defensive_label} ({format_ratio_percent(snapshot.defensive_leader_momentum, digits=2)})，"
        f"目标仓位 {format_allocation_percent(snapshot.desired_exposure or DEFAULT_WEAK_TREND_DEFENSIVE_WEIGHT)}"
    )


def _format_compact_footer(snapshot: Any) -> str:
    sample_text = str(snapshot.historical_regime_count) if snapshot.historical_regime_count is not None else "N/A"
    win_rate = format_ratio_percent(snapshot.historical_win_rate_60, digits=0)
    avg_ret = format_ratio_percent(snapshot.historical_avg_ret_60, digits=2)
    avg_mdd = format_ratio_percent(snapshot.historical_avg_mdd_60, digits=2)
    ratio_20_60 = format_ratio_percent(snapshot.market_amount_ratio_20_60, digits=1)
    ratio_5_20 = format_ratio_percent(snapshot.market_amount_ratio_5_20, digits=1)
    return (
        f"同类60日({sample_text}样本): 胜率{win_rate} · 均益{avg_ret} · 回撤{avg_mdd}"
        f" | 量能 20/60={ratio_20_60} · 5/20={ratio_5_20}"
    )


def _format_nav_delta(snapshot: Any) -> str:
    if (
        snapshot.current_nav is None
        or snapshot.live_nav is None
        or abs(float(snapshot.current_nav)) <= 1e-12
        or (snapshot.nav_date and snapshot.live_nav_date and snapshot.nav_date == snapshot.live_nav_date)
    ):
        return ""
    return f" ({format_signed_ratio_percent(float(snapshot.live_nav) / float(snapshot.current_nav) - 1.0, digits=2)})"


def _format_momentum_summary(snapshot: Any) -> str:
    mom_text = format_ratio_percent(snapshot.current_momentum, digits=2)
    parts = [f"**{mom_text}**"]
    if (
        snapshot.effective_momentum is not None
        and snapshot.current_momentum is not None
        and abs(float(snapshot.effective_momentum) - float(snapshot.current_momentum)) >= 1e-4
    ):
        parts.append(f"热度 {format_ratio_percent(snapshot.effective_momentum, digits=2)}")
    pct_parts: list[str] = []
    if snapshot.momentum_percentile is not None:
        pct_parts.append(f"分位 {format_ratio_percent(snapshot.momentum_percentile, digits=1)}")
    if getattr(snapshot, "selected_momentum_percentile", None) is not None:
        pct_parts.append(f"标的 {format_ratio_percent(snapshot.selected_momentum_percentile, digits=1)}")
    suffix = f"（{' / '.join(pct_parts)}）" if pct_parts else ""
    return " / ".join(parts) + suffix


def format_monitor_message(snapshot: Any) -> str:
    session = snapshot.market_session_label or "N/A"
    holding_date = format_short_date(snapshot.current_holding_date)
    target_tag = "盘中推演" if session in {"盘中", "午间休市"} else "收盘推演"
    today_trade_text, today_trade_reason_text = _resolve_today_trade(snapshot)
    risk_text = (
        f"{snapshot.entry_risk_score:.1f}/100 ({snapshot.entry_risk_level})"
        if snapshot.entry_risk_score is not None and snapshot.entry_risk_level is not None
        else "N/A"
    )
    advice_text = snapshot.entry_advice if snapshot.entry_advice is not None else "N/A"
    current_nav_text = f"{snapshot.current_nav:.4f}" if snapshot.current_nav is not None else "N/A"
    live_nav_text = f"{snapshot.live_nav:.4f}" if snapshot.live_nav is not None else "N/A"
    nav_delta = _format_nav_delta(snapshot)
    current_dd_text = format_ratio_percent(snapshot.current_drawdown, digits=2)
    max_dd_text = format_ratio_percent(snapshot.max_drawdown, digits=2)
    peak_text = (
        f"{snapshot.peak_nav_value:.4f} ({format_short_date(snapshot.peak_nav_date)})"
        if snapshot.peak_nav_value is not None and snapshot.peak_nav_date is not None
        else "N/A"
    )
    lines = [
        f"ETF策略监控 {snapshot.trade_date} · {session}",
        f"当前持仓({holding_date}): {snapshot.current_portfolio}",
        f"今日目标({target_tag}): {snapshot.desired_portfolio}",
    ]
    today_holding_ret = getattr(snapshot, "today_holding_return", None)
    today_holding_detail = getattr(snapshot, "today_holding_return_detail", None)
    if today_holding_ret is not None:
        detail_suffix = f"（{today_holding_detail}）" if today_holding_detail else ""
        lines.append(f"今日持仓收益: {format_signed_ratio_percent(today_holding_ret, digits=2)}{detail_suffix}")
    lines.append(f"今日调仓: {today_trade_text if today_trade_text != '无' else '无调仓'}")
    if today_trade_text != "无" and today_trade_reason_text and today_trade_reason_text != "无":
        lines.append(f"调仓依据: {today_trade_reason_text}")
    weak_note = _build_weak_trend_note(snapshot)
    if weak_note is not None and weak_note not in today_trade_reason_text:
        lines.append(f"弱趋势切换: {weak_note}")
    cap_notes = _collect_risk_cap_notes(snapshot)
    if cap_notes:
        lines.append(f"风控动作: {'；'.join(cap_notes)}")
    suspension_note = format_suspension_note(snapshot)
    if suspension_note is not None:
        lines.append(suspension_note)
    lines.extend(
        [
            f"建仓风险: {risk_text} · {advice_text} | 25日动量: {_format_momentum_summary(snapshot).replace('**', '')}",
            f"策略净值: {live_nav_text}{nav_delta}（上收 {current_nav_text}, {format_short_date(snapshot.nav_date)}）",
            f"回撤状况: 当前 {current_dd_text} / 最大 {max_dd_text}（峰值 {peak_text}）",
            _format_compact_footer(snapshot),
        ]
    )
    return "\n".join(lines)


def build_monitor_card(snapshot: Any) -> dict[str, Any]:
    session = snapshot.market_session_label or "N/A"
    is_intraday = session in {"盘中", "午间休市"}
    template_map = {"低": "green", "中": "yellow", "高": "red"}
    template = template_map.get(snapshot.entry_risk_level, "blue")
    title_text = f"ETF策略监控 {snapshot.trade_date} · {session}"

    holding_date = format_short_date(snapshot.current_holding_date)
    holding_title = (
        f"**当前持仓** <font color='grey'>({holding_date})</font>"
        if snapshot.current_holding_date and snapshot.trade_date != snapshot.current_holding_date
        else "**当前持仓**"
    )
    holding_body = _style_portfolio_lines(snapshot.current_portfolio)
    target_tag = "盘中推演" if is_intraday else "收盘推演"
    target_title = f"**今日目标** <font color='grey'>({target_tag})</font>"
    target_body = _style_portfolio_lines(snapshot.desired_portfolio)

    today_trade_text, today_trade_reason_text = _resolve_today_trade(snapshot)
    if today_trade_text != "无":
        trade_items = [_style_trade_line(part) for part in today_trade_text.split("；") if part.strip()]
        trade_md = "**今日调仓**\n" + "\n".join(trade_items)
        if today_trade_reason_text and today_trade_reason_text != "无":
            trade_md += f"\n<font color='grey'>依据：{today_trade_reason_text}</font>"
    else:
        trade_md = "**今日调仓**  <font color='grey'>无调仓</font>"

    if snapshot.entry_risk_score is not None and snapshot.entry_risk_level is not None:
        score_label = f"{snapshot.entry_risk_score:.1f}/100 ({snapshot.entry_risk_level})"
        if snapshot.entry_risk_level == "低":
            score_styled = f"<font color='green'>{score_label}</font>"
        elif snapshot.entry_risk_level == "高":
            score_styled = f"<font color='red'>{score_label}</font>"
        else:
            score_styled = f"**{score_label}**"
        risk_text = f"{score_styled} <font color='grey'>·</font> {snapshot.entry_advice or 'N/A'}"
    else:
        risk_text = "<font color='grey'>N/A</font>"

    mom_parts = [format_colored_ratio_percent(snapshot.current_momentum, digits=2, signed=True)]
    if (
        snapshot.effective_momentum is not None
        and snapshot.current_momentum is not None
        and abs(float(snapshot.effective_momentum) - float(snapshot.current_momentum)) >= 1e-4
    ):
        mom_parts.append(f"<font color='grey'>热度</font> {format_colored_ratio_percent(snapshot.effective_momentum, digits=2, signed=True)}")
    pct_parts: list[str] = []
    if snapshot.momentum_percentile is not None:
        pct_parts.append(f"分位 {format_ratio_percent(snapshot.momentum_percentile, digits=1)}")
    if getattr(snapshot, "selected_momentum_percentile", None) is not None:
        pct_parts.append(f"标的 {format_ratio_percent(snapshot.selected_momentum_percentile, digits=1)}")
    pct_suffix = f" <font color='grey'>({' / '.join(pct_parts)})</font>" if pct_parts else ""
    momentum_text = " <font color='grey'>/</font> ".join(mom_parts) + pct_suffix

    current_nav_text = f"{snapshot.current_nav:.4f}" if snapshot.current_nav is not None else "N/A"
    live_nav_text = f"{snapshot.live_nav:.4f}" if snapshot.live_nav is not None else "N/A"
    nav_delta_styled = ""
    if (
        snapshot.current_nav is not None
        and snapshot.live_nav is not None
        and abs(float(snapshot.current_nav)) > 1e-12
        and not (snapshot.nav_date and snapshot.live_nav_date and snapshot.nav_date == snapshot.live_nav_date)
    ):
        nav_ret = float(snapshot.live_nav) / float(snapshot.current_nav) - 1.0
        nav_delta_styled = f" {format_colored_ratio_percent(nav_ret, digits=2, signed=True)}"
    nav_title = "**策略净值** <font color='grey'>(盘中)</font>" if is_intraday else "**策略净值**"
    nav_sub_parts: list[str] = []
    if snapshot.nav_date and snapshot.live_nav_date and snapshot.nav_date != snapshot.live_nav_date:
        nav_sub_parts.append(f"上收 {current_nav_text}")
    if snapshot.peak_nav_value is not None:
        peak_part = f"峰值 {snapshot.peak_nav_value:.4f}"
        if not nav_sub_parts and snapshot.peak_nav_date is not None:
            peak_part += f" ({format_short_date(snapshot.peak_nav_date)})"
        nav_sub_parts.append(peak_part)
    nav_sub = f"\n<font color='grey'>{' · '.join(nav_sub_parts)}</font>" if nav_sub_parts else ""
    current_dd_text = format_ratio_percent(snapshot.current_drawdown, digits=2)
    max_dd_text = format_ratio_percent(snapshot.max_drawdown, digits=2)

    dd_ratio = snapshot.drawdown_buffer_ratio
    if (
        dd_ratio is None
        and snapshot.current_drawdown is not None
        and snapshot.max_drawdown is not None
        and abs(float(snapshot.max_drawdown)) > 1e-12
    ):
        dd_ratio = abs(float(snapshot.current_drawdown)) / abs(float(snapshot.max_drawdown))

    if snapshot.current_drawdown is not None and dd_ratio is not None:
        if dd_ratio >= 0.80:
            dd_icon = "🔴"
            dd_ratio_line = f"\n<font color='red'>回撤进度 {dd_ratio:.1%}</font>"
        elif dd_ratio >= 0.50:
            dd_icon = "🟠"
            dd_ratio_line = f"\n<font color='grey'>回撤进度 {dd_ratio:.1%}</font>"
        else:
            dd_icon = "🟢"
            dd_ratio_line = f"\n<font color='grey'>回撤进度 {dd_ratio:.1%}</font>"
        current_dd_block = f"{dd_icon} **{current_dd_text}**{dd_ratio_line}"
    else:
        current_dd_block = f"**{current_dd_text}**"

    if snapshot.current_drawdown is not None and snapshot.max_drawdown is not None:
        remaining_buffer = float(snapshot.current_drawdown) - float(snapshot.max_drawdown)
        if remaining_buffer > 1e-4:
            max_dd_sub = f"\n<font color='grey'>距极值余量 {remaining_buffer:.2%}</font>"
        else:
            max_dd_sub = "\n<font color='red'>已触及历史极值</font>"
    else:
        max_dd_sub = ""
    max_dd_block = f"**{max_dd_text}**{max_dd_sub}"

    elements: list[dict[str, Any]] = [
        {
            "tag": "div",
            "fields": [
                {"is_short": True, "text": {"tag": "lark_md", "content": f"{holding_title}\n{holding_body}"}},
                {"is_short": True, "text": {"tag": "lark_md", "content": f"{target_title}\n{target_body}"}},
            ],
        },
    ]
    today_holding_ret = getattr(snapshot, "today_holding_return", None)
    today_holding_detail = getattr(snapshot, "today_holding_return_detail", None)
    if today_holding_ret is not None:
        ret_styled = format_colored_ratio_percent(today_holding_ret, digits=2, signed=True)
        detail_styled = f"  <font color='grey'>({today_holding_detail})</font>" if today_holding_detail else ""
        elements.append({"tag": "markdown", "content": f"**今日收益**  {ret_styled}{detail_styled}"})
    elements.append(
        {"tag": "markdown", "content": trade_md},
    )

    weak_note = _build_weak_trend_note(snapshot)
    if weak_note is not None and weak_note not in today_trade_reason_text:
        elements.append({"tag": "markdown", "content": f"<font color='red'>弱趋势切换</font>：{weak_note}"})
    cap_notes = _collect_risk_cap_notes(snapshot)
    if cap_notes:
        elements.append({"tag": "markdown", "content": "<font color='red'>风控动作</font>：" + "；".join(cap_notes)})
    suspension_note = format_suspension_note(snapshot)
    if suspension_note is not None:
        elements.append({"tag": "markdown", "content": f"⚠️ <font color='red'>{suspension_note}</font>"})

    elements.extend(
        [
            {"tag": "hr"},
            {
                "tag": "div",
                "fields": [
                    {"is_short": True, "text": {"tag": "lark_md", "content": f"**当前回撤**\n{current_dd_block}"}},
                    {"is_short": True, "text": {"tag": "lark_md", "content": f"**历史最大回撤**\n{max_dd_block}"}},
                    {"is_short": True, "text": {"tag": "lark_md", "content": f"**建仓评估**\n{risk_text}\n<font color='grey'>25日动量</font> {momentum_text}"}},
                    {"is_short": True, "text": {"tag": "lark_md", "content": f"{nav_title}\n**{live_nav_text}**{nav_delta_styled}{nav_sub}"}},
                ],
            },
            {
                "tag": "note",
                "elements": [{"tag": "plain_text", "content": _format_compact_footer(snapshot)}],
            },
        ]
    )

    return {
        "config": {"wide_screen_mode": True},
        "header": {
            "template": template,
            "title": {"tag": "plain_text", "content": title_text},
        },
        "elements": elements,
    }


def _html_color_for_number(value: float | None) -> str:
    if value is None or abs(float(value)) < 5e-6:
        return "#6b7280"
    return "#dc2626" if float(value) > 0 else "#16a34a"


def _style_portfolio_html(portfolio_text: str) -> str:
    rows: list[str] = []
    for raw_part in str(portfolio_text).split("；"):
        part = raw_part.strip()
        if not part:
            continue
        if part == "空仓":
            rows.append("<div style='color:#6b7280;'>空仓</div>")
            continue
        tokens = part.rsplit(" ", 1)
        if len(tokens) == 2 and tokens[1].endswith("%"):
            name_and_code, weight = tokens
            if "(" in name_and_code and name_and_code.endswith(")"):
                idx = name_and_code.rfind("(")
                name_part = html.escape(name_and_code[:idx].strip())
                code_part = html.escape(name_and_code[idx:].strip())
                rows.append(
                    f"<div style='margin:2px 0;line-height:1.45;'>"
                    f"<span style='color:#111827;font-weight:500;'>{name_part}</span> "
                    f"<span style='color:#6b7280;font-size:12px;'>{code_part}</span> "
                    f"<strong style='color:#111827;'>{html.escape(weight)}</strong></div>"
                )
            else:
                rows.append(
                    f"<div style='margin:2px 0;line-height:1.45;'>"
                    f"{html.escape(name_and_code)} <strong>{html.escape(weight)}</strong></div>"
                )
        else:
            rows.append(f"<div style='margin:2px 0;'>{html.escape(part)}</div>")
    return "".join(rows) if rows else "<div style='color:#6b7280;'>空仓</div>"


def _style_trade_html_line(raw_item: str) -> str:
    item = raw_item.strip()
    badge_bg, badge_fg, label, rest = "#f3f4f6", "#374151", "•", item
    if item.startswith("买入 "):
        badge_bg, badge_fg, label, rest = "#fef2f2", "#dc2626", "▲ 买入", item[3:].strip()
    elif item.startswith("加仓 "):
        badge_bg, badge_fg, label, rest = "#fef2f2", "#dc2626", "▲ 加仓", item[3:].strip()
    elif item.startswith("卖出 "):
        badge_bg, badge_fg, label, rest = "#f0fdf4", "#16a34a", "▼ 卖出", item[3:].strip()
    elif item.startswith("减仓 "):
        badge_bg, badge_fg, label, rest = "#f0fdf4", "#16a34a", "▼ 减仓", item[3:].strip()
    badge = (
        f"<span style='display:inline-block;padding:1px 6px;border-radius:4px;"
        f"background:{badge_bg};color:{badge_fg};font-size:12px;font-weight:600;margin-right:6px;'>"
        f"{label}</span>"
    )
    tokens = rest.rsplit(" ", 1)
    if len(tokens) == 2 and ("→" in tokens[1] or "->" in tokens[1]):
        asset_part, transition = tokens
        transition = html.escape(transition.replace("->", "→"))
        if "(" in asset_part and asset_part.endswith(")"):
            idx = asset_part.rfind("(")
            name_part = html.escape(asset_part[:idx].strip())
            code_part = html.escape(asset_part[idx:].strip())
            return (
                f"<div style='margin:4px 0;line-height:1.5;'>{badge}"
                f"<span style='color:#111827;'>{name_part}</span> "
                f"<span style='color:#6b7280;font-size:12px;'>{code_part}</span> "
                f"<strong style='color:#111827;'>{transition}</strong></div>"
            )
        return f"<div style='margin:4px 0;line-height:1.5;'>{badge}{html.escape(asset_part)} <strong>{transition}</strong></div>"
    return f"<div style='margin:4px 0;line-height:1.5;'>{badge}{html.escape(rest)}</div>"


def build_monitor_wxpusher_message(snapshot: Any) -> dict[str, str]:
    session = snapshot.market_session_label or "N/A"
    is_intraday = session in {"盘中", "午间休市"}
    header_color_map = {"低": "#16a34a", "中": "#d97706", "高": "#dc2626"}
    header_bg = header_color_map.get(snapshot.entry_risk_level, "#2563eb")
    title_text = f"ETF策略监控 {snapshot.trade_date} · {session}"

    holding_date = format_short_date(snapshot.current_holding_date)
    holding_suffix = (
        f" <span style='font-weight:400;color:#6b7280;'>({html.escape(holding_date)})</span>"
        if snapshot.current_holding_date and snapshot.trade_date != snapshot.current_holding_date
        else ""
    )
    target_tag = "盘中推演" if is_intraday else "收盘推演"

    today_holding_ret = getattr(snapshot, "today_holding_return", None)
    today_holding_detail = getattr(snapshot, "today_holding_return_detail", None)
    if today_holding_ret is not None:
        ret_color = _html_color_for_number(today_holding_ret)
        ret_bg = "#fef2f2" if float(today_holding_ret) > 5e-6 else ("#f0fdf4" if float(today_holding_ret) < -5e-6 else "#f9fafb")
        ret_text = format_signed_ratio_percent(today_holding_ret, digits=2)
        detail_html = (
            f"<span style='color:#6b7280;font-size:12px;margin-left:8px;'>({html.escape(today_holding_detail)})</span>"
            if today_holding_detail
            else ""
        )
        return_block = (
            f"<div style='margin:12px 0;padding:10px 12px;border-radius:8px;background:{ret_bg};'>"
            f"<span style='font-size:13px;font-weight:600;color:#374151;'>今日收益</span>"
            f"<span style='font-size:16px;font-weight:700;color:{ret_color};margin-left:8px;"
            f"font-variant-numeric:tabular-nums;'>{html.escape(ret_text)}</span>"
            f"{detail_html}</div>"
        )
    else:
        ret_text = ""
        return_block = ""

    today_trade_text, today_trade_reason_text = _resolve_today_trade(snapshot)
    if today_trade_text != "无":
        trade_rows = "".join(_style_trade_html_line(part) for part in today_trade_text.split("；") if part.strip())
        reason_html = (
            f"<div style='margin-top:6px;font-size:12px;color:#6b7280;line-height:1.5;'>依据：{html.escape(today_trade_reason_text)}</div>"
            if today_trade_reason_text and today_trade_reason_text != "无"
            else ""
        )
        trade_block = (
            f"<div style='margin:12px 0;padding:10px 12px;border-radius:8px;background:#f9fafb;border:1px solid #eef0f3;'>"
            f"<div style='font-size:13px;font-weight:600;color:#111827;margin-bottom:4px;'>今日调仓</div>"
            f"{trade_rows}{reason_html}</div>"
        )
    else:
        trade_block = (
            "<div style='margin:10px 0;font-size:13px;color:#374151;'>"
            "<strong style='color:#111827;'>今日调仓</strong>"
            "<span style='display:inline-block;margin-left:8px;padding:1px 8px;border-radius:999px;"
            "background:#f3f4f6;color:#6b7280;font-size:12px;'>无调仓</span></div>"
        )

    alerts: list[str] = []
    weak_note = _build_weak_trend_note(snapshot)
    if weak_note is not None and weak_note not in today_trade_reason_text:
        alerts.append(f"<strong>弱趋势切换：</strong>{html.escape(weak_note)}")
    cap_notes = _collect_risk_cap_notes(snapshot)
    if cap_notes:
        alerts.append(f"<strong>风控动作：</strong>{html.escape('；'.join(cap_notes))}")
    suspension_note = format_suspension_note(snapshot)
    if suspension_note is not None:
        alerts.append(f"<strong>⚠️ 停牌提示：</strong>{html.escape(suspension_note)}")
    alert_block = "".join(
        f"<div style='margin:8px 0;padding:8px 10px;border-radius:6px;background:#fef2f2;"
        f"border-left:3px solid #dc2626;color:#991b1b;font-size:12px;line-height:1.5;'>{item}</div>"
        for item in alerts
    )

    current_dd_text = format_ratio_percent(snapshot.current_drawdown, digits=2)
    max_dd_text = format_ratio_percent(snapshot.max_drawdown, digits=2)
    dd_ratio = snapshot.drawdown_buffer_ratio
    if (
        dd_ratio is None
        and snapshot.current_drawdown is not None
        and snapshot.max_drawdown is not None
        and abs(float(snapshot.max_drawdown)) > 1e-12
    ):
        dd_ratio = abs(float(snapshot.current_drawdown)) / abs(float(snapshot.max_drawdown))
    dd_pct_clamped = min(max(float(dd_ratio) * 100.0, 0.0), 100.0) if dd_ratio is not None else 0.0
    if dd_ratio is not None and dd_ratio >= 0.80:
        dd_accent, dd_bg, dd_icon = "#dc2626", "#fef2f2", "🔴"
    elif dd_ratio is not None and dd_ratio >= 0.50:
        dd_accent, dd_bg, dd_icon = "#d97706", "#fffbeb", "🟠"
    else:
        dd_accent, dd_bg, dd_icon = "#16a34a", "#f0fdf4", "🟢"
    dd_progress_html = (
        f"<div style='margin-top:6px;height:5px;border-radius:999px;background:#e5e7eb;overflow:hidden;'>"
        f"<div style='width:{dd_pct_clamped:.1f}%;height:100%;background:{dd_accent};'></div></div>"
        f"<div style='margin-top:4px;font-size:11px;color:{'#dc2626' if dd_ratio >= 0.80 else '#6b7280'};'>"
        f"回撤进度 {dd_ratio:.1%}</div>"
        if dd_ratio is not None
        else ""
    )
    if snapshot.current_drawdown is not None and snapshot.max_drawdown is not None:
        remaining_buffer = float(snapshot.current_drawdown) - float(snapshot.max_drawdown)
        max_dd_sub = (
            f"<div style='margin-top:4px;font-size:11px;color:#6b7280;'>距极值余量 {remaining_buffer:.2%}</div>"
            if remaining_buffer > 1e-4
            else "<div style='margin-top:4px;font-size:11px;color:#dc2626;font-weight:600;'>已触及历史极值</div>"
        )
    else:
        max_dd_sub = ""

    risk_color = header_color_map.get(snapshot.entry_risk_level, "#111827")
    risk_score_html = (
        f"<span style='color:{risk_color};font-weight:700;'>{snapshot.entry_risk_score:.1f}/100 ({html.escape(str(snapshot.entry_risk_level))})</span>"
        f"<span style='color:#6b7280;'> · </span><span style='color:#111827;'>{html.escape(str(snapshot.entry_advice or 'N/A'))}</span>"
        if snapshot.entry_risk_score is not None and snapshot.entry_risk_level is not None
        else "<span style='color:#6b7280;'>N/A</span>"
    )
    mom_color = _html_color_for_number(snapshot.current_momentum)
    mom_val = html.escape(format_signed_ratio_percent(snapshot.current_momentum, digits=2))
    mom_pct_text = (
        f" (分位 {format_ratio_percent(snapshot.momentum_percentile, digits=1)})"
        if snapshot.momentum_percentile is not None
        else ""
    )
    mom_sub_html = (
        f"<div style='margin-top:4px;font-size:12px;color:#6b7280;'>"
        f"25日动量 <span style='color:{mom_color};font-weight:600;'>{mom_val}</span>{html.escape(mom_pct_text)}</div>"
    )

    live_nav_text = f"{snapshot.live_nav:.4f}" if snapshot.live_nav is not None else "N/A"
    current_nav_text = f"{snapshot.current_nav:.4f}" if snapshot.current_nav is not None else "N/A"
    nav_delta_html = ""
    if (
        snapshot.current_nav is not None
        and snapshot.live_nav is not None
        and abs(float(snapshot.current_nav)) > 1e-12
        and not (snapshot.nav_date and snapshot.live_nav_date and snapshot.nav_date == snapshot.live_nav_date)
    ):
        nav_ret = float(snapshot.live_nav) / float(snapshot.current_nav) - 1.0
        nav_delta_html = (
            f" <span style='font-size:12px;font-weight:600;color:{_html_color_for_number(nav_ret)};'>"
            f"{html.escape(format_signed_ratio_percent(nav_ret, digits=2))}</span>"
        )
    nav_sub_parts: list[str] = []
    if snapshot.nav_date and snapshot.live_nav_date and snapshot.nav_date != snapshot.live_nav_date:
        nav_sub_parts.append(f"上收 {current_nav_text}")
    if snapshot.peak_nav_value is not None:
        peak_part = f"峰值 {snapshot.peak_nav_value:.4f}"
        if not nav_sub_parts and snapshot.peak_nav_date is not None:
            peak_part += f" ({format_short_date(snapshot.peak_nav_date)})"
        nav_sub_parts.append(peak_part)
    nav_sub_html = (
        f"<div style='margin-top:4px;font-size:11px;color:#6b7280;'>{html.escape(' · '.join(nav_sub_parts))}</div>"
        if nav_sub_parts
        else ""
    )

    nav_intraday_badge = " <span style='font-weight:400;color:#6b7280;'>(盘中)</span>" if is_intraday else ""
    card_html = (
        "<div style='max-width:560px;margin:0 auto;font-family:-apple-system,BlinkMacSystemFont,\"PingFang SC\",\"Helvetica Neue\",sans-serif;"
        "color:#111827;background:#ffffff;border:1px solid #e5e7eb;border-radius:12px;overflow:hidden;'>"
        f"<div style='background:{header_bg};color:#ffffff;padding:12px 16px;font-size:16px;font-weight:700;'>"
        f"{html.escape(title_text)}</div>"
        "<div style='padding:14px 16px;'>"
        "<table style='width:100%;border-collapse:collapse;table-layout:fixed;'><tr>"
        "<td style='width:50%;vertical-align:top;padding-right:8px;'>"
        f"<div style='font-size:12px;font-weight:600;color:#374151;margin-bottom:4px;'>当前持仓{holding_suffix}</div>"
        f"<div style='font-size:13px;'>{_style_portfolio_html(snapshot.current_portfolio)}</div></td>"
        "<td style='width:50%;vertical-align:top;padding-left:8px;border-left:1px solid #f3f4f6;'>"
        f"<div style='font-size:12px;font-weight:600;color:#374151;margin-bottom:4px;'>今日目标 "
        f"<span style='font-weight:400;color:#6b7280;'>({target_tag})</span></div>"
        f"<div style='font-size:13px;'>{_style_portfolio_html(snapshot.desired_portfolio)}</div></td>"
        "</tr></table>"
        f"{return_block}{trade_block}{alert_block}"
        "<div style='height:1px;background:#eef0f3;margin:12px 0;'></div>"
        "<table style='width:100%;border-collapse:separate;border-spacing:8px 8px;margin:-8px -8px 0 -8px;table-layout:fixed;'>"
        "<tr>"
        f"<td style='width:50%;vertical-align:top;padding:10px 12px;border-radius:8px;background:{dd_bg};border:1px solid #eef0f3;'>"
        "<div style='font-size:12px;color:#374151;font-weight:600;'>当前回撤</div>"
        f"<div style='margin-top:4px;font-size:18px;font-weight:700;color:#111827;font-variant-numeric:tabular-nums;'>"
        f"{dd_icon} {html.escape(current_dd_text)}</div>{dd_progress_html}</td>"
        "<td style='width:50%;vertical-align:top;padding:10px 12px;border-radius:8px;background:#f9fafb;border:1px solid #eef0f3;'>"
        "<div style='font-size:12px;color:#374151;font-weight:600;'>历史最大回撤</div>"
        f"<div style='margin-top:4px;font-size:18px;font-weight:700;color:#111827;font-variant-numeric:tabular-nums;'>"
        f"{html.escape(max_dd_text)}</div>{max_dd_sub}</td>"
        "</tr><tr>"
        "<td style='width:50%;vertical-align:top;padding:10px 12px;border-radius:8px;background:#f9fafb;border:1px solid #eef0f3;'>"
        "<div style='font-size:12px;color:#374151;font-weight:600;'>建仓评估</div>"
        f"<div style='margin-top:4px;font-size:13px;line-height:1.4;'>{risk_score_html}</div>{mom_sub_html}</td>"
        "<td style='width:50%;vertical-align:top;padding:10px 12px;border-radius:8px;background:#f9fafb;border:1px solid #eef0f3;'>"
        f"<div style='font-size:12px;color:#374151;font-weight:600;'>策略净值{nav_intraday_badge}</div>"
        f"<div style='margin-top:4px;font-size:16px;font-weight:700;color:#111827;font-variant-numeric:tabular-nums;'>"
        f"{html.escape(live_nav_text)}{nav_delta_html}</div>{nav_sub_html}</td>"
        "</tr></table>"
        f"<div style='margin-top:12px;padding-top:10px;border-top:1px solid #f3f4f6;font-size:11px;color:#9ca3af;line-height:1.5;'>"
        f"{html.escape(_format_compact_footer(snapshot))}</div>"
        "</div></div>"
    )

    summary_parts = [f"ETF策略监控 {format_short_date(snapshot.trade_date)} {session}"]
    if ret_text:
        summary_parts.append(f"收益 {ret_text}")
    summary_parts.append(f"回撤 {current_dd_text}")
    if today_trade_text != "无":
        summary_parts.append("有调仓")
    return {"summary": " | ".join(summary_parts)[:100], "html": card_html}
