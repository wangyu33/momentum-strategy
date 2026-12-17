"""纯 ETF 动量正式策略主链（8 层精简流水线：C3+B2+D6，11 只 ETF）。"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .backtest import (
    build_trades_from_weight_frame,
    compute_signal_asset_momentum,
    finalize_position_columns,
    recompute_return_chain,
    run_target_weights_strategy,
    run_threshold_dual_strategy,
)
from .config import (
    DEFAULT_ABSOLUTE_MOMENTUM_EXIT_THRESHOLD,
    DEFAULT_ABSOLUTE_MOMENTUM_THRESHOLD,
    DEFAULT_ASSET_PERCENTILE_CAP_CODES,
    DEFAULT_ASSET_PERCENTILE_CAP_EXTREME_CAP,
    DEFAULT_ASSET_PERCENTILE_CAP_HIGH,
    DEFAULT_ASSET_PERCENTILE_CAP_HIGH_CAP,
    DEFAULT_ASSET_PERCENTILE_CAP_MID,
    DEFAULT_ASSET_PERCENTILE_CAP_MID_CAP,
    DEFAULT_ASSET_PERCENTILE_CAP_MIN_PERIODS,
    DEFAULT_ASSET_PERCENTILE_CAP_START,
    DEFAULT_ASSET_PERCENTILE_CAP_STATE_LOOKBACK,
    DEFAULT_ASSET_VOL_CAP_ENABLED,
    DEFAULT_ASSET_VOL_CAP_FLOOR,
    DEFAULT_ASSET_VOL_CAP_REDEPLOY_DEAD_BOOST,
    DEFAULT_ASSET_VOL_CAP_REDEPLOY_ENABLED,
    DEFAULT_ASSET_VOL_CAP_REDEPLOY_MA_WINDOW,
    DEFAULT_ASSET_VOL_CAP_REDEPLOY_MOM_CUT,
    DEFAULT_ASSET_VOL_CAP_REDEPLOY_RANK,
    DEFAULT_ASSET_VOL_CAP_REDEPLOY_REQUIRE_MACD,
    DEFAULT_ASSET_VOL_CAP_TARGET,
    DEFAULT_ASSET_VOL_CAP_WINDOW,
    DEFAULT_BOLL_EXTREME_HOT_BANDWIDTH_PCT,
    DEFAULT_BOLL_EXTREME_HOT_CAP,
    DEFAULT_BOLL_HOT_BANDWIDTH_PCT,
    DEFAULT_BOLL_HOT_CAP,
    DEFAULT_BULL_DIP_ENABLED,
    DEFAULT_BULL_DIP_EXIT_MA_WINDOW,
    DEFAULT_BULL_DIP_MAX_HOLD_DAYS,
    DEFAULT_BULL_DIP_MAX_WEIGHT,
    DEFAULT_BULL_DIP_RET_CUT,
    DEFAULT_BULL_DIP_RET_WINDOW,
    DEFAULT_BULL_DIP_RSI_CUT,
    DEFAULT_BULL_DIP_RSI_WINDOW,
    DEFAULT_BULL_DIP_TREND_MA_WINDOW,
    DEFAULT_DUAL_CASH_EXIT_THRESHOLD,
    DEFAULT_FEE_RATE,
    DEFAULT_IDLE_CASH_ETF_COST_RATE,
    DEFAULT_IDLE_CASH_PARK_CHAIN,
    DEFAULT_IDLE_CASH_PARK_ENABLED,
    DEFAULT_IDLE_CASH_PARK_MIN_WEIGHT,
    DEFAULT_LOOKBACK,
    DEFAULT_MACD_DEATH_CROSS_SCALE,
    DEFAULT_MACD_FAST_SPAN,
    DEFAULT_MACD_GATE_ENABLED,
    DEFAULT_MACD_SIGNAL_SPAN,
    DEFAULT_MACD_SLOW_SPAN,
    DEFAULT_MACD_UNDERWATER_DEATH_CROSS_SCALE,
    DEFAULT_MA_TREND_CUT,
    DEFAULT_MA_TREND_WINDOW,
    DEFAULT_SAME_ASSET_REBALANCE_DEADBAND,
    DEFAULT_SIGNAL_QUALITY_METHOD,
    DEFAULT_SIGNAL_SLOPE_PENALTY,
    DEFAULT_SLIPPAGE_RATE,
    DEFAULT_STRESS_BOND_CODE,
    DEFAULT_WEAK_TREND_DEFENSIVE_WEIGHT,
    DEFENSIVE_CODES,
    IDLE_CASH_PARK_CODES,
    NON_REDEPLOY_BOND_CODES,
    RISK_CODES,
)
from .io import normalize_code
from .signals import build_asset_own_momentum_percentile


def apply_asset_momentum_percentile_cap_to_target_weights(
    prices: pd.DataFrame,
    target_weights: pd.DataFrame,
    *,
    asset_codes: list[str] | None = None,
    cap_start: float = DEFAULT_ASSET_PERCENTILE_CAP_START,
    cap_mid: float = DEFAULT_ASSET_PERCENTILE_CAP_MID,
    mid_cap: float = DEFAULT_ASSET_PERCENTILE_CAP_MID_CAP,
    cap_high: float = DEFAULT_ASSET_PERCENTILE_CAP_HIGH,
    high_cap: float = DEFAULT_ASSET_PERCENTILE_CAP_HIGH_CAP,
    extreme_cap: float = DEFAULT_ASSET_PERCENTILE_CAP_EXTREME_CAP,
    state_lookback: int = DEFAULT_ASSET_PERCENTILE_CAP_STATE_LOOKBACK,
    min_periods: int = DEFAULT_ASSET_PERCENTILE_CAP_MIN_PERIODS,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """第 3 层：指定标的（豆粕/红利低波）自身 3 年动量分位进入极热区时线性减仓至清零。"""
    adjusted = target_weights.reindex(index=prices.index, columns=prices.columns, fill_value=0.0).fillna(0.0).copy()
    selected_pct = pd.Series(index=adjusted.index, dtype="float64", name="asset_momentum_percentile")
    cap_series = pd.Series(1.0, index=adjusted.index, dtype="float64", name="asset_momentum_percentile_cap")
    triggered = pd.Series(False, index=adjusted.index, dtype=bool, name="asset_momentum_percentile_cap_triggered")
    triggered_asset = pd.Series(pd.NA, index=adjusted.index, dtype="object", name="asset_momentum_percentile_cap_code")

    effective_codes = [
        code
        for code in (DEFAULT_ASSET_PERCENTILE_CAP_CODES if asset_codes is None else asset_codes)
        if code in adjusted.columns and code in prices.columns
    ]
    if not effective_codes:
        return adjusted, selected_pct, cap_series, triggered, triggered_asset

    signal_pct = build_asset_own_momentum_percentile(
        prices[effective_codes],
        lookback=DEFAULT_LOOKBACK,
        state_lookback=state_lookback,
        min_periods=min_periods,
    )
    for asset_code in effective_codes:
        for dt_idx in adjusted.index:
            asset_weight = float(adjusted.loc[dt_idx, asset_code]) if pd.notna(adjusted.loc[dt_idx, asset_code]) else 0.0
            if asset_weight <= 1e-12:
                continue
            pct_value = signal_pct.loc[dt_idx, asset_code]
            if pd.isna(pct_value):
                continue

            pct_value = float(pct_value)
            selected_pct.loc[dt_idx] = pct_value
            triggered_asset.loc[dt_idx] = asset_code
            cap_value = None
            if cap_start <= pct_value < cap_mid:
                progress = min(max((pct_value - cap_start) / (cap_mid - cap_start), 0.0), 1.0)
                cap_value = 1.0 + (mid_cap - 1.0) * progress
            elif cap_mid <= pct_value < cap_high:
                if cap_high > cap_mid:
                    progress = min(max((pct_value - cap_mid) / (cap_high - cap_mid), 0.0), 1.0)
                    cap_value = mid_cap + (high_cap - mid_cap) * progress
                else:
                    cap_value = high_cap
            elif pct_value >= cap_high:
                cap_value = extreme_cap

            if cap_value is None:
                continue
            total_weight = float(adjusted.loc[dt_idx].sum())
            cap_series.loc[dt_idx] = cap_value
            if total_weight > cap_value + 1e-12:
                adjusted.loc[dt_idx, :] = adjusted.loc[dt_idx, :] * (cap_value / total_weight)
                triggered.loc[dt_idx] = True

    return adjusted, selected_pct, cap_series, triggered, triggered_asset


def apply_boll_hot_cap_to_target_weights(
    prices: pd.DataFrame,
    target_weights: pd.DataFrame,
    *,
    cap: float = DEFAULT_BOLL_HOT_CAP,
    bandwidth_pct_cut: float = DEFAULT_BOLL_HOT_BANDWIDTH_PCT,
    extreme_cap: float = DEFAULT_BOLL_EXTREME_HOT_CAP,
    extreme_bandwidth_pct_cut: float = DEFAULT_BOLL_EXTREME_HOT_BANDWIDTH_PCT,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """第 4 层：布林带过热压仓（普通层与极热层独立开关，>= 1.0 表示关闭）。"""
    adjusted = target_weights.reindex(index=prices.index, columns=prices.columns, fill_value=0.0).fillna(0.0).copy()
    signal = adjusted.idxmax(axis=1).where(adjusted.max(axis=1) > 1e-12, pd.NA)
    triggered = pd.Series(False, index=adjusted.index, dtype=bool, name="boll_hot_cap_triggered")
    extreme_triggered = pd.Series(False, index=adjusted.index, dtype=bool, name="boll_extreme_hot_cap_triggered")
    hot_enabled = cap < 1.0
    extreme_enabled = extreme_cap < 1.0
    if not hot_enabled and not extreme_enabled:
        return adjusted, triggered, extreme_triggered

    ma20 = prices.rolling(20, min_periods=20).mean()
    std20 = prices.rolling(20, min_periods=20).std(ddof=0)
    upper20 = ma20 + 2.0 * std20
    lower20 = ma20 - 2.0 * std20
    bandwidth = ((upper20 - lower20) / ma20.replace(0.0, pd.NA)).replace([float("inf"), -float("inf")], pd.NA)
    bandwidth_pct120 = bandwidth.rolling(120, min_periods=30).apply(
        lambda arr: (
            (pd.Series(arr).dropna() < pd.Series(arr).dropna().iloc[-1]).sum()
            + 0.5 * (pd.Series(arr).dropna() == pd.Series(arr).dropna().iloc[-1]).sum()
        )
        / max(len(pd.Series(arr).dropna()), 1)
        if len(pd.Series(arr).dropna()) > 0
        else float("nan"),
        raw=False,
    )

    gate_pct_cut = min(bandwidth_pct_cut, extreme_bandwidth_pct_cut)
    for dt_idx in adjusted.index:
        signal_code = normalize_code(signal.loc[dt_idx])
        if signal_code is None or signal_code not in adjusted.columns:
            continue
        price_now = prices.loc[dt_idx, signal_code]
        upper_now = upper20.loc[dt_idx, signal_code]
        bw_pct = bandwidth_pct120.loc[dt_idx, signal_code]
        if pd.isna(price_now) or pd.isna(upper_now) or pd.isna(bw_pct):
            continue
        if float(price_now) < float(upper_now) or float(bw_pct) < gate_pct_cut:
            continue

        original_total = float(adjusted.loc[dt_idx].sum())
        need_hot = hot_enabled and original_total > cap + 1e-12 and float(bw_pct) >= bandwidth_pct_cut
        need_extreme = extreme_enabled and original_total > extreme_cap + 1e-12 and float(bw_pct) >= extreme_bandwidth_pct_cut
        if not need_hot and not need_extreme:
            continue

        target_cap = 1.0
        if need_hot:
            triggered.loc[dt_idx] = True
            target_cap = min(target_cap, cap)
        if need_extreme:
            extreme_triggered.loc[dt_idx] = True
            target_cap = min(target_cap, extreme_cap)
        if target_cap < 1.0 - 1e-12:
            adjusted.loc[dt_idx, :] = adjusted.loc[dt_idx, :] * (target_cap / original_total)

    return adjusted, triggered, extreme_triggered


def apply_ma_trend_cut_to_target_weights(
    prices: pd.DataFrame,
    target_weights: pd.DataFrame,
    window: int = DEFAULT_MA_TREND_WINDOW,
    cut: float = DEFAULT_MA_TREND_CUT,
) -> tuple[pd.DataFrame, pd.Series]:
    """第 5 层：持仓标的收盘价跌破自身 250 日均线时仓位减半。"""
    triggered = pd.Series(False, index=target_weights.index, name="ma_trend_triggered")
    if window <= 0 or cut >= 1.0:
        return target_weights, triggered

    moving_avg = prices.rolling(window).mean()
    holding = target_weights.idxmax(axis=1)
    current_price = pd.Series(
        [
            float(prices.loc[dt, code]) if code in prices.columns and pd.notna(prices.loc[dt, code]) else np.nan
            for dt, code in zip(target_weights.index, holding)
        ],
        index=target_weights.index,
    )
    ma_price = pd.Series(
        [
            float(moving_avg.loc[dt, code]) if code in moving_avg.columns and pd.notna(moving_avg.loc[dt, code]) else np.nan
            for dt, code in zip(target_weights.index, holding)
        ],
        index=target_weights.index,
    )
    invested = target_weights.sum(axis=1) > 1e-9
    triggered = (((current_price < ma_price).fillna(False)) & invested).rename("ma_trend_triggered")
    adjusted = target_weights.mul(np.where(triggered.to_numpy(), cut, 1.0), axis=0)
    return adjusted, triggered


def apply_asset_vol_cap_and_calm_redeploy_to_target_weights(
    prices: pd.DataFrame,
    target_weights: pd.DataFrame,
    *,
    macd_gate_enabled: bool = DEFAULT_MACD_GATE_ENABLED,
    macd_fast_span: int = DEFAULT_MACD_FAST_SPAN,
    macd_slow_span: int = DEFAULT_MACD_SLOW_SPAN,
    macd_signal_span: int = DEFAULT_MACD_SIGNAL_SPAN,
    macd_death_cross_scale: float = DEFAULT_MACD_DEATH_CROSS_SCALE,
    macd_underwater_death_cross_scale: float = DEFAULT_MACD_UNDERWATER_DEATH_CROSS_SCALE,
    vol_window: int = DEFAULT_ASSET_VOL_CAP_WINDOW,
    vol_cap: float = DEFAULT_ASSET_VOL_CAP_TARGET,
    floor: float = DEFAULT_ASSET_VOL_CAP_FLOOR,
    redeploy_enabled: bool = DEFAULT_ASSET_VOL_CAP_REDEPLOY_ENABLED,
    redeploy_mom_lookback: int = DEFAULT_LOOKBACK,
    redeploy_mom_cut: float = DEFAULT_ASSET_VOL_CAP_REDEPLOY_MOM_CUT,
    redeploy_ma_window: int = DEFAULT_ASSET_VOL_CAP_REDEPLOY_MA_WINDOW,
    redeploy_rank: str = DEFAULT_ASSET_VOL_CAP_REDEPLOY_RANK,
    redeploy_require_macd: bool = DEFAULT_ASSET_VOL_CAP_REDEPLOY_REQUIRE_MACD,
    redeploy_dead_boost: float = DEFAULT_ASSET_VOL_CAP_REDEPLOY_DEAD_BOOST,
    excluded_redeploy_codes: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """第 6 层：日线 MACD 零轴分级门控（水上死叉减半/水下死叉清零）+ 22% 尾波上限 + 金叉低波 75% 接棒再配置。"""
    base = target_weights.reindex(index=prices.index, columns=prices.columns, fill_value=0.0).fillna(0.0).copy()
    macd_gate_triggered = pd.Series(False, index=base.index, dtype=bool, name="macd_gate_triggered")
    vol_cap_triggered = pd.Series(False, index=base.index, dtype=bool, name="vol_cap_triggered")
    vol_cap_scale = pd.Series(1.0, index=base.index, dtype="float64", name="vol_cap_scale")
    redeploy_code = pd.Series(pd.NA, index=base.index, dtype="object", name="calm_redeploy_code")
    if base.empty or vol_cap <= 0 or vol_window <= 1:
        return base, macd_gate_triggered, vol_cap_triggered, vol_cap_scale, redeploy_code

    dif = prices.ewm(span=macd_fast_span, adjust=False).mean() - prices.ewm(span=macd_slow_span, adjust=False).mean()
    dea = dif.ewm(span=macd_signal_span, adjust=False).mean()
    macd_bull = dif > dea

    if macd_gate_enabled and (macd_death_cross_scale < 1.0 or macd_underwater_death_cross_scale < 1.0):
        macd_scale = pd.DataFrame(
            np.where(
                macd_bull,
                1.0,
                np.where(dif > 0.0, float(macd_death_cross_scale), float(macd_underwater_death_cross_scale)),
            ),
            index=base.index,
            columns=base.columns,
        )
        after_macd = (base * macd_scale).copy()
        freed_macd = (base - after_macd).clip(lower=0.0).sum(axis=1)
        macd_gate_triggered.loc[freed_macd > 1e-6] = True
    else:
        after_macd = base.copy()
        freed_macd = pd.Series(0.0, index=base.index, dtype="float64")

    returns = prices.pct_change(fill_method=None)
    vol = returns.rolling(vol_window).std(ddof=0) * math.sqrt(252.0)
    scale = (float(vol_cap) / vol.replace(0.0, np.nan)).clip(lower=float(floor), upper=1.0).fillna(1.0)
    adjusted = (after_macd * scale).copy()
    freed_vc = (after_macd - adjusted).clip(lower=0.0).sum(axis=1)
    capped_mask = freed_vc > 1e-6
    vol_cap_triggered.loc[capped_mask] = True

    after_macd_sum = after_macd.sum(axis=1)
    valid_ratio = capped_mask & (after_macd_sum > 1e-12)
    vol_cap_scale.loc[valid_ratio] = (adjusted.sum(axis=1).loc[valid_ratio] / after_macd_sum.loc[valid_ratio]).clip(0.0, 1.0)
    total_freed = freed_vc + freed_macd

    if redeploy_enabled:
        excluded = set(NON_REDEPLOY_BOND_CODES if excluded_redeploy_codes is None else excluded_redeploy_codes)
        redep_cols = [str(code) for code in adjusted.columns if str(code) not in excluded]
        if redep_cols:
            mom = prices[redep_cols] / prices[redep_cols].shift(redeploy_mom_lookback) - 1.0
            ma = prices[redep_cols].rolling(redeploy_ma_window).mean()
            elig = (
                (adjusted[redep_cols] <= 0.01)
                & (mom > float(redeploy_mom_cut))
                & (prices[redep_cols] > ma)
                & (vol[redep_cols] < float(vol_cap))
            )
            if redeploy_require_macd and macd_gate_enabled:
                elig = elig & macd_bull[redep_cols]
            rank_metric = (mom / vol[redep_cols].clip(lower=0.05)) if redeploy_rank == "sharpe" else mom
            masked = rank_metric.where(elig)
            has_cand = masked.notna().any(axis=1) & (total_freed > 1e-6)
            if has_cand.any():
                for dt_idx, best_code in masked.loc[has_cand].idxmax(axis=1).items():
                    add_w = float(total_freed.loc[dt_idx])
                    if add_w > 1e-6 and pd.notna(best_code):
                        if redeploy_dead_boost > 0 and float(freed_macd.loc[dt_idx]) > 1e-6:
                            cur_row = adjusted.loc[dt_idx]
                            prim = cur_row.idxmax()
                            prim_w = float(cur_row[prim])
                            if prim_w > 1e-12 and str(prim) != str(best_code):
                                extra = min(prim_w, float(redeploy_dead_boost) * prim_w)
                                adjusted.loc[dt_idx, prim] -= extra
                                add_w += extra
                        adjusted.loc[dt_idx, str(best_code)] += add_w
                        redeploy_code.loc[dt_idx] = str(best_code)

    return adjusted, macd_gate_triggered, vol_cap_triggered, vol_cap_scale, redeploy_code


def apply_same_asset_rebalance_deadband_to_target_weights(
    target_weights: pd.DataFrame,
    threshold: float,
) -> tuple[pd.DataFrame, pd.Series]:
    """第 7 层：同标的微调仓死区（主标的未切换且单日仓位变动 < 15% 时沿用前日权重）。"""
    adjusted = target_weights.copy()
    blocked = pd.Series(False, index=adjusted.index, dtype=bool, name="rebalance_threshold_blocked")
    if threshold <= 0 or adjusted.empty:
        return adjusted, blocked

    previous = adjusted.iloc[0].copy()
    for dt_idx in adjusted.index[1:]:
        desired = adjusted.loc[dt_idx]
        prev_code = previous.idxmax() if float(previous.max()) > 1e-12 else None
        curr_code = desired.idxmax() if float(desired.max()) > 1e-12 else None
        turnover = float((desired - previous).abs().sum())
        if prev_code is not None and prev_code == curr_code and 1e-12 < turnover < threshold:
            adjusted.loc[dt_idx] = previous
            blocked.loc[dt_idx] = True
        else:
            previous = desired.copy()
    return adjusted, blocked


def apply_idle_cash_bull_dip_to_target_weights(
    prices: pd.DataFrame,
    target_weights: pd.DataFrame,
    *,
    candidate_codes: list[str] | None = None,
    max_weight: float = DEFAULT_BULL_DIP_MAX_WEIGHT,
    rsi_window: int = DEFAULT_BULL_DIP_RSI_WINDOW,
    rsi_cut: float = DEFAULT_BULL_DIP_RSI_CUT,
    ret_window: int = DEFAULT_BULL_DIP_RET_WINDOW,
    ret_cut: float = DEFAULT_BULL_DIP_RET_CUT,
    exit_ma_window: int = DEFAULT_BULL_DIP_EXIT_MA_WINDOW,
    max_hold_days: int = DEFAULT_BULL_DIP_MAX_HOLD_DAYS,
    trend_ma_window: int = DEFAULT_BULL_DIP_TREND_MA_WINDOW,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """第 8 层：牛市闲置现金恐慌抄底（年线之上急杀短线反弹，仅使用闲置现金，上限 50%）。"""
    adjusted = target_weights.reindex(index=prices.index, columns=prices.columns, fill_value=0.0).fillna(0.0).copy()
    triggered = pd.Series(False, index=adjusted.index, dtype=bool, name="bull_dip_triggered")
    dip_code = pd.Series(pd.NA, index=adjusted.index, dtype="object", name="bull_dip_code")
    if max_weight <= 0 or adjusted.empty:
        return adjusted, triggered, dip_code

    pool = [
        str(code)
        for code in ([c for c in RISK_CODES if c != DEFAULT_STRESS_BOND_CODE] if candidate_codes is None else candidate_codes)
        if str(code) in prices.columns and str(code) in adjusted.columns
    ]
    if not pool:
        return adjusted, triggered, dip_code

    delta = prices[pool].diff()
    avg_gain = delta.clip(lower=0.0).rolling(rsi_window, min_periods=rsi_window).mean()
    avg_loss = (-delta.clip(upper=0.0)).rolling(rsi_window, min_periods=rsi_window).mean().replace(0.0, pd.NA)
    rsi = 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    ret_n = prices[pool] / prices[pool].shift(ret_window) - 1.0
    exit_ma = prices[pool].rolling(exit_ma_window, min_periods=exit_ma_window).mean()
    trend_ma = prices[pool].rolling(trend_ma_window, min_periods=trend_ma_window).mean()

    dip_weights = pd.DataFrame(0.0, index=adjusted.index, columns=pool)
    active_code: str | None = None
    hold_days = 0
    for dt_idx in adjusted.index:
        if active_code is not None:
            hold_days += 1
            exit_val = exit_ma.loc[dt_idx, active_code]
            price_val = prices.loc[dt_idx, active_code]
            if (pd.notna(exit_val) and pd.notna(price_val) and float(price_val) > float(exit_val)) or hold_days >= max_hold_days:
                active_code = None
                hold_days = 0
        if active_code is None:
            rsi_row = rsi.loc[dt_idx].dropna()
            ret_row = ret_n.loc[dt_idx].dropna()
            cands = [
                code
                for code in rsi_row.index
                if code in ret_row.index
                and float(rsi_row[code]) < rsi_cut
                and float(ret_row[code]) < ret_cut
                and pd.notna(trend_ma.loc[dt_idx, code])
                and pd.notna(prices.loc[dt_idx, code])
                and float(prices.loc[dt_idx, code]) > float(trend_ma.loc[dt_idx, code])
            ]
            if cands:
                active_code = min(cands, key=lambda code: float(ret_row[code]))
                hold_days = 0
        if active_code is not None:
            dip_weights.loc[dt_idx, active_code] = 1.0

    idle_cash = (1.0 - adjusted.sum(axis=1)).clip(lower=0.0)
    for code in pool:
        add_w = (dip_weights[code] * idle_cash).clip(upper=max_weight)
        active_mask = add_w > 1e-12
        if active_mask.any():
            adjusted.loc[active_mask, code] += add_w.loc[active_mask]
            triggered.loc[active_mask] = True
            dip_code.loc[active_mask] = code

    return adjusted, triggered, dip_code


def apply_idle_cash_park_to_target_weights(
    prices: pd.DataFrame,
    target_weights: pd.DataFrame,
    *,
    park_chain: list[str] | tuple[str, ...] | None = None,
    min_idle_weight: float = DEFAULT_IDLE_CASH_PARK_MIN_WEIGHT,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """第 9 层：剩余闲置现金 > 15% 时按接力链停泊 T+0 场内债基/货基（511520 -> 511220 -> 511880）。"""
    adjusted = target_weights.reindex(index=prices.index, columns=prices.columns, fill_value=0.0).fillna(0.0).copy()
    park_triggered = pd.Series(False, index=adjusted.index, dtype=bool, name="idle_park_triggered")
    park_code = pd.Series(pd.NA, index=adjusted.index, dtype="object", name="idle_park_code")
    if adjusted.empty:
        return adjusted, park_triggered, park_code

    idle = (1.0 - adjusted.sum(axis=1)).clip(lower=0.0)
    remaining = idle > float(min_idle_weight)
    effective_chain = list(DEFAULT_IDLE_CASH_PARK_CHAIN if park_chain is None else park_chain)
    for code in effective_chain:
        if code not in prices.columns or code not in adjusted.columns:
            continue
        ok = remaining & prices[code].notna()
        if ok.any():
            adjusted.loc[ok, code] += idle.loc[ok]
            park_triggered.loc[ok] = True
            park_code.loc[ok] = code
            remaining = remaining & (~ok)
    return adjusted, park_triggered, park_code


def run_default_strategy(
    prices: pd.DataFrame,
    selected: pd.DataFrame,
    fee_rate: float = DEFAULT_FEE_RATE,
    slippage_rate: float = DEFAULT_SLIPPAGE_RATE,
    market_proxy: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """运行当前正式基线（threshold_hysteresis_macd_zero_boost_volcap22_policybond_c3，C3+B2+D6，8 层 11 只 ETF）。"""
    del market_proxy  # 保留参数签名以兼容监控与外部调用

    # 第 1-2 层：25 日斜率惩罚质量分 + 滞回双池（进 5% / 出 2%）
    base_result, _ = run_threshold_dual_strategy(
        prices,
        selected,
        lookback=DEFAULT_LOOKBACK,
        fee_rate=fee_rate,
        slippage_rate=slippage_rate,
        absolute_threshold=DEFAULT_ABSOLUTE_MOMENTUM_THRESHOLD,
        absolute_exit_threshold=DEFAULT_ABSOLUTE_MOMENTUM_EXIT_THRESHOLD,
        weak_trend_defensive_weight=DEFAULT_WEAK_TREND_DEFENSIVE_WEIGHT,
        cash_exit_threshold=DEFAULT_DUAL_CASH_EXIT_THRESHOLD,
        risk_codes=list(RISK_CODES),
        defensive_codes=list(DEFENSIVE_CODES),
        signal_quality_method=DEFAULT_SIGNAL_QUALITY_METHOD,
        slope_penalty=DEFAULT_SIGNAL_SLOPE_PENALTY,
    )
    base_target_weights = base_result[[col for col in base_result.columns if col.startswith("weight_")]].copy()
    base_target_weights.columns = [col.removeprefix("weight_") for col in base_target_weights.columns]

    # 第 3 层：豆粕/红利低波高分位压仓清零
    target_weights, asset_pct_rank, asset_pct_cap, asset_pct_cap_triggered, asset_pct_cap_code = (
        apply_asset_momentum_percentile_cap_to_target_weights(prices, base_target_weights)
    )

    # 第 4 层：布林极热清仓（普通层关闭）
    target_weights, boll_hot_triggered, boll_extreme_hot_triggered = apply_boll_hot_cap_to_target_weights(
        prices,
        target_weights,
        cap=DEFAULT_BOLL_HOT_CAP,
        bandwidth_pct_cut=DEFAULT_BOLL_HOT_BANDWIDTH_PCT,
        extreme_cap=DEFAULT_BOLL_EXTREME_HOT_CAP,
        extreme_bandwidth_pct_cut=DEFAULT_BOLL_EXTREME_HOT_BANDWIDTH_PCT,
    )

    # 第 5 层：跌破 250 日均线仓位减半
    ma_trend_triggered = None
    if DEFAULT_MA_TREND_WINDOW > 0 and DEFAULT_MA_TREND_CUT < 1.0:
        target_weights, ma_trend_triggered = apply_ma_trend_cut_to_target_weights(
            prices,
            target_weights,
            window=DEFAULT_MA_TREND_WINDOW,
            cut=DEFAULT_MA_TREND_CUT,
        )

    # 第 6 层：日线 MACD(12,26,9) 共振门控 + 单标的 22% 尾波上限 + 金叉冷静夏普再配置
    macd_gate_triggered = pd.Series(False, index=target_weights.index, dtype=bool, name="macd_gate_triggered")
    vol_cap_triggered = pd.Series(False, index=target_weights.index, dtype=bool, name="vol_cap_triggered")
    vol_cap_scale = pd.Series(1.0, index=target_weights.index, dtype="float64", name="vol_cap_scale")
    calm_redeploy_code = pd.Series(pd.NA, index=target_weights.index, dtype="object", name="calm_redeploy_code")
    if DEFAULT_ASSET_VOL_CAP_ENABLED and DEFAULT_ASSET_VOL_CAP_TARGET > 0:
        target_weights, macd_gate_triggered, vol_cap_triggered, vol_cap_scale, calm_redeploy_code = (
            apply_asset_vol_cap_and_calm_redeploy_to_target_weights(
                prices,
                target_weights,
                macd_gate_enabled=DEFAULT_MACD_GATE_ENABLED,
                macd_fast_span=DEFAULT_MACD_FAST_SPAN,
                macd_slow_span=DEFAULT_MACD_SLOW_SPAN,
                macd_signal_span=DEFAULT_MACD_SIGNAL_SPAN,
                macd_death_cross_scale=DEFAULT_MACD_DEATH_CROSS_SCALE,
                macd_underwater_death_cross_scale=DEFAULT_MACD_UNDERWATER_DEATH_CROSS_SCALE,
                vol_window=DEFAULT_ASSET_VOL_CAP_WINDOW,
                vol_cap=DEFAULT_ASSET_VOL_CAP_TARGET,
                floor=DEFAULT_ASSET_VOL_CAP_FLOOR,
                redeploy_enabled=DEFAULT_ASSET_VOL_CAP_REDEPLOY_ENABLED,
                redeploy_mom_lookback=DEFAULT_LOOKBACK,
                redeploy_mom_cut=DEFAULT_ASSET_VOL_CAP_REDEPLOY_MOM_CUT,
                redeploy_ma_window=DEFAULT_ASSET_VOL_CAP_REDEPLOY_MA_WINDOW,
                redeploy_rank=DEFAULT_ASSET_VOL_CAP_REDEPLOY_RANK,
                redeploy_require_macd=DEFAULT_ASSET_VOL_CAP_REDEPLOY_REQUIRE_MACD,
                redeploy_dead_boost=DEFAULT_ASSET_VOL_CAP_REDEPLOY_DEAD_BOOST,
            )
        )

    # 第 7 层：同标的 15% 微调仓死区
    rebalance_deadband_blocked = pd.Series(False, index=target_weights.index, dtype=bool, name="rebalance_threshold_blocked")
    if DEFAULT_SAME_ASSET_REBALANCE_DEADBAND > 0:
        target_weights, rebalance_deadband_blocked = apply_same_asset_rebalance_deadband_to_target_weights(
            target_weights,
            threshold=DEFAULT_SAME_ASSET_REBALANCE_DEADBAND,
        )

    # 第 8 层：牛市闲置现金恐慌抄底
    bull_dip_triggered = pd.Series(False, index=target_weights.index, dtype=bool, name="bull_dip_triggered")
    bull_dip_code = pd.Series(pd.NA, index=target_weights.index, dtype="object", name="bull_dip_code")
    if DEFAULT_BULL_DIP_ENABLED and DEFAULT_BULL_DIP_MAX_WEIGHT > 0:
        target_weights, bull_dip_triggered, bull_dip_code = apply_idle_cash_bull_dip_to_target_weights(
            prices,
            target_weights,
            max_weight=DEFAULT_BULL_DIP_MAX_WEIGHT,
        )

    # 第 9 层：剩余闲置现金按 511520 政金债券 -> 511220 城投债 -> 511880 银华日利 停泊
    idle_park_triggered = pd.Series(False, index=target_weights.index, dtype=bool, name="idle_park_triggered")
    idle_park_code = pd.Series(pd.NA, index=target_weights.index, dtype="object", name="idle_park_code")
    if DEFAULT_IDLE_CASH_PARK_ENABLED:
        target_weights, idle_park_triggered, idle_park_code = apply_idle_cash_park_to_target_weights(
            prices,
            target_weights,
            park_chain=list(DEFAULT_IDLE_CASH_PARK_CHAIN),
            min_idle_weight=DEFAULT_IDLE_CASH_PARK_MIN_WEIGHT,
        )

    # 收益链重算与标准输出字段装配
    per_asset_cost_rates = {code: DEFAULT_IDLE_CASH_ETF_COST_RATE for code in IDLE_CASH_PARK_CODES}
    result, _ = run_target_weights_strategy(
        prices,
        selected,
        target_weights,
        base_result["current_momentum"],
        fee_rate,
        slippage_rate,
        per_asset_cost_rates=per_asset_cost_rates,
    )
    return_weight_cols = [col for col in result.columns if col.startswith("weight_")]
    return_weights = result[return_weight_cols].copy()
    return_weights.columns = [col.removeprefix("weight_") for col in return_weight_cols]
    result = finalize_position_columns(
        result,
        selected,
        confirmed_weights=target_weights,
        return_weights=return_weights,
        return_holding=result["holding"] if "holding" in result.columns else None,
        return_exposure=result["exposure"] if "exposure" in result.columns else None,
    )
    result = recompute_return_chain(
        result,
        prices,
        fee_rate=fee_rate,
        slippage_rate=slippage_rate,
        per_asset_cost_rates=per_asset_cost_rates,
    )
    trades = build_trades_from_weight_frame(target_weights, result["nav"], selected)
    signal_momentum = compute_signal_asset_momentum(prices, result["signal"], DEFAULT_LOOKBACK)

    result["current_momentum"] = signal_momentum
    result["effective_momentum"] = signal_momentum
    result["signal_asset_momentum"] = signal_momentum
    result["base_target_exposure"] = base_target_weights.sum(axis=1).rename("base_target_exposure")
    result["target_exposure"] = target_weights.sum(axis=1).rename("target_exposure")
    result["asset_momentum_percentile"] = asset_pct_rank.reindex(result.index)
    result["asset_momentum_percentile_cap"] = asset_pct_cap.reindex(result.index).fillna(1.0)
    result["asset_momentum_percentile_cap_triggered"] = asset_pct_cap_triggered.reindex(result.index).fillna(False)
    result["asset_momentum_percentile_cap_code"] = asset_pct_cap_code.reindex(result.index)
    result["boll_hot_cap_triggered"] = boll_hot_triggered.reindex(result.index).fillna(False)
    result["boll_extreme_hot_cap_triggered"] = boll_extreme_hot_triggered.reindex(result.index).fillna(False)
    result["extra_cap_triggered"] = (
        asset_pct_cap_triggered.reindex(result.index).fillna(False)
        | boll_hot_triggered.reindex(result.index).fillna(False)
        | boll_extreme_hot_triggered.reindex(result.index).fillna(False)
    )
    result["extra_cap_reason"] = pd.Series(pd.NA, index=result.index, dtype="object")
    result.loc[result["asset_momentum_percentile_cap_triggered"], "extra_cap_reason"] = "asset_momentum_percentile_cap"
    result.loc[result["boll_hot_cap_triggered"], "extra_cap_reason"] = "boll_hot_cap"
    result.loc[result["boll_extreme_hot_cap_triggered"], "extra_cap_reason"] = "boll_extreme_hot_cap"
    if ma_trend_triggered is not None:
        result["ma_trend_triggered"] = ma_trend_triggered.reindex(result.index).fillna(False)
    result["rebalance_threshold_blocked"] = rebalance_deadband_blocked.reindex(result.index).fillna(False)
    result["bull_dip_triggered"] = bull_dip_triggered.reindex(result.index).fillna(False)
    result["bull_dip_code"] = bull_dip_code.reindex(result.index)
    result["macd_gate_triggered"] = macd_gate_triggered.reindex(result.index).fillna(False)
    result["vol_cap_triggered"] = vol_cap_triggered.reindex(result.index).fillna(False)
    result["vol_cap_scale"] = vol_cap_scale.reindex(result.index).fillna(1.0)
    result["calm_redeploy_code"] = calm_redeploy_code.reindex(result.index)
    result["idle_park_triggered"] = idle_park_triggered.reindex(result.index).fillna(False)
    result["idle_park_code"] = idle_park_code.reindex(result.index)
    result = pd.concat([result, target_weights.add_prefix("target_weight_")], axis=1)
    return result, trades
