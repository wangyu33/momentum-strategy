"""正式策略核心配置与常量。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


# 输出目录与**调用时的 cwd 解耦**：始终指向本项目（momentum_backtest）下的 output。
# 旧实现是相对路径 Path("momentum_backtest/output")，只有从仓库根目录运行时才正确；
# 从 momentum_backtest/ 内运行会在其下再套一层 momentum_backtest/output 脏目录（2026-09-24 踩到）。
_PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = _PROJECT_DIR / "output"
CORE_OUTPUT_DIR = OUTPUT_DIR / "core"
ANALYSIS_OUTPUT_DIR = OUTPUT_DIR / "analysis"
MONITOR_OUTPUT_DIR = OUTPUT_DIR / "monitor"
TRADE_CALENDAR_CACHE = MONITOR_OUTPUT_DIR / "trade_calendar_cache.csv"

DEFAULT_LOOKBACK = 25
DEFAULT_YEARS = 15
DEFAULT_HISTORY_START = pd.Timestamp("2012-01-01")
DEFAULT_FEE_RATE = 0.0003
DEFAULT_SLIPPAGE_RATE = 0.0002
DEFAULT_CASH_THRESHOLD = None
DEFAULT_STRATEGY_NAME = "threshold_hysteresis_volcap22_credit"
DEFAULT_ABSOLUTE_MOMENTUM_THRESHOLD = 0.05
# 风险池退出滞回阈值：新进风险池仍需 > 5%，已持风险资产时跌破 2% 才退回防守池。
# 设成与 DEFAULT_ABSOLUTE_MOMENTUM_THRESHOLD 相同即关闭滞回带。
DEFAULT_ABSOLUTE_MOMENTUM_EXIT_THRESHOLD = 0.02
DEFAULT_WEAK_TREND_DEFENSIVE_WEIGHT = 1.00
DEFAULT_DUAL_CASH_EXIT_THRESHOLD = 0.0
# 同标的微调仓死区：主信号标的未变且单日仓位变动小于该值时沿用前一日目标仓位，
# 过滤分位压仓线性插值产生的小幅碎单；设为 <= 0 即关闭。
DEFAULT_SAME_ASSET_REBALANCE_DEADBAND = 0.15
# 布林带过热压仓分两层，各自独立开关：值 >= 1.0 表示该层关闭。
# 普通层（cap）实测为纯负贡献：开启时以 0.50pp CAGR 换取 0.11pp 回撤，性价比差，故关闭。
DEFAULT_BOLL_HOT_CAP = 1.00
DEFAULT_BOLL_HOT_BANDWIDTH_PCT = 0.80
# 极热层清仓（0.00）：实测极热触发日标的年化均值约 -22.6%，0.30->0.10->0.00 在年化、回撤、夏普和回撤积分上单调改善。
DEFAULT_BOLL_EXTREME_HOT_CAP = 0.00
DEFAULT_BOLL_EXTREME_HOT_BANDWIDTH_PCT = 0.90
DEFAULT_ASSET_PERCENTILE_CAP_CODES = ["159985", "512890"]
DEFAULT_ASSET_PERCENTILE_CAP_STATE_LOOKBACK = 756
DEFAULT_ASSET_PERCENTILE_CAP_MIN_PERIODS = 120
DEFAULT_ASSET_PERCENTILE_CAP_START = 0.90
DEFAULT_ASSET_PERCENTILE_CAP_MID = 0.95
DEFAULT_ASSET_PERCENTILE_CAP_MID_CAP = 0.00
DEFAULT_ASSET_PERCENTILE_CAP_HIGH = 0.97
DEFAULT_ASSET_PERCENTILE_CAP_HIGH_CAP = 0.00
DEFAULT_ASSET_PERCENTILE_CAP_EXTREME_CAP = 0.00
DEFAULT_SIGNAL_QUALITY_METHOD = "slope"
DEFAULT_SIGNAL_SLOPE_PENALTY = 0.85
DEFAULT_SIGNAL_LEADER_MARGIN = 0.0
DEFAULT_CLOSE_TOP2_GAP = 0.005
DEFAULT_CLOSE_TOP2_RISK_CAP = 0.70
DEFAULT_STRESS_BOND_CODE = "511260"
DEFAULT_STRESS_BOND_RISK_CAP = 0.0
DEFAULT_STRESS_BOND_RATIO_CUT = 0.90
DEFAULT_STRESS_BOND_BREADTH_CUT = -0.031
DEFAULT_STRESS_BOND_ENTER_DAYS = 1
DEFAULT_STRESS_BOND_EXIT_DAYS = 1
DEFAULT_STRESS_BOND_FILL_RESIDUAL_CASH = False
DEFAULT_BASELINE_DROP_CODES = ["511580", "513650"]
DEFAULT_REGIME_MIX_AGGRESSIVE_CORE_WEIGHT = 0.28
DEFAULT_REGIME_MIX_CONSERVATIVE_CORE_WEIGHT = 0.27
DEFAULT_REGIME_MIX_MOMENTUM_CUT = 0.06
DEFAULT_REGIME_MIX_VOLUME_RATIO_CUT = 0.91
DEFAULT_REGIME_MIX_VOLUME_SHORT_RATIO_CUT = 0.90
DEFAULT_REGIME_MIX_VOLUME_BREADTH_CUT = -0.04
DEFAULT_REGIME_MIX_PROXY_KIND = "hybrid_breadth_blend"
DEFAULT_REGIME_MIX_VOLUME_GUARD_CAP = 0.50
DEFAULT_REGIME_MIX_VOLUME_GUARD_MOMENTUM_CEILING = 0.16
DEFAULT_REGIME_MIX_OVERHEAT_DRAWDOWN_CUT = -0.02
DEFAULT_REGIME_MIX_PRE_OVERHEAT_START_CUT = 0.15
DEFAULT_REGIME_MIX_PRE_OVERHEAT_END_CUT = 0.20
DEFAULT_REGIME_MIX_PRE_OVERHEAT_END_EXPOSURE = 0.90
DEFAULT_REGIME_MIX_OVERHEAT_MOMENTUM_CUT = 0.25
DEFAULT_REGIME_MIX_OVERHEAT_MAX_EXPOSURE = 0.30
DEFAULT_REGIME_MIX_OVERHEAT_HIGH_MOMENTUM_CUT = 0.30
DEFAULT_REGIME_MIX_OVERHEAT_HIGH_MAX_EXPOSURE = 0.10
DEFAULT_REGIME_MIX_OVERHEAT_CAP_MODE = "continuous"
DEFAULT_MA_TREND_WINDOW = 250
DEFAULT_MA_TREND_CUT = 0.5
# 牛市闲置现金恐慌抄底（正交反转腿）：仅在主策略有闲置现金时，对仍位于年线之上且突发急杀的宽基权益 ETF 短线接反弹。
DEFAULT_BULL_DIP_ENABLED = True
DEFAULT_BULL_DIP_MAX_WEIGHT = 0.50
DEFAULT_BULL_DIP_RSI_WINDOW = 4
DEFAULT_BULL_DIP_RSI_CUT = 15.0
DEFAULT_BULL_DIP_RET_WINDOW = 5
DEFAULT_BULL_DIP_RET_CUT = -0.06
DEFAULT_BULL_DIP_EXIT_MA_WINDOW = 5
DEFAULT_BULL_DIP_MAX_HOLD_DAYS = 6
DEFAULT_BULL_DIP_TREND_MA_WINDOW = 250
DEFAULT_RISK_POOL_INCLUDE_TREASURY = True
# 单标的尾波上限 + 冷静趋势再配置（Moreira-Muir Volatility-Managed Barbell）：
# 主标的近 20 日年化波动率超过 22% 时按 target/vol20 压仓（下限 30%），释放仓位转投站上年线且动量 > 5%、波动率 < 22% 的最强低波标的。
DEFAULT_ASSET_VOL_CAP_ENABLED = True
DEFAULT_ASSET_VOL_CAP_WINDOW = 20
DEFAULT_ASSET_VOL_CAP_TARGET = 0.22
DEFAULT_ASSET_VOL_CAP_FLOOR = 0.30
DEFAULT_ASSET_VOL_CAP_REDEPLOY_ENABLED = True
DEFAULT_ASSET_VOL_CAP_REDEPLOY_MOM_CUT = 0.05
DEFAULT_ASSET_VOL_CAP_REDEPLOY_MA_WINDOW = 250
# 闲置现金真实 T+0 场内债基/货基停泊：剩余闲置现金 > 15% 时停泊城投债 ETF（上市前由银华日利兜底），场内免佣按单边 1bp 计。
DEFAULT_IDLE_CASH_PARK_ENABLED = True
DEFAULT_IDLE_CASH_PARK_MIN_WEIGHT = 0.15
DEFAULT_IDLE_CASH_PRIMARY_CODE = "511220"
DEFAULT_IDLE_CASH_FALLBACK_CODE = "511880"
DEFAULT_IDLE_CASH_ETF_COST_RATE = 0.0001

FIXED_ETF_POOL = [
    {"theme": "沪深300", "code": "510300", "name": "沪深300ETF华泰柏瑞", "sina_symbol": "sh510300"},
    {"theme": "创业板50", "code": "159949", "name": "创业板50ETF华安", "sina_symbol": "sz159949"},
    {"theme": "H股", "code": "159954", "name": "H股ETF", "sina_symbol": "sz159954"},
    {"theme": "纳指ETF", "code": "159941", "name": "纳指ETF广发", "sina_symbol": "sz159941"},
    {"theme": "标普500ETF", "code": "513650", "name": "标普500ETF南方", "sina_symbol": "sh513650"},
    {"theme": "政金ETF", "code": "511580", "name": "国债政金债ETF招商", "sina_symbol": "sh511580"},
    {"theme": "黄金ETF", "code": "518880", "name": "黄金ETF华安", "sina_symbol": "sh518880"},
    {"theme": "日经ETF", "code": "513880", "name": "日经225ETF华安", "sina_symbol": "sh513880"},
    {"theme": "红利低波ETF", "code": "512890", "name": "红利低波ETF华泰柏瑞", "sina_symbol": "sh512890"},
    {"theme": "豆粕", "code": "159985", "name": "豆粕ETF", "sina_symbol": "sz159985"},
]

STRESS_BOND_ETF = {
    "theme": "十年国债ETF",
    "code": "511260",
    "name": "十年国债ETF",
    "sina_symbol": "sh511260",
}

IDLE_CASH_PARK_ETFS = [
    {"theme": "城投债ETF", "code": "511220", "name": "城投债ETF", "sina_symbol": "sh511220"},
    {"theme": "银华日利", "code": "511880", "name": "银华日利", "sina_symbol": "sh511880"},
]
IDLE_CASH_PARK_CODES = [item["code"] for item in IDLE_CASH_PARK_ETFS]
NON_REDEPLOY_BOND_CODES = [DEFAULT_STRESS_BOND_CODE, *IDLE_CASH_PARK_CODES]

# 注意：513650（标普500ETF）与 511580（政金ETF）位于 DEFAULT_BASELINE_DROP_CODES，
# 数据层不会加载它们，因此不要写进下面两个分组（写进去也不会生效，只会误导调参）。
RISK_CODES = ["510300", "159949", "159954", "159941", "513880"]
if DEFAULT_RISK_POOL_INCLUDE_TREASURY:
    RISK_CODES = RISK_CODES + [DEFAULT_STRESS_BOND_CODE]
DEFENSIVE_CODES = ["518880", "512890", "159985"]


def load_default_strategy_pool() -> pd.DataFrame:
    return pd.DataFrame([item for item in FIXED_ETF_POOL if item["code"] not in set(DEFAULT_BASELINE_DROP_CODES)])


def load_default_strategy_backtest_pool() -> pd.DataFrame:
    base_pool = load_default_strategy_pool()
    extra_rows = [STRESS_BOND_ETF, *IDLE_CASH_PARK_ETFS]
    return pd.concat([base_pool, pd.DataFrame(extra_rows)], ignore_index=True)
