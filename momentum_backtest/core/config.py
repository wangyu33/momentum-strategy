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
DEFAULT_STRATEGY_NAME = "threshold_hysteresis_macd_zero_boost_volcap22_policybond_c3"
DEFAULT_ABSOLUTE_MOMENTUM_THRESHOLD = 0.05
# 风险池退出滞回阈值：新进风险池仍需 > 5%，已持风险资产时跌破 2% 才退回防守池。
# 设成与 DEFAULT_ABSOLUTE_MOMENTUM_THRESHOLD 相同即关闭滞回带。
DEFAULT_ABSOLUTE_MOMENTUM_EXIT_THRESHOLD = 0.02
DEFAULT_WEAK_TREND_DEFENSIVE_WEIGHT = 1.00
DEFAULT_DUAL_CASH_EXIT_THRESHOLD = 0.0
# 同标的微调仓死区：C3 审计证实该层在 M1 下已冗余（去后 MDD 更优、积分更低、夏普持平），故关闭。
DEFAULT_SAME_ASSET_REBALANCE_DEADBAND = 0.0
# 布林带过热压仓分两层，各自独立开关：值 >= 1.0 表示该层关闭。
# 普通层（cap）实测为纯负贡献：开启时以 0.50pp CAGR 换取 0.11pp 回撤，性价比差，故关闭。
DEFAULT_BOLL_HOT_CAP = 1.00
DEFAULT_BOLL_HOT_BANDWIDTH_PCT = 0.80
# 极热层清仓（0.00）：实测极热触发日标的年化均值约 -22.6%，0.30->0.10->0.00 在年化、回撤、夏普和回撤积分上单调改善。
DEFAULT_BOLL_EXTREME_HOT_CAP = 0.00
DEFAULT_BOLL_EXTREME_HOT_BANDWIDTH_PCT = 0.90
DEFAULT_ASSET_PERCENTILE_CAP_CODES = ["159985"]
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
DEFAULT_STRESS_BOND_CODE = "511260"
DEFAULT_BASELINE_DROP_CODES = ["511580", "513650", "512890"]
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
# 日线 MACD(12,26,9) 零轴分级门控 + 单标的 22% 尾波上限 + 金叉冷静夏普 75% 接棒再配置（C3+B2+D6）：
# 水上死叉（DIF > 0 且 DIF <= DEA）减半（x0.5），水下死叉（DIF <= 0 且 DIF <= DEA）直接清零（x0.0），叠加 22% 尾波反波压仓；
# 若池内存在 MACD 金叉、站上年线、mom25 > 2% 且波动率 < 22% 的低波标的，按 mom25/vol20 转投释放仓位并在主标的死叉时额外转出其剩余仓位的 50%（形成 75% 接棒），否则停泊政金债券 ETF。
DEFAULT_MACD_GATE_ENABLED = True
DEFAULT_MACD_FAST_SPAN = 12
DEFAULT_MACD_SLOW_SPAN = 26
DEFAULT_MACD_SIGNAL_SPAN = 9
DEFAULT_MACD_DEATH_CROSS_SCALE = 0.50
DEFAULT_MACD_UNDERWATER_DEATH_CROSS_SCALE = 0.00
DEFAULT_ASSET_VOL_CAP_ENABLED = True
DEFAULT_ASSET_VOL_CAP_WINDOW = 20
DEFAULT_ASSET_VOL_CAP_TARGET = 0.22
DEFAULT_ASSET_VOL_CAP_FLOOR = 0.30
DEFAULT_ASSET_VOL_CAP_REDEPLOY_ENABLED = True
DEFAULT_ASSET_VOL_CAP_REDEPLOY_MOM_CUT = 0.02
DEFAULT_ASSET_VOL_CAP_REDEPLOY_MA_WINDOW = 250
DEFAULT_ASSET_VOL_CAP_REDEPLOY_RANK = "sharpe"
DEFAULT_ASSET_VOL_CAP_REDEPLOY_REQUIRE_MACD = True
DEFAULT_ASSET_VOL_CAP_REDEPLOY_DEAD_BOOST = 0.50
# 闲置现金真实 T+0 场内债基/货基停泊：剩余闲置现金 > 15% 时优先停泊政金债券 ETF（511520），上市前由城投债（511220）-> 银华日利（511880）接力；场内免佣按单边 1bp 计。
DEFAULT_IDLE_CASH_PARK_ENABLED = True
DEFAULT_IDLE_CASH_PARK_MIN_WEIGHT = 0.15
DEFAULT_IDLE_CASH_PRIMARY_CODE = "511520"
DEFAULT_IDLE_CASH_FALLBACK_CODE = "511220"
DEFAULT_IDLE_CASH_PARK_CHAIN = ["511520", "511220", "511880"]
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
    {"theme": "政金债券ETF", "code": "511520", "name": "政金债券ETF", "sina_symbol": "sh511520"},
    {"theme": "城投债ETF", "code": "511220", "name": "城投债ETF", "sina_symbol": "sh511220"},
    {"theme": "银华日利", "code": "511880", "name": "银华日利", "sina_symbol": "sh511880"},
]
IDLE_CASH_PARK_CODES = [item["code"] for item in IDLE_CASH_PARK_ETFS]
NON_REDEPLOY_BOND_CODES = [DEFAULT_STRESS_BOND_CODE, *IDLE_CASH_PARK_CODES]

# 注意：513650（标普500ETF）、511580（政金ETF）与 512890（红利低波ETF）位于 DEFAULT_BASELINE_DROP_CODES，
# 数据层不会加载它们，因此不要写进下面两个分组（写进去也不会生效，只会误导调参）。
RISK_CODES = ["510300", "159949", "159954", "159941", "513880"]
if DEFAULT_RISK_POOL_INCLUDE_TREASURY:
    RISK_CODES = RISK_CODES + [DEFAULT_STRESS_BOND_CODE]
DEFENSIVE_CODES = ["518880", "159985"]


def load_default_strategy_pool() -> pd.DataFrame:
    return pd.DataFrame([item for item in FIXED_ETF_POOL if item["code"] not in set(DEFAULT_BASELINE_DROP_CODES)])


def load_default_strategy_backtest_pool() -> pd.DataFrame:
    base_pool = load_default_strategy_pool()
    extra_rows = [STRESS_BOND_ETF, *IDLE_CASH_PARK_ETFS]
    return pd.concat([base_pool, pd.DataFrame(extra_rows)], ignore_index=True)
