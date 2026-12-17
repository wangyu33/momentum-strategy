"""价值投资策略回测 —— 全局配置。

数据约定
--------
- 价格有两套：`close_raw`（不复权，用于计算 PE/PB/市值/股息率）
  与 `close_hfq`（后复权，用于计算收益率）。混用会得出错误的估值。
- 财务数据为季度频率，按「报告期 + 法定披露截止日」映射到生效日，
  避免把尚未公告的财报用于选股（未来函数）。
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------- 路径

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "output" / "data"
FACTOR_DIR = ROOT / "output" / "factor"
REPORT_DIR = ROOT / "output" / "report"
MONITOR_DIR = ROOT / "output" / "monitor"
TRADE_CALENDAR_CACHE = MONITOR_DIR / "trade_calendar_cache.csv"
for _d in (DATA_DIR, FACTOR_DIR, REPORT_DIR, MONITOR_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- 股票池

# 中证800 = 沪深300 + 中证500，覆盖 A 股大中盘，流动性足够，
# 且能规避全 A 池里大量微盘股带来的不可交易问题。
POOL_INDEX_CODES = ("000300", "000905")
POOL_NAME = "中证800"

# 需要剔除的板块前缀（北交所流动性差、科创/创业部分个股亏损无 PE 意义）
EXCLUDE_PREFIXES = ("4", "8", "688")

# ---------------------------------------------------------------- 时间

START_DATE = "2008-05-01"      # 回测起点：新会计准则后财务数据质量较稳定
END_DATE = None                # None = 到最新
# 新浪财务接口在起始年份早于该股数据起点时会整体返回空表，故按序回退重试
FINANCE_START_YEARS = (2006, 2008, 2010, 2012, 2014, 2016, 2018)

# ---------------------------------------------------------------- 财报公告滞后

# A 股法定披露截止日：一季报 4/30、半年报 8/31、三季报 10/31、年报 4/30。
# 这里按「报告期所在月份 + 截止日」映射到生效日，生效日当天起该期财报可用。
REPORT_EFFECTIVE_LAG = {
    3: (5, 1),     # Q1  -> 05-01
    6: (9, 1),     # 半年 -> 09-01
    9: (11, 1),    # Q3  -> 11-01
    12: (5, 1),    # 年报 -> 次年 05-01
}
REPORT_EFFECTIVE_YEAR_OFFSET = {3: 0, 6: 0, 9: 0, 12: 1}

# ---------------------------------------------------------------- 回测

DEFAULT_REBALANCE_MONTH = 5        # 每年 5 月调仓（年报+一季报落地后）
DEFAULT_REBALANCE_DAY = 1
DEFAULT_TOP_N = 30                 # 持仓只数
DEFAULT_MAX_WEIGHT = 0.10          # 单只上限，避免等权组合过度集中

BUY_COST_RATE = 0.0015             # 买入：佣金 + 冲击
SELL_COST_RATE = 0.0020            # 卖出：佣金 + 印花税 + 冲击

BENCHMARK_SYMBOL = "sh000300"      # 沪深300
BENCHMARK_NAME = "沪深300"

INITIAL_NAV = 1.0

# ---------------------------------------------------------------- 下载

MAX_WORKERS = 6                    # 并发下载线程数
DOWNLOAD_RETRY = 3
