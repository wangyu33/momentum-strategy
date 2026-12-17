# 量化策略仓库总览

本仓库包含**两个完全独立、零代码耦合的策略项目**，各自维护自己的数据缓存、回测引擎、飞书通知、状态文件与定时任务：

| 项目目录 | 策略定位 | 核心标的池 | 调仓频率 | 正式核心指标（截至 `2026-12-17`） | 详细文档 |
|---|---|---|---|---|---|
| `momentum_backtest/` | **纯 ETF 跨资产动量轮动** (`M1: D-MACD(x0.5)->金叉再配置(m>2%)`) | 9 只轮动 ETF + 3 只 T+0 闲置停泊债基/货基 | 日频信号（含死区与滞回） | 年化 `29.00%` / MDD `-13.41%` / 日夏普 `1.766`（`CAGR/Vol 1.854`）/ 净值 `40.71` | [README](momentum_backtest/README.md) / [迭代研究日志](momentum_backtest/RESEARCH_LOG.md) |
| `value_strategy/` | **A 股三合一超预期纯股票** (`SUR + SUE + 低换手 M20`) | 中证 800（剔北交所/科创，约 639 只） | 每月第 1 个交易日（T+1 收盘成交） | 年化 `25.32%` / MDD `-39.04%` / 夏普 `1.15` / 净值 `26.69` | [value_strategy/README.md](value_strategy/README.md) |

## 项目边界与目录结构

```text
momentum-strategy/
├── momentum_backtest/          # 项目 1：纯 ETF 动量策略（独立回测、每日通知、动量榜、桌面端）
│   ├── core/                   # 策略核心（config / data / signals / backtest / strategy / proxy / reporting）
│   ├── output/                 # core 产物、analysis 图表、monitor 状态与日志
│   ├── run_backtest.py         # 正式全历史回测入口
│   ├── daily_monitor.py        # ETF 每日通知入口（盘中/收盘飞书卡片）
│   ├── daily_momentum_board.py # ETF 动量榜单推送入口
│   └── README.md
├── value_strategy/             # 项目 2：A 股纯股票三合一策略（独立回测、月初增量更新、变动通知）
│   ├── core/                   # 策略核心（config / data / factors / strategies / backtest / feishu / io）
│   ├── output/                 # data 缓存、report 报告、monitor 状态与日志
│   ├── run_backtest.py         # 全策略回测对比入口
│   ├── refresh_incremental.py  # 中证 800 月初自动增量刷新 + 变动触发通知
│   ├── stock_monitor.py        # 三合一 M20 独立巡检与持仓变动飞书通知入口
│   └── README.md
└── scripts/                    # 本机快捷命令与 macOS launchd 安装脚本
```

两个项目之间**无任何跨目录代码 import**，也**不共用状态文件或日志目录**。

## 常用命令速查

**项目 1：纯 ETF 动量策略（`momentum_backtest/`）**

```bash
# 全历史正式回测（固定从 2012-01-01 裸重算至最新确认交易日）
PYTHONPATH=.tools/python_packages python3 momentum_backtest/run_backtest.py

# ETF 每日通知预览（不改写去重状态） / 正式补发
PYTHONPATH=.tools/python_packages python3 momentum_backtest/daily_monitor.py --preview-send
PYTHONPATH=.tools/python_packages python3 momentum_backtest/daily_monitor.py --force --disable-direct-feishu

# ETF 动量榜单预览
PYTHONPATH=.tools/python_packages python3 momentum_backtest/daily_momentum_board.py --preview-send
```

**项目 2：A 股三合一纯股票策略（`value_strategy/`）**

```bash
# 仅查看最新 20 只持仓与回测摘要（不发送通知）
python3 value_strategy/stock_monitor.py --dry-run

# 预览发送 A 股三合一 M20 飞书卡片（不改写状态）
python3 value_strategy/stock_monitor.py --preview-send

# 手动触发中证 800 增量刷新 + 持仓变动自动通知
./scripts/refresh_stock_surprise_monthly.command --force

# 安装/重装月初自动增量刷新定时任务（launchd: 每月 1-10 日 15:20，仅首个交易日执行一次）
./scripts/install_stock_surprise_monthly_launchd.sh
```
