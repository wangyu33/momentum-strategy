# 纯 ETF 跨资产动量轮动策略（`momentum_backtest`）

本项目是完全独立的纯场内 ETF 动量轮动工程（与 `value_strategy/` 零耦合），只保留正式链路：**正式回测**、**每日飞书通知**、**盘后动量榜单**与**本地桌面端**。

- 历史实验思路、9 代基线演进路径、反过拟合审计与已证伪清单见：[RESEARCH_LOG.md](RESEARCH_LOG.md)。

## 当前正式基线与核心指标

- 策略标识：`threshold_hysteresis_macd_zero_boost_volcap22_policybond_c3`（`C3+B2+D6`: 8 层逻辑、11 只 ETF，水下死叉清零 + 金叉 75% 接棒）
- 回测区间：`2012-05-28` 至 `2026-12-17`（固定从 `2012-01-01` 起全历史裸重算，无历史锚点）
- 交易成本：主轮动 ETF 单边 `5bp`（佣金 `3bp` + 滑点 `2bp`）；T+0 场内免佣闲置停泊债基/货基（`511520` / `511220` / `511880`）按单边 `1bp` 冲击成本计

| 指标 | 当前正式基线 (`C3+B2+D6`) | 上一正式版 (`C3`, 截至 `2026-12-17`) | 变化 |
|---|---:|---:|---:|
| 期末净值 | **`45.3349`** | `43.7150` | **`+1.6199`** |
| 年化收益 (CAGR) | **`29.96%`** | `29.64%` | **`+0.32pp`** |
| 年化波动率 | `15.72%` | `15.67%` | `+0.05pp` |
| 日收益夏普 (`CAGR/Vol`) | **`1.806` (`1.905`)** | `1.796` (`1.892`) | **`+0.010` (`+0.013`)** |
| 最大回撤 (MDD) | **`-11.76%`** | `-13.16%` | **`+1.40pp`** |
| 全期累计回撤积分 | **`105.65`** | `106.89` | **`-1.24`** |
| 有交易天数 / 动作数 | **`1649` / `3590`** | `1675` / `3652` | 交易略降 |
| 最新目标组合 (`2026-12-17`) | **`511520 100%`** | `511520 56% + 159985 44%` | 豆粕水下死叉清零，100% 停泊政金债 |

## 资产池分工（11 只实盘场内 ETF）

- **风险池（6 只）**：`510300` 沪深300、`159949` 创业板50、`159954` H股、`159941` 纳指、`513880` 日经225、`511260` 十年国债（温度计角色）
- **防守池（2 只，纯非权益避险）**：`518880` 黄金、`159985` 豆粕（剔除带 A 股贝塔的 `512890` 红利低波）
- **闲置现金停泊层（3 只，仅承接闲置现金，不参与选股）**：`511520` 政金债券 ETF（实盘首选，2022-10 起）、`511220` 城投债 ETF（2014-12 至 2022-10 接力）、`511880` 银华日利（2014-12 前兜底）

## 8 层核心策略逻辑（`core/strategy.py`）

1. **质量动量排序**：以 `25` 日动量为基底，扣除短期加速冲高惩罚：`质量分 = mom25 - 0.85 * max(ret5 - mom25 / 5, 0)`，风险池与防守池各自选出第 1 名。
2. **滞回双池切换（进 `5%` / 出 `2%`）**：未持风险资产时，风险池第一名动量 `> 5%` 才满仓进风险池；已持风险资产时，跌破 `<= 2%` 才退回防守池；双池同时 `<= 0` 则空仓。
3. **豆粕高分位压仓清零**：针对 `159985` 豆粕，自身 3 年动量分位在 `90%-95%` 线性降仓至 `0%`，`>= 95%` 直接清零（防商品尾部急杀）。
4. **布林极热清仓**：关闭普通过热层（`1.00`）；价格触及 20 日布林上轨且 120 日带宽分位 `>= 90%` 时直接清仓至 `0%`。
5. **250 日年线减半**：主标的收盘价跌破自身 `250` 日均线时，当日目标仓位乘以 `0.5`。
6. **日线 MACD(12,26,9) 零轴分级门控 + 22% 尾波上限 + 金叉冷静 75% 接棒再配置**：主标的日线 `MACD(12,26,9)` 发生**水上死叉（`DIF > 0` 且 `DIF <= DEA`）** 时减半（`x0.5`），发生**水下死叉（`DIF <= 0` 且 `DIF <= DEA`）** 时直接清零（`x0.0`）；叠加近 20 日年化波动率 `> 22%` 时的 `clip(22% / vol20, 0.30, 1.0)` 尾波压降。若池内（不含债基/货基）存在未持有、站上年线、`mom25 > 2%`、`vol20 < 22%` 且处于 **MACD 金叉（`DIF > DEA`）** 的低波标的，则按 **`mom25 / vol20`** 选出最强者转投释放仓位，并在主标的死叉时额外将旧主标的剩余仓位的 `50%` 转给新标的（形成 `75%` 接棒 / `25%` 观察仓）；否则释放仓位自动交由第 8 层停泊政金债。
7. **牛市闲置现金恐慌抄底**：仅动用闲置现金（上限 `50%`），当权益风险池中存在站稳 `MA250` 且突发急杀（`RSI(4) < 15` 且 5 日跌幅 `< -6%`）的标的时短线接反弹，站回 `MA5` 或满 6 日离场。
8. **闲置现金真实 T+0 停泊**：上述步骤后若剩余闲置现金 `> 15%`，按 `511520` 政金债券 ETF -> `511220` 城投债 ETF -> `511880` 银华日利 接力停泊（当前实盘直接停泊 `511520`）。

## 目录结构

```text
momentum_backtest/
├── core/
│   ├── config.py          # 正式常量、9 层策略参数与资产池配置
│   ├── io.py              # 原子落盘、交易日历与代码标准化
│   ├── data.py            # 新浪复权历史价、分红总收益、拆分修复与实时价拼接
│   ├── validation.py      # 价格断点检测（输出 price_validation_issues.csv）
│   ├── signals.py         # 质量动量分、滞回双池信号与动量历史分位
│   ├── proxy.py           # 上证/深证成交额与市场广度代理（供监控热度卡片）
│   ├── backtest.py        # 权重回测引擎、分标的交易成本、绩效与回撤积分统计
│   ├── strategy.py        # 正式 9 层策略主链（run_default_strategy）
│   └── reporting.py       # output/core 与 output/analysis 产物落盘与绘图
├── run_backtest.py        # 正式全历史回测入口
├── daily_monitor.py       # ETF 每日巡检与飞书双卡片推送入口（市场热度 + 交易回撤）
├── daily_momentum_board.py# 盘后候选池动量榜单推送入口
├── monitor_pipeline.py    # 监控行情面板拼接与策略运行编排
├── monitor_snapshot.py    # 盘中净值估算、停牌保护与建仓风险评分
├── monitor_snapshot_builders.py # 持仓/交易变动与历史同类区间统计装配
├── monitor_render.py      # 文本与飞书交互卡片渲染
├── monitor_delivery.py    # 飞书 Webhook / 直连发送、重试与幂等去重状态
├── desktop_app.py         # macOS 本地桌面控制台
├── test_suspension_guard.py # 停牌/0 价污染防线单元测试（19 项）
└── output/
    ├── core/              # selected_etfs.csv / prices.csv / backtest_nav.csv / trades.csv / 图表
    ├── analysis/          # 收益贡献、回撤区间与调研报告
    └── monitor/           # daily_monitor_state.json / 运行日志 / 交易日历缓存
```

## 常用命令

```bash
# 1. 运行正式全历史回测并刷新 output/core/
PYTHONPATH=.tools/python_packages python3 momentum_backtest/run_backtest.py

# 2. 每日通知：仅打印排查（不发送、不改状态）
PYTHONPATH=.tools/python_packages python3 momentum_backtest/daily_monitor.py --dry-run

# 3. 每日通知：预览发送（发送飞书但不改写去重状态）
PYTHONPATH=.tools/python_packages python3 momentum_backtest/daily_monitor.py --preview-send

# 4. 每日通知：正式强制补发（仅 Webhook）
PYTHONPATH=.tools/python_packages python3 momentum_backtest/daily_monitor.py --force --disable-direct-feishu

# 5. 盘后动量榜单预览发送
PYTHONPATH=.tools/python_packages python3 momentum_backtest/daily_momentum_board.py --preview-send

# 6. 启动本地桌面控制台
bash scripts/open_momentum_desktop.command
```

## 改动后最小验收流程

```bash
# 1. 全量语法编译检查
PYTHONPYCACHEPREFIX=.pycache python3 -m py_compile momentum_backtest/core/*.py momentum_backtest/*.py

# 2. 停牌与脏数据防线单测（应通过 19/19）
PYTHONPATH=".:.tools/python_packages" python3 momentum_backtest/test_suspension_guard.py

# 3. 重跑正式回测并核对期末净值、年化、MDD、回撤积分与 price_validation_issues.csv
PYTHONPATH=.tools/python_packages python3 momentum_backtest/run_backtest.py
```

## 执行与风控边界提示

- **停牌防线**：盘中实时接口返回 `0` 或缺失价的 ETF 会自动剔除并回退至最近确认收盘价，不会导致净值或回撤归零异常。
- **T+0 与 T+1 边界**：`C3+B2+D6` 在 `5bp`（年化 `29.96%` / `MDD -11.76%` / `Calmar 2.55` / `Sh 1.806`）、`10bp`（`Sh 1.613`）与 `5bp T+1`（年化 `20.89%` / `Sh 1.291`）下均优于 `C3` 与 `M1`；仅第 7 层牛市恐慌抄底腿依赖次日急反弹，适合尾盘（如 `14:50`）当日执行。
- **跨引擎与样本外验证**：`B2+D6` 在 7 套不同底层引擎上实现日夏普 `6/7` 胜（平均 `+0.027`）与 T+1 夏普 **`7/7` 全胜**（平均 `+0.017`），9/21 后真样本外回撤进一步收窄至 **`-4.00%`**（`2023-06` 至今近 3.5 年年化 `49.38%` / MDD `-9.38%` / 夏普 `2.371`）。
