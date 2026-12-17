# ETF Momentum Backtest

这个目录现在只保留正式链路：

- 正式回测
- 每日通知
- 动量榜单

如果只关心当前正式版本，只看下面 3 个入口：

- `run_backtest.py`
- `daily_monitor.py`
- `daily_momentum_board.py`

## 正式架构

正式实现已经收口到 `core/`，当前分成 8 层：

- `core/config.py`
  正式常量、资产池定义、输出目录定义

- `core/io.py`
  原子写文件、交易日历、代码标准化、通用 I/O

- `core/data.py`
  ETF 历史价格加载、现金分红总收益复权、实时价格拼接、正式价格缓存读取

- `core/validation.py`
  正式价格校验
  当前会输出 `output/core/price_validation_issues.csv`
  用来显式检查拆分/断点类异常；已知的拆分类断点会先本地回补复权，再把剩余异常写出来

- `core/signals.py`
  动量、质量分数、确认筛选、top2 接近压仓等信号层逻辑

- `core/proxy.py`
  大盘量能代理、市场广度代理、HS300 regime 过滤

- `core/backtest.py`
  权重回测、收益链重算、交易流水、绩效汇总

- `core/strategy.py`
  正式基线主链
  当前正式策略的 core-satellite、弱量能保护、过热压仓、弱市切债都在这一层

当前状态下：

- `run_backtest.py` 是正式最小 wrapper
- 正式实现只来自 `core/`
- 旧研究脚本已经移除，不再作为正式依赖
- 当前正式口径以仓库内这套实现和 `output/core/backtest_nav.csv` 为准
- 正式回测现在不再使用历史锚点
  - 固定起点：`2012-01-01`
  - 固定终点：最新确认交易日
  - 结果全部按当前代码、当前参数、当前价格口径全历史裸重算

## 当前正式指标

最近一次正式回测结果：

- 截至 `2026-12-16`
- 策略标识：`threshold_hysteresis_volcap22_credit`（`V2+Credit`）
- 期末净值：`41.5137`
- 年化收益：`29.1823%`
- 年化波动：`17.4420%`
- 夏普比率（`rf=0`）：CAGR/Vol `1.6731` / 日收益夏普 `1.6094`
- 最大回撤：`-16.4575%`
- 最大回撤区间积分：`19.5705`
- 全期累计回撤积分：`137.8396`
- 交易动作数：`1744`（有交易的天数 `729`，含闲置现金债基/货基停泊）
- 最新目标组合：`512890 红利低波ETF 100%`

这个数值不是 README 手填口径，而是每次改正式链路后都要重新跑 `run_backtest.py` 校验的结果。

## 当前口径与已知限制

当前这套正式口径现在是“固定起止日期的全历史裸重算”版本。

- 回测起点固定为 `2012-01-01`
- 回测终点固定为最新确认交易日
- 参数、代码、价格处理方式只要变化，整条历史 `nav` 都会跟着重跑

- `price_validation_issues.csv` 现在是“已知拆分型断点先修，再把剩余异常显式暴露”
  - 像 `159941` 这种接近整数拆分因子的跳变，会在正式价格链里先做本地 back-adjust
  - 不能识别成拆分的异常 gap，仍然会继续保留在报告里，避免静默污染回测

- `slope_085` 的收益贡献集中在 2019-2021，最近两年是负贡献
  - 分年差（接入后 - 接入前）：2018 `+4.14pp`、2019 `+6.46pp`、2020 `+17.16pp`、2021 `+14.11pp`
  - 但 2024 `-9.80pp`、2025 `-13.75pp`
  - 全期 `+1.67pp` 是两个相反方向的大数相减，不等于「每年都多赚 1.67pp」

- Boll 解耦（关普通层 + 极热层 `0.4225 -> 0.30`）的收益同样集中
  - 分年差：2019 `+2.43pp`、2020 `+5.43pp`、2025 `+4.71pp`、2026 `+1.29pp`
  - 2014-2016 是小幅负贡献（`-0.33` / `-0.55` / `-0.84pp`）
  - 全期 `+0.63pp` 年化、`+0.88pp` 回撤改善，但最大回撤区间积分略升 `+0.10`
  - 成本敏感性上候选在各档成本下都优于旧基线，分段上 2019 年后更优、2012-2018 略差

- 2026-12-16 基线升级为「滞回双池（进 5% / 出 2%）+ 同标的 15% 微调仓死区」
  - 相比旧基线（单阈值 5%/5%、无死区），截至 `2026-12-16` 全期年化由 `24.13%` 升至 `27.38%`（`+3.25pp`），年化换手由 `69.8x` 降至 `52.9x`（`-24%`），调仓日由 `790` 天降至 `584` 天
  - 在更严格的 `10bp` 单边成本下年化 `24.05%`（旧基线 `19.86%`），在 `T+1` 延迟成交下年化 `19.09%`（旧基线 `15.09%`）；2017-2026 十年滚动样本外走查在 `10bp` 下 `8/10` 年跑赢旧基线
  - 代价：T+0 最大回撤略增 `+0.96pp`（`-16.57% -> -17.53%`），且最深回撤点转移到耗时更长的单轮，导致最差回撤区间积分由 `5.75` 升至 `22.73`（全期累计回撤积分由 `175.7` 升至 `189.1`）

- 2026-12-16 帕累托升级为 D2（「布林极热清仓 0% + 闲置现金牛市恐慌抄底」）
  - 相比滞回基线，全期年化由 `27.38%` 升至 `28.75%`（`+1.37pp`），最大回撤由 `-17.53%` 改善至 `-17.37%`，全期累计回撤积分由 `189.07` 降至 `173.08`（`-16.0`），日收益夏普由 `1.331` 升至 `1.380`；三个大历史时代（2012-18 / 2019-23 / 2024-26）夏普全面提升，10bp 年化由 `24.05%` 升至 `25.26%`
  - 执行边界：布林极热清仓在 T+0 与 T+1 下均优于旧值；但牛市恐慌抄底腿依赖次日急反弹，适合尾盘（如 14:50）当日执行，若延迟至 T+1 收盘成交则该腿失去超额

- 2026-12-17 帕累托升级为 `V2+Credit`（`threshold_hysteresis_volcap22_credit`：「单标的 22% 尾波上限 + 冷静趋势再配置 + 高分位清零 + 闲置现金停泊城投债/银华日利」）
  - 相比 D2（`28.75% / -17.37% / 夏普 1.380 / 积分 173.08`），全期年化升至 `29.18%`（`+0.44pp`），最大回撤改善至 `-16.46%`（`+0.91pp`），年化波动率由 `20.51%` 降至 `17.44%`（`-3.07pp`），日收益夏普跃升至 `1.609`（`CAGR/Vol 1.673`），全期累计回撤积分由 `173.08` 骤降至 `137.84`（`-35.24`，`-20.4%`），最差回撤区间积分由 `22.80` 降至 `19.57`
  - 成本与延迟口径：权益/商品主轮动标的维持单边 `5bp`（`fee 3bp + slippage 2bp`）；T+0 场内免佣债基/货基（`511220 城投债ETF`、`511880 银华日利`）按单边 `1bp` 冲击成本计。在 `10bp` 高成本（年化 `25.76%` / 夏普 `1.453`）与 `5bp T+1` 延迟成交（年化 `19.14%` / 夏普 `1.117`）下均大幅领先 D2
  - 反过拟合验证：将该尾波上限与冷静趋势再配置机制独立叠加到 7 套不同引擎（`D2`、无抄底、纯 `raw`、`LB=20/22/28/30`），7/7 全部提升夏普 `+0.15 ~ +0.20` 且压降回撤积分 `-24 ~ -45` 点；2017-2026 十年严格滚动样本外走查在 2018-2026 连续 9 年稳定选中 `22%`（OOS 5bp 夏普 `1.750` vs `1.497`，T+1 MDD `-18.94%` vs `-24.02%`）；2015-2026 连续 `12/12` 个完整年度的回撤积分全部低于 D2

- 当前没有把 walk-forward / 样本外验证并入正式链路
  - 这次重构重点是先把正式实现收口、把历史研究残留清理掉
  - 参数稳健性验证仍然需要后续单独补建设计

所以现在的仓库状态可以概括成：

- 正式代码结构已经大幅收口
- 正式产物和通知链路已经只依赖核心模块
- 正式收益口径已经改成当前代码全历史裸重算
- 数据断点检测和已知拆分类自动修复都已经并入正式链路

## 正式命令

正式回测：

```bash
PYTHONPATH=.tools/python_packages python3 momentum_backtest/run_backtest.py
```

默认会从 `2012-01-01` 起，重算到最新确认交易日。

每日通知预览发送：

```bash
PYTHONPATH=.tools/python_packages python3 momentum_backtest/daily_monitor.py --preview-send
```

动量榜单预览发送：

```bash
PYTHONPATH=.tools/python_packages python3 momentum_backtest/daily_momentum_board.py --preview-send
```

桌面版入口：

```bash
bash scripts/open_momentum_desktop.command
```

Mac 上也可以直接双击 `scripts/open_momentum_desktop.command` 启动本地桌面窗口。

## 正式输出

正式结果统一写到：

- `output/core/`
- `output/analysis/`
- `output/monitor/`

其中最重要的是：

- `output/core/selected_etfs.csv`
- `output/core/prices.csv`
- `output/core/backtest_nav.csv`
- `output/core/trades.csv`
- `output/core/price_validation_issues.csv`

## 当前正式基线

当前正式策略标识：

`threshold_hysteresis_volcap22_credit`

可以把它理解成 9 层：

1. 风险池 / 防守池主选
   - 基数值是 `25` 日原始动量
   - 排名用的是质量分：`质量分 = 原始动量 - 斜率惩罚 × 超额斜率`
     - 超额斜率 = `max(近 5 日涨幅 - 25 日涨幅 / 5, 0)`
     - `DEFAULT_SIGNAL_SLOPE_PENALTY = 0.85`
     - 含义：惩罚「近 5 日涨幅明显快于 25 日均速」的加速冲高标的，等于不追短期急拉
   - 开关：`DEFAULT_SIGNAL_QUALITY_METHOD`
     - `slope`：启用斜率惩罚（当前默认，即 README 里一直写的 `slope_085`）
     - `raw`：关闭惩罚，等价于纯原始动量排名
   - 风险池和防守池各自选出 1 个主信号
   - 风险池默认额外纳入 `511260 十年国债ETF`（`DEFAULT_RISK_POOL_INCLUDE_TREASURY`），
     它波动极低、几乎不可能赢过 `5%` 绝对门槛，作用是「空仓温度计」而非实际持仓
   - 分组里不要写 `513650` / `511580`：这两只在 `DEFAULT_BASELINE_DROP_CODES` 中，
     数据层不会加载，写进分组也不会生效

2. dual momentum 滞回仓位框架（进 `5%` / 出 `2%`）
   - 入口阈值 `DEFAULT_ABSOLUTE_MOMENTUM_THRESHOLD = 0.05`，退出滞回阈值 `DEFAULT_ABSOLUTE_MOMENTUM_EXIT_THRESHOLD = 0.02`
   - 当前未持有风险资产时：风险池最强主信号 `> 5%` 才满仓切入风险资产
   - 当前已持有风险资产时：风险池最强主信号保持 `> 2%` 则继续持有风险池第一名；跌破 `<= 2%` 才退回防守池
   - 风险池与防守池最强主信号同时 `<= 0`：空仓持现金；否则风险池未达阈值且 `> 0` 时切到防守池（`100%`），风险池 `<= 0` 且防守池 `> 0` 时满仓防守池

3. 标的高分位压仓
   - 当前默认只对 `159985 豆粕ETF` 和 `512890 红利低波ETF` 生效
   - 标的自身 25 日动量历史分位在 `90%-95%`：总仓位线性从 `100%` 降到 `0%`
   - 分位 `>= 95%`：直接清仓至 `0%`（`MID_CAP = HIGH_CAP = EXTREME_CAP = 0.00`，避免在极热尾部留残仓吃回撤）

4. Boll 过热压仓（两层独立开关，`>= 1.0` 即关闭该层）
   - 触发前提：当前持仓价格触及 20 日布林上轨
   - 普通层（`DEFAULT_BOLL_HOT_CAP`，当前 `1.00` = 关闭）
     - 布林带宽 120 日百分位 `>= 80%` 时，仓位上限压到 `80%`
     - 实测纯负贡献：开启时用 `0.50pp` 年化换 `0.11pp` 回撤，性价比太差，故关闭
   - 极热层（`DEFAULT_BOLL_EXTREME_HOT_CAP`，当前 `0.00`）
     - 布林带宽 120 日百分位 `>= 90%` 时，直接清仓至 `0%`
     - 实测极热触发日标的年化均值约 `-22.6%`，`0.30 -> 0.10 -> 0.00` 在年化、最大回撤、夏普与历史回撤积分上单调改善
   - 两层解耦前，`cap >= 1.0` 会被前置短路连带关掉极热层，两层无法独立配置
   - 解耦也顺带修掉了「极热层被普通层门槛嵌套」：旧实现里总仓位 `<= cap` 时极热层同样不生效
     在旧默认参数下只多 `2` 个触发日、期末净值 `+0.0175`，可忽略

5. 持仓标的均线趋势减仓
   - 当前持仓标的收盘价跌破自身 `250` 日均线：当日目标仓位乘以 `0.5`
   - 参数为 `DEFAULT_MA_TREND_WINDOW` / `DEFAULT_MA_TREND_CUT`，`window<=0` 或 `cut>=1` 即关闭
   - 只改仓位、不改选股，触发日记录在 `backtest_nav.csv` 的 `ma_trend_triggered` 列

6. 单标的尾波上限 + 冷静趋势再配置（Moreira-Muir Volatility-Managed Barbell）
   - 开关 `DEFAULT_ASSET_VOL_CAP_ENABLED = True`，窗口 `20` 个交易日，年化波动率上限 `DEFAULT_ASSET_VOL_CAP_TARGET = 0.22`，缩放下限 `DEFAULT_ASSET_VOL_CAP_FLOOR = 0.30`
   - 当持仓标的近 20 日年化实现波动率 `<= 22%` 时保持原仓位不稀释；超过 `22%` 时按 `clip(22% / vol20, 0.30, 1.0)` 压缩单标的仓位
   - 被释放出的仓位若池内（不含债基/货基）存在「当前未持有、收盘价站上 `250` 日均线、25 日动量 `> 5%`、且自身 20 日年化波动率 `< 22%`」的标的，则转投其中 25 日动量最强的一只
   - 状态记录在 `backtest_nav.csv` 的 `vol_cap_triggered`、`vol_cap_scale`、`calm_redeploy_code` 列

7. 同标的微调仓死区
   - 参数为 `DEFAULT_SAME_ASSET_REBALANCE_DEADBAND = 0.15`（设为 `<= 0` 即关闭）
   - 当主信号标的未切换、且单日目标仓位绝对变动 `< 15%` 时，沿用前一日目标仓位，过滤标的高分位线性压仓产生的碎单
   - 不拦截跨标的切换、入场或清仓；被拦截日期记录在 `backtest_nav.csv` 的 `rebalance_threshold_blocked` 列

8. 牛市闲置现金恐慌抄底（正交反转腿）
   - 开关 `DEFAULT_BULL_DIP_ENABLED = True`，上限 `DEFAULT_BULL_DIP_MAX_WEIGHT = 0.50`
   - 仅利用主策略留出的闲置现金（总仓位永不超过 `100%`，不改动主信号仓位）
   - 触发条件：宽基权益风险池（不含国债）中存在标的收盘价仍站稳 `250` 日均线之上，且短期突发急杀（`RSI(4) < 15` 且近 `5` 日跌幅 `< -6%`），选跌幅最深的一只短线接反弹
   - 退出条件：收盘站回 `5` 日均线或持有满 `6` 个交易日；触发记录在 `backtest_nav.csv` 的 `bull_dip_triggered` / `bull_dip_code` 列

9. 闲置现金真实 T+0 场内债基/货基停泊
   - 开关 `DEFAULT_IDLE_CASH_PARK_ENABLED = True`，阈值 `DEFAULT_IDLE_CASH_PARK_MIN_WEIGHT = 0.15`
   - 上述各层执行后若仍有剩余闲置现金 `> 15%`，自动停泊至 `511220 城投债ETF`（2014-12 上市前由 `511880 银华日利` 兜底）
   - `511220` 与 `511880` 仅用于闲置现金停泊，不参与风险池/防守池/冷静趋势/抄底选股；场内 T+0 免佣按单边 `1bp`（`DEFAULT_IDLE_CASH_ETF_COST_RATE = 0.0001`）计入成本，触发记录在 `idle_park_triggered` / `idle_park_code` 列

当前正式基线不包含：

- regime 双核
- 弱量能压仓
- top2 接近降仓
- stress bond 覆盖
- 其他标的的过热分位减仓 / RSI / KDJ / 跨标的换仓缓冲

## 数据完整性约束

这次重构明确把之前踩过的坑固化进正式链路：

- 现金分红不能忽略
  - 历史价格会走本地总收益复权

- 份额拆分/断点不能静默通过
  - 会额外生成 `price_validation_issues.csv`
  - 像 `159941` 这种接近整数拆分因子的大跳变，会先做本地 back-adjust，再把修复后仍残留的异常打出来

- 正式策略收益不能靠研究脚本“顺手拼出来”
  - 正式回测必须走 `core/strategy.py`

- 正式输出 schema 必须稳定
  - `daily_monitor.py` 和 `daily_momentum_board.py` 依赖的字段保持兼容

## 重构方法

这次重构不是简单“拆文件”，而是按可持续演进的思路收口：

1. 先保收益，再收结构
   - 正式策略先保持行为不变，再把实现迁到 `core/`
   - 每次只改一小段，再跑正式回测确认指标没有漂移

2. 用最小 wrapper 隔离入口
   - `run_backtest.py`
   - `daily_monitor.py`
   - `daily_momentum_board.py`
   这 3 个入口尽量只做参数解析和流程编排，不再承载策略细节

3. 用稳定接口替代跨脚本耦合
   - `core/strategy.py` 只负责正式策略
   - `core/data.py` 只负责价格链
   - `core/reporting.py` 只负责落盘和汇总
   这样后面扩展新变体时，可以新增旁路模块，而不是再去复制正式脚本

4. 先补观察点，再做大改
   - 价格链先加 `price_validation_issues.csv`
   - 正式结果先稳定输出 `selected_momentum_percentile`、`target_exposure`、`rebalance_threshold_blocked` 这些关键状态字段
   这样后续重构不只看终值，还能看内部状态是否漂移

## 外部参考

这次重构的做法主要参考下面几类方法：

- Martin Fowler 的 `Refactoring`
  - 强调用一系列小的、行为保持的变换来改结构，而不是一次性重写
  - 这里对应到本项目，就是每次收一个模块后都重新回测，而不是直接整体翻掉

- Martin Fowler / Trunk-Based Development 的 `Branch by Abstraction`
  - 大改动先在稳定入口后面引入新抽象层，再逐步把旧实现迁过去
  - 这里对应到本项目，就是先让 `run_backtest.py` / 通知入口继续稳定，再把正式逻辑收口到 `core/`

- Legacy code 的 `seam` / characterization 思路
  - 先把已有行为显式观察出来，再做结构调整
  - 这里对应到本项目，就是先把正式输出和关键状态字段稳定下来，再删旧逻辑

- 固定输入、全量重跑的可复现回测原则
  - 固定起点、固定终点、固定价格处理口径之后，策略结果应完全由当前代码和参数决定
  - 这里对应到本项目，就是不再引入历史净值锚点，而是每次从头跑到尾

参考材料：

- Martin Fowler, Refactoring
  - `https://martinfowler.com/books/refactoring.html`
- Martin Fowler, Branch by Abstraction
  - `https://martinfowler.com/bliki/BranchByAbstraction.html`
- Trunk-Based Development, Branch by Abstraction
  - `https://trunkbaseddevelopment.com/branch-by-abstraction/`
- Martin Fowler, Legacy Seam
  - `https://martinfowler.com/bliki/LegacySeam.html`

## 后续开发原则

后续如果继续开发正式策略，按这几个原则来：

- 先改 `core/`
- 新策略变体先做旁路，不直接改正式入口
- 正式字段新增可以，重命名或删字段要先检查通知链路
- 任何价格处理改动，都先看 `price_validation_issues.csv`
- 任何正式逻辑改动，都必须重新跑正式回测
- 每次改完至少核对：
  - 期末净值
  - 年化
  - 最大回撤
  - trade_count / trade_action_count
  - 最新目标组合
  - `target_exposure`
  - `selected_momentum_percentile`

## 最小验收流程

每次动正式链路，按下面顺序验收：

1. 编译检查

```bash
PYTHONPYCACHEPREFIX=/Users/bytedance/wy_test/momentum-strategy/.pycache python3 -m py_compile \
  momentum_backtest/core/config.py \
  momentum_backtest/core/strategy.py \
  momentum_backtest/monitor_snapshot_builders.py \
  momentum_backtest/monitor_render.py \
  momentum_backtest/daily_monitor.py \
  momentum_backtest/daily_momentum_board.py
```

2. 正式回测

```bash
MPLCONFIGDIR=/Users/bytedance/wy_test/momentum-strategy/.mpl \
PYTHONPATH=.tools/python_packages \
python3 momentum_backtest/run_backtest.py
```

3. 通知预览

```bash
PYTHONPATH=.tools/python_packages python3 momentum_backtest/daily_monitor.py --preview-send
PYTHONPATH=.tools/python_packages python3 momentum_backtest/daily_momentum_board.py --preview-send
```

4. 对比影响

- 如果是纯重构，`backtest_nav.csv` 的净值链应保持不变
- 如果是策略改动，至少要明确说明对年化、最大回撤、净值终值、最新组合的影响
- 如果是数据修正或参数变动，接受整条历史 `nav` 随当前代码全量重算

## 当前重构状态

已经完成的部分：

- 新建正式 `core/` 包
- 正式策略主链迁入 `core/strategy.py`
- 正式市场代理迁入 `core/proxy.py`
- 正式价格复权与价格校验迁入 `core/data.py` / `core/validation.py`
- 正式输出与汇总迁入 `core/reporting.py`
- `run_backtest.py` 已收成正式最小 wrapper
- 非正式研究脚本与归档文件已移除
