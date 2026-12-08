# us-quant 美股量化分析（静态站）

仿 duowei-quant 的 GitHub Pages 架构：每日美股收盘后用 GitHub Actions 批量
跑量化引擎，生成全静态站点（GitHub Pages 托管）；美股盘前/盘中/盘后由三路
错峰工作流约每 2 分钟合并一层盘中快照部署（只换 intraday.json，不动逐股
数据），盘中价格 Yahoo 优先（约 1 分钟级延迟）、腾讯约 15 分钟延迟兜底。

## 股票池

美股龙头精选池，写死在 `app/universe.py`：标普/纳指核心 149 只个股
（AAPL/MSFT/NVDA/AMZN/GOOGL/META/TSLA/AMD/AVGO/NFLX/JPM/LLY 等）
+ SPY/QQQ/IWM/DIA/VIXY 五个 ETF 代理，共 154 个标的。**非全市场**，
页面上已注明。

## 分析口径（美股交易员主流体系，2026-12-02 改版）

- 形态：62 蜡烛图形态 + 12 均线形态 + 5 底部形态（pandas-ta-classic）
- 技术：63 个指标状态判定（MACD/RSI/KDJ/BOLL/ATR/ADX/OBV/CMF/MFI/VWAP/
  CCI/威廉/PSAR/一目均衡 等 5 大家族）+ DeMark Sequential（TD 序列，
  Tom DeMark；中文俗称「神奇九转」，按来源标注）+ TV 社区指标
  （Williams Vix Fix / QQE MOD / Ehlers ITL·MAMA-FAMA / TEMA 带，
  公开公式自实现，见 app/tv_indicators.py）
- 结构（SMC + 趋势层）：摆动结构与 BOS/CHoCH、Premium/Discount 位置、
  流动性扫单、订单块（含 Mitigation/Breaker 生命周期）、FVG；EMA
  9/21/50/200 排列、ADX 强度、VWAP/AVWAP 位置（app/structure.py）
- 美股指标补强：Volume Profile 量价分布（POC/VAH/VAL）、斐波那契回撤、
  RSI/MACD 背离（常规 + 隐藏）、经典 Pivot Points、Anchored VWAP ±σ 带、
  RVOL 相对成交量（app/us_indicators.py）
- 策略：美股原生策略集 8 条（52周新高突破 / EMA缎带趋势跟踪 / VWAP回踩
  续涨 / 缺口延续 Gap & Go / RSI(2) 均值回归（Connors）/ TTM挤压突破 /
  开盘区间突破 ORB（盘中口径）/ 财报后漂移 PEAD（公告口径），
  见 app/strategies.py）
- 综合评分 = 形态 30% + 技术 35% + 结构 35%；15 个共振投票源；
  5 日跌幅 ≥12% 时评分封顶 52（急跌风控）
- 原 A 股框架的理论层与策略层已按用户指令与美股站彻底分离：理论层
  文件已删除，策略层整体替换为上面的美股原生策略集
- 多周期分时（盘中快照）：Yahoo v8 chart 分钟线（1m/5m 原生；15m/30m/
  60m 由 5m 重采样并标注）→ 五档趋势灯 + 各档 VWAP 位置 + ORB 开盘
  区间 + 5m RSI + ICT 杀戮区/Silver Bullet 时段与杀戮区 FVG 标注
- 详情页当日分时图（日构建注入详情 JSON 的 tf 段，全池覆盖）：最新
  交易日常规时段（09:30–16:00 ET）1m 价格线 + 累计 VWAP 均价线
  （典型价 (H+L+C)/3 口径，与 session_vwap 一致）+ 每分钟量柱 +
  昨收参考线 + 十字线查价；Yahoo 分钟线拿不到的逐只标缺失，不编造

## 特色数据（仅评分榜 Top 50，不含 ETF）

- 内部人交易：SEC EDGAR Form 4 近 30 天汇总（公开市场买入 P / 卖出 S
  笔数、股数、金额与净额 + 最近交易明细），来源标注 SEC。
- 做空成交量：FINRA Reg SHO 每日文件最近 5 个交易日，做空量占总成交量
  比例（最新日 + 5 日量加权平均）。口径注意：这是当日空头成交量占比，
  不是未平仓空头余额（short interest）。

## 数据源（全部免费）

- 日线 K 线 + 盘中行情：腾讯美股通道（fqkline 前复权 / qt.gtimg.cn 行情，
  可能较交易所延迟约 15 分钟）。
- 分钟线：Yahoo v8 chart（本机与预期 Actions 出口实测/按判空兜底；
  腾讯分钟端点对美股只回日线粒度，实测弃用；Nasdaq chart 只有收盘价
  线无量，未启用）。Stooq 被其 JS 验证墙拦截，不可用。
- 延长时段价：Yahoo（app/extended.py，判空兜底）。
- 内部人：SEC EDGAR（需 User-Agent 声明，已内置 SEC_CONTACT）。
- 做空：FINRA Reg SHO 官方每日文件。

## 工作流

- `daily-site.yml`：周一至周五 21:40 UTC（美股收盘后，北京次日 05:40）
  全量重算并部署；也可手动 workflow_dispatch。
- `intraday-snapshot.yml` / `-b` / `-c`：三路同构错峰（偏移 0/+2/+4 分钟，
  每路 5 分钟网格，并集约 1.7 分钟间隔，共用 pages 并发组），美股盘前/
  盘中/盘后拉快照，下载上一次成功的日更产物合并后部署；夜盘仅 A 流每
  30 分钟。逐股 JSON 数 < 100 时跳过部署，绝不用空数据覆盖线上站。
- Pages 来源须为 GitHub Actions（仓库 Settings → Pages 手动开启一次）。

仅供研究，不构成投资建议。
