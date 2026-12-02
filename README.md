# us-quant 美股量化分析（静态站）

仿 duowei-quant 的 GitHub Pages 架构：每日美股收盘后用 GitHub Actions 批量
跑量化引擎，生成全静态站点（GitHub Pages 托管）；美股时段内每 15 分钟用
腾讯实时行情合并一层盘中快照部署（只换 intraday.json，不动逐股数据）。

## 股票池

美股龙头精选池，写死在 `app/universe.py`：标普/纳指核心 149 只个股
（AAPL/MSFT/NVDA/AMZN/GOOGL/META/TSLA/AMD/AVGO/NFLX/JPM/LLY 等）
+ SPY/QQQ/IWM/DIA/VIXY 五个 ETF 代理，共 154 个标的。**非全市场**，
页面上已注明。

## 分析口径（与 duowei-quant 同引擎思路，本仓复制后独立维护）

- 形态：62 蜡烛图形态 + 12 均线形态 + 5 底部形态（pandas-ta-classic）
- 技术：57 个指标状态判定（MACD/RSI/KDJ/BOLL/ATR/ADX/OBV/CMF/MFI/VWAP/
  CCI/威廉/PSAR/一目均衡 等 5 大家族）+ 神奇九转 TD 序列（自算）
- 结构理论：缠论（czsc 笔/中枢/背驰 + 买卖点）、江恩（角度线/八分法/
  九方图/时间窗口）、道氏（高低点结构状态机）、波浪（zigzag 启发式，标注）
- 战法：9 个命名战法命中
- 综合评分 = 形态 30% + 技术 35% + 理论 35%（无 A 股资金面源，美股版不设
  资金分）；14 个共振投票源；5 日跌幅 ≥12% 时评分封顶 52（急跌风控）
- FVG：日线三烛公允价值缺口自算（区间/形成日/回补状态/距现价），
  未回补区间标注在 K 线图上

## 特色数据（仅评分榜 Top 50，不含 ETF）

- 内部人交易：SEC EDGAR Form 4 近 30 天汇总（公开市场买入 P / 卖出 S
  笔数、股数、金额与净额 + 最近交易明细），来源标注 SEC。
- 做空成交量：FINRA Reg SHO 每日文件最近 5 个交易日，做空量占总成交量
  比例（最新日 + 5 日量加权平均）。口径注意：这是当日空头成交量占比，
  不是未平仓空头余额（short interest）。

## 数据源（全部免费）

- 日线 K 线 + 盘中行情：腾讯美股通道（fqkline 前复权 / qt.gtimg.cn 行情，
  可能较交易所延迟约 15 分钟）。Yahoo Finance、Stooq 在部分网络环境
  不可达，故不依赖。
- 内部人：SEC EDGAR（需 User-Agent 声明，已内置 SEC_CONTACT）。
- 做空：FINRA Reg SHO 官方每日文件。

## 工作流

- `daily-site.yml`：周一至周五 21:40 UTC（美股收盘后，北京次日 05:40）
  全量重算并部署；也可手动 workflow_dispatch。
- `intraday-snapshot.yml`：美股时段（13:00–21:00 UTC 覆盖夏令/冬令）
  每 15 分钟拉快照，下载上一次成功的日更产物合并后部署；逐股 JSON 数
  < 100 时跳过部署，绝不用空数据覆盖线上站。
- Pages 来源须为 GitHub Actions（仓库 Settings → Pages 手动开启一次）。

仅供研究，不构成投资建议。
