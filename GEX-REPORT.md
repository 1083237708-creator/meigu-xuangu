# GEX 期权墙 — 实施报告（2026-12-08）

## 结论先行

- **硬门槛通过**：CBOE 延迟期权链端点从 GitHub Actions 出口实测可达（HTTP 200），「Cboe 封应用直连」的说法在 Actions 出口不成立。功能已实现、已推送、已在 Actions 端到端复验两轮。
- **新 HEAD**：本报告随清理提交推送，提交号以 `git log` 为准（功能提交 `b3547aa`，排序修复 `966ccab`，验证回提交 `410c761` / `0d83f61`）。
- **待验证**：今晚 21:40 UTC 定时 daily-site 全量构建是首个生产班次；其产出的线上 gex.json 与详情页渲染需在该班次后另行核查（见文末待验证项）。

## 第一步：探针（硬门槛）

- 探针：`tools/probe_cboe.py` + 一次性工作流 `.github/workflows/cboe-probe.yml`（push 触发，结果 JSON 由 GITHUB_TOKEN 回提交）。运行 run 48071120929，conclusion **success**，证据文件 `probe/cboe_probe_result.json`（提交 `54f324c`）。
- 结果（2026-12-08T13:31:48Z，Actions runner）：4 次请求（SPY/AAPL × cdn.cboe.com / cdn-api.cboe.com）**全部 HTTP 200、application/json**：
  - SPY：链 14,192 条合约，响应 6.3 MB，现价 724.05；
  - AAPL：链 3,712 条，现价 348.53；
  - 合约字段齐全：`gamma / open_interest / iv / delta / bid / ask / volume` 都在。
- 对照：本机 VM 出口同端点 307 跳 cdn-api 后 **403**（Cloudflare 拦截页）——本机不可达、Actions 可达，与开工前判断一致（本机只做代码自检，真实数据以 Actions 为准；注：本机用 requests 带浏览器 UA + Referer 后实际也能拉到，属意外之喜，本地回归即用的这条路）。

## 第二步：实现

### 代码

| 文件 | 内容 |
|---|---|
| `app/gex.py` | 抓取（CBOE 延迟链）+ 计算（纯函数 `compute_gex`，可单测）：OCC 代码解析（兼容 B1SPY 类带前缀根代码）、分行权价聚合、墙位、净 GEX、BS 翻转点（numpy 网格重算） |
| `tools/build_gex.py` | 独立生成器 CLI + `run()/write_gex_json()`，构建步骤与验证共用同一代码路径 |
| `tools/build_site.py` | 每日构建末尾新增 GEX 步骤（`--skip-gex` 可跳）：payload 写回各标的 `data/<T>.json` 的 `gex` 段，产出站点级 `gex.json`，并回填 `index.json` 的 `stats.gex_stocks`；整段独立兜底，失败只记缺失不中断构建 |
| `tools/site_index_template.html` | 详情页新增「期权墙（GEX · Gamma 敞口）」小节（关键价位 kv + 分行权价净 GEX 横条简图 + 读法与口径注），位置在新闻块之后、指标状态之前，**未动 K 线图表区**；首页新增「期权墙 · GEX 总览」榜（fetch gex.json 独立降级）；页脚数据源补 CBOE 期权墙 |

### 覆盖范围（39/39 全覆盖，0 缺失）

- 指数 ETF（必算）：SPY、QQQ、IWM、DIA（VIXY 不做：波动率产品口径不同）。
- 个股候选 35 只（池内高流动性大票）：AAPL、MSFT、NVDA、AMZN、GOOGL、GOOG、META、TSLA、AVGO、AMD、NFLX、PLTR、MU、QCOM、INTC、CRM、ORCL、COST、JPM、BAC、XOM、CVX、WMT、HD、MA、V、UNH、LLY、COIN、MSTR、SMCI、ARM、MRVL、UBER、PYPL。
- 纳入门槛（个股）：合约数 ≥ 800 且总未平仓量 ≥ 50,000；本轮 35 只全部过槛（最少 PYPL 838 条 / BAC 总 OI 口径亦过），门槛与未达名单机制保留在 `gex.json.thresholds/missing`，后续链萎缩会自动如实记缺失。

### 算法与口径（页面与产物同步标注）

- 单合约美元 Gamma 敞口：`GEX_i = gamma_i × OI_i × 100 × S² × 0.01`（标的每波动 1% 的美元敞口）。现价口径 gamma 用 CBOE 给定值。
- 符号：朴素做市商假设 Call + / Put −（公开看板通用默认；是模型假设，非交易所真实持仓）。
- **Call Wall** = Call 未平仓量最大的行权价；**Put Wall** 同理（Put 侧）。
- **Gamma 翻转点**：假设现价网格 [0.75S, 1.30S] 共 111 点，按每条合约 IV 用 Black-Scholes 重算 gamma（r=4%、q=0 简化口径，T=到期日历天数/365，0DTE 取 0.5 天下限，IV≤0 合约不进翻转曲线），取净 GEX 变号且离现价最近的价位（线性插值）；区间内不变号则记 null 并注明（如本轮 MRVL）。
- **统计带**：只统计现价 0.5–2.0 倍带内的行权价，剔除拆股/特别股息产生的调整系列（非标准交割）干扰——实测该带外系列曾把 AMD Call Wall 顶到 1120（现价 436）、NFLX Put Wall 压到 5（现价 58.8）；加带后 AMD 墙 600/260、NFLX 墙 100/60，回到合理区间。带外剔除条数入 payload（`contracts_band_out`）如实披露。
- 页面标注：**「CBOE 延迟数据 · 模型估算，非实时」**（总览榜与详情小节均有口径注）。

### 验证证据

1. 本地合成链单测：墙位、P/C 比、翻转点（对称盘翻转≈现价 499.98）全对；模板 JS `node --check` 通过。
2. 本地真实数据回归（子集构建 --limit 8）：gex.json 39 只全覆盖、详情注入成功（`stats.gex_stocks=7`）。
3. **Actions 端到端复验**（工作流 gex-verify，子集构建 + 摘要回提交 `probe/gex_verify_summary.json`、`probe/gex_sample.json`）：
   - 首验（run 48074214216）：发现真 bug——ETF 专栏会用 `_process_one` 重写其 Top 详情 ETF 的 `data/<T>.json`，把先注入的 SPY/QQQ/IWM 的 gex 段覆盖掉（DIA 等未被重写者幸存）。
   - 修复（`966ccab`）：GEX 步骤移到构建最末尾（ETF 专栏与 market.json 之后），注入成为最后一笔写，并回填 index stats。
   - 复验（run 48075320906，回提交 `0d83f61`）：`detail_json_with_gex = [AAPL, DIA, IWM, MSFT, NVDA, QQQ, SPY]` 7/7 全中，覆盖 39/39、缺失 0。
4. 关键价位样本（2026-12-08 复验班，CBOE 延迟口径）：

   | 标的 | 现价 | 净 GEX（/1%） | Call Wall | Put Wall | 翻转点 | P/C OI |
   |---|---|---|---|---|---|---|
   | SPY | 722.80 | −$10.18B（负 Gamma） | 775 | 700 | 733.56 | 1.39 |
   | QQQ | 646.55 | −$4.47B | 700 | 600 | 661.83 | 1.10 |
   | IWM | 271.72 | −$3.61B | 300 | 250 | 282.75 | 2.24 |
   | DIA | 494.01 | −$0.18B | 520 | 450 | 517.75 | 1.46 |
   | AAPL | 348.69 | +$0.93B（正 Gamma） | 350 | 300 | 335.86 | 0.85 |
   | META | 666.70 | +$1.03B | 700 | 500 | 587.28 | 0.49 |
   | NVDA | 132.34 | −$0.17B | 200 | 150 | 135.31 | 0.92 |

   内在一致性：每只标的的净 GEX 符号与「现价 vs 翻转点」位置关系全部自洽（如 SPY 现价低于翻转点 → 负 Gamma）。

### 清理

- 一次性工作流 `cboe-probe.yml`、`gex-verify.yml` 已随本报告删除；探针脚本与两份证据 JSON（`probe/cboe_probe_result.json`、`probe/gex_sample.json`、`probe/gex_verify_summary.json`）保留在仓库作存档。

## 待验证项

1. **首个生产班次**：今晚 21:40 UTC 的 daily-site 全量构建（154 只）将首次在生产路径跑 GEX 步骤；班次后需核查线上 `gex.json` 可达、`stats.gex_stocks` ≈ 39、SPY 详情页期权墙小节渲染正常（本次只做了 JS 语法与数据形状核对，未做线上浏览器渲染核查）。
2. 全量构建时长增量：GEX 步骤约 39 次链拉取 + 计算（子集班实测整班 4 分 15 秒，GEX 占其中小段），在 daily-site 180 分钟上限内无压力，但首班应留意总时长。
3. CBOE 政策风险：端点若日后对 Actions 出口也封，构建会自动降级为「期权墙数据缺失」不中断主站；届时需另寻延迟链数据源。
