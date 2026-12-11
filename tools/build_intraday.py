"""盘中快照生成器：只拉行情、不做分析 → intraday.json。

价格源优先级（提速轮，2026-12-02）：Yahoo 优先、腾讯兜底——
  ① Yahoo v7 quote 批量（一把拉全池 regularMarketPrice/昨收/量 +
     preMarket/postMarket 字段，延长时段段复用同一批结果）；
  ② v7 不可用（本机实测 401，需 crumb）时用 Yahoo v8 chart 最新
     1 分钟 bar 收盘价补现价（复用 tf 分钟线拉取结果，不重复请求）；
  ③ 两者都缺才回退腾讯批量行情（约 15 分钟延迟）。
每行带 src 来源标注，整班标 price_source（yahoo / tencent_fallback）
与 price_counts 分布；quote_note 按实际来源动态生成。
腾讯字段口径（~分隔，实测 73 字段）：[1]名称 [3]现价 [4]昨收 [6]成交量(股)
[32]涨跌幅% [37]成交额(美元) [46]英文名；涨跌幅以现价/昨收自算为准。
产物 intraday.json：
  generated_at 生成时间（美东）/ generated_at_bj 生成时间（北京）
  mode 快照类型（live 盘中 / close 收盘）
  session      当前时段段（盘前/盘中/盘后/夜盘/周末休市，美东时钟判定，
               含四时段进度条数据与夜盘无报价源标注）
  news         市场新闻流（Nasdaq RSS 媒体 + SEC EDGAR 8-K 公告双源，
               英文标题关键词利好标记；见 app/market_news.py）
  indices      SPY/QQQ/IWM/DIA/VIXY 现值与涨跌
  breadth      {total, up, down, flat} 池内涨跌家数
  surge_up / surge_down  强势/弱势家数（美股无单日涨跌幅限制，以 ±5% 计）
  top_gainers  涨幅榜 Top 20 / top_losers 跌幅榜 Top 20
  top_amount   成交额榜 Top 50 / top_volume 成交量榜 Top 30
  top_turnover 换手率榜 Top 20（换手率 = 成交量 ÷ 总股本，总股本由腾讯
               行情总市值（字段 45，亿美元）÷ 现价推导；无市值/无量不入榜）
  quotes       全池紧凑报价映射 {代码: [现价, 涨跌幅%]}，供前端把页首
               指数条 / 总览榜单 / 个股详情顶部现价覆盖为盘中快照价
  session_boards 按时段组织的榜单 {regular/pre/post/overnight}：regular
               恒可用（即快照主榜）；pre/post 仅当本班快照正处该时段且
               Yahoo 延长时段价有覆盖时可用（榜内 p/pct 为延长时段价）；
               overnight 恒不可用（免费源无覆盖，标缺失说明）
  每条：{c 代码, s 代码, n 名称, p 现价, pct 涨跌幅%, amount 成交额(美元),
         volume 成交量(股), to 换手率%, ext? 延长时段价
         {price, pct, label, src}}
延长时段价：腾讯 73 字段实测无盘前/盘后价字段，故走 Yahoo（app/extended.py，
仅 GitHub Actions 出口可用，本机不可达时自动缺失）；夜盘免费源无覆盖，
overnight_price_available 恒 False，严禁用盘后价冒充夜盘价。
多周期分时（tf / tf_series / tf_boards）：分钟线走 Yahoo v8 chart
（app/intraday.py，本机实测可用；腾讯分钟端点对美股只回日线粒度已弃用）：
全池每只算 1m/5m/15m/30m/60m 五档趋势灯（EMA9/21）+ 各档 VWAP 位置 +
ORB 开盘区间状态 + 5m RSI + 杀戮区 FVG；信号档位口径不变（五档灯），
图表序列改为 1m/5m/10m/20m 四档（10m/20m 由 5m 重采样，标注
resampled_from_5m；15m/30m/60m 不再随快照下发序列）。个股分时序列
只带 5 只 ETF + 成交额 Top 30。tf_boards 除原三榜（共振多头 / ORB
上破 / 5m 转强）外，另以 tf 存量字段组五榜：共振空头（down_count≥4）、
VWAP 偏离、5m RSI 极值、杀戮区未回补 FVG、EMA9 上方共振，每榜 Top 10。
数据护栏：解析到的股票 < MIN_COUNT（默认 80）只 → 报错退出、不写文件。
用法：python tools/build_intraday.py [--out site] [--min-count 80]
可被 build_site.py import：build_snapshot() 返回 dict，write_snapshot() 落盘。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, time as dtime

import requests

try:
    from zoneinfo import ZoneInfo

    ET = ZoneInfo("America/New_York")
    BJ = ZoneInfo("Asia/Shanghai")
except Exception:  # noqa: BLE001
    from datetime import timezone

    ET = timezone.utc
    BJ = timezone.utc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.universe import BY_TICKER, INDEX_BAR, UNIVERSE  # noqa: E402

_HEADERS = {"Referer": "https://gu.qq.com/", "User-Agent": "Mozilla/5.0"}
BATCH = 60
MIN_COUNT = 80
SURGE_PCT = 5.0

QUOTE_NOTE = ("行情源：腾讯美股行情（qt.gtimg.cn），可能较交易所延迟约 15 分钟；"
              "美股无单日涨跌幅限制，强势/弱势家数以单日 ±5% 计；"
              "成交额缺失时以现价×成交量近似；"
              "盘前/盘后延长时段价来自 Yahoo（行内小字标注），夜盘免费源无可靠"
              "覆盖、不提供夜盘价（不以盘后价冒充）。")

QUOTE_NOTE_YAHOO = ("行情源：Yahoo Finance 实时报价（约 1 分钟级延迟，行内标注"
                    "来源）；个别代码 Yahoo 缺失时以腾讯行情补（约 15 分钟延迟）；"
                    "美股无单日涨跌幅限制，强势/弱势家数以单日 ±5% 计；"
                    "成交额缺失时以现价×成交量近似；"
                    "盘前/盘后延长时段价来自 Yahoo（行内小字标注），夜盘免费源"
                    "无可靠覆盖、不提供夜盘价（不以盘后价冒充）。")

# 行内来源标注（页面小字）：Yahoo 两条路线同为实时口径，腾讯为延迟口径
SRC_LABEL = {"yahoo_v7": "Yahoo 实时", "yahoo_chart": "Yahoo 实时",
             "tencent": "腾讯·约15分延迟"}

# 美东四时段（本地时钟，zoneinfo 自动处理夏令/冬令时）
_SEGMENTS = [
    ("pre", "盘前", "04:00", "09:30"),
    ("regular", "盘中", "09:30", "16:00"),
    ("post", "盘后", "16:00", "20:00"),
    ("overnight", "夜盘", "20:00", "04:00"),
]


def session_info(now_et: datetime | None = None) -> dict:
    """按美东时钟判定当前时段。夜盘免费源无可靠报价，恒标不可用。"""
    now = now_et or datetime.now(ET)
    bj = now.astimezone(BJ)
    t = now.time()
    if now.weekday() >= 5:
        key = "closed"
    elif dtime(4, 0) <= t < dtime(9, 30):
        key = "pre"
    elif dtime(9, 30) <= t < dtime(16, 0):
        key = "regular"
    elif dtime(16, 0) <= t < dtime(20, 0):
        key = "post"
    else:
        key = "overnight"
    segmap = {k: (n, s, e) for k, n, s, e in _SEGMENTS}
    name, start, end = segmap.get(key, ("周末休市", "", ""))
    info = {
        "key": key, "name": name, "start_et": start, "end_et": end,
        "now_et": now.strftime("%Y-%m-%d %H:%M ET"),
        "now_bj": bj.strftime("%Y-%m-%d %H:%M 北京"),
        "overnight_price_available": False,
        "segments": [{"key": k, "name": n, "start": s, "end": e,
                      "active": k == key} for k, n, s, e in _SEGMENTS],
    }
    if key == "overnight":
        info["note"] = "夜盘暂无可靠报价源，以下为盘后收盘参考（常规时段收盘价）"
    elif key == "closed":
        info["note"] = "周末休市，以下为最近交易日收盘参考"
    return info


def _f(x) -> float | None:
    try:
        return float(x)
    except Exception:  # noqa: BLE001
        return None


def _fetch_batch(session: requests.Session, tickers: list[str]) -> dict[str, list[str]]:
    """拉一批腾讯美股行情，返回 {ticker: 字段列表}。"""
    url = "https://qt.gtimg.cn/q=" + ",".join("us" + t for t in tickers)
    last_err = None
    for _ in range(2):
        try:
            r = session.get(url, headers=_HEADERS, timeout=45)
            text = r.content.decode("gbk", errors="ignore")
            out: dict[str, list[str]] = {}
            for line in text.split(";"):
                line = line.strip()
                if not line.startswith("v_") or '="' not in line:
                    continue
                sym = line[2:line.index("=")]  # usAAPL
                body = line[line.index('="') + 2:].rstrip('"')
                parts = body.split("~")
                if len(parts) > 37:
                    out[sym[2:]] = parts
            return out
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(1)
    raise RuntimeError(f"批次拉取失败（{len(tickers)} 只）：{last_err}")


def fetch_quotes(tickers: list[str]) -> dict[str, list[str]]:
    from concurrent.futures import ThreadPoolExecutor

    batches = [tickers[i:i + BATCH] for i in range(0, len(tickers), BATCH)]

    def one(batch: list[str]):
        try:
            return _fetch_batch(requests.Session(), batch)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] {e}，该批跳过", flush=True)
            return {}

    all_q: dict[str, list[str]] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for part in ex.map(one, batches):
            all_q.update(part)
    return all_q


_YAHOO_UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                           "AppleWebKit/537.36 (KHTML, like Gecko) "
                           "Chrome/120.0 Safari/537.36"}
_YAHOO_HOSTS = ["https://query2.finance.yahoo.com",
                "https://query1.finance.yahoo.com"]


def _yahoo_v7_quotes(tickers: list[str]) -> dict[str, dict] | None:
    """Yahoo v7 quote 批量（一把拉全池）→ {ticker: 原始行}；整体不可用返回 None。

    符号按 Yahoo 口径转换（BRK.B → BRK-B），结果映射回原 ticker。
    v7 现需 crumb/cookie（本机实测 401）：非 200 即判该批失败，两入口
    都失败且无任何成功批 → None（上层走 v8 chart 兜底），绝不逐只死磕。
    """
    from app.intraday import yahoo_symbol

    out: dict[str, dict] = {}
    ok_any = False
    for i in range(0, len(tickers), 60):
        chunk = tickers[i:i + 60]
        back = {yahoo_symbol(t): t for t in chunk}
        got = None
        for host in _YAHOO_HOSTS:
            try:
                r = requests.get(
                    f"{host}/v7/finance/quote?symbols={','.join(back)}",
                    headers=_YAHOO_UA, timeout=12)
                if r.status_code == 200:
                    got = (r.json().get("quoteResponse") or {}).get("result")
                    if got is not None:
                        break
            except Exception:  # noqa: BLE001
                continue
        if got is None:
            if not ok_any:
                return None
            continue
        ok_any = True
        for row in got:
            sym = row.get("symbol")
            if sym and back.get(sym):
                out[back[sym]] = row
    return out if ok_any else None


def _fetch_tf_bars(tickers: list[str]) -> dict:
    """全池分钟线一次拉取（5m/5d + 1m/1d）：chart 兜底价与 tf 信号共用。"""
    from app import intraday as tfm

    jobs = [(t, "5m", "5d") for t in tickers] + [(t, "1m", "1d") for t in tickers]
    # 整体预算 600s、单请求超时 12s：分钟线是 best-effort（单只失败自动缺失），
    # 绝不允许它拖垮整班快照的发布（工作流时限 20 分钟，还要留给报价/组装/部署）
    return tfm.fetch_many(jobs, workers=12, deadline_s=600, timeout=12)


def _build_tf(rows: list[dict], fetched: dict,
              extra_rows: list[dict] | None = None) -> tuple[dict, dict, dict]:
    """多周期分时：返回 (tf, tf_series, tf_boards)。单只失败自动缺失。

    fetched 为 _fetch_tf_bars 的结果（与 chart 兜底价共用，不重复请求）。
    """
    from app import intraday as tfm

    now_et = datetime.now(ET)
    tickers = [r["c"] for r in rows]
    by_t = {r["c"]: r for r in rows}
    series_set = {t for t in INDEX_BAR if t in by_t}
    series_set |= {r["c"] for r in sorted((r for r in rows if r["amount"]),
                                          key=lambda r: -r["amount"])[:30]}
    tf: dict = {}
    tf_series: dict = {}

    def _one(t, price, want_series):
        bars5 = fetched.get((t, "5m"))
        if not bars5:
            return
        bars1 = fetched.get((t, "1m"))
        bars10 = tfm.resample(bars5, 10)
        bars20 = tfm.resample(bars5, 20)
        bars15 = tfm.resample(bars5, 15)
        bars30 = tfm.resample(bars5, 30)
        bars60 = tfm.resample(bars5, 60)
        sig = tfm.tf_signal({"1m": bars1, "5m": bars5, "15m": bars15,
                             "30m": bars30, "60m": bars60}, price)
        closes5 = [b["c"] for b in bars5]
        entry = dict(sig)
        entry["orb"] = tfm.orb_status(bars5, price, now_et)
        entry["rsi5"] = tfm.rsi_last(closes5)
        entry["cross5"] = tfm.cross_up_recent(closes5)
        entry["kz_fvg"] = tfm.minute_fvg(bars5)
        tf[t] = entry
        if want_series:
            ser = {"src": {"1m": "Yahoo原生", "5m": "Yahoo原生",
                           "10m": "resampled_from_5m",
                           "20m": "resampled_from_5m"}}
            if bars1:
                ser1 = tfm.trim_series(bars1, 390, regular_only=True)
                if not ser1["c"]:
                    # 常规时段过滤后为空（如盘前快照只有盘前 bar）：退回
                    # 全时段口径；仍为空则不写 1m 键——绝不发出空序列，
                    # 否则前端会误判「有 1m 档」却画出一片空白
                    ser1 = tfm.trim_series(bars1, 390)
                if ser1["c"]:
                    ser["1m"] = ser1
            ser["5m"] = tfm.trim_series(bars5, 200)
            ser["10m"] = tfm.trim_series(bars10, 200)
            ser["20m"] = tfm.trim_series(bars20, 160)
            tf_series[t] = ser

    for t in tickers:
        _one(t, by_t[t]["p"], t in series_set)

    def board(pred, limit=10):
        items = [{"c": t, "n": by_t[t]["n"], "p": by_t[t]["p"],
                  "pct": by_t[t]["pct"], "res": tf[t].get("up_count"),
                  "orb": tf[t]["orb"]["status"], "src": by_t[t].get("src")}
                 for t in tf if pred(t)]
        return sorted(items, key=lambda x: -(x["pct"] or 0))[:limit]

    def entry(t, **kw):
        e = {"c": t, "n": by_t[t]["n"], "p": by_t[t]["p"],
             "pct": by_t[t]["pct"], "res": tf[t].get("up_count"),
             "orb": tf[t]["orb"]["status"], "src": by_t[t].get("src")}
        e.update(kw)
        return e

    # —— 共振空头版：down_count≥4（存量字段，原只做了多头侧） ——
    resonance_down = sorted(
        (entry(t, res=tf[t].get("down_count"))
         for t in tf if (tf[t].get("down_count") or 0) >= 4),
        key=lambda x: (-(x["res"] or 0), (x["pct"] or 0)))[:10]

    # —— VWAP 偏离榜：现价相对 5m 档 VWAP（无 5m 时取任一可用档）的
    #    偏离 %，按 |偏离| 降序；偏离值带符号下发 ——
    def _vwap_dev(t):
        cell = None
        for k in ("5m", "15m", "30m", "60m", "1m"):
            c = tf[t].get(k)
            if c and c.get("vwap"):
                cell = c
                break
        if not cell or not by_t[t]["p"]:
            return None
        return round((by_t[t]["p"] / cell["vwap"] - 1) * 100, 2)

    vwap_dev = []
    for t in tf:
        d = _vwap_dev(t)
        if d is not None and d != 0:
            vwap_dev.append(entry(t, dev=d))
    vwap_dev = sorted(vwap_dev, key=lambda x: -abs(x["dev"]))[:10]

    # —— 5m RSI 极值榜：|RSI-50| 降序（两端极值同榜，值随条目下发） ——
    rsi_ext = sorted(
        (entry(t, rsi=tf[t]["rsi5"]) for t in tf
         if tf[t].get("rsi5") is not None),
        key=lambda x: -abs(x["rsi"] - 50))[:10]

    # —— 杀戮区未回补 FVG 榜：kz_fvg 非空者入榜 ——
    fvg_open = sorted(
        (entry(t, fvg=len(tf[t]["kz_fvg"]),
               ftime=tf[t]["kz_fvg"][-1]["time"])
         for t in tf if tf[t].get("kz_fvg")),
        key=lambda x: (-x["fvg"], -(x["pct"] or 0)))[:10]

    # —— EMA9 位置榜：五档中位于 EMA9 上方的档数 ≥4 ——
    def _ema9_cnt(t):
        return sum(1 for k in ("1m", "5m", "15m", "30m", "60m")
                   if (tf[t].get(k) or {}).get("above_ema9"))

    ema9_pos = sorted(
        (entry(t, res=_ema9_cnt(t)) for t in tf if _ema9_cnt(t) >= 4),
        key=lambda x: (-(x["res"] or 0), -(x["pct"] or 0)))[:10]

    boards = {
        "orb_up": board(lambda t: tf[t]["orb"]["status"] == "上破"),
        "strong5": board(lambda t: tf[t]["cross5"]),
        "resonance": sorted(
            (entry(t) for t in tf if (tf[t].get("up_count") or 0) >= 4),
            key=lambda x: (-(x["res"] or 0), -(x["pct"] or 0)))[:10],
        "resonance_down": resonance_down,
        "vwap_dev": vwap_dev,
        "rsi_ext": rsi_ext,
        "fvg_open": fvg_open,
        "ema9_pos": ema9_pos,
    }
    # 池外标的（ETF 专栏 Top30 详情）：信号与分时序列同口径补算后并入。
    # 必须排在 boards 全部算完之后——board/entry 与各派生榜都遍历 tf
    # 且用 by_t 取池内行，提前合并会让池外代码混入榜单并触发 KeyError
    for r in extra_rows or ():
        _one(r["c"], r["p"], True)
    return tf, tf_series, boards


def build_snapshot(det_rows: list | None = None) -> dict:
    """拉全池行情并组装快照 dict。解析数不足 MIN_COUNT 时抛 RuntimeError。

    价格源优先级：Yahoo v7 批量 → Yahoo v8 chart 最新 1m bar → 腾讯。
    Yahoo 两路全空才整班回退腾讯并标 price_source=tencent_fallback。
    """
    from app.extended import _num, _pctnum

    tickers = [u["ticker"] for u in UNIVERSE]
    t0 = time.time()
    sess = session_info()

    # ① Yahoo v7 quote 批量（整体不可用返回 None，不卡死）
    yq: dict[str, dict] | None = None
    try:
        yq = _yahoo_v7_quotes(tickers)
    except Exception as e:  # noqa: BLE001
        print(f"[warn] Yahoo v7 批量异常（走兜底）：{str(e)[:100]}", flush=True)
    print(f"[info] Yahoo v7：{'命中 ' + str(len(yq)) + ' 只' if yq else '不可用'}",
          flush=True)

    # ② 腾讯批量（兜底源 + 昨收/量额补充）
    quotes = fetch_quotes(tickers)

    # ③ 分钟线一次拉取（chart 兜底价与 tf 信号共用，失败整段为空）
    fetched: dict = {}
    try:
        fetched = _fetch_tf_bars(tickers)
    except Exception as e:  # noqa: BLE001
        print(f"[warn] 分钟线拉取异常（缺失）：{str(e)[:100]}", flush=True)

    # ④ 组装 rows：Yahoo v7 > Yahoo 1m 最新 bar > 腾讯
    rows: list[dict] = []
    counts = {"yahoo_v7": 0, "yahoo_chart": 0, "tencent": 0}
    for t in tickers:
        tp = quotes.get(t)
        tprev = _f(tp[4]) if tp else None
        price = prev = vol = amt = None
        src = None
        yrow = (yq or {}).get(t)
        if yrow:
            price = _num(yrow.get("regularMarketPrice"))
            prev = _num(yrow.get("regularMarketPreviousClose"))
            if prev is None and price is not None:
                chg = _pctnum(yrow.get("regularMarketChange"))
                if chg is not None:
                    prev = price - chg
            vol = _num(yrow.get("regularMarketVolume"))
            if price is None or not prev:
                price = prev = vol = None
            else:
                src = "yahoo_v7"
        if src is None:
            bars1 = fetched.get((t, "1m"))
            if bars1 and tprev:
                cp = bars1[-1]["c"]
                if cp and cp > 0:
                    price, prev = cp, tprev
                    src = "yahoo_chart"
                    if tp:
                        vol, amt = _f(tp[6]), _f(tp[37])
                    if vol is None:
                        last_day = datetime.fromtimestamp(
                            bars1[-1]["ts"], ET).date()
                        vol = sum(b["v"] for b in bars1
                                  if datetime.fromtimestamp(
                                      b["ts"], ET).date() == last_day) or None
        if src is None and tp:
            price, prev = _f(tp[3]), tprev
            vol, amt = _f(tp[6]), _f(tp[37])
            if price is not None and prev:
                src = "tencent"
        if src is None or price is None or price <= 0 or not prev:
            continue
        pct = (price / prev - 1) * 100
        if amt is None and vol is not None:
            amt = price * vol
        # 换手率：总股本由腾讯行情总市值（字段 45，亿美元）÷ 现价推导，
        # 换手率% = 成交量 ÷ 总股本 × 100；市值/量任一缺失 → None 不入榜
        to = None
        cap = _f(tp[45]) if tp and len(tp) > 45 else None
        if cap and vol:
            shares = cap * 1e8 / price
            if shares > 0:
                to = round(vol / shares * 100, 2)
        counts[src] += 1
        u = BY_TICKER.get(t) or {}
        rows.append({
            "c": t, "s": t, "n": u.get("name_cn") or (tp[1] if tp else t),
            "p": round(price, 2), "pct": round(pct, 2),
            "amount": int(amt) if amt is not None else None,
            "volume": int(vol) if vol is not None else None,
            "to": to,
            "src": SRC_LABEL[src],
        })
    if len(rows) < MIN_COUNT:
        raise RuntimeError(f"解析到 {len(rows)} 只 < {MIN_COUNT}，数据不足，放弃生成")
    yahoo_n = counts["yahoo_v7"] + counts["yahoo_chart"]
    price_source = "yahoo" if yahoo_n > 0 else "tencent_fallback"
    quote_note = QUOTE_NOTE_YAHOO if price_source == "yahoo" else QUOTE_NOTE
    print(f"[info] 价格来源分布：v7 {counts['yahoo_v7']} / chart "
          f"{counts['yahoo_chart']} / 腾讯 {counts['tencent']} → {price_source}",
          flush=True)
    up = sum(1 for r in rows if r["pct"] > 0)
    down = sum(1 for r in rows if r["pct"] < 0)
    by_t = {r["c"]: r for r in rows}
    indices = [{"code": t, "name": (BY_TICKER.get(t) or {}).get("name_cn", t),
                "close": by_t[t]["p"], "chg": by_t[t]["pct"]}
               for t in INDEX_BAR if t in by_t]
    by_pct = sorted(rows, key=lambda r: -r["pct"])

    # —— 延长时段价（仅盘前/盘后；复用本班 v7 结果，失败自动缺失不中断） ——
    if sess["key"] in ("pre", "post"):
        try:
            from app.extended import fetch_extended

            by_amt = sorted(rows, key=lambda r: -(r["amount"] or 0))
            ext_map = fetch_extended([r["c"] for r in by_amt], sess["key"],
                                     datetime.now(ET),
                                     quotes=yq if yq is not None else {})
            for r in rows:
                e = ext_map.get(r["c"])
                if e:
                    r["ext"] = {"price": e["price"], "pct": e["pct"],
                                "label": sess["name"], "src": e["src"]}
            sess["ext_source"] = "Yahoo 延长时段" if ext_map else None
            sess["ext_count"] = len(ext_map)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] 延长时段价拉取异常（缺失）：{str(e)[:100]}", flush=True)
            sess["ext_source"] = None
            sess["ext_count"] = 0

    # —— 市场新闻流（双源，失败降级为空，不中断快照） ——
    try:
        from app.market_news import market_news

        news = market_news(tickers)
    except Exception as e:  # noqa: BLE001
        print(f"[warn] 新闻流拉取异常（缺失）：{str(e)[:100]}", flush=True)
        news = {"items": [], "note": "新闻流拉取失败（缺失）", "bullish_count": 0}

    # —— 多周期分时（复用 ③ 的分钟线；失败整段缺失，不中断快照） ——
    from app.intraday import TF_NOTE

    tf, tf_series, tf_boards, tf_note = {}, {}, {}, TF_NOTE
    # —— ETF 专栏 Top30 详情的分时覆盖：det 名单由 main 从基础产物的
    #    etf.json 读入；用腾讯行情组 lite 行（仅供 _build_tf 算信号与
    #    序列，不进任何池内榜单/行情段），分钟线单独补拉 ——
    extra_rows: list[dict] = []
    if det_rows:
        try:
            pool_codes = {r["c"] for r in rows}
            want = [d for d in det_rows if d["c"] not in pool_codes]
            if want:
                dq = fetch_quotes([d["c"] for d in want])
                for d in want:
                    tp = dq.get(d["c"])
                    if not tp:
                        continue
                    p, prev = _f(tp[3]), _f(tp[4])
                    if not p or not prev:
                        continue
                    extra_rows.append({
                        "c": d["c"], "n": d.get("n") or d["c"],
                        "p": round(p, 2),
                        "pct": round((p / prev - 1) * 100, 2),
                        "amount": int(_f(tp[37])) if _f(tp[37]) else None,
                        "volume": int(_f(tp[6])) if _f(tp[6]) else None})
                if extra_rows:
                    fetched.update(
                        _fetch_tf_bars([r["c"] for r in extra_rows]))
                print(f"[info] ETF det 分时覆盖：{len(extra_rows)}/"
                      f"{len(want)} 只组装 lite 行", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] ETF det 分时覆盖失败（缺失）：{str(e)[:100]}",
                  flush=True)
            extra_rows = []
    try:
        tf, tf_series, tf_boards = _build_tf(rows, fetched, extra_rows)
        print(f"[info] 分时完成：信号 {len(tf)} 只，序列 {len(tf_series)} 只，"
              f"ORB 上破 {len(tf_boards['orb_up'])} / 5m 转强 "
              f"{len(tf_boards['strong5'])} / 共振 {len(tf_boards['resonance'])}",
              flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[warn] 分时组装异常（缺失）：{str(e)[:100]}", flush=True)
        tf_note = f"分时数据组装失败（缺失）：{str(e)[:80]}"

    top_gainers = by_pct[:20]
    top_losers = by_pct[-20:][::-1]
    top_amount = sorted((r for r in rows if r["amount"] is not None),
                        key=lambda r: -r["amount"])[:50]
    top_volume = sorted((r for r in rows if r["volume"] is not None),
                        key=lambda r: -r["volume"])[:30]
    top_turnover = sorted((r for r in rows if r.get("to") is not None),
                          key=lambda r: -r["to"])[:20]

    # —— 按时段组织的榜单：regular 恒为快照主榜（常规时段报价口径）；
    #    pre/post 仅当本班正处该时段且延长时段价有覆盖时可用，榜内
    #    p/pct 换成延长时段价（成交额/量仍为当日累计口径）；overnight
    #    免费源无覆盖恒缺失，严禁用盘后价冒充 ——
    def _ext_board(key: str, label: str) -> dict:
        if sess["key"] != key:
            return {"available": False,
                    "note": f"{label}延长时段价仅在{label}时段的快照中提供"
                            f"（Yahoo 延长时段源），本班快照时段为"
                            f"「{sess['name']}」，未覆盖{label}榜"}
        ext_rows = [r for r in rows if r.get("ext")]
        if not ext_rows:
            return {"available": False,
                    "note": f"{label}时段延长价本班未取到（Yahoo 延长时段源"
                            f"不可达或无覆盖），{label}榜缺失"}
        er = [{**r, "p": r["ext"]["price"], "pct": r["ext"]["pct"]}
              for r in ext_rows if r["ext"].get("pct") is not None]
        er_pct = sorted(er, key=lambda r: -r["pct"])
        return {"available": True,
                "note": f"{label}延长时段价（Yahoo）· 覆盖 {len(er)} 只；"
                        f"成交额/成交量为当日累计口径",
                "gainers": er_pct[:20], "losers": er_pct[-20:][::-1],
                "amount": sorted(er, key=lambda r: -(r["amount"] or 0))[:50],
                "volume": sorted(er, key=lambda r: -(r["volume"] or 0))[:30]}

    session_boards = {
        "regular": {"available": True,
                    "note": "常规时段（09:30–16:00 ET）报价口径",
                    "gainers": top_gainers, "losers": top_losers,
                    "amount": top_amount, "volume": top_volume},
        "pre": _ext_board("pre", "盘前"),
        "post": _ext_board("post", "盘后"),
        "overnight": {"available": False,
                      "note": "夜盘（20:00–04:00 ET）免费源无可靠覆盖，"
                              "不提供夜盘价（不以盘后价冒充），夜盘榜缺失"},
    }

    snap = {
        "generated_at": datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S ET"),
        "generated_at_bj": datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S 北京"),
        "mode": "live",
        "session": sess,
        "session_boards": session_boards,
        "news": news,
        "tf": tf,
        "tf_series": tf_series,
        "tf_boards": tf_boards,
        "tf_note": tf_note,
        "indices": indices,
        "quotes": {r["c"]: [r["p"], r["pct"]] for r in rows},
        "breadth": {"total": len(rows), "up": up, "down": down,
                    "flat": len(rows) - up - down},
        "surge_up": sum(1 for r in rows if r["pct"] >= SURGE_PCT),
        "surge_down": sum(1 for r in rows if r["pct"] <= -SURGE_PCT),
        "top_gainers": top_gainers,
        "top_losers": top_losers,
        "top_amount": top_amount,
        "top_volume": top_volume,
        "top_turnover": top_turnover,
        # 统一榜单全池行（2026-12-11 三榜合并）：前端一榜分段切换
        # 综合/成交额/换手需全池 amount/to，不只各榜 Top
        "board_rows": [{"c": r["c"], "n": r["n"], "p": r["p"], "pct": r["pct"],
                        "amount": r.get("amount"), "to": r.get("to")} for r in rows],
        "price_source": price_source,
        "price_counts": counts,
        "quote_note": quote_note,
    }
    print(f"[info] 快照完成：解析 {len(rows)} 只，涨 {up} / 跌 {down}，"
          f"强势 {snap['surge_up']} / 弱势 {snap['surge_down']}，"
          f"时段 {sess['name']}，延长价 {sess.get('ext_count', 0)} 只，"
          f"新闻 {len(news.get('items', []))} 条（利好 "
          f"{news.get('bullish_count', 0)}），"
          f"耗时 {time.time() - t0:.0f}s", flush=True)
    return snap


def write_snapshot(snap: dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(snap, f, ensure_ascii=False, separators=(",", ":"))


def main() -> None:
    global MIN_COUNT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "site"),
                    help="输出目录（写入 <out>/intraday.json）")
    ap.add_argument("--min-count", type=int, default=MIN_COUNT)
    args = ap.parse_args()
    MIN_COUNT = args.min_count
    path = os.path.join(args.out, "intraday.json")
    # ETF det 名单：读基础产物（日构建站点）里的 etf.json——必须赶在
    # 本班 build_etf 重写它之前；读不到就跳过 ETF 分时覆盖，不中断快照
    det_rows: list = []
    try:
        epath = os.path.join(args.out, "etf.json")
        if os.path.exists(epath):
            with open(epath, encoding="utf-8") as f:
                edoc = json.load(f)
            det_rows = [{"c": r["c"],
                         "n": r.get("cn") or r.get("n") or r["c"]}
                        for r in edoc.get("rows", []) if r.get("det")]
    except Exception as e:  # noqa: BLE001
        print(f"[warn] ETF det 名单读取失败（跳过覆盖）：{str(e)[:100]}",
              flush=True)
    snap = build_snapshot(det_rows)  # 数据不足会抛错 → 非零退出、不写文件
    write_snapshot(snap, path)
    print(f"[done] intraday.json → {path}", flush=True)
    # 宏观复检：随快照节奏重拉官方宏观序列写 macro.json（前端总览优先
    # 读它、缺失时回退日构建 market.json 的宏观段）。宏观源为低频官方
    # 发布（FRED/BLS/纽约联储/财政部），复检只更新「最近复检时间」与
    # 各序列自身最新一期；整段独立兜底，失败不影响盘中快照本体。
    try:
        from app.market import macro_strip

        macro_doc = {
            "generated_at": datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S ET"),
            "generated_at_bj": datetime.now(BJ).strftime(
                "%Y-%m-%d %H:%M:%S 北京"),
            "macro": macro_strip(),
        }
        mpath = os.path.join(args.out, "macro.json")
        with open(mpath, "w", encoding="utf-8") as f:
            json.dump(macro_doc, f, ensure_ascii=False, separators=(",", ":"))
        ok_n = sum(1 for i in macro_doc["macro"]["items"] if i["available"])
        print(f"[done] macro.json → {mpath}（{ok_n}/"
              f"{len(macro_doc['macro']['items'])} 项可用）", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[warn] 宏观复检失败（不影响盘中快照）：{str(e)[:120]}",
              flush=True)
    # ETF 专栏：并入同一快照通道（写 <out>/etf.json，随整站 artifact
    # 合并部署）；失败只跳过 ETF，不影响盘中快照本体
    try:
        import build_etf

        build_etf.build_etf_section(args.out, with_details=False)
    except Exception as e:  # noqa: BLE001
        print(f"[warn] ETF 专栏构建失败（不影响盘中快照）：{str(e)[:120]}",
              flush=True)


if __name__ == "__main__":
    main()
