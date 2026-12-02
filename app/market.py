"""市场层三件套（第二批）：市值热力图数据 / 自研恐慌贪婪指数 / 宏观条。

口径与数据源（全部免费、无 token，2026-12-02 本机出口实测）：
- 市值：腾讯美股批量行情（qt.gtimg.cn，与盘中快照同源）。个股取字段 45
  「总市值」（单位亿美元，AAPL 实测 51035.57 ≈ $5.10 万亿，与价×总股本
  互验一致）；ETF 无总市值字段，用现价 × 字段 71（基金份额）折算。
  拉不到市值的标的以成交额（价×量）作面积代理并在产物里标注口径。
- 恐慌贪婪：**自研指数，不是 CNN 官方 Fear & Greed**（CNN 为专有 7 因子、
  无公开授权接口）。本指数 5 因子、权重与映射全部公开（见 fear_greed 的
  docstring 与页面口径区）。Put/Call 因子**未纳入**：CBOE 官方统计文件
  （www.cboe.com/publish/.../totalpc.csv）在构建出口实测超时不可达，
  按「能验证才纳入」原则排除并在口径中写明。
  VIX 因子用 CBOE 官方 VIX 历史 CSV（cdn.cboe.com 可达，实测最新
  2026-12-01 收盘 19.26）。
- 宏观条：底层即 MacroMicro 所用的官方序列。每项按 [FRED graph CSV →
  发布机构官方源] 顺序取数并标注实际来源：FRED（fred.stlouisfed.org）
  本机出口实测超时，纽约联储 EFFR API / BLS 公共 API / 美财政部
  yield.xml 均实测可达且为同一官方数据。美元广义贸易加权指数
  （DTWEXBGS）只有 FRED 一路，FRED 不可达时该项如实缺失。
  每项的日期都是序列自身的最新一期，绝不把旧数据当现值。
"""
from __future__ import annotations

import time
import xml.etree.ElementTree as ET

import requests

_UA = {"User-Agent": "Mozilla/5.0"}
_TC_HEADERS = {"Referer": "https://gu.qq.com/", "User-Agent": "Mozilla/5.0"}


def _get(url: str, timeout: int = 25, headers: dict | None = None,
         retries: int = 1) -> requests.Response:
    last = None
    for i in range(retries + 1):
        try:
            r = requests.get(url, headers=headers or _UA, timeout=timeout)
            if r.status_code == 200:
                return r
            last = RuntimeError(f"HTTP {r.status_code}")
        except Exception as e:  # noqa: BLE001
            last = e
        if i < retries:
            time.sleep(1.0)
    raise RuntimeError(f"GET 失败 {url[:60]}: {last}")


def _r2(x) -> float | None:
    try:
        return round(float(x), 2)
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------- 市值 ----
def market_caps(tickers: list[str]) -> dict[str, dict]:
    """腾讯批量行情取市值：{ticker: {cap_e8usd, price, chg, shares_e}}。

    cap_e8usd 单位亿美元。个股 = 字段 45（总市值）；ETF（字段 45 空）=
    现价 × 字段 71（份额）/ 1e8。整批失败返回 {}，单只缺失不进 dict。
    """
    out: dict[str, dict] = {}
    for i in range(0, len(tickers), 60):
        chunk = tickers[i:i + 60]
        try:
            r = _get("https://qt.gtimg.cn/q=" + ",".join("us" + t for t in chunk),
                     timeout=30, headers=_TC_HEADERS)
            text = r.content.decode("gbk", errors="ignore")
        except Exception:  # noqa: BLE001
            continue
        for line in text.split(";"):
            line = line.strip()
            if not line.startswith("v_") or '="' not in line:
                continue
            sym = line[2:line.index("=")][2:]  # usAAPL.OQ → AAPL.OQ
            ticker = sym.split(".")[0]
            parts = line[line.index('="') + 2:].rstrip('"').split("~")
            if len(parts) < 72:
                continue

            def f(idx):
                try:
                    return float(parts[idx])
                except Exception:  # noqa: BLE001
                    return None

            price, chg = f(3), f(32)
            cap = f(45)
            if cap is None and price and f(71):
                cap = price * f(71) / 1e8  # ETF：现价 × 份额 → 亿美元
            if cap:
                out[ticker] = {"cap": round(cap, 1), "price": price,
                               "chg": chg}
    return out


# ---------------------------------------------------------- 恐慌贪婪 ----
def _clamp100(x: float) -> float:
    return max(0.0, min(100.0, x))


def _vix_latest() -> tuple[float, str] | None:
    """CBOE 官方 VIX 历史 CSV → (最新收盘, 日期)。只解析尾部行。"""
    r = _get("https://cdn.cboe.com/api/global/us_indices/daily_prices/"
             "VIX_History.csv", timeout=40)
    lines = r.text.strip().splitlines()
    for line in reversed(lines[1:]):
        p = line.split(",")
        if len(p) >= 5:
            try:
                return float(p[4]), p[0]
            except Exception:  # noqa: BLE001
                continue
    return None


def fear_greed(bars: dict[str, "object"], tickers: list[str],
               etf_tickers: set[str]) -> dict:
    """自研恐慌贪婪指数（0–100）。因子与映射（公开口径）：

    1. 市场动量（权重 25）：SPY 收盘相对 125 日均线偏离 dev% →
       score = clamp(50 + 5×dev)（+10% → 100，−10% → 0）。
    2. 近高广度（权重 20）：池内个股（不含 ETF 代理）收盘 ≥ 52 周
       （252 日）最高价 95% 的占比 % → score = 占比。
    3. 涨跌广度（权重 20）：池内个股当日上涨占比 % → score = 占比。
    4. 波动率 VIX（权重 20）：CBOE VIX 收盘 → score =
       clamp((45 − VIX) / (45 − 11) × 100)（VIX 11 → 100，45 → 0）。
    5. 股债相对强弱（权重 15）：SPY 与 TLT 近 20 日涨幅差 diff% →
       score = clamp(50 + 5×diff)。
    Put/Call 因子未纳入（CBOE 官方统计文件构建出口不可达，见模块头）。
    综合分 = 可用因子按权重归一化加权；缺失因子如实标注、权重重分配。
    分档：0–24 极度恐惧 / 25–44 恐惧 / 45–55 中性 / 56–74 贪婪 /
    75–100 极度贪婪。
    """
    import pandas as pd  # 局部导入：bars 为 data.get_bars 的 DataFrame

    factors: list[dict] = []

    def add(key, name, weight, score, value_txt, source):
        factors.append({"key": key, "name": name, "weight": weight,
                        "score": (_r2(score) if score is not None else None),
                        "value": value_txt, "source": source,
                        "available": score is not None})

    spy = bars.get("SPY")
    # 1 动量
    if spy is not None and len(spy) >= 126:
        c = spy["close"]
        ma125 = float(c.tail(125).mean())
        dev = (float(c.iloc[-1]) / ma125 - 1) * 100
        add("momentum", "市场动量（SPY vs 125 日均线）", 25,
            _clamp100(50 + 5 * dev),
            f"SPY {float(c.iloc[-1]):.2f}，偏离 125 日均线 {dev:+.2f}%",
            "腾讯日线（SPY 代理标普500）")
    else:
        add("momentum", "市场动量（SPY vs 125 日均线）", 25, None,
            "SPY 日线不足（缺失）", "腾讯日线（SPY 代理标普500）")
    # 2 近高广度 + 3 涨跌广度（同遍历）
    stocks = [t for t in tickers if t not in etf_tickers]
    near_high = up = counted_h = counted_b = 0
    for t in stocks:
        df = bars.get(t)
        if df is None or len(df) < 60:
            continue
        counted_b += 1
        if float(df["close"].iloc[-1]) > float(df["close"].iloc[-2]):
            up += 1
        if len(df) >= 200:
            counted_h += 1
            hi = float(df["high"].tail(252).max())
            if hi > 0 and float(df["close"].iloc[-1]) >= 0.95 * hi:
                near_high += 1
    if counted_h >= 30:
        pct = near_high / counted_h * 100
        add("breadth_high", "近高广度（距 52 周高点 ≤5% 占比）", 20,
            _clamp100(pct),
            f"{near_high}/{counted_h} 只在 52 周高点 5% 以内（{pct:.1f}%）",
            "精选池个股日线自算（池口径，非全市场）")
    else:
        add("breadth_high", "近高广度（距 52 周高点 ≤5% 占比）", 20, None,
            "样本不足（缺失）", "精选池个股日线自算（池口径，非全市场）")
    if counted_b >= 30:
        pct = up / counted_b * 100
        add("breadth_up", "涨跌广度（当日上涨占比）", 20, _clamp100(pct),
            f"{up}/{counted_b} 只上涨（{pct:.1f}%）",
            "精选池个股日线自算（池口径，非全市场）")
    else:
        add("breadth_up", "涨跌广度（当日上涨占比）", 20, None,
            "样本不足（缺失）", "精选池个股日线自算（池口径，非全市场）")
    # 4 VIX
    try:
        vix = _vix_latest()
    except Exception:  # noqa: BLE001
        vix = None
    if vix:
        v, d = vix
        add("vix", "波动率（VIX 指数）", 20,
            _clamp100((45 - v) / (45 - 11) * 100),
            f"VIX 收盘 {v:.2f}（{d}）", "CBOE 官方 VIX 历史数据")
    else:
        add("vix", "波动率（VIX 指数）", 20, None, "VIX 数据拉取失败（缺失）",
            "CBOE 官方 VIX 历史数据")
    # 5 股债相对强弱
    tlt = bars.get("TLT")
    if (spy is not None and tlt is not None and len(spy) > 21
            and len(tlt) > 21):
        rs = (float(spy["close"].iloc[-1]) / float(spy["close"].iloc[-21]) - 1) * 100
        rb = (float(tlt["close"].iloc[-1]) / float(tlt["close"].iloc[-21]) - 1) * 100
        diff = rs - rb
        add("stock_bond", "股债相对强弱（SPY vs TLT · 20 日）", 15,
            _clamp100(50 + 5 * diff),
            f"SPY 20 日 {rs:+.2f}% vs TLT {rb:+.2f}%，差 {diff:+.2f}%",
            "腾讯日线（TLT 为 20 年期美债 ETF，不进榜单）")
    else:
        add("stock_bond", "股债相对强弱（SPY vs TLT · 20 日）", 15, None,
            "SPY/TLT 日线不足（缺失）", "腾讯日线")
    avail = [f for f in factors if f["available"]]
    if avail:
        wsum = sum(f["weight"] for f in avail)
        score = round(sum(f["score"] * f["weight"] for f in avail) / wsum)
    else:
        score = None
    band = None
    if score is not None:
        band = ("极度恐惧" if score <= 24 else "恐惧" if score <= 44 else
                "中性" if score <= 55 else "贪婪" if score <= 74 else "极度贪婪")
    return {"score": score, "band": band, "factors": factors,
            "method": "自研 5 因子加权（动量 25 / 近高广度 20 / 涨跌广度 20 / "
                      "VIX 20 / 股债强弱 15），缺失因子权重按可用因子归一化",
            "not_cnn": "自研指数，非 CNN Fear & Greed（CNN 为专有 7 因子、"
                       "无公开授权接口）；Put/Call 因子因 CBOE 官方统计文件"
                       "在构建出口不可达未纳入"}


# ------------------------------------------------------------- 宏观条 ----
def _fred(sid: str) -> list[tuple[str, float]]:
    """FRED graph CSV（免 key）→ [(date, value)] 升序，去掉缺失点。"""
    r = _get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}",
             timeout=20, retries=0)
    out = []
    for line in r.text.strip().splitlines()[1:]:
        p = line.split(",")
        if len(p) == 2 and p[1] not in ("", "."):
            try:
                out.append((p[0], float(p[1])))
            except Exception:  # noqa: BLE001
                pass
    if not out:
        raise RuntimeError(f"FRED {sid} 空")
    return out


def _bls(sid: str) -> list[tuple[str, float]]:
    """BLS 公共 API v1（免 key）→ [(YYYY-MM, value)] 升序（月度）。"""
    import datetime as _dt

    y = _dt.date.today().year
    r = _get(f"https://api.bls.gov/publicAPI/v1/timeseries/data/{sid}"
             f"?startyear={y - 2}&endyear={y}", timeout=30)
    data = r.json()["Results"]["series"][0]["data"]
    out = []
    for d in data:
        per = d.get("period", "")
        if not per.startswith("M") or per == "M13":
            continue
        try:
            out.append((f"{d['year']}-{int(per[1:]):02d}", float(d["value"])))
        except Exception:  # noqa: BLE001
            pass  # 值为空（如停摆期缺口）跳过，调用方按可得期计算
    out.sort()
    if not out:
        raise RuntimeError(f"BLS {sid} 空")
    return out


def _nyfed_effr() -> list[tuple[str, float]]:
    r = _get("https://markets.newyorkfed.org/api/rates/unsecured/effr/"
             "last/25.json", timeout=30)
    rows = r.json().get("refRates") or []
    out = sorted((x["effectiveDate"], float(x["percentRate"]))
                 for x in rows if x.get("percentRate") is not None)
    if not out:
        raise RuntimeError("NYFed EFFR 空")
    return out


def _treasury_10y() -> list[tuple[str, float]]:
    """美财政部 yield.xml → [(YYYY-MM-DD, 10Y%)]（文件内全部日期）。"""
    r = _get("https://home.treasury.gov/sites/default/files/interest-rates/"
             "yield.xml", timeout=30)
    root = ET.fromstring(r.content)
    out = []
    for g in root.iter("G_NEW_DATE"):
        date_txt = bc = None
        for el in g.iter():
            if el.tag == "BID_CURVE_DATE":
                date_txt = el.text
            elif el.tag == "BC_10YEAR" and el.text:
                bc = el.text
        if date_txt and bc:
            import datetime as _dt

            d = _dt.datetime.strptime(date_txt.strip(), "%d-%b-%y")
            out.append((d.strftime("%Y-%m-%d"), float(bc)))
    out.sort()
    if not out:
        raise RuntimeError("Treasury yield.xml 无 10Y")
    return out


def _mk(key, name, unit, series, source, fmt="{:.2f}", delta_unit=None):
    """series 升序 [(date, value)] → 宏观条一项（最新值 + 自身日期 + 环比）。"""
    date, val = series[-1]
    prev = series[-2][1] if len(series) > 1 else None
    return {"key": key, "name": name, "unit": unit, "available": True,
            "value": _r2(val), "value_txt": fmt.format(val),
            "date": date, "prev": _r2(prev) if prev is not None else None,
            "delta": (_r2(val - prev) if prev is not None else None),
            "delta_unit": delta_unit or unit, "source": source}


def _missing(key, name, unit, note):
    return {"key": key, "name": name, "unit": unit, "available": False,
            "value": None, "value_txt": "缺失", "date": None, "prev": None,
            "delta": None, "delta_unit": unit, "source": note}


def macro_strip() -> dict:
    """宏观条 5 项：联邦基金有效利率 / CPI 同比 / 10 年美债 / 失业率 /
    美元广义指数。每项独立取数、独立成败，失败标缺失不拖累整条。"""
    items: list[dict] = []
    # 1 联邦基金有效利率：FRED DFF → 纽约联储 EFFR（同一官方数据）
    try:
        items.append(_mk("ffr", "联邦基金有效利率", "%", _fred("DFF"),
                         "FRED DFF"))
    except Exception:  # noqa: BLE001
        try:
            items.append(_mk("ffr", "联邦基金有效利率", "%", _nyfed_effr(),
                             "纽约联储 EFFR（FRED 不可达时兜底）"))
        except Exception:  # noqa: BLE001
            items.append(_missing("ffr", "联邦基金有效利率", "%",
                                  "FRED 与纽约联储均不可达"))
    # 2 CPI 同比：FRED CPIAUCSL → BLS 同序列自算同比（找最近可算月）
    def _cpi_yoy(series):
        by = dict(series)
        keys = sorted(by)
        for k in reversed(keys):
            y, m = int(k[:4]), int(k[5:7])
            prev_k = f"{y - 1}-{m:02d}"
            if prev_k in by:
                yoy = (by[k] / by[prev_k] - 1) * 100
                # 上一个可算月同比（环比方向用）
                prev_yoy = None
                idx = keys.index(k)
                for k2 in reversed(keys[:idx]):
                    y2, m2 = int(k2[:4]), int(k2[5:7])
                    pk2 = f"{y2 - 1}-{m2:02d}"
                    if pk2 in by:
                        prev_yoy = (by[k2] / by[pk2] - 1) * 100
                        break
                return k, yoy, prev_yoy
        raise RuntimeError("无可算同比月份")

    cpi_done = False
    for src_name, fn in (("FRED CPIAUCSL", lambda: _fred("CPIAUCSL")),
                         ("BLS CPI（FRED 不可达时兜底）",
                          lambda: _bls("CUSR0000SA0"))):
        try:
            k, yoy, prev_yoy = _cpi_yoy(fn())
            items.append({"key": "cpi", "name": "CPI 同比", "unit": "%",
                          "available": True, "value": _r2(yoy),
                          "value_txt": f"{yoy:.2f}", "date": k,
                          "prev": _r2(prev_yoy) if prev_yoy is not None else None,
                          "delta": (_r2(yoy - prev_yoy)
                                    if prev_yoy is not None else None),
                          "delta_unit": "个百分点", "source": src_name})
            cpi_done = True
            break
        except Exception:  # noqa: BLE001
            continue
    if not cpi_done:
        items.append(_missing("cpi", "CPI 同比", "%",
                              "FRED 与 BLS 均不可达或无可算同比月份"))
    # 3 10 年期美债收益率：FRED DGS10 → 财政部 yield.xml
    try:
        items.append(_mk("us10y", "10 年期美债收益率", "%", _fred("DGS10"),
                         "FRED DGS10"))
    except Exception:  # noqa: BLE001
        try:
            items.append(_mk("us10y", "10 年期美债收益率", "%",
                             _treasury_10y(),
                             "美财政部收益率曲线（FRED 不可达时兜底）"))
        except Exception:  # noqa: BLE001
            items.append(_missing("us10y", "10 年期美债收益率", "%",
                                  "FRED 与财政部均不可达"))
    # 4 失业率：FRED UNRATE → BLS 同序列
    try:
        items.append(_mk("unrate", "失业率", "%", _fred("UNRATE"),
                         "FRED UNRATE"))
    except Exception:  # noqa: BLE001
        try:
            items.append(_mk("unrate", "失业率", "%", _bls("LNS14000000"),
                             "BLS（FRED 不可达时兜底）"))
        except Exception:  # noqa: BLE001
            items.append(_missing("unrate", "失业率", "%",
                                  "FRED 与 BLS 均不可达"))
    # 5 美元广义贸易加权指数：仅 FRED DTWEXBGS
    try:
        items.append(_mk("dxy", "美元广义贸易加权指数", "", _fred("DTWEXBGS"),
                         "FRED DTWEXBGS"))
    except Exception:  # noqa: BLE001
        items.append(_missing("dxy", "美元广义贸易加权指数", "",
                              "仅 FRED DTWEXBGS 一路，本次不可达"))
    return {"items": items,
            "note": "数据为各序列自身最新一期（日期逐项标注）；源为 FRED 及"
                    "发布机构官方接口，与 MacroMicro 底层数据同源"}
