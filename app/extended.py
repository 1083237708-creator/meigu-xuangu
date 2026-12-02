"""延长时段（盘前/盘后）报价：Yahoo Finance 路线，GitHub Actions 环境专用。

本机（VM 出口）实测 Yahoo 不可达（SSL 失败），腾讯美股 73 字段逐一核对后
确认无盘前/盘后价字段，所以延长时段价只能走 Yahoo，且只能在 Actions
出口下工作。本模块的字段名（v7 quote 的 preMarketPrice /
postMarketPrice / preMarketChangePercent / postMarketChangePercent；
v8 chart 的 meta.regularMarketPrice / chartPreviousClose 与 1 分钟序列）
**未在本机验证过**，全部取值都做判空/类型校验，任何一步失败返回空 dict，
上层据此把延长时段标为缺失——绝不拿常规时段价冒充延长时段价。

策略：先探活 v7 quote 批量接口（一次 60 只）；探活失败立即整体放弃
（避免在本机这类 Yahoo 不可达环境里逐只超时拖死快照）。quote 拿到但
个别代码字段缺失时，用 v8 chart（includePrePost 的 1 分钟序列最后一根）
对少量代码兜底（上限 EXT_CHART_MAX 只，线程池并发，单只超时 6 秒）。
夜盘（20:00–04:00 ET）免费源基本无覆盖，本模块不处理夜盘。
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time as dtime

import requests

_UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/120.0 Safari/537.36"}
_QUOTE_URLS = [
    "https://query2.finance.yahoo.com/v7/finance/quote?symbols={}",
    "https://query1.finance.yahoo.com/v7/finance/quote?symbols={}",
]
_CHART_URL = ("https://query1.finance.yahoo.com/v8/finance/chart/{}"
              "?range=1d&interval=1m&includePrePost=true")
EXT_CHART_MAX = 60
BATCH = 60


def _num(x) -> float | None:
    try:
        v = float(x)
        return v if v == v and v > 0 else None
    except Exception:  # noqa: BLE001
        return None


def _pctnum(x) -> float | None:
    """涨跌幅字段：允许负数与 0，只排除 NaN/非数。"""
    try:
        v = float(x)
        return v if v == v else None
    except Exception:  # noqa: BLE001
        return None


def _quote_batch(tickers: list[str]) -> dict[str, dict] | None:
    """v7 quote 批量拉取；接口不可用返回 None（触发整体放弃/兜底判定）。"""
    out: dict[str, dict] = {}
    ok_any = False
    for i in range(0, len(tickers), BATCH):
        chunk = tickers[i:i + BATCH]
        got = None
        for tpl in _QUOTE_URLS:
            try:
                r = requests.get(tpl.format(",".join(chunk)), headers=_UA,
                                 timeout=12)
                if r.status_code == 200:
                    got = (r.json().get("quoteResponse") or {}).get("result")
                    if got is not None:
                        break
            except Exception:  # noqa: BLE001
                continue
        if got is None:
            return None if not ok_any else out
        ok_any = True
        for row in got:
            sym = row.get("symbol")
            if sym:
                out[sym] = row
    return out if ok_any else None


def _chart_ext(ticker: str, session_key: str, now_et: datetime) -> dict | None:
    """v8 chart 兜底：1 分钟含盘前盘后序列的最后一根 ≈ 当前延长时段价。"""
    try:
        r = requests.get(_CHART_URL.format(ticker), headers=_UA, timeout=6)
        if r.status_code != 200:
            return None
        res = ((r.json().get("chart") or {}).get("result") or [None])[0]
        if not res:
            return None
        meta = res.get("meta") or {}
        reg = _num(meta.get("regularMarketPrice"))
        prev = _num(meta.get("chartPreviousClose"))
        ts = res.get("timestamp") or []
        closes = ((res.get("indicators") or {}).get("quote") or [{}])[0] \
            .get("close") or []
        last_px = last_ts = None
        for t, c in zip(ts, closes):
            if c is not None:
                last_px, last_ts = float(c), t
        if last_px is None or last_ts is None:
            return None
        # 只接受落在当前延长时段内的最后一根（防拿到常规时段收盘价冒充）
        last_dt = datetime.fromtimestamp(last_ts, tz=now_et.tzinfo)
        if last_dt.date() != now_et.date():
            return None
        lt = last_dt.time()
        if session_key == "post" and not (dtime(16, 0) <= lt <= dtime(20, 5)):
            return None
        if session_key == "pre" and not (dtime(4, 0) <= lt <= dtime(9, 35)):
            return None
        base = reg if session_key == "post" else prev
        pct = round((last_px / base - 1) * 100, 2) if base else None
        return {"price": round(last_px, 2), "pct": pct, "src": "Yahoo 延长时段"}
    except Exception:  # noqa: BLE001
        return None


def fetch_extended(tickers: list[str], session_key: str,
                   now_et: datetime,
                   quotes: dict[str, dict] | None = None) -> dict[str, dict]:
    """拉盘前/盘后价 → {ticker: {price, pct, src}}。失败/无数据返回 {}。

    session_key 只接受 "pre" / "post"；其余时段直接返回 {}。
    quotes 复用：调用方已拉过 v7 quote 批量时把结果（{ticker: 原始行}）
    传进来避免重复请求；传 {} 表示调用方已探明 v7 不可用——跳过 v7
    探活、直接走 v8 chart 兜底（v7 返 401 需 crumb 时 chart 仍可用）。
    """
    if session_key not in ("pre", "post") or not tickers:
        return {}
    if quotes is None:
        quotes = _quote_batch(tickers)
    if quotes is None:
        # Yahoo 整体不可达（如本机环境）：立即放弃，不逐只兜底拖时间
        return {}
    price_key = "preMarketPrice" if session_key == "pre" else "postMarketPrice"
    pct_key = ("preMarketChangePercent" if session_key == "pre"
               else "postMarketChangePercent")
    out: dict[str, dict] = {}
    missing: list[str] = []
    for t in tickers:
        row = quotes.get(t) or {}
        px = _num(row.get(price_key))
        if px is not None:
            pct = _pctnum(row.get(pct_key))
            out[t] = {"price": round(px, 2),
                      "pct": round(pct, 2) if pct is not None else None,
                      "src": "Yahoo 延长时段"}
        else:
            missing.append(t)
    # quote 缺字段的少量代码用 chart 兜底（上限保护快照时延）
    todo = missing[:EXT_CHART_MAX]
    if todo:
        with ThreadPoolExecutor(max_workers=10) as ex:
            for t, ext in zip(todo, ex.map(
                    lambda x: _chart_ext(x, session_key, now_et), todo)):
                if ext:
                    out[t] = ext
    return out
