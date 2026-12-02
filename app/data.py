"""数据层：美股日线 K 线（腾讯美股通道）+ 本地文件缓存。

数据源实测（2026-12-02，本机出口）：
- 腾讯 fqkline 可用：web.ifzq.gtimg.cn / ifzq.gtimg.cn /
  proxy.finance.qq.com/ifzqgtimg 三入口轮换，param=us{TICKER}.{后缀},day,,,N,qfq
  返回前复权日线（本机单入口偶发 HTTP 501，轮换+重试后稳定）；qfq 拉空时
  降级未复权 day 字段。单次最多约 320 根。
- Yahoo Finance 本机不可达（SSL 错误）；Stooq 免费 CSV 被其 JS 浏览器
  验证墙拦截，本机不可用。故主源定为腾讯，口径在页面/报告中标注。
全部免费、无需 token。缓存 6 小时（data/cache/<ticker>.csv）。
"""
from __future__ import annotations

import os
import time

import pandas as pd
import requests

from .universe import BY_TICKER

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "cache")
os.makedirs(CACHE_DIR, exist_ok=True)
CACHE_TTL = 6 * 3600
_HEADERS = {"Referer": "https://gu.qq.com/", "User-Agent": "Mozilla/5.0"}
_HOSTS = ["https://web.ifzq.gtimg.cn", "https://ifzq.gtimg.cn",
          "https://proxy.finance.qq.com/ifzqgtimg"]


def tencent_code(ticker: str) -> str:
    u = BY_TICKER.get(ticker)
    if u:
        return u["tencent"]
    return f"us{ticker}.OQ"  # 池外代码默认纳斯达克后缀


def _fetch_kline(code: str, count: int) -> pd.DataFrame:
    last_err = None
    for adjust in ("qfq", ""):  # 先前复权，拉空降级未复权
        param = f"{code},day,,,{count},{adjust}" if adjust else f"{code},day,,,{count},"
        for host in _HOSTS:
            for attempt in range(2):
                try:
                    r = requests.get(f"{host}/appstock/app/fqkline/get",
                                     params={"param": param},
                                     headers=_HEADERS, timeout=20)
                    payload = r.json()
                    node = (payload.get("data") or {}).get(code) or {}
                    rows = node.get("qfqday") or node.get("day") or []
                    if not rows:
                        raise RuntimeError("空数据")
                    rows = [row[:6] for row in rows]
                    df = pd.DataFrame(rows, columns=["date", "open", "close", "high", "low", "volume"])
                    df["date"] = pd.to_datetime(df["date"])
                    for c in ["open", "close", "high", "low", "volume"]:
                        df[c] = pd.to_numeric(df[c], errors="coerce")
                    df = df.dropna().reset_index(drop=True)
                    df.attrs["source"] = f"tencent({adjust or 'raw'})"
                    return df
                except Exception as e:  # noqa: BLE001
                    last_err = e
                    time.sleep(0.6 * (attempt + 1))
    raise RuntimeError(f"腾讯美股K线全入口失败: {last_err}")


def get_bars(ticker: str, count: int = 400, use_cache: bool = True) -> pd.DataFrame:
    """取日线 DataFrame：date/open/close/high/low/volume（前复权优先），按日期升序。"""
    ticker = str(ticker).strip().upper()
    cache_file = os.path.join(CACHE_DIR, f"{ticker.replace('.', '_')}.csv")
    if use_cache and os.path.exists(cache_file) and time.time() - os.path.getmtime(cache_file) < CACHE_TTL:
        df = pd.read_csv(cache_file, parse_dates=["date"])
        if len(df) >= 60:
            return df.tail(count).reset_index(drop=True)
    df = _fetch_kline(tencent_code(ticker), count)
    if len(df) < 30:
        raise RuntimeError(f"{ticker} 数据不足（{len(df)} 根）")
    try:
        df.to_csv(cache_file, index=False)
    except Exception:  # noqa: BLE001
        pass
    return df.tail(count).reset_index(drop=True)


def get_name(ticker: str) -> str:
    u = BY_TICKER.get(str(ticker).strip().upper())
    return u["name_cn"] if u else str(ticker)
