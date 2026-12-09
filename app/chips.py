"""筹码峰 / 筹码分布（CYQ，换手衰减成本分布 · 日线口径）。

与 A 股站 duowei-quant/app/chips.py 同一套算法移植（通达信筹码分布的
公开算法思路，自行实现）：
- 回溯最近 `days` 个交易日（默认 250），价格区间 [最低低价, 最高高价]
  等分为 `bins` 档（默认 120）。
- 逐日迭代：先按当日换手率 tr 衰减已有筹码（× (1-tr)），再把当日成交
  按「三角分布」注入当日 [low, high] 区间——峰值在当日均价
  (开+高+低+收)/4 处，low/high 两端权重为 0；锁价日（high==low）
  全部注入该价位一档。当日注入总量 = tr（tr 上限 1.0）。
- 输出：分布直方图（档位价格 + 权重%）、当前价获利比例、平均成本、
  90%/70% 成本集中区（筹码累积 5%~95% / 15%~85% 对应价格区间）。

美股口径差异（与 A 股版的区别只在换手率来源）：
- 换手率 tr = 当日成交量（股）/ 总股本。总股本取腾讯美股行情：
  字段 45「总市值」（亿美元）÷ 字段 3 现价推算；个股字段 45 缺失时
  回退字段 71（份额，ETF 口径）。7 天文件缓存（data/cache/）。
- 用当前总股本回溯全部历史（拆股已反映在复权价与当前股本上，是
  日线近似的标准做法，与 A 股版用当前流通股本同理）。
- 取不到股本 → 返回 available=False，页面如实回退到量价分布直方图
  并标注「股数缺失，按量价分布显示」，不假装是筹码峰。

口径声明：这是日线近似——真实筹码分布需要逐笔成交与真实换手，
免费日线只能做到区间三角分布近似，页面标注「筹码峰 · 换手衰减
成本分布（日线）」。
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
import requests

_QQ_H = {"Referer": "https://gu.qq.com/", "User-Agent": "Mozilla/5.0"}
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(_ROOT, "data", "cache")
SHARES_TTL = 7 * 24 * 3600
NOTE = ("换手衰减成本分布（日线近似）：回溯期内成交按当日价格区间三角分布"
        "注入、按当日换手率（成交量÷总股本）逐日衰减；总股本由腾讯行情"
        "总市值÷现价推算，非逐笔真实筹码")


def _quote_fields(ticker: str) -> dict | None:
    """腾讯美股行情关键字段：[3]现价 [45]总市值(亿美元) [71]份额。"""
    try:
        r = requests.get(f"https://qt.gtimg.cn/q=us{ticker}", headers=_QQ_H,
                         timeout=10)
        text = r.content.decode("gbk", errors="ignore")
    except Exception:  # noqa: BLE001
        return None
    for line in text.split(";"):
        line = line.strip()
        if not line.startswith("v_") or '="' not in line:
            continue
        parts = line[line.index('="') + 2:].rstrip('"').split("~")
        if len(parts) <= 71:
            return None

        def f(i):
            try:
                return float(parts[i])
            except Exception:  # noqa: BLE001
                return None

        return {"price": f(3), "cap_e8usd": f(45), "shares71": f(71)}
    return None


def shares_outstanding(ticker: str) -> float | None:
    """总股本（股）：腾讯行情总市值÷现价推算，7 天缓存；失败返回 None。"""
    fn = os.path.join(CACHE_DIR,
                      f"shares_{ticker.replace('.', '_')}.json")
    try:
        if os.path.exists(fn) and time.time() - os.path.getmtime(fn) < SHARES_TTL:
            with open(fn, encoding="utf-8") as fh:
                got = json.load(fh).get("shares")
            if got:
                return float(got)
    except Exception:  # noqa: BLE001
        pass
    q = _quote_fields(ticker)
    if not q:
        return None
    shares = None
    if q.get("cap_e8usd") and q.get("price"):
        shares = q["cap_e8usd"] * 1e8 / q["price"]
    elif q.get("shares71"):
        shares = q["shares71"]
    if not shares or shares <= 0:
        return None
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(fn, "w", encoding="utf-8") as fh:
            json.dump({"shares": shares}, fh)
    except Exception:  # noqa: BLE001
        pass
    return float(shares)


def _turnover_series(df: pd.DataFrame, shares: float) -> np.ndarray:
    """逐日换手率（小数，0~1）：成交量（股）/ 总股本，封顶 1.0。"""
    vol = df["volume"].astype(float).to_numpy()
    return np.clip(vol / shares, 0.0, 1.0)


def chip_distribution(df: pd.DataFrame, ticker: str, days: int = 250,
                      bins: int = 120) -> dict:
    """筹码分布主函数。失败/数据不足一律返回 {"available": False, ...}。"""
    try:
        if df is None or len(df) < 20:
            return {"available": False, "note": "日线不足 20 根，筹码缺失"}
        d = df.tail(days).reset_index(drop=True)
        shares = shares_outstanding(ticker)
        if not shares:
            return {"available": False,
                    "note": "股数未取到（腾讯行情总市值缺失），按量价分布显示"}
        tr = _turnover_series(d, shares)
        lo = float(d["low"].min())
        hi = float(d["high"].max())
        if not hi > lo > 0:
            return {"available": False, "note": "价格区间异常，筹码缺失"}
        edges = np.linspace(lo, hi, bins + 1)
        centers = (edges[:-1] + edges[1:]) / 2
        chips = np.zeros(bins)
        o = d["open"].to_numpy(float)
        h = d["high"].to_numpy(float)
        lw = d["low"].to_numpy(float)
        c = d["close"].to_numpy(float)
        for i in range(len(d)):
            t = float(tr[i])
            if t <= 0:
                continue
            chips *= (1.0 - t)
            if h[i] <= lw[i]:
                j = int(np.clip(np.searchsorted(edges, c[i]) - 1, 0, bins - 1))
                chips[j] += t
                continue
            avg = (o[i] + h[i] + lw[i] + c[i]) / 4.0
            # 三角分布：[low, avg] 线性升、[avg, high] 线性降，端点为 0
            w = np.where(centers <= avg,
                         (centers - lw[i]) / max(avg - lw[i], 1e-9),
                         (h[i] - centers) / max(h[i] - avg, 1e-9))
            w = np.clip(w, 0.0, None)
            s = w.sum()
            if s > 0:
                chips += t * w / s
        total = chips.sum()
        if total <= 0:
            return {"available": False, "note": "回溯期无有效成交，筹码缺失"}
        weights = chips / total
        cur = float(c[-1])
        profit = float(weights[centers <= cur].sum()) * 100
        avg_cost = float((weights * centers).sum())
        cum = np.cumsum(weights)

        def pct_price(p: float) -> float:
            j = int(np.searchsorted(cum, p))
            return float(centers[min(j, bins - 1)])

        payload = {
            "available": True,
            "bins": [round(float(x), 2) for x in centers],
            "weights": [round(float(x) * 100, 2) for x in weights],
            "current": round(cur, 2),
            "profit_pct": round(profit, 1),
            "avg_cost": round(avg_cost, 2),
            "zone90": [round(pct_price(0.05), 2), round(pct_price(0.95), 2)],
            "zone70": [round(pct_price(0.15), 2), round(pct_price(0.85), 2)],
            "days": int(len(d)),
            "note": NOTE,
        }
        # 前端按周期/选中日重算用：总股本 + 同窗口日线（日期/开/高/低/收/量）。
        # 拿不到日期列时整体跳过，前端自动回退上面的构建侧分布，不假装。
        try:
            payload["shares"] = round(float(shares))
            payload["hist"] = [[str(d["date"].iloc[i])[:10],
                                round(float(o[i]), 2), round(float(h[i]), 2),
                                round(float(lw[i]), 2), round(float(c[i]), 2),
                                int(d["volume"].iloc[i])]
                               for i in range(len(d))]
        except Exception:  # noqa: BLE001
            pass
        return payload
    except Exception as e:  # noqa: BLE001
        return {"available": False, "note": f"筹码计算异常：{str(e)[:80]}"}
