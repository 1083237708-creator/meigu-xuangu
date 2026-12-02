"""美股交易员指标补强（日线口径，全部按公开定义自算）：

- 经典 Pivot Points（上一交易日 H/L/C → P/R1/R2/S1/S2）；
- Volume Profile 量价分布（近 120 日，24 档，每日成交量按当日 [low, high]
  覆盖的价格档均匀摊分——日线近似口径）：POC / VAH / VAL（70% 价值区）；
- Anchored VWAP（锚最近摆动高点与低点两条）±1σ/±2σ 带（σ 为锚后窗口内
  典型价的成交量加权标准差）；注：真·日内 VWAP 在盘中 tf 段（5m 口径）；
- 斐波那契回撤：最近一段完整摆动腿（摆动低→高或高→低）的
  23.6/38.2/50/61.8/78.6 位与现价所处档位/回撤深度；
  扩展位（同腿 127.2/161.8/261.8 目标位）、时间窗（腿起点后第
  8/13/21/34/55/89 个交易日，超出数据按交易日历推估并标注）、
  斐波通道（最近两同类摆动点连线为基线、异类摆动点定宽，通道内
  斐波分档，自动锚定口径）一并在此计算；
- RSI / MACD 背离：摆动点配对判定——常规顶背离（价更高高、指标更低高）、
  常规底背离（价更低低、指标更高低）、隐藏看涨（价更高低、指标更低低）、
  隐藏看跌（价更低高、指标更高高）；只认最近摆动点（20 根内）；
- Supertrend 线值（pandas-ta，ATR 10 × 3）；
- RVOL 相对成交量：当日量 / 20 日均量（日线口径）。
TV 社区指标增补（公开公式自实现，见 app/tv_indicators.py）：Williams Vix
Fix / QQE MOD / Ehlers 均线族在指标状态表里，本模块不重复。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .patterns import _swing_points


def pivot_points(df: pd.DataFrame) -> dict | None:
    if len(df) < 2:
        return None
    prev = df.iloc[-2]  # 以上一完成交易日 H/L/C 计算当日枢轴（最后一根为当日）
    last = df.iloc[-1]
    h, l, c = float(last["high"]), float(last["low"]), float(last["close"])
    p = (h + l + c) / 3
    return {"p": round(p, 2), "r1": round(2 * p - l, 2), "r2": round(p + (h - l), 2),
            "s1": round(2 * p - h, 2), "s2": round(p - (h - l), 2),
            "base_date": pd.Timestamp(last["date"]).strftime("%Y-%m-%d")}


def volume_profile(df: pd.DataFrame, days: int = 120, bins: int = 24) -> dict | None:
    seg = df.tail(days)
    if len(seg) < 30:
        return None
    lo, hi = float(seg["low"].min()), float(seg["high"].max())
    if hi <= lo:
        return None
    edges = np.linspace(lo, hi, bins + 1)
    vols = np.zeros(bins)
    for row in seg.itertuples():
        a, b, v = float(row.low), float(row.high), float(row.volume)
        if v <= 0:
            continue
        i0 = int(np.searchsorted(edges, a, side="right") - 1)
        i1 = int(np.searchsorted(edges, b, side="left") - 1)
        i0, i1 = max(0, i0), min(bins - 1, i1)
        share = v / (i1 - i0 + 1)
        vols[i0:i1 + 1] += share
    total = vols.sum()
    if total <= 0:
        return None
    poc_i = int(np.argmax(vols))
    # 价值区：自 POC 向两侧逐档扩张至累计 70%
    acc = vols[poc_i]
    a = b = poc_i
    while acc < 0.70 * total and (a > 0 or b < bins - 1):
        va = vols[a - 1] if a > 0 else -1
        vb = vols[b + 1] if b < bins - 1 else -1
        if vb >= va and b < bins - 1:
            b += 1
            acc += vols[b]
        elif a > 0:
            a -= 1
            acc += vols[a]
        else:
            break
    price = float(df["close"].iloc[-1])
    poc = (edges[poc_i] + edges[poc_i + 1]) / 2
    vah, val = float(edges[b + 1]), float(edges[a])
    pos = "价值区上方" if price > vah else ("价值区下方" if price < val else "价值区内")
    return {"poc": round(float(poc), 2), "vah": round(vah, 2), "val": round(val, 2),
            "pos": pos, "days": len(seg),
            "bins": [[round(float(edges[i]), 2), round(float(edges[i + 1]), 2),
                      round(float(vols[i] / total * 100), 1)] for i in range(bins)]}


def anchored_vwap(df: pd.DataFrame) -> list[dict]:
    """锚最近摆动高/低点两条 AVWAP ± σ 带。"""
    out = []
    if len(df) < 40:
        return out
    tail = df.tail(250).reset_index(drop=True)
    pts = _swing_points(tail, win=5)
    off = len(df) - len(tail)
    tp = (df["high"] + df["low"] + df["close"]) / 3
    price = float(df["close"].iloc[-1])
    seen = set()
    for want in ("H", "L"):
        cand = [p for p in pts if p[1] == want]
        if not cand:
            continue
        gi = off + cand[-1][0]
        if gi in seen or gi >= len(df) - 3:
            continue
        seen.add(gi)
        w = df.iloc[gi:]
        vv = float(w["volume"].sum())
        if vv <= 0:
            continue
        vw = float((tp.iloc[gi:] * w["volume"]).sum() / vv)
        var = float((((tp.iloc[gi:] - vw) ** 2) * w["volume"]).sum() / vv)
        sd = float(np.sqrt(max(var, 0.0)))
        out.append({
            "anchor": "摆动高点" if want == "H" else "摆动低点",
            "date": pd.Timestamp(df["date"].iloc[gi]).strftime("%Y-%m-%d"),
            "avwap": round(vw, 2), "sd": round(sd, 2),
            "p1": round(vw + sd, 2), "p2": round(vw + 2 * sd, 2),
            "m1": round(vw - sd, 2), "m2": round(vw - 2 * sd, 2),
            "above": price > vw,
        })
    return out


def fib_retracement(df: pd.DataFrame) -> dict | None:
    """最近一段完整摆动腿的斐波回撤位。"""
    if len(df) < 60:
        return None
    tail = df.tail(200).reset_index(drop=True)
    pts = _swing_points(tail, win=5)
    if len(pts) < 2:
        return None
    # 最近一段腿：最后一个摆动点与其前一个异类摆动点
    (i2, t2, p2) = pts[-1]
    prev = [p for p in pts[:-1] if p[1] != t2]
    if not prev:
        return None
    (i1, t1, p1) = prev[-1]
    up_leg = t1 == "L" and t2 == "H"
    hi, lo = max(p1, p2), min(p1, p2)
    rng = hi - lo
    if rng <= 0:
        return None
    price = float(df["close"].iloc[-1])
    levels = []
    for pct in (0.0, 23.6, 38.2, 50.0, 61.8, 78.6, 100.0):
        lv = hi - rng * pct / 100 if up_leg else lo + rng * pct / 100
        levels.append([pct, round(float(lv), 2)])
    if up_leg:
        depth = (hi - price) / rng * 100
    else:
        depth = (price - lo) / rng * 100
    band = "腿外（已越过起点/终点）"
    prices = [lv for _, lv in levels]
    for j in range(len(levels) - 1):
        a, b = prices[j], prices[j + 1]
        if min(a, b) <= price <= max(a, b):
            band = f"{levels[j][0]}% ~ {levels[j + 1][0]}% 位之间"
            break
    # 斐波扩展位：沿腿方向越过终点的 127.2 / 161.8 / 261.8 目标位
    ext_levels = []
    for pct in (127.2, 161.8, 261.8):
        lv = lo + rng * pct / 100 if up_leg else hi - rng * pct / 100
        ext_levels.append([pct, round(float(lv), 2)])
    return {"dir": "上行腿（低→高）" if up_leg else "下行腿（高→低）",
            "from_price": round(float(p1), 2), "to_price": round(float(p2), 2),
            "from_date": pd.Timestamp(tail["date"].iloc[i1]).strftime("%Y-%m-%d"),
            "to_date": pd.Timestamp(tail["date"].iloc[i2]).strftime("%Y-%m-%d"),
            "levels": levels, "depth_pct": round(float(depth), 1), "band": band,
            "ext_levels": ext_levels,
            "time_zones": _fib_time_zones(tail, i1)}


def _fib_time_zones(tail: pd.DataFrame, start_i: int) -> dict:
    """斐波时间窗：以摆动腿起点为第 0 日，其后第 8/13/21/34/55/89 个
    交易日为时间窗（变盘敏感日）。超出已有 K 线的按交易日历推估并标注。"""
    dates = [pd.Timestamp(d) for d in tail["date"]]
    last_i = len(dates) - 1
    last_date = dates[last_i]
    zones, nxt = [], None
    for n in (8, 13, 21, 34, 55, 89):
        gi = start_i + n
        if gi <= last_i:
            d, est = dates[gi], False
        else:
            rem = gi - last_i
            d = last_date + pd.Timedelta(days=int(round(rem * 7 / 5)) + 1)
            est = True
        item = {"n": n, "date": d.strftime("%Y-%m-%d"), "est": est,
                "passed": bool(d <= last_date and not est)}
        zones.append(item)
        if nxt is None and (est or d > last_date):
            nxt = item
    return {"start_date": dates[start_i].strftime("%Y-%m-%d"),
            "zones": zones, "next": nxt}


def fib_channel(df: pd.DataFrame) -> dict | None:
    """斐波通道（自动三点口径）：趋势线取最近两个同类摆动点连线
    （上升＝两摆动低点、下降＝两摆动高点），通道宽度取最近异类摆动点
    到趋势线的垂直价差，通道内按 0/23.6/38.2/50/61.8/78.6/100% 分档、
    外加 161.8% 扩展档；价位为按趋势线斜率外推到最新一根的数值。
    非单边结构（高低点不同向）返回 None。"""
    if len(df) < 80:
        return None
    tail = df.tail(200).reset_index(drop=True)
    pts = _swing_points(tail, win=5)
    highs = [p for p in pts if p[1] == "H"]
    lows = [p for p in pts if p[1] == "L"]
    if len(highs) < 2 or len(lows) < 2:
        return None
    (li1, _, lp1), (li2, _, lp2) = lows[-2], lows[-1]
    (hi1, _, hp1), (hi2, _, hp2) = highs[-2], highs[-1]
    x = len(tail) - 1
    price = float(tail["close"].iloc[-1])

    def line_at(a, b, xx):
        (x1, p1), (x2, p2) = a, b
        if x2 == x1:
            return float(p2)
        return float(p1 + (p2 - p1) * (xx - x1) / (x2 - x1))

    fr = (0.0, 23.6, 38.2, 50.0, 61.8, 78.6, 100.0, 161.8)
    if lp2 > lp1 and hp2 > hp1:  # 上升通道：基线＝两低点连线，向上分档
        width = hp2 - line_at((li1, lp1), (li2, lp2), hi2)
        if width <= 0:
            return None
        base = line_at((li1, lp1), (li2, lp2), x)
        levels = [[f, round(base + f / 100 * width, 2)] for f in fr]
        pos = (price - base) / width * 100
        d = "上升通道（基线＝最近两摆动低点连线）"
    elif lp2 < lp1 and hp2 < hp1:  # 下降通道：基线＝两高点连线，向下分档
        width = line_at((hi1, hp1), (hi2, hp2), li2) - lp2
        if width <= 0:
            return None
        base = line_at((hi1, hp1), (hi2, hp2), x)
        levels = [[f, round(base - f / 100 * width, 2)] for f in fr]
        pos = (base - price) / width * 100
        d = "下降通道（基线＝最近两摆动高点连线）"
    else:
        return None
    return {"dir": d, "width": round(float(width), 2),
            "levels": levels, "pos_pct": round(float(pos), 1),
            "caliber": "日线摆动点自动锚定（win=5），宽度为垂直价差近似"}


def _rsi_series(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def divergences(df: pd.DataFrame) -> list[dict]:
    """RSI/MACD 背离（摆动点配对，最近摆动点须在 20 根内）。规则见模块头注。"""
    out: list[dict] = []
    if len(df) < 80:
        return out
    tail = df.tail(200).reset_index(drop=True)
    pts = _swing_points(tail, win=5)
    if len(pts) < 4:
        return out
    rsi = _rsi_series(tail["close"]).values
    ema12 = tail["close"].ewm(span=12, adjust=False).mean()
    ema26 = tail["close"].ewm(span=26, adjust=False).mean()
    dif = (ema12 - ema26).values
    n = len(tail)
    highs = [p for p in pts if p[1] == "H"]
    lows = [p for p in pts if p[1] == "L"]

    def check(pair, series, name, is_high):
        if len(pair) < 2:
            return
        (i1, _, p1), (i2, _, p2) = pair[-2], pair[-1]
        if n - 1 - i2 > 20:
            return
        v1, v2 = float(series[i1]), float(series[i2])
        date = pd.Timestamp(tail["date"].iloc[i2]).strftime("%Y-%m-%d")
        if is_high:
            if p2 > p1 and v2 < v1:
                out.append({"ind": name, "type": "顶背离（常规）", "dir": -1, "date": date,
                            "text": f"{name} 顶背离：价格新高 {p2:.2f}>{p1:.2f}，{name} {v2:.1f}<{v1:.1f}"})
            elif p2 < p1 and v2 > v1:
                out.append({"ind": name, "type": "隐藏看跌背离", "dir": -1, "date": date,
                            "text": f"{name} 隐藏看跌：价格更低高点 {p2:.2f}<{p1:.2f}，{name} 反而走高 {v2:.1f}>{v1:.1f}（下跌趋势延续信号）"})
        else:
            if p2 < p1 and v2 > v1:
                out.append({"ind": name, "type": "底背离（常规）", "dir": 1, "date": date,
                            "text": f"{name} 底背离：价格新低 {p2:.2f}<{p1:.2f}，{name} {v2:.1f}>{v1:.1f}"})
            elif p2 > p1 and v2 < v1:
                out.append({"ind": name, "type": "隐藏看涨背离", "dir": 1, "date": date,
                            "text": f"{name} 隐藏看涨：价格更高低点 {p2:.2f}>{p1:.2f}，{name} 反而走低 {v2:.1f}<{v1:.1f}（上涨趋势延续信号）"})

    check(highs, rsi, "RSI", True)
    check(lows, rsi, "RSI", False)
    check(highs, dif, "MACD", True)
    check(lows, dif, "MACD", False)
    return out[:4]


def supertrend_value(df: pd.DataFrame) -> dict | None:
    try:
        import pandas_ta_classic as ta

        s = ta.supertrend(df["high"], df["low"], df["close"])
        line = d = None
        for col in s.columns:
            if str(col).upper().startswith("SUPERT_"):
                line = float(s[col].iloc[-1])
            if str(col).upper().startswith("SUPERTD"):
                d = int(s[col].iloc[-1])
        if line is None:
            return None
        return {"line": round(line, 2), "dir": d}
    except Exception:  # noqa: BLE001
        return None


def rvol(df: pd.DataFrame) -> dict | None:
    if len(df) < 21:
        return None
    v = df["volume"]
    base = float(v.iloc[-21:-1].mean())
    if base <= 0:
        return None
    val = float(v.iloc[-1]) / base
    tier = "异常放量" if val >= 2 else ("放量" if val >= 1.5 else ("平量" if val >= 0.7 else "缩量"))
    return {"value": round(val, 2), "tier": tier}


def compute_us_indicators(df: pd.DataFrame) -> dict:
    """B 部分汇总：{pivots, vp, avwap, fib, fib_channel, div, supertrend,
    rvol}，缺失为 None/[]。"""
    def safe(fn):
        try:
            return fn(df)
        except Exception:  # noqa: BLE001
            return None
    return {
        "pivots": safe(pivot_points),
        "vp": safe(volume_profile),
        "avwap": safe(anchored_vwap) or [],
        "fib": safe(fib_retracement),
        "fib_channel": safe(fib_channel),
        "div": safe(divergences) or [],
        "supertrend": safe(supertrend_value),
        "rvol": safe(rvol),
    }
