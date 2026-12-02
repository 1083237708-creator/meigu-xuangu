"""FVG（Fair Value Gap，公允价值缺口）：日线三烛缺口自算。

定义（ICT 口径）：对连续三根 K 线 i-2, i-1, i：
- 看涨 FVG：low[i] > high[i-2]，缺口区间 = [high[i-2], low[i]]，
  形成日记为中间烛 i-1 的日期（缺口在 i-2 与 i 之间张开）。
- 看跌 FVG：high[i] < low[i-2]，缺口区间 = [high[i], low[i-2]]。
回补状态（以形成之后的 K 线判定）：
- 看涨：后续最低价 <= 区间下沿 → 已回补；曾进入区间（最低价 < 上沿）
  但未破下沿 → 部分回补；从未进入 → 未回补。看跌镜像。
输出：近期缺口列表（形成日/方向/上下沿/状态/距现价%）+ 现价下方最近
未回补看涨缺口（支撑候选）与上方最近未回补看跌缺口（压力候选）+
供 K 线图标注的未回补区间（含在图窗口内的起始位置由建站层换算）。
"""
from __future__ import annotations

import pandas as pd


def compute_fvg(df: pd.DataFrame, lookback: int = 250, keep_recent: int = 8) -> dict:
    out = {"list": [], "nearest_bull": None, "nearest_bear": None,
           "counts": {"bull_unfilled": 0, "bear_unfilled": 0,
                      "bull_total": 0, "bear_total": 0},
           "zones": []}
    if len(df) < 10:
        return out
    d = df.tail(lookback).reset_index(drop=True)
    highs, lows = d["high"].values, d["low"].values
    dates = [pd.Timestamp(x).strftime("%Y-%m-%d") for x in d["date"]]
    close = float(d["close"].iloc[-1])
    gaps = []
    for i in range(2, len(d)):
        if lows[i] > highs[i - 2]:  # 看涨
            top, bottom = float(lows[i]), float(highs[i - 2])
            status = "未回补"
            for j in range(i + 1, len(d)):
                if lows[j] <= bottom:
                    status = "已回补"
                    break
                if lows[j] < top:
                    status = "部分回补"
            gaps.append({"type": "bull", "top": round(top, 2), "bottom": round(bottom, 2),
                         "date": dates[i - 1], "end_date": dates[i], "status": status,
                         "idx": int(i)})
        elif highs[i] < lows[i - 2]:  # 看跌
            top, bottom = float(lows[i - 2]), float(highs[i])
            status = "未回补"
            for j in range(i + 1, len(d)):
                if highs[j] >= top:
                    status = "已回补"
                    break
                if highs[j] > bottom:
                    status = "部分回补"
            gaps.append({"type": "bear", "top": round(top, 2), "bottom": round(bottom, 2),
                         "date": dates[i - 1], "end_date": dates[i], "status": status,
                         "idx": int(i)})
    for g in gaps:
        mid = (g["top"] + g["bottom"]) / 2
        g["dist_pct"] = round((mid / close - 1) * 100, 2)
        g["width_pct"] = round((g["top"] - g["bottom"]) / mid * 100, 2) if mid else None
        out["counts"][f"{g['type']}_total"] += 1
        if g["status"] == "未回补":
            out["counts"][f"{g['type']}_unfilled"] += 1
    unfilled = [g for g in gaps if g["status"] in ("未回补", "部分回补")]
    bulls_below = [g for g in unfilled if g["type"] == "bull" and g["top"] <= close]
    bears_above = [g for g in unfilled if g["type"] == "bear" and g["bottom"] >= close]
    if bulls_below:
        out["nearest_bull"] = max(bulls_below, key=lambda g: g["top"])
    if bears_above:
        out["nearest_bear"] = min(bears_above, key=lambda g: g["bottom"])
    out["list"] = [{k: g[k] for k in ("type", "top", "bottom", "date", "status",
                                      "dist_pct", "width_pct")}
                   for g in gaps[-keep_recent:]][::-1]
    # 图表标注：未/部分回补的区间（带形成日与结束日，建站层换算为图内下标）
    out["zones"] = [{k: g[k] for k in ("type", "top", "bottom", "date", "end_date", "status")}
                    for g in unfilled[-10:]]
    return out
