"""结构层（美股主流口径）：SMC 市场结构 + 趋势层，替代原「四论」。

SMC（Smart Money Concepts / ICT 公开口径）：
- 摆动高低点序列（HH/HL/LH/LL）与结构趋势；
- BOS（Break of Structure，顺势突破前摆动点）/ CHoCH（Change of
  Character，逆原趋势的首个突破）事件（收盘确认，最近 10 根内）；
- Premium / Discount / Equilibrium：近 120 日交易区间（dealing range）
  位置（>55% Premium、<45% Discount、其间 Equilibrium）；
- 流动性扫单（Liquidity Sweep）：影线扫过前期摆动高/低后收盘收回；
- 订单块（Order Block）生命周期：BOS 前最后一根反向 K 线的区间为 OB；
  价格回到区间内且未收盘穿透 = Mitigation（缓解/回测）；收盘穿透对侧
  = Breaker Block（破位块，极性翻转）。规则为日线近似口径。
趋势层：EMA 9/21/50/200 排列与价位关系、ADX 强度、20 日 VWAP 与
锚定 VWAP（最近摆动点锚）位置。
结构分（0-100）供综合评分的结构分量；dir 供共振投票。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .patterns import _swing_points


def _ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def _swing_seq(df: pd.DataFrame, win: int = 5):
    """摆动点序列（含日期），取近 250 日。返回 [(idx_in_tail, type, price, date)]。"""
    tail = df.tail(250).reset_index(drop=True)
    pts = _swing_points(tail, win=win)
    return [(i, t, p, tail["date"].iloc[i]) for i, t, p in pts], tail


def _structure_trend(pts) -> tuple[int, str]:
    highs = [p for p in pts if p[1] == "H"]
    lows = [p for p in pts if p[1] == "L"]
    if len(highs) < 2 or len(lows) < 2:
        return 0, "摆动点不足"
    hh = highs[-1][2] > highs[-2][2]
    hl = lows[-1][2] > lows[-2][2]
    lh = highs[-1][2] < highs[-2][2]
    ll = lows[-1][2] < lows[-2][2]
    if hh and hl:
        return 1, "上升结构（HH+HL）"
    if lh and ll:
        return -1, "下降结构（LH+LL）"
    return 0, "过渡结构（高低点方向不一致）"


def _last_event(df: pd.DataFrame, pts, trend: int) -> dict | None:
    """最近 10 根收盘对最近确认摆动高/低的突破 → BOS / CHoCH。"""
    if not pts:
        return None
    tail_off = len(df) - min(len(df), 250)
    highs = [p for p in pts if p[1] == "H"]
    lows = [p for p in pts if p[1] == "L"]
    closes = df["close"].values
    dates = df["date"]
    n = len(df)
    # 摆动点需 win 根确认：只用 idx <= n-6（全局坐标）的摆动点
    def usable(p):
        return tail_off + p[0] <= n - 6
    sh = [p for p in highs if usable(p)]
    sl = [p for p in lows if usable(p)]
    for back in range(0, 10):
        i = n - 1 - back
        if i < 30:
            break
        c = closes[i]
        prev_sh = [p for p in sh if tail_off + p[0] < i]
        prev_sl = [p for p in sl if tail_off + p[0] < i]
        if prev_sh and c > prev_sh[-1][2] and closes[i - 1] <= prev_sh[-1][2]:
            typ = "CHoCH" if trend == -1 else "BOS"
            return {"type": typ, "dir": 1, "level": round(float(prev_sh[-1][2]), 2),
                    "date": pd.Timestamp(dates.iloc[i]).strftime("%Y-%m-%d"),
                    "text": f"{typ} 向上（收盘突破摆动高点 {prev_sh[-1][2]:.2f}）"}
        if prev_sl and c < prev_sl[-1][2] and closes[i - 1] >= prev_sl[-1][2]:
            typ = "CHoCH" if trend == 1 else "BOS"
            return {"type": typ, "dir": -1, "level": round(float(prev_sl[-1][2]), 2),
                    "date": pd.Timestamp(dates.iloc[i]).strftime("%Y-%m-%d"),
                    "text": f"{typ} 向下（收盘跌破摆动低点 {prev_sl[-1][2]:.2f}）"}
    return None


def _sweep(df: pd.DataFrame, pts) -> dict | None:
    """流动性扫单：近 5 根影线扫过更早的摆动高/低、收盘收回区间内。"""
    if not pts:
        return None
    tail_off = len(df) - min(len(df), 250)
    n = len(df)
    highs = [p for p in pts if p[1] == "H"]
    lows = [p for p in pts if p[1] == "L"]
    for back in range(0, 5):
        i = n - 1 - back
        row = df.iloc[i]
        date = pd.Timestamp(row["date"]).strftime("%Y-%m-%d")
        older_h = [p for p in highs if tail_off + p[0] < i - 5]
        older_l = [p for p in lows if tail_off + p[0] < i - 5]
        if older_h and row["high"] > older_h[-1][2] and row["close"] < older_h[-1][2]:
            return {"dir": -1, "level": round(float(older_h[-1][2]), 2), "date": date,
                    "text": f"扫上方流动性后回落（{date} 影线扫过摆动高点 {older_h[-1][2]:.2f} 未收住）"}
        if older_l and row["low"] < older_l[-1][2] and row["close"] > older_l[-1][2]:
            return {"dir": 1, "level": round(float(older_l[-1][2]), 2), "date": date,
                    "text": f"扫下方流动性后收回（{date} 影线扫过摆动低点 {older_l[-1][2]:.2f} 未收住）"}
    return None


def _order_blocks(df: pd.DataFrame, pts) -> list[dict]:
    """订单块 + 生命周期（日线近似）：

    - 看涨 OB：向上 BOS（收盘破最近摆动高点）之前、推动段起点处最后一根
      阴线（close<open）的 [low, high] 区间；看跌 OB 镜像。
    - 状态：未回测 / Mitigation（其后价格回到区间内、收盘未穿透对侧）/
      Breaker（收盘穿透对侧，极性翻转：看涨 OB 破位后转压力）。
    只取近 180 日内形成的最近 3 个。
    """
    out: list[dict] = []
    if len(df) < 40 or not pts:
        return out
    tail_off = len(df) - min(len(df), 250)
    closes = df["close"].values
    opens = df["open"].values
    n = len(df)
    start = max(30, n - 180)
    swings_h = sorted([(tail_off + p[0], p[2]) for p in pts if p[1] == "H"])
    swings_l = sorted([(tail_off + p[0], p[2]) for p in pts if p[1] == "L"])

    def last_swing_before(lst, i, kind):
        cand = [x for x in lst if x[0] < i - 4]
        return cand[-1] if cand else None

    events = []
    for i in range(start, n):
        sh = last_swing_before(swings_h, i, "H")
        sl = last_swing_before(swings_l, i, "L")
        if sh and closes[i] > sh[1] and closes[i - 1] <= sh[1]:
            events.append((i, 1))
        elif sl and closes[i] < sl[1] and closes[i - 1] >= sl[1]:
            events.append((i, -1))
    for i, d in events[-6:]:
        # 推动段起点：自 i 向前找连续同向段的起点，再取其前最后一根反向 K 线
        j = i
        while j > 1 and (closes[j - 1] > opens[j - 1]) == (d > 0) and j > i - 15:
            j -= 1
        ob_idx = None
        for k in range(j, max(j - 6, 0), -1):
            if (closes[k] < opens[k]) if d > 0 else (closes[k] > opens[k]):
                ob_idx = k
                break
        if ob_idx is None:
            continue
        row = df.iloc[ob_idx]
        top, bot = float(row["high"]), float(row["low"])
        status, status_txt = "未回测", "形成后价格未回到区间"
        for m in range(i + 1, n):
            r = df.iloc[m]
            if d > 0:
                if r["close"] < bot:
                    status, status_txt = "Breaker", "收盘跌破区间下沿，极性翻转为压力（Breaker Block）"
                    break
                if r["low"] <= top and r["close"] >= bot:
                    status, status_txt = "Mitigation", "价格已回到区间内测试且未收盘穿透（Mitigation）"
            else:
                if r["close"] > top:
                    status, status_txt = "Breaker", "收盘突破区间上沿，极性翻转为支撑（Breaker Block）"
                    break
                if r["high"] >= bot and r["close"] <= top:
                    status, status_txt = "Mitigation", "价格已回到区间内测试且未收盘穿透（Mitigation）"
        out.append({
            "dir": d, "top": round(top, 2), "bottom": round(bot, 2),
            "date": pd.Timestamp(row["date"]).strftime("%Y-%m-%d"),
            "status": status, "status_text": status_txt,
            "text": ("看涨订单块" if d > 0 else "看跌订单块") + f" {bot:.2f}~{top:.2f}（{status}）",
        })
    return out[-3:][::-1]


def compute_structure(df: pd.DataFrame) -> dict:
    """SMC 结构 + 趋势层 → {dir, score, summary, swings, event, sweep,
    zone, ema, adx, vwap, order_blocks}。"""
    out = {"dir": 0, "score": 50, "summary": "", "state": "", "event": None,
           "sweep": None, "zone": None, "ema": None, "adx": None,
           "vwap": None, "order_blocks": []}
    if len(df) < 60:
        out["summary"] = "结构：数据不足"
        return out
    price = float(df["close"].iloc[-1])
    pts, _tail = _swing_seq(df)
    trend, state = _structure_trend(pts)
    out["state"] = state
    event = _last_event(df, pts, trend)
    out["event"] = event
    sweep = _sweep(df, pts)
    out["sweep"] = sweep
    out["order_blocks"] = _order_blocks(df, pts)

    # Premium / Discount（近 120 日 dealing range）
    seg = df.tail(120)
    hi, lo = float(seg["high"].max()), float(seg["low"].min())
    eq = (hi + lo) / 2
    pos = (price - lo) / max(hi - lo, 1e-9)
    zone = "Premium（溢价区）" if pos > 0.55 else ("Discount（折价区）" if pos < 0.45 else "Equilibrium（均衡区）")
    out["zone"] = {"name": zone, "pos_pct": round(pos * 100, 1),
                   "eq": round(eq, 2), "range_hi": round(hi, 2), "range_lo": round(lo, 2)}

    # EMA 趋势层
    c = df["close"]
    emas = {n: float(_ema(c, n).iloc[-1]) for n in (9, 21, 50, 200) if len(df) >= n}
    align = 0
    align_txt = "EMA 数据不足"
    if all(k in emas for k in (9, 21, 50, 200)):
        seq = [emas[9], emas[21], emas[50], emas[200]]
        if seq == sorted(seq, reverse=True):
            align, align_txt = 2, "EMA 多头排列（9>21>50>200）"
        elif seq == sorted(seq):
            align, align_txt = -2, "EMA 空头排列（9<21<50<200）"
        elif emas[9] > emas[21] and price > emas[50]:
            align, align_txt = 1, "EMA 短期偏多（9>21 且价在 50 上方）"
        elif emas[9] < emas[21] and price < emas[50]:
            align, align_txt = -1, "EMA 短期偏空（9<21 且价在 50 下方）"
        else:
            align_txt = "EMA 交织（无明确排列）"
    out["ema"] = {"values": {str(k): round(v, 2) for k, v in emas.items()},
                  "align": align, "text": align_txt,
                  "above200": (price > emas[200]) if 200 in emas else None}

    # ADX
    adx_val = None
    try:
        import pandas_ta_classic as ta

        a = ta.adx(df["high"], df["low"], df["close"])
        for col in a.columns:
            if str(col).upper().startswith("ADX"):
                adx_val = float(a[col].iloc[-1])
                break
    except Exception:  # noqa: BLE001
        adx_val = None
    if adx_val is not None and adx_val == adx_val:
        strength = "强趋势" if adx_val > 25 else ("弱趋势/震荡" if adx_val < 20 else "中等趋势")
        out["adx"] = {"value": round(adx_val, 1), "strength": strength}

    # VWAP 位置：20 日滚动 VWAP + 最近摆动点锚定 VWAP
    tp = (df["high"] + df["low"] + df["close"]) / 3
    vwap20 = float((tp * df["volume"]).rolling(20).sum().iloc[-1]
                   / df["volume"].rolling(20).sum().iloc[-1])
    avwap, avwap_anchor = None, ""
    if pts:
        tail_off = len(df) - min(len(df), 250)
        ai = tail_off + pts[-1][0]
        if 0 <= ai < len(df):
            w = df.iloc[ai:]
            vv = float(w["volume"].sum())
            if vv > 0:
                avwap = float((tp.iloc[ai:] * w["volume"]).sum() / vv)
                avwap_anchor = f"锚最近摆动{'高' if pts[-1][1] == 'H' else '低'}点（{pd.Timestamp(pts[-1][3]).strftime('%Y-%m-%d')}）"
    vwap_dir = 1 if price > vwap20 and (avwap is None or price > avwap) else (
        -1 if price < vwap20 and (avwap is None or price < avwap) else 0)
    out["vwap"] = {"vwap20": round(vwap20, 2), "avwap": round(avwap, 2) if avwap else None,
                   "anchor": avwap_anchor, "dir": vwap_dir,
                   "text": f"价{'上' if price > vwap20 else '下'} 20日VWAP {vwap20:.2f}"
                           + (f"，{'上' if price > avwap else '下'}锚定VWAP {avwap:.2f}" if avwap else "")}

    # —— 结构分与方向 ——
    score = 50.0
    score += 12 * trend
    if event:
        score += 10 * event["dir"]
    if sweep:
        score += 7 * sweep["dir"]
    score += 6 * align if abs(align) == 2 else 4 * align
    if out["ema"] and out["ema"]["above200"] is not None:
        score += 5 if out["ema"]["above200"] else -5
    score += 4 * vwap_dir
    if adx_val is not None and adx_val == adx_val and adx_val < 18:
        score = 50 + (score - 50) * 0.7  # 弱趋势时结构信号打折
    out["score"] = int(max(0, min(100, round(score))))
    votes = [trend, event["dir"] if event else 0, sweep["dir"] if sweep else 0,
             int(np.sign(align)), vwap_dir]
    s = sum(votes)
    out["dir"] = 1 if s > 0 else (-1 if s < 0 else 0)
    parts = [f"市场结构：{state}"]
    if event:
        parts.append(event["text"])
    parts.append(f"现价处{zone}（120日区间 {pos:.0%}，均衡线 {eq:.2f}）")
    parts.append(align_txt)
    if out["adx"]:
        parts.append(f"ADX {out['adx']['value']}（{out['adx']['strength']}）")
    if sweep:
        parts.append(sweep["text"])
    out["summary"] = "；".join(parts)
    return out
