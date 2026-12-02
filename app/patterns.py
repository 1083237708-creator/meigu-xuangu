"""形态层：蜡烛图形态（pandas-ta-classic cdl_pattern）+ 自研均线形态 + 底部形态（启发式）。
（引擎思路移植自 duowei-quant 仓库，本仓复制后独立维护，不跨仓 import。）

蜡烛形态数量以运行时 cdl_pattern(name="all") 实际返回的列数为准（62 种）。
每个命中的形态输出：名称 / 类别 / 方向（多/空）/ 距今交易日 / 说明。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CDL_BULLISH_HINT = "看涨形态"
CDL_BEARISH_HINT = "看跌形态"


def candle_patterns(df: pd.DataFrame) -> dict:
    """返回 {count: 蜡烛形态总数, hits: [命中形态...]}，命中取最近 3 根 K 线内出现的。"""
    out = {"count": 0, "hits": []}
    try:
        import pandas_ta_classic as ta

        res = df.ta.cdl_pattern(name="all")
        if res is None or not hasattr(res, "columns"):
            res = ta.cdl_pattern(df["open"], df["high"], df["low"], df["close"], name="all")
        cols = [c for c in res.columns if str(c).upper().startswith("CDL")]
        out["count"] = len(cols)
        tail = res.tail(3)
        for col in cols:
            vals = tail[col].values
            for ago in range(len(vals) - 1, -1, -1):
                v = vals[ago]
                if v != 0:
                    name = col.replace("CDL_", "").replace("CDL", "").strip("_")
                    out["hits"].append({
                        "name": name, "kind": "蜡烛形态",
                        "dir": 1 if v > 0 else -1,
                        "ago": int(len(vals) - 1 - ago),
                        "desc": CDL_BULLISH_HINT if v > 0 else CDL_BEARISH_HINT,
                    })
                    break
    except Exception as e:  # noqa: BLE001
        out["error"] = str(e)
    return out


def _ma(df: pd.DataFrame, n: int) -> pd.Series:
    return df["close"].rolling(n).mean()


def ma_patterns(df: pd.DataFrame) -> list[dict]:
    """自研均线形态（12 种）。命中判定基于最后一根 K 线（金叉/死叉类看最近 1-5 日）。"""
    hits = []
    if len(df) < 60:
        return hits
    ma5, ma10, ma20, ma60 = _ma(df, 5), _ma(df, 10), _ma(df, 20), _ma(df, 60)
    ma250 = _ma(df, 250) if len(df) >= 250 else None
    c = df["close"].iloc[-1]
    v = dict(ma5=ma5.iloc[-1], ma10=ma10.iloc[-1], ma20=ma20.iloc[-1], ma60=ma60.iloc[-1])

    def cross_up(a: pd.Series, b: pd.Series, within: int = 1) -> bool:
        for i in range(1, within + 1):
            if a.iloc[-1 - i] <= b.iloc[-1 - i] and a.iloc[-i] > b.iloc[-i]:
                return True
        return False

    def cross_dn(a: pd.Series, b: pd.Series, within: int = 1) -> bool:
        for i in range(1, within + 1):
            if a.iloc[-1 - i] >= b.iloc[-1 - i] and a.iloc[-i] < b.iloc[-i]:
                return True
        return False

    if v["ma5"] > v["ma10"] > v["ma20"] > v["ma60"]:
        hits.append({"name": "多头排列", "kind": "均线形态", "dir": 1, "ago": 0,
                     "desc": "MA5>MA10>MA20>MA60，趋势多头结构"})
    if v["ma5"] < v["ma10"] < v["ma20"] < v["ma60"]:
        hits.append({"name": "空头排列", "kind": "均线形态", "dir": -1, "ago": 0,
                     "desc": "MA5<MA10<MA20<MA60，趋势空头结构"})
    if cross_up(ma5, ma10):
        hits.append({"name": "均线金叉(5/10)", "kind": "均线形态", "dir": 1, "ago": 0,
                     "desc": "MA5 上穿 MA10"})
    if cross_dn(ma5, ma10):
        hits.append({"name": "均线死叉(5/10)", "kind": "均线形态", "dir": -1, "ago": 0,
                     "desc": "MA5 下穿 MA10"})
    if cross_up(ma20, ma60, within=5):
        hits.append({"name": "中长期金叉(20/60)", "kind": "均线形态", "dir": 1, "ago": 0,
                     "desc": "近5日 MA20 上穿 MA60"})
    spread = (max(v.values()) - min(v.values())) / c
    if spread < 0.02:
        hits.append({"name": "均线粘合", "kind": "均线形态", "dir": 0, "ago": 0,
                     "desc": f"四线价差仅 {spread:.1%}，变盘临近"})
    elif ma5.iloc[-1] - ma5.iloc[-6] > 0 and ma20.iloc[-1] > ma20.iloc[-6] and c > v["ma5"]:
        hits.append({"name": "均线向上发散", "kind": "均线形态", "dir": 1, "ago": 0,
                     "desc": "短期均线上行张口，价格站于 MA5 上方"})
    if ma250 is not None and not np.isnan(ma250.iloc[-1]):
        if c > ma250.iloc[-1]:
            hits.append({"name": "站上年线(MA250)", "kind": "均线形态", "dir": 1, "ago": 0,
                         "desc": "收盘位于年线之上"})
        else:
            hits.append({"name": "年线下方(MA250)", "kind": "均线形态", "dir": -1, "ago": 0,
                         "desc": "收盘位于年线之下"})
    prev = df.iloc[-2]
    mas_now = [v["ma5"], v["ma10"], v["ma20"]]
    if prev["close"] < min(ma5.iloc[-2], ma10.iloc[-2], ma20.iloc[-2]) and c > max(mas_now):
        hits.append({"name": "蛟龙出海(一阳穿三线)", "kind": "均线形态", "dir": 1, "ago": 0,
                     "desc": "一根阳线自下而上穿过 MA5/10/20"})
    if prev["close"] > max(ma5.iloc[-2], ma10.iloc[-2], ma20.iloc[-2]) and c < min(mas_now):
        hits.append({"name": "断头铡刀(一阴破三线)", "kind": "均线形态", "dir": -1, "ago": 0,
                     "desc": "一根阴线自上而下跌破 MA5/10/20"})
    if ma20.iloc[-1] > ma20.iloc[-6] and df["low"].iloc[-1] <= v["ma20"] * 1.01 and c > v["ma20"]:
        hits.append({"name": "回踩MA20支撑", "kind": "均线形态", "dir": 1, "ago": 0,
                     "desc": "上升均线附近获支撑收回"})
    # 旗形整理（v2 新增）：近 20 日窄幅横盘且价格位于 60 日区间上半部
    seg20 = df.tail(20)
    seg60 = df.tail(60)
    rng20 = (seg20["high"].max() - seg20["low"].min()) / max(seg20["low"].min(), 1e-9)
    rng60 = max(seg60["high"].max() - seg60["low"].min(), 1e-9)
    pos60 = (c - seg60["low"].min()) / rng60
    if rng20 < 0.10 and pos60 > 0.55:
        hits.append({"name": "旗形整理(高位横盘)", "kind": "均线形态", "dir": 0, "ago": 0,
                     "desc": f"近20日振幅仅 {rng20:.1%}，价格处60日区间 {pos60:.0%} 位横盘"})
    return hits


def _swing_points(df: pd.DataFrame, win: int = 5):
    """简易摆动高低点（左右 win 根确认）。返回 [(idx, 'H'/'L', price)]。"""
    pts = []
    h, l = df["high"].values, df["low"].values
    for i in range(win, len(df) - win):
        if h[i] == h[i - win:i + win + 1].max():
            pts.append((i, "H", float(h[i])))
        if l[i] == l[i - win:i + win + 1].min():
            pts.append((i, "L", float(l[i])))
    return pts


def bottom_patterns(df: pd.DataFrame) -> list[dict]:
    """底部形态（启发式判定，5 种）：双底 / 三重底 / 头肩底 / 圆弧底 / 潜伏底。"""
    hits = []
    if len(df) < 60:
        return hits
    pts = _swing_points(df.tail(160).reset_index(drop=True), win=5)
    lows = [p for p in pts if p[1] == "L"]
    highs = [p for p in pts if p[1] == "H"]
    last_close = float(df["close"].iloc[-1])

    # 双底 / 三重底：两个（或三个）相近低点（差<3%），其间有反弹高点，当前价在颈线附近或上方
    if len(lows) >= 2:
        (i1, _, p1), (i2, _, p2) = lows[-2], lows[-1]
        if abs(p1 - p2) / min(p1, p2) < 0.03 and i2 - i1 >= 8:
            neck = max([p for (j, t, p) in highs if i1 < j < i2], default=None)
            if neck and last_close >= min(p1, p2):
                hits.append({"name": "双底(W底)", "kind": "底部形态", "dir": 1, "ago": 0,
                             "desc": f"两底 {p1:.2f}/{p2:.2f}，颈线约 {neck:.2f}"})
        if len(lows) >= 3:
            (j1, _, q1), (j2, _, q2), (j3, _, q3) = lows[-3], lows[-2], lows[-1]
            if max(q1, q2, q3) / min(q1, q2, q3) < 1.03 and j3 - j1 >= 16:
                hits.append({"name": "三重底", "kind": "底部形态", "dir": 1, "ago": 0,
                             "desc": f"三底 {q1:.2f}/{q2:.2f}/{q3:.2f} 相近"})
    # 头肩底：三低点，中间最低，两侧相近，中间低点低出 >2%
    if len(lows) >= 3:
        (a, _, pa), (b, _, pb), (cc, _, pc) = lows[-3], lows[-2], lows[-1]
        if pb < pa * 0.98 and pb < pc * 0.98 and abs(pa - pc) / min(pa, pc) < 0.04 and cc - a >= 15:
            hits.append({"name": "头肩底", "kind": "底部形态", "dir": 1, "ago": 0,
                         "desc": f"左肩 {pa:.2f} / 头 {pb:.2f} / 右肩 {pc:.2f}"})
    # 圆弧底：近 60 日价格路径呈 U 形（中段均价低于两端均价 3% 以上）且当前回升至区间上半部
    seg = df.tail(60)
    if len(seg) >= 50:
        closes = seg["close"].values
        head, mid, tail_ = closes[:12].mean(), closes[24:36].mean(), closes[-12:].mean()
        if mid < head * 0.97 and mid < tail_ * 0.97 and last_close > (seg["high"].max() + seg["low"].min()) / 2:
            hits.append({"name": "圆弧底", "kind": "底部形态", "dir": 1, "ago": 0,
                         "desc": "近60日走势呈U形且已回升至区间上半部"})
    # 潜伏底：近 40 日振幅 <12% 且波动收窄，最新量能温和放大
    seg40 = df.tail(40)
    rng = (seg40["high"].max() - seg40["low"].min()) / seg40["low"].min()
    vol5 = df["volume"].tail(5).mean()
    vol40 = seg40["volume"].mean()
    if rng < 0.12 and vol5 > vol40 * 1.1:
        hits.append({"name": "潜伏底(横盘待发)", "kind": "底部形态", "dir": 1, "ago": 0,
                     "desc": f"40日振幅仅 {rng:.1%}，近5日量能温和放大"})
    return hits


# ---- 形态分组（v2：形态量化选股一等公民，screen 的 pattern 模式按此分组） ----
PATTERN_GROUPS = ["突破型", "底背离与底部形态", "旗形整理", "强势跟随",
                  "趋势跟随", "风险形态", "其他形态"]
_BREAKOUT_NAMES = {"蛟龙出海(一阳穿三线)", "站上年线(MA250)", "均线向上发散",
                   "多头排列", "中长期金叉(20/60)", "均线金叉(5/10)"}
_TREND_NAMES = {"回踩MA20支撑"}


def classify_group(hit: dict) -> str:
    """单个形态命中 → 选股分组。强势跟随不在此判定（由 screen 按当日涨幅/策略补）。"""
    name, kind, d = hit.get("name", ""), hit.get("kind", ""), hit.get("dir", 0)
    if kind == "底部形态":
        return "底背离与底部形态"
    if name in _BREAKOUT_NAMES:
        return "突破型"
    if "旗形" in name or name == "均线粘合":
        return "旗形整理"
    if name in _TREND_NAMES:
        return "趋势跟随"
    if d < 0:
        return "风险形态"
    if d > 0:
        return "趋势跟随"
    return "其他形态"


def all_patterns(df: pd.DataFrame) -> dict:
    cdl = candle_patterns(df)
    ma = ma_patterns(df)
    bot = bottom_patterns(df)
    hits = cdl["hits"] + ma + bot
    for h in hits:
        h["group"] = classify_group(h)
    return {
        "candle_total": cdl.get("count", 0),
        "ma_total": 12,
        "bottom_total": 5,
        "hits": hits,
        "bullish": sum(1 for h in hits if h["dir"] > 0),
        "bearish": sum(1 for h in hits if h["dir"] < 0),
        "neutral": sum(1 for h in hits if h["dir"] == 0),
    }
