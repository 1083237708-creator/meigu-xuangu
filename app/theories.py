"""理论层：缠论 / 江恩 / 道氏 / 波浪，全部按公开理论方法实现（见 quant-research/LEARNINGS.md）。
（引擎思路移植自 duowei-quant 仓库，本仓复制后独立维护，不跨仓 import。）

【已下架 2026-12-02】按用户指令，美股站改用美股交易员主流体系
（SMC + 趋势层，见 app/structure.py），本文件保留但不再被任何模块引用、
不在页面展示。czsc 已同步从 requirements.txt 移除。

每个理论输出 dir（1 多 / 0 中性 / -1 空）+ 一句话 + 结构化细节。
波浪为 zigzag 启发式计数，明确标注「启发式」。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .patterns import _swing_points


# ---------------- 缠论（czsc） ----------------

def _macd_hist(close: pd.Series) -> pd.Series:
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    return 2 * (dif - dea)


def chan_theory(df: pd.DataFrame) -> dict:
    out = {"dir": 0, "summary": "", "engine": "czsc", "bi_count": 0,
           "last_bi_dir": "", "zs": None, "last_signal": "无确认买卖点",
           "divergence_ratio": None}
    try:
        from czsc import CZSC, Freq, RawBar

        bars = [RawBar(symbol="X", dt=row.date.to_pydatetime(), freq=Freq.D,
                       open=float(row.open), close=float(row.close), high=float(row.high),
                       low=float(row.low), vol=float(row.volume), amount=0.0)
                for row in df.itertuples()]
        c = CZSC(bars)
        bis = c.bi_list
        out["bi_count"] = len(bis)
        if not bis:
            out["summary"] = "缠论：笔数据不足"
            return out
        last = bis[-1]
        last_dir = "向上" if "Up" in str(last.direction) else "向下"
        out["last_bi_dir"] = last_dir
        price = float(df["close"].iloc[-1])

        # 中枢：最近三笔重叠区间 [ZD, ZG]
        zs = None
        for i in range(len(bis) - 2):
            seg = bis[i:i + 3]
            lows = [min(b.fx_a.fx, b.fx_b.fx) for b in seg]
            highs = [max(b.fx_a.fx, b.fx_b.fx) for b in seg]
            zd, zg = max(lows), min(highs)
            if zd < zg:
                zs = (zd, zg)
        if zs:
            out["zs"] = {"zd": round(zs[0], 2), "zg": round(zs[1], 2)}
            pos = "中枢上方" if price > zs[1] else ("中枢下方" if price < zs[0] else "中枢内部")
        else:
            pos = "无有效中枢"

        # 背驰力度比：最近同向两笔的 MACD 柱面积比（新高/新低时才有意义）
        hist = _macd_hist(df["close"])
        date_idx = {d: i for i, d in enumerate(df["date"])}
        same_dir = [b for b in bis if ("Up" in str(b.direction)) == ("Up" in str(last.direction))]
        ratio = None
        if len(same_dir) >= 2:
            def force(b):
                i0 = date_idx.get(pd.Timestamp(b.fx_a.dt), None)
                i1 = date_idx.get(pd.Timestamp(b.fx_b.dt), None)
                if i0 is None or i1 is None:
                    return None
                seg = hist.iloc[min(i0, i1):max(i0, i1) + 1]
                return float(seg[seg > 0].sum()) if "Up" in str(b.direction) else float((-seg[seg < 0]).sum())
            f_last, f_prev = force(same_dir[-1]), force(same_dir[-2])
            if f_last is not None and f_prev:
                ratio = round(f_last / f_prev, 2)
        out["divergence_ratio"] = ratio

        # 买卖点（结构判定）：向上笔结束于中枢上方且回试不回中枢≈三买，反之类推
        # bsp 为结构化买卖点级别（一/二/三类），供决策层与页面直接取数字
        signal = "无确认买卖点"
        bsp = {"type": "无", "level": None, "side": None}
        d = 0
        if last_dir == "向上" and zs and price > zs[1]:
            signal = "三买观察（向上笔离开中枢上方）"
            bsp = {"type": "三买", "level": 3, "side": "买"}
            d = 1
            if ratio is not None and ratio <= 0.9:
                signal = "顶背驰风险（创新高但力度比 %.2f ≤0.9）" % ratio
                bsp = {"type": "一卖（顶背驰）", "level": 1, "side": "卖"}
                d = -1
        elif last_dir == "向下" and zs and price < zs[0]:
            signal = "三卖观察（向下笔离开中枢下方）"
            bsp = {"type": "三卖", "level": 3, "side": "卖"}
            d = -1
            if ratio is not None and ratio <= 0.9:
                signal = "底背驰观察（创新低但力度比 %.2f ≤0.9）" % ratio
                bsp = {"type": "一买（底背驰）", "level": 1, "side": "买"}
                d = 1
        elif zs and zs[0] <= price <= zs[1]:
            signal = "中枢震荡，无方向性买卖点"
            width = max(zs[1] - zs[0], 1e-9)
            if last_dir == "向下" and price <= zs[0] + width / 3 and ratio is not None and ratio <= 0.9:
                signal = "二买观察（中枢内回试下沿且力度衰减）"
                bsp = {"type": "二买", "level": 2, "side": "买"}
            elif last_dir == "向上" and price >= zs[1] - width / 3 and ratio is not None and ratio <= 0.9:
                signal = "二卖观察（中枢内冲高上沿且力度衰减）"
                bsp = {"type": "二卖", "level": 2, "side": "卖"}
        out["last_signal"] = signal
        out["bsp"] = bsp
        out["dir"] = d
        out["summary"] = (f"缠论：最近笔{last_dir}，现价位于{pos}"
                          + (f"（中枢 {zs[0]:.2f}~{zs[1]:.2f}）" if zs else "")
                          + f"，{signal}")
        return out
    except Exception as e:  # noqa: BLE001
        out["engine"] = f"fallback({type(e).__name__})"
        pts = _swing_points(df, win=5)
        if len(pts) >= 2:
            (i1, t1, p1), (i2, t2, p2) = pts[-2], pts[-1]
            last_dir = "向上" if p2 > p1 else "向下"
            out["last_bi_dir"] = last_dir
            out["dir"] = 1 if last_dir == "向上" else -1
            out["summary"] = f"缠论(czsc不可用，摆动近似)：最近摆动{last_dir} {p1:.2f}→{p2:.2f}"
        else:
            out["summary"] = "缠论：数据不足"
        return out


# ---------------- 江恩 ----------------

GANN_WINDOWS = [7, 14, 21, 30, 45, 49, 60, 90, 120, 144, 180, 240, 270, 360]


def _sq9_levels(anchor: float, s: float, steps=(45, 90, 180, 270, 360)):
    root = np.sqrt(anchor * s)
    up, dn = {}, {}
    for th in steps:
        up[th] = round((root + th / 180) ** 2 / s, 2)
        dn[th] = round((root - th / 180) ** 2 / s, 2) if root > th / 180 else None
    return up, dn


def gann_theory(df: pd.DataFrame) -> dict:
    out = {"dir": 0, "summary": ""}
    pts = _swing_points(df.tail(300).reset_index(drop=True), win=5)
    if len(pts) < 2:
        out["summary"] = "江恩：摆动点不足"
        return out
    n = len(df)
    tail_offset = n - min(n, 300)
    price = float(df["close"].iloc[-1])
    (ai, at, ap), (bi, bt, bp) = pts[-2], pts[-1]
    anchor_idx, anchor_type, anchor_price = tail_offset + bi, bt, bp
    days_since = n - 1 - anchor_idx
    # 单位 u：锚点所在摆动段价差 / 段交易日数（波动率法，LEARNINGS 8.2 定法①）
    seg_days = max(bi - ai, 1)
    u = abs(bp - ap) / seg_days
    # 角度线：锚点为低点→上行线族；锚点为高点→下行线族
    sign = 1 if anchor_type == "L" else -1
    line_1x1 = anchor_price + sign * u * days_since
    line_1x2 = anchor_price + sign * u * 0.5 * days_since
    line_2x1 = anchor_price + sign * u * 2 * days_since
    above_1x1 = (price > line_1x1) if sign > 0 else (price < line_1x1)
    # 八分法：最近摆动段 [L, H]
    seg_lo, seg_hi = min(ap, bp), max(ap, bp)
    eighths = {f"{k}/8": round(seg_lo + (seg_hi - seg_lo) * k / 8, 2) for k in range(1, 8)}
    mid = eighths["4/8"]
    # 九方图：尺度因子规则（LEARNINGS 8.3）：<50→100，50~500→10，其余→1
    s = 100 if price < 50 else (10 if price < 500 else 1)
    lows = [p for p in pts if p[1] == "L"]
    highs = [p for p in pts if p[1] == "H"]
    sq9_res, sq9_sup = {}, {}
    if lows:
        sq9_res, _ = _sq9_levels(lows[-1][2], s)
    if highs:
        _, sq9_sup = _sq9_levels(highs[-1][2], s)
    # 时间窗
    def window_info(days: int):
        for w in GANN_WINDOWS:
            if abs(days - w) <= 2:
                return {"in_window": True, "window": w}
        nxt = next((w for w in GANN_WINDOWS if w > days), None)
        return {"in_window": False, "next_window": nxt, "days_to_next": (nxt - days) if nxt else None}
    win = window_info(days_since)
    d = 1 if above_1x1 else -1
    # 下一个变盘窗口日期：锚点日期 + 窗口交易日数，按交易日推算
    # （跳周末、未扣法定节假日，口径写明）；九方图关键价 = 离现价最近的上方/下方档位
    def _add_trading_days(d0, n):
        cur, left = d0, n
        while left > 0:
            cur = cur + pd.Timedelta(days=1)
            if cur.weekday() < 5:
                left -= 1
        return cur

    anchor_date = pd.Timestamp(df["date"].iloc[anchor_idx])
    if win.get("in_window"):
        next_win_date = pd.Timestamp(df["date"].iloc[-1])
    elif win.get("next_window"):
        next_win_date = _add_trading_days(anchor_date, int(win["next_window"]))
    else:
        next_win_date = None
    sq9_all = [v for v in list(sq9_res.values()) + list(sq9_sup.values()) if v]
    sq9_above = [v for v in sq9_all if v > price]
    sq9_below = [v for v in sq9_all if v < price]
    out.update({
        "anchor": {"type": anchor_type, "price": round(anchor_price, 2), "days_since": days_since,
                   "date": anchor_date.strftime("%Y-%m-%d")},
        "next_window_date": next_win_date.strftime("%Y-%m-%d") if next_win_date is not None else None,
        "window_date_note": "按交易日自锚点推算（跳周末，未扣法定节假日）",
        "sq9_key_resistance": min(sq9_above) if sq9_above else None,
        "sq9_key_support": max(sq9_below) if sq9_below else None,
        "unit_u": round(u, 4), "unit_rule": "摆动段价差/段交易日数（波动率法）",
        "line_1x1": round(line_1x1, 2), "line_1x2": round(line_1x2, 2), "line_2x1": round(line_2x1, 2),
        "above_1x1": bool(above_1x1),
        "eighths": eighths, "mid_50pct": mid,
        "sq9_scale": s, "sq9_resistance": sq9_res, "sq9_support": sq9_sup,
        "time_window": win, "dir": d,
    })
    out["summary"] = (f"江恩：锚点为最近摆动{'低' if anchor_type == 'L' else '高'}点 {anchor_price:.2f}"
                      f"（{days_since} 个交易日前），1x1 线现值 {line_1x1:.2f}，现价在其"
                      f"{'上' if above_1x1 else '下'}方；八分法 50% 位 {mid:.2f}"
                      + ("；正处时间窗口" if win["in_window"]
                         else f"；下一变盘窗口约 {out['next_window_date']}（锚点后 {win.get('next_window')} 个交易日）"))
    return out


# ---------------- 道氏 ----------------

def dow_theory(df: pd.DataFrame) -> dict:
    out = {"dir": 0, "summary": ""}
    pts = _swing_points(df, win=5)
    highs = [p for p in pts if p[1] == "H"]
    lows = [p for p in pts if p[1] == "L"]
    if len(highs) < 2 or len(lows) < 2:
        out["summary"] = "道氏：摆动点不足"
        return out
    hh = highs[-1][2] > highs[-2][2]
    hl = lows[-1][2] > lows[-2][2]
    if hh and hl:
        state, d = "上升结构（HH+HL）", 1
        reversal = lows[-1][2]
        rev_txt = f"跌破最近更高低点 {reversal:.2f} 才算反转触发"
    elif not hh and not hl:
        state, d = "下降结构（LH+LL）", -1
        reversal = highs[-1][2]
        rev_txt = f"突破最近更低高点 {reversal:.2f} 才算反转触发"
    else:
        state, d = "过渡结构（高低点方向不一致）", 0
        reversal = lows[-1][2] if hh else highs[-1][2]
        rev_txt = f"关键位 {reversal:.2f}"
    # 阶段：250 日区间位置 + 结构
    seg = df.tail(250)
    pos = (float(df["close"].iloc[-1]) - seg["low"].min()) / max(seg["high"].max() - seg["low"].min(), 1e-9)
    if d > 0:
        phase = "积累/参与早期" if pos < 0.4 else "公众参与（主升）" if pos < 0.8 else "高位派发警戒"
    elif d < 0:
        phase = "派发后下跌段" if pos > 0.4 else "下跌末段/筑底观察"
    else:
        phase = "方向未明（次级折返）"
    # 量能确认：最近上行段均量 vs 下行段均量
    vol_conf = None
    if len(pts) >= 3:
        segs = []
        for (i1, t1, _), (i2, t2, _) in zip(pts[-3:-1], pts[-2:]):
            seg_vol = float(df["volume"].iloc[i1:i2 + 1].mean())
            segs.append(("up" if t2 == "H" else "dn", seg_vol))
        ups = [v for k, v in segs if k == "up"]
        dns = [v for k, v in segs if k == "dn"]
        if ups and dns:
            vol_conf = bool(np.mean(ups) > np.mean(dns))
    out.update({"state": state, "phase": phase, "reversal_price": round(float(reversal), 2),
                "range_pos_250d": round(float(pos), 2), "volume_confirmed": vol_conf, "dir": d})
    out["summary"] = (f"道氏：{state}，阶段≈{phase}（250日区间位置 {pos:.0%}），{rev_txt}"
                      + ("" if vol_conf is None else f"，量能{'确认' if vol_conf else '不确认'}趋势"))
    return out


# ---------------- 波浪（zigzag 启发式） ----------------

def wave_theory(df: pd.DataFrame, threshold: float = 0.05) -> dict:
    """Zigzag（5% 转向）波浪计数启发式：自最近极值起数摆动段，给出疑似浪序标签。
    明确标注启发式——波浪计数本身存在多义性，本结果只作参考。"""
    closes = df["close"].values[-250:]
    pivots: list[tuple[int, str, float]] = []
    trend, extreme_i, extreme_p = 0, 0, closes[0]
    for i, p in enumerate(closes):
        if trend >= 0 and p > extreme_p:
            extreme_i, extreme_p = i, p
        if trend <= 0 and p < extreme_p:
            extreme_i, extreme_p = i, p
        if trend == 0:
            if p >= closes[0] * (1 + threshold):
                trend, extreme_i, extreme_p = 1, i, p
            elif p <= closes[0] * (1 - threshold):
                trend, extreme_i, extreme_p = -1, i, p
        elif trend == 1 and p <= extreme_p * (1 - threshold):
            pivots.append((extreme_i, "H", float(extreme_p)))
            trend, extreme_i, extreme_p = -1, i, p
        elif trend == -1 and p >= extreme_p * (1 + threshold):
            pivots.append((extreme_i, "L", float(extreme_p)))
            trend, extreme_i, extreme_p = 1, i, p
    if len(pivots) < 3:
        return {"dir": 0, "label": "波浪（启发式）：摆动不足", "pivot_count": len(pivots), "heuristic": True}
    # 取最近一段单调推进：自最后一个与前序方向构成极值的点起算浪数
    last_dir_up = pivots[-1][1] == "L"  # 最后枢轴是低点 → 当前段向上
    count = min(len(pivots), 5)
    if last_dir_up:
        label = {1: "疑似第1浪上行", 2: "疑似第2浪回调后重启", 3: "疑似第3浪主升",
                 4: "疑似第4浪整理后重启", 5: "疑似第5浪末段"}.get(count, "上行段")
        d = 1 if count in (1, 3) else 0
    else:
        label = {1: "疑似A浪下跌", 2: "疑似B浪反弹后下跌", 3: "疑似C浪下跌",
                 4: "下跌段延伸", 5: "下跌段延伸"}.get(count, "下行段")
        d = -1 if count in (1, 3) else 0
    return {"dir": d, "label": f"波浪（启发式）：{label}", "pivot_count": len(pivots),
            "current_leg": "向上" if last_dir_up else "向下", "heuristic": True}


def all_theories(df: pd.DataFrame) -> dict:
    return {"chan": chan_theory(df), "gann": gann_theory(df),
            "dow": dow_theory(df), "wave": wave_theory(df)}
