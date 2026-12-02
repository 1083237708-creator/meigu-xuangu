"""美股原生策略集（2026-12-02 策略层分离轮整体替换）。

上一轮（改版轮）已把理论层与 A 股分离（SMC 结构层替代原理论层）；本轮
把策略层也彻底换成美股市场原生、规则公开的策略，与 A 股站的策略体系
不再共用任何一条。每条规则与参数写在各函数注释里并标注出处口径。

策略清单（8 条）：
  日线口径（本模块由日线 df 直接计算，进综合评分的策略加分与共振票）：
    1. 52周新高突破      —— 动量经典规则（收盘创 52 周新高 + 放量确认）
    2. EMA缎带趋势跟踪   —— 美股趋势跟踪常用 EMA Ribbon 口径
    3. VWAP回踩续涨      —— 机构日内锚（VWAP/AVWAP）回踩，日线近似口径
    4. 缺口延续 Gap & Go —— 美股日内经典，日线近似口径（见函数注释）
    5. RSI(2) 均值回归   —— Larry Connors 公开口径
    6. TTM挤压突破       —— John Carter TTM Squeeze 释放口径
  盘中口径（状态由盘中快照给出，本模块只占位，hit=None）：
    7. 开盘区间突破 ORB  —— 状态见 intraday.json 的 tf 段 orb 字段
  公告口径（建站层对评分榜 Top 50 用 SEC 8-K 计算，见 pead_status）：
    8. 财报后漂移 PEAD   —— 经典财报后漂移异象，8-K 事项 2.02 口径

每条输出 {name, hit(True/False/None), caliber, state, values, desc}：
hit=None 表示该口径在本层无数据（盘中/公告），state 写明去哪里看状态；
评分只统计 hit is True 的日线策略。策略只做信号识别，是研究筛选工具，
不构成买卖建议。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _vol_ratio20(df: pd.DataFrame) -> float:
    """当日量 / 此前 20 日均量（RVOL 的 20 日口径）。"""
    v = df["volume"]
    if len(v) < 21:
        return 1.0
    base = float(v.iloc[-21:-1].mean())
    return float(v.iloc[-1]) / base if base > 0 else 1.0


def _ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def _vwap20_series(df: pd.DataFrame) -> pd.Series:
    """20 日滚动 VWAP（典型价×量 / 量），日线口径的 VWAP 代理序列。"""
    tp = (df["high"] + df["low"] + df["close"]) / 3
    pv = (tp * df["volume"]).rolling(20).sum()
    vv = df["volume"].rolling(20).sum()
    return pv / vv.replace(0, np.nan)


# ---------------- 1. 52周新高突破 ----------------
def s_high52(df: pd.DataFrame) -> dict:
    """规则（动量经典口径）：收盘价突破此前 252 个交易日最高价（52 周新高），
    且当日成交量 ≥ 1.5 × 此前 20 日均量（放量确认）。历史不足 252 日时用
    可得窗口（≥120 日）并在 values 注明实际窗口。"""
    n = len(df)
    win = min(252, n - 1)
    prior_high = df["high"].shift(1).rolling(win, min_periods=min(win, 120)).max()
    brk = (df["close"] > prior_high).fillna(False)
    hit_today = bool(brk.iloc[-1])
    vr = _vol_ratio20(df)
    ph = float(prior_high.iloc[-1]) if prior_high.iloc[-1] == prior_high.iloc[-1] else None
    close = float(df["close"].iloc[-1])
    hit = bool(hit_today and vr >= 1.5)
    ago = None
    if not hit_today:
        idx = np.where(brk.values)[0]
        idx = idx[idx < n - 1]
        if len(idx) and n - 1 - idx[-1] <= 60:
            ago = int(n - 1 - idx[-1])
    if hit:
        state = f"今日收盘创 {win} 日新高并放量确认（量比 {vr:.2f}）"
    elif hit_today:
        state = f"今日收盘创 {win} 日新高，但量比 {vr:.2f} < 1.5，未确认"
    elif ph:
        state = f"距 {win} 日高点 {ph:.2f} 尚有 {(ph / close - 1) * 100:+.1f}%"
        if ago is not None:
            state += f"；最近一次收盘新高在 {ago} 个交易日前"
    else:
        state = "数据不足"
    return {"hit": hit, "caliber": "日线", "state": state,
            "values": {f"{win}日高点": round(ph, 2) if ph else None,
                       "收盘": round(close, 2), "量比(20日)": round(vr, 2)},
            "desc": "收盘创52周新高（此前252日最高价）且量能≥1.5×20日均量"}


# ---------------- 2. EMA缎带趋势跟踪 ----------------
def s_ema_ribbon(df: pd.DataFrame) -> dict:
    """规则（EMA Ribbon 趋势跟踪口径）：EMA 9 > 21 > 50 > 200 多头缎带排列，
    且收盘连续 ≥3 日站在 20 日 VWAP 上方（趋势持续性确认）。"""
    c = df["close"]
    if len(df) < 200:
        return {"hit": False, "caliber": "日线", "state": "数据不足（需 200 日）",
                "values": {}, "desc": "EMA 9/21/50/200 多头排列 + 价持续在 VWAP 上方"}
    e9, e21, e50, e200 = (_ema(c, k).iloc[-1] for k in (9, 21, 50, 200))
    stack = bool(e9 > e21 > e50 > e200)
    vw = _vwap20_series(df)
    above = (c > vw).fillna(False)
    streak = 0
    for v in reversed(above.values):
        if v:
            streak += 1
        else:
            break
    hit = bool(stack and streak >= 3)
    if hit:
        state = f"EMA 缎带多头排列，收盘已连续 {streak} 日在 20 日 VWAP 上方"
    elif stack:
        state = f"EMA 缎带多头排列，但站上 VWAP 仅 {streak} 日（需 ≥3 日）"
    else:
        state = "EMA 缎带未形成多头排列（9>21>50>200 不成立）"
    return {"hit": hit, "caliber": "日线", "state": state,
            "values": {"EMA9": round(float(e9), 2), "EMA21": round(float(e21), 2),
                       "EMA50": round(float(e50), 2), "EMA200": round(float(e200), 2),
                       "VWAP20": round(float(vw.iloc[-1]), 2), "站上VWAP天数": streak},
            "desc": "EMA 9>21>50>200 多头排列且收盘连续≥3日站上20日VWAP"}


# ---------------- 3. VWAP回踩续涨 ----------------
def s_vwap_pullback(df: pd.DataFrame, us_ind: dict | None = None) -> dict:
    """规则（VWAP/AVWAP 回踩，日线近似口径）：中期上升趋势（收盘 > EMA50
    且 EMA50 上行）中，近 3 日最低价回踩到 AVWAP（锚最近摆动低点）或
    20 日 VWAP 的 ±1% 带内且未有效跌穿（不低于其 97%），当日收盘重新
    站回该线上方——机构成本线附近止跌续涨。真·日内 VWAP 回踩需分钟线，
    本条为日线近似，口径如上写明。"""
    c = df["close"]
    ema50 = _ema(c, 50)
    trend = bool(c.iloc[-1] > ema50.iloc[-1] and ema50.iloc[-1] > ema50.iloc[-6])
    levels: list[tuple[str, float]] = []
    for a in (us_ind or {}).get("avwap") or []:
        levels.append((f"AVWAP（锚{a.get('anchor', '')}）", float(a["avwap"])))
    vw20 = _vwap20_series(df).iloc[-1]
    if vw20 == vw20:
        levels.append(("20日VWAP", float(vw20)))
    close = float(c.iloc[-1])
    low3 = float(df["low"].tail(3).min())
    touched_name, touched_level = None, None
    for name, lv in levels:
        if lv * 0.97 <= low3 <= lv * 1.01 and close > lv:
            touched_name, touched_level = name, lv
            break
    hit = bool(trend and touched_name)
    if hit:
        state = f"上升趋势中回踩 {touched_name} {touched_level:.2f} 不破，收盘收回其上方"
    elif not trend:
        state = "非中期上升趋势（收盘未站上上行 EMA50），回踩策略不适用"
    elif levels:
        nm, lv = levels[0]
        state = f"近 3 日未回踩到 {nm} {lv:.2f} 的 ±1% 带内（3 日最低 {low3:.2f}）"
    else:
        state = "VWAP/AVWAP 数据缺失"
    return {"hit": hit, "caliber": "日线", "state": state,
            "values": {"回踩线": touched_name or (levels[0][0] if levels else None),
                       "线值": round(touched_level, 2) if touched_level else
                       (round(levels[0][1], 2) if levels else None),
                       "近3日最低": round(low3, 2), "收盘": round(close, 2),
                       "趋势(站上EMA50且上行)": trend},
            "desc": "上升趋势中回踩AVWAP/20日VWAP ±1%带内不破，收盘收回线上（日线近似）"}


# ---------------- 4. 缺口延续 Gap & Go ----------------
def s_gap_go(df: pd.DataFrame) -> dict:
    """规则（Gap & Go 美股日内经典的日线近似口径）：当日开盘较前收跳空
    高开 ≥2%，当日成交量 ≥1.5×20 日均量，且当日最低价不跌破前收
    （缺口未回补、守在缺口上方）并收阳。日内原版还看盘前量与开盘后
    5 分钟守缺口，日线层只能验全天结果，口径如上写明。"""
    if len(df) < 22:
        return {"hit": False, "caliber": "日线", "state": "数据不足",
                "values": {}, "desc": "跳空高开≥2% + 放量 + 全天守缺口上方（日线近似）"}
    prev_close = df["close"].shift(1)
    gap = (df["open"] / prev_close - 1) * 100
    vr_series = df["volume"] / df["volume"].shift(1).rolling(20).mean()
    defended = (df["low"] >= prev_close) & (df["close"] > df["open"])
    trig = (gap >= 2) & (vr_series >= 1.5) & defended
    hit = bool(trig.iloc[-1])
    g = float(gap.iloc[-1])
    vr = _vol_ratio20(df)
    ago = None
    if not hit:
        idx = np.where(trig.fillna(False).values)[0]
        idx = idx[idx < len(df) - 1]
        if len(idx) and len(df) - 1 - idx[-1] <= 20:
            ago = int(len(df) - 1 - idx[-1])
    if hit:
        state = f"今日跳空高开 {g:+.1f}%，放量（量比 {vr:.2f}）且全天守在缺口上方"
    else:
        state = f"今日开盘跳空 {g:+.1f}%（需 ≥+2% 且放量守缺口）"
        if ago is not None:
            state += f"；最近一次 Gap & Go 触发在 {ago} 个交易日前"
    return {"hit": hit, "caliber": "日线", "state": state,
            "values": {"跳空%": round(g, 2), "量比(20日)": round(vr, 2),
                       "前收": round(float(prev_close.iloc[-1]), 2),
                       "当日最低": round(float(df["low"].iloc[-1]), 2)},
            "desc": "跳空高开≥2% + 量≥1.5×20日均量 + 最低不破前收且收阳（日线近似）"}


# ---------------- 5. RSI(2) 均值回归（Connors） ----------------
def _rsi_wilder(close: pd.Series, n: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def s_rsi2(df: pd.DataFrame) -> dict:
    """规则（Larry Connors RSI(2) 均值回归，公开口径）：长期多头过滤
    收盘 > SMA200；短期超卖触发 RSI(2) ≤ 10 → 待反弹买入设置。
    出场口径（Connors 原版）：收盘站上 SMA5 离场——本层只给状态：
    若当前收盘已 > SMA5，标注出场条件已满足（设置窗口已过）。"""
    c = df["close"]
    if len(df) < 200:
        return {"hit": False, "caliber": "日线", "state": "数据不足（需 200 日）",
                "values": {}, "desc": "价在SMA200上方 + RSI(2)≤10 超卖待反弹（Connors）"}
    sma200 = float(c.rolling(200).mean().iloc[-1])
    sma5 = float(c.rolling(5).mean().iloc[-1])
    rsi2 = float(_rsi_wilder(c, 2).iloc[-1])
    close = float(c.iloc[-1])
    hit = bool(close > sma200 and rsi2 <= 10)
    if hit:
        state = f"超卖待反弹：RSI(2)={rsi2:.1f} ≤10，且收盘在 SMA200 上方（多头过滤通过）"
    elif close <= sma200:
        state = f"收盘在 SMA200（{sma200:.2f}）下方，Connors 多头过滤不通过"
    else:
        state = f"RSI(2)={rsi2:.1f}，未达 ≤10 超卖触发"
    if close > sma5:
        state += "；当前收盘已站上 SMA5（Connors 出场条件口径）"
    return {"hit": hit, "caliber": "日线", "state": state,
            "values": {"RSI(2)": round(rsi2, 1), "SMA200": round(sma200, 2),
                       "SMA5": round(sma5, 2),
                       "距SMA200%": round((close / sma200 - 1) * 100, 2)},
            "desc": "收盘>SMA200 + RSI(2)≤10 超卖待反弹；出场口径为收盘站上SMA5（Connors）"}


# ---------------- 6. TTM挤压突破 ----------------
def s_squeeze(df: pd.DataFrame) -> dict:
    """规则（John Carter TTM Squeeze 口径，与指标表 squeeze 同源）：
    布林带整体收进肯特纳通道 = 挤压中（SQZ_ON）；由挤压转释放
    （SQZ_ON 1→0）且释放动量（SQZ）为正 = 多头挤压突破。释放发生在
    近 3 根内（含当日）即算触发；动量为负的释放为空头方向，不计命中。"""
    try:
        import pandas_ta_classic as ta

        sq = ta.squeeze(df["high"], df["low"], df["close"])
        on = sq[[c for c in sq.columns if str(c).upper().startswith("SQZ_ON")][0]]
        mom_col = [c for c in sq.columns
                   if str(c).upper().startswith("SQZ_")
                   and str(c).upper() not in ("SQZ_ON", "SQZ_OFF", "SQZ_NO")][0]
        mom = sq[mom_col]
    except Exception as e:  # noqa: BLE001
        return {"hit": False, "caliber": "日线", "state": f"挤压计算失败（缺失）：{str(e)[:60]}",
                "values": {}, "desc": "TTM Squeeze 由挤压转释放 + 动量为正"}
    on_v = on.fillna(0).values
    mom_now = float(mom.iloc[-1]) if mom.iloc[-1] == mom.iloc[-1] else 0.0
    release_ago = None
    for back in range(0, 3):
        i = len(on_v) - 1 - back
        if i >= 1 and on_v[i] == 0 and on_v[i - 1] == 1:
            release_ago = back
            break
    if on_v[-1] == 1:
        state = "挤压蓄势中（布林带仍在肯特纳通道内，SQZ_ON）"
        hit = False
    elif release_ago is not None and mom_now > 0:
        state = f"挤压于 {release_ago} 个交易日前释放，动量为正（{mom_now:.3f}），多头突破"
        hit = True
    elif release_ago is not None:
        state = f"挤压于 {release_ago} 个交易日前释放，但动量为负（{mom_now:.3f}），空头方向"
        hit = False
    else:
        state = f"当前非挤压状态，动量 {mom_now:.3f}（近 3 日无挤压释放）"
        hit = False
    return {"hit": hit, "caliber": "日线", "state": state,
            "values": {"挤压动量": round(mom_now, 3), "挤压中": bool(on_v[-1] == 1),
                       "释放距今(交易日)": release_ago},
            "desc": "TTM Squeeze 由挤压转释放（近3日内）且动量为正（Carter 口径）"}


# ---------------- 7. ORB（盘中口径占位） ----------------
def s_orb_placeholder() -> dict:
    """开盘区间突破 ORB（日内经典口径）：常规时段前 30 分钟高低点被
    收盘价突破判定——只能由分钟线在盘中算，本日线层不计算。
    状态来源：盘中快照 intraday.json 的 tf 段 orb 字段（详情页分时
    分析区与本策略行同步显示）；无盘中快照时标缺失。"""
    return {"hit": None, "caliber": "盘中",
            "state": "盘中口径：状态见盘中快照 ORB（详情页分时分析区）",
            "values": {},
            "desc": "常规时段前30分钟开盘区间（OR30）上破/下破判定，分钟线口径"}


# ---------------- 8. PEAD（公告口径，建站层计算） ----------------
def s_pead_placeholder() -> dict:
    return {"name": "财报后漂移 PEAD", "hit": None, "caliber": "公告",
            "state": "公告口径：由 SEC 8-K 数据在建站层计算（仅评分榜 Top 50）",
            "values": {},
            "desc": "近3日财报类8-K（事项2.02）披露后价格正反应，财报后漂移窗口"}


def pead_status(df: pd.DataFrame, news: dict | None) -> dict:
    """财报后漂移 PEAD（公告口径）：近 3 日内有 SEC 8-K 且事项含 2.02
    （财报成果披露），且披露当日（披露日及其后首个交易日）收盘正反应
    （涨幅 > 0）→ 处于财报后漂移窗口，hit=True。
    news 为 app/special.py::edgar_recent_8k 的返回；数据缺失如实标缺失，
    不硬凑。供建站层在附加 8-K 列表后调用。"""
    base = s_pead_placeholder()
    if not news or not news.get("available"):
        base["state"] = "8-K 数据缺失（未覆盖或拉取失败），PEAD 无法判定"
        return base
    if df is None or len(df) < 2:
        base["state"] = "K 线数据不足，PEAD 无法判定"
        return base
    dates = [pd.Timestamp(d) for d in df["date"]]
    last_day = dates[-1]
    chg = df["close"].pct_change() * 100
    found = None
    for it in news.get("items") or []:
        items = str(it.get("items") or "")
        if "2.02" not in items:
            continue
        try:
            fday = pd.Timestamp(it.get("date"))
        except Exception:  # noqa: BLE001
            continue
        if (last_day - fday).days > 3 or fday > last_day + pd.Timedelta(days=1):
            continue
        # 披露当日或其后首个交易日的收盘涨幅（披露在周末/盘后时顺延）
        cand = [i for i, d in enumerate(dates) if d >= fday]
        i = cand[0] if cand else len(dates) - 1
        react = float(chg.iloc[i]) if i >= 1 and chg.iloc[i] == chg.iloc[i] else None
        found = (it.get("date"), react, dates[i].strftime("%Y-%m-%d"))
        break
    if found is None:
        base["hit"] = False
        base["state"] = "近 3 日无财报类 8-K（事项 2.02）披露"
        return base
    fdate, react, rdate = found
    if react is None:
        base["state"] = f"{fdate} 有财报类 8-K（事项 2.02），但反应日涨幅不可得"
        return base
    base["values"] = {"披露日": fdate, "反应日": rdate, "反应日涨幅%": round(react, 2)}
    if react > 0:
        base["hit"] = True
        base["state"] = (f"{fdate} 披露财报（8-K 事项 2.02），{rdate} 收盘 "
                         f"{react:+.2f}% 正反应，处于财报后漂移窗口")
    else:
        base["hit"] = False
        base["state"] = (f"{fdate} 披露财报（8-K 事项 2.02），{rdate} 收盘 "
                         f"{react:+.2f}% 未正反应，不计漂移")
    return base


STRATEGY_NAMES = ["52周新高突破", "EMA缎带趋势跟踪", "VWAP回踩续涨",
                  "缺口延续 Gap & Go", "RSI(2) 均值回归", "TTM挤压突破",
                  "开盘区间突破 ORB", "财报后漂移 PEAD"]


def run_strategies(df: pd.DataFrame, us_ind: dict | None = None,
                   structure: dict | None = None) -> dict:
    """跑美股原生策略集。structure 参数保留接口兼容（当前策略不依赖）。"""
    fns = [
        ("52周新高突破", lambda: s_high52(df)),
        ("EMA缎带趋势跟踪", lambda: s_ema_ribbon(df)),
        ("VWAP回踩续涨", lambda: s_vwap_pullback(df, us_ind)),
        ("缺口延续 Gap & Go", lambda: s_gap_go(df)),
        ("RSI(2) 均值回归", lambda: s_rsi2(df)),
        ("TTM挤压突破", lambda: s_squeeze(df)),
        ("开盘区间突破 ORB", s_orb_placeholder),
        ("财报后漂移 PEAD", s_pead_placeholder),
    ]
    results = []
    for name, fn in fns:
        try:
            r = fn()
        except Exception as e:  # noqa: BLE001
            r = {"hit": False, "caliber": "日线", "state": f"计算失败: {e}",
                 "values": {}, "desc": ""}
        results.append({"name": name, **r})
    hits = [r["name"] for r in results if r["hit"] is True]
    return {"total": len(fns), "hits": hits, "hit_count": len(hits),
            "details": results}
