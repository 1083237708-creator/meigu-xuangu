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


# ------------------------------------------------------------------
# 2026-12-10 扩容（与工作台「踏平纳指」策略集对齐，共 39 条）：
#   原生 8（上方）+ 扩展 11（相对强度/黄金交叉/MACD金叉/20日通道/
#   RSI(14)超卖回升/ADX强趋势/随机指标超卖金叉/威廉极值回升/CCI反转/
#   OBV量价新高/布林带宽挤压）+ 美股特色缺失 3（Form 4 / 逼空 / 13F，
#   无数据管线，保持 hit=None 诚实缺失）+ A股条件移植 17（式后缀）。
# 每条带 logic（人话逻辑，详情页「i」展开）。口径与工作台 TS 版逐条对齐。
# ------------------------------------------------------------------

LOGIC = {
    "52周新高突破": "用过去 252 个交易日（约一年）的最高价当标尺，今天收盘站上它、而且成交量至少是 20 日平均的 1.5 倍。能创一年新高说明上方没有套牢盘压着、买盘愿意追价，放量确认不是无量假突破，这类股往往是阶段强势股。",
    "EMA缎带趋势跟踪": "看 9/21/50/200 四条指数均线是否从短到长依次向上排开（多头排列），再看收盘是否连续 3 天站在 20 日 VWAP（近 20 日成交均价）上方。均线全多头说明短中长期趋势同向；站在成交均价上方说明近 20 日买入的人整体浮盈、持股心态稳，属于顺势跟随型条件。",
    "VWAP回踩续涨": "先确认中期趋势向上（收盘在上行的 50 日均线上方），再看最近 3 天是否回踩到锚定 VWAP 或 20 日 VWAP 上下 1% 的带子里、没跌破 97%、且收盘又站回去。强势股回调到「平均成本线」附近被接住，是趋势没坏、洗盘结束的常见形态，比直接追高更稳。",
    "缺口延续 Gap & Go": "今天开盘比昨天收盘高开至少 2%，成交量放大到 1.5 倍以上，且全天最低价没跌回昨天收盘（缺口没被回补）、收盘收阳。跳空高开是消息或资金抢筹的痕迹，缺口守住说明买方不肯让价格回去。这是经典盘中战法的日线近似口径。",
    "RSI(2) 均值回归": "只在长期多头里用——收盘先要在 200 日均线上方；然后看 2 日 RSI 跌到 10 以下（短线超卖到极端）。逻辑是好股票被短线错杀后的反弹出手机会（Connors 经典策略），出场参考是收盘重新站上 5 日线；跌破 200 日线的票不碰，避免去接下跌趋势的刀。和 RSI(14) 超卖回升的区别：那条是 14 日口径的回升确认，节奏更慢；这条是 2 日极端超卖抢反弹。",
    "TTM挤压突破": "布林带整个缩进肯特纳通道里面叫「挤压」，说明波动被压缩到极低；最近 3 天内挤压刚解除、且动量转正，说明压缩的能量开始往上释放。波动率从极低转向放大时容易走出一段趋势行情（Carter 经典口径）。和布林带宽挤压蓄势的区别：这条看的是「已经释放并往上突破」（触发），那条看的是「正在蓄势」（观察）。",
    "开盘区间突破 ORB": "用开盘后 30 分钟的最高/最低价画一条区间（OR30），盘中价格突破区间上沿，说明开盘观望的资金开始往上打。它是纯盘中口径、必须用分钟线判定，所以日线构建里这条只给状态说明，实际判定由盘中快照覆盖显示。",
    "财报后漂移 PEAD": "公司发财报（SEC 8-K 事项 2.02）后 3 天内如果股价是正反应，说明市场认可这份业绩；实证上这类股票在财报后一段时间容易继续慢慢涨（财报后漂移）。这条只看「披露＋正反应」：站内没有分析师一致预期数据，算不出真实 EPS 超预期幅度，所以只做到价格反应口径，不冒充业绩超预期。",
    "相对强度跑赢大盘": "把个股近 63 个交易日（约一个季度）的涨幅和标普 500（SPY）同期涨幅比，跑赢至少 10 个百分点、且股价在 50 日均线上方才算。逻辑是美股强者恒强：能持续跑赢大盘的股票背后通常有机构资金在持续买入（IBD 相对强度思路）。这是日线简化口径，不是 IBD 官方 RS 评级。",
    "黄金交叉 Golden Cross": "50 日均线从下往上穿过 200 日均线，是中线趋势由弱转强的经典分界（Finviz 等筛选器的标准信号）。穿越发生 10 天内才算命中，太久远的只在状态里注明日期。缺点是滞后：它确认的是趋势已经转强，不是抄底信号。",
    "MACD 金叉": "MACD 快线（DIF）上穿慢线（DEA）说明短期动量刚翻多，近 3 天内发生的才算。逻辑是在动量拐点刚出现时介入，比金叉很久以后再追更贴近启动点；单独用假信号不少，通常和趋势类条件一起看。",
    "20日通道放量突破": "收盘站上此前 20 个交易日的最高价（一个月新高）、且量比 ≥1.5。一个月新高意味着近期买入的人全部浮盈、上方没有套牢盘，放量说明有真金白银推动，是短线强势启动的经典形态；和 52 周突破是同一思路的短周期版。",
    "RSI(14) 超卖回升": "RSI(14) 先跌进 30 以下的超卖区、近 3 天内又涨回 30 以上，且收盘站上 5 日线。逻辑是等超卖后的「确认回升」，比在超卖区里盲目抄底更稳——等卖压衰竭、买盘开始回来才动手。和 RSI(2) 那条的区别：那条是 2 日极端超卖抢反弹，这条是 14 日口径的回升确认，节奏更慢。",
    "ADX 强趋势": "ADX(14) 到 25 以上说明趋势强度够（不分方向），再要求 +DI 在 −DI 上方确认是多头方向。逻辑是很多指标在震荡市里全是假信号，先用 ADX 把「有趋势」的股票筛出来，其他条件才可信（Finviz 筛选器同款条件）。",
    "随机指标超卖金叉": "随机指标 K 线在 20 以下的超卖区上穿 D 线，说明价格在近 14 日区间里已跌到贴近底部、又出现短线拐头，适合找超跌反弹的起点。它反应快、假信号也多，最好配合趋势过滤一起看。站内 KDJ 与随机指标同源同口径。",
    "威廉指标极值回升": "Williams %R 跌到 −80 以下，说明收盘价贴近 14 日最低（卖压极端）；近 3 天内回升穿回 −80 上方，说明卖压开始衰竭。和 RSI 超卖是同一类逻辑的不同算法，互相印证用。",
    "CCI 反转回升": "CCI(20) 跌破 −100 代表价格明显跌出 20 日均价的常态区下沿；回升穿回 −100 说明过度偏离开始修复。常用来找「跌过头开始回归」的拐点。",
    "OBV 量价新高": "OBV 是按每日收盘涨跌累加成交量的「资金流向线」，它创 60 日新高说明累积买盘力量达到阶段最强；再要求股价也在近 20 日高点 5% 以内，避免量价背离（OBV 新高但股价趴着不动的不算）。逻辑是量在价先、资金先行确认。",
    "布林带宽挤压蓄势": "布林带宽（上下轨距离）缩到近 120 日最窄的一成，说明波动率被压到极低、股价在蓄势；再要求收盘在中轨上方（偏多方向的蓄势）。和 TTM 挤压突破的区别：这条看的是「正在蓄势」（观察），TTM 看的是「已经释放并往上突破」（触发）。",
    "内部人增持 Form 4": "公司高管/董事用自己的钱在公开市场买自家股票（Form 4 里交易代码 P），通常被视为内部人看好自家公司的信号。要判定必须解析 Form 4 的交易明细，本站目前只有 8-K 管线、没接 Form 4 明细，所以如实标缺失，不拿「有申报记录」冒充增持。",
    "逼空观察": "空头持仓占比高的股票，一旦放量上涨，空头被迫买回平仓会加速上涨（逼空）。判定需要 FINRA 的空头持仓/空头成交量数据，本站没有这条数据管线，如实标缺失。",
    "机构持仓变化 13F": "13F 报告披露基金等机构每季度的持仓，机构新进或增持的股票有资金背书。要判定需接入 SEC 13F 数据并做季度环比，本站暂无此管线，如实标缺失。",
}


def _sma_np(a: np.ndarray, p: int) -> np.ndarray:
    out = np.full(len(a), np.nan)
    if len(a) >= p:
        cs = np.cumsum(np.insert(a, 0, 0.0))
        out[p - 1:] = (cs[p:] - cs[:-p]) / p
    return out


def _ema_np(a: np.ndarray, p: int) -> np.ndarray:
    return pd.Series(a).ewm(span=p, adjust=False).mean().to_numpy()


def _rsi_wilder_np(c: np.ndarray, p: int) -> np.ndarray:
    n = len(c)
    out = np.full(n, np.nan)
    if n < p + 1:
        return out
    d = np.diff(c)
    gain = np.where(d > 0, d, 0.0)
    loss = np.where(d < 0, -d, 0.0)
    ag = gain[:p].mean()
    al = loss[:p].mean()
    for i in range(p, n):
        if i > p:
            ag = (ag * (p - 1) + gain[i - 1]) / p
            al = (al * (p - 1) + loss[i - 1]) / p
        out[i] = 100.0 if al == 0 else 100 - 100 / (1 + ag / al)
    return out


def _cross_up_ago(a: np.ndarray, b, within: int):
    """a 上穿 b（b 可为数组或常数）在 within 日内的距今天数，无则 None。"""
    n = len(a)
    bb = np.full(n, float(b)) if np.isscalar(b) else np.asarray(b, dtype=float)
    for back in range(within):
        i = n - 1 - back
        if i < 1:
            break
        a0, a1, b0, b1 = a[i - 1], a[i], bb[i - 1], bb[i]
        if np.isnan(a0) or np.isnan(a1) or np.isnan(b0) or np.isnan(b1):
            continue
        if a0 <= b0 and a1 > b1:
            return back
    return None


def _dmi_last_np(h: np.ndarray, l: np.ndarray, c: np.ndarray, p: int = 14):
    n = len(c)
    if n < 2 * p:
        return None
    tr = np.empty(n)
    tr[0] = h[0] - l[0]
    for i in range(1, n):
        tr[i] = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
    up = np.diff(h, prepend=h[0])
    dn = -np.diff(l, prepend=l[0])
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    pdm[0] = 0.0
    mdm[0] = 0.0

    def wilder(x):
        out = np.full(n, np.nan)
        s = None
        for i in range(n):
            s = x[i] if s is None else s + (x[i] - s) / p
            if i >= p - 1:
                out[i] = s
        return out

    st_, sp, sm = wilder(tr), wilder(pdm), wilder(mdm)
    with np.errstate(invalid="ignore", divide="ignore"):
        pdi = np.where(st_ > 0, sp / st_ * 100, np.nan)
        mdi = np.where(st_ > 0, sm / st_ * 100, np.nan)
        dx = np.where((pdi + mdi) > 0, np.abs(pdi - mdi) / (pdi + mdi) * 100, np.nan)
    adx = wilder(np.where(np.isnan(dx), 0.0, dx))
    if np.isnan(adx[-1]) or np.isnan(pdi[-1]) or np.isnan(mdi[-1]):
        return None
    return float(pdi[-1]), float(mdi[-1]), float(adx[-1])


def s_rel_strength(df: pd.DataFrame, bench: pd.DataFrame | None) -> dict:
    name = "相对强度跑赢大盘"
    base = {"caliber": "日线", "desc": "近63日涨幅跑赢SPY≥10个百分点且收盘>EMA50（IBD相对强度思路·日线简化口径）",
            "logic": LOGIC[name], "values": {}}
    n = len(df)
    if bench is None or len(bench) == 0:
        return {**base, "hit": None,
                "state": "SPY 基准数据缺失（基准序列未接入本次构建），相对强度无法判定"}
    if n < 64:
        return {**base, "hit": False, "state": f"数据不足（需至少 64 日历史，现有 {n} 日）"}
    c = df["close"].to_numpy(float)
    dates = [pd.Timestamp(d) for d in df["date"]]
    bclose = bench["close"].to_numpy(float)
    bdates = [pd.Timestamp(d) for d in bench["date"]]

    def bench_at(d):
        v = None
        for bd, bc in zip(bdates, bclose):
            if bd <= d:
                v = bc
            else:
                break
        return v

    spy_from = bench_at(dates[-64])
    spy_to = bench_at(dates[-1])
    if not spy_from or not spy_to:
        return {**base, "hit": None, "state": "SPY 基准在对应日期区间无数据，相对强度无法判定"}
    stock_ret = (c[-1] / c[-64] - 1) * 100
    spy_ret = (spy_to / spy_from - 1) * 100
    diff = stock_ret - spy_ret
    e50 = float(_ema_np(c, 50)[-1])
    above = c[-1] > e50
    hit = diff >= 10 and above
    state = (f"近63日涨幅 {stock_ret:+.1f}%，跑赢 SPY（{spy_ret:+.1f}%）{diff:.1f} 个百分点，且收盘在 EMA50（{e50:.2f}）上方"
             if hit else
             f"近63日涨幅 {stock_ret:+.1f}% vs SPY {spy_ret:+.1f}%，差值 {diff:+.1f} 个百分点（需 ≥+10），收盘{'在' if above else '未站上'} EMA50（{e50:.2f}）")
    return {**base, "hit": hit, "state": state,
            "values": {"63日涨幅%": round(stock_ret, 1), "SPY同期%": round(spy_ret, 1), "差值": round(diff, 1)}}


def s_golden_cross(df: pd.DataFrame) -> dict:
    name = "黄金交叉 Golden Cross"
    base = {"caliber": "日线", "desc": "SMA50 于近10日内上穿 SMA200", "logic": LOGIC[name], "values": {}}
    n = len(df)
    if n < 210:
        return {**base, "hit": False, "state": f"数据不足（判定金叉需至少 210 日历史，现有 {n} 日）"}
    c = df["close"].to_numpy(float)
    s50, s200 = _sma_np(c, 50), _sma_np(c, 200)
    ago = _cross_up_ago(s50, s200, 10)
    if ago is not None:
        return {**base, "hit": True,
                "state": f"SMA50 于 {ago} 个交易日前上穿 SMA200（当前 SMA50 {s50[-1]:.2f} / SMA200 {s200[-1]:.2f}）",
                "values": {"SMA50": round(float(s50[-1]), 2), "SMA200": round(float(s200[-1]), 2)}}
    return {**base, "hit": False,
            "state": f"近 10 日无黄金交叉；当前 SMA50 {s50[-1]:.2f} / SMA200 {s200[-1]:.2f}",
            "values": {"SMA50": round(float(s50[-1]), 2), "SMA200": round(float(s200[-1]), 2)}}


def s_macd_cross(df: pd.DataFrame) -> dict:
    name = "MACD 金叉"
    base = {"caliber": "日线", "desc": "近3日内 DIF 上穿 DEA（MACD 信号线金叉）", "logic": LOGIC[name], "values": {}}
    n = len(df)
    if n < 35:
        return {**base, "hit": False, "state": f"数据不足（MACD 需至少 35 日，现有 {n} 日）"}
    c = df["close"].to_numpy(float)
    dif = _ema_np(c, 12) - _ema_np(c, 26)
    dea = _ema_np(dif, 9)
    ago = _cross_up_ago(dif, dea, 3)
    state = (f"DIF 于 {ago} 个交易日前上穿 DEA；当前 DIF {dif[-1]:.2f} / DEA {dea[-1]:.2f}" if ago is not None
             else f"近 3 日无 MACD 金叉；当前 DIF {dif[-1]:.2f} / DEA {dea[-1]:.2f}（DIF 在 DEA {'上方' if dif[-1] > dea[-1] else '下方'}）")
    return {**base, "hit": ago is not None, "state": state,
            "values": {"DIF": round(float(dif[-1]), 2), "DEA": round(float(dea[-1]), 2)}}


def s_channel20(df: pd.DataFrame) -> dict:
    name = "20日通道放量突破"
    base = {"caliber": "日线", "desc": "收盘突破此前20日最高价且量比≥1.5", "logic": LOGIC[name], "values": {}}
    n = len(df)
    if n < 21:
        return {**base, "hit": False, "state": "数据不足（需至少 21 日）"}
    c = df["close"].to_numpy(float)
    h = df["high"].to_numpy(float)
    vr = _vol_ratio20(df)
    prior_high = float(h[-21:-1].max())
    brk = c[-1] > prior_high
    hit = brk and vr >= 1.5
    if hit:
        state = f"收盘 {c[-1]:.2f} 突破此前 20 日高点 {prior_high:.2f}，量比 {vr:.2f} ≥1.5 放量确认"
    elif brk:
        state = f"收盘已突破此前 20 日高点 {prior_high:.2f}，但量比 {vr:.2f} < 1.5，未确认"
    else:
        state = f"距此前 20 日高点 {prior_high:.2f} 尚有 {(prior_high / c[-1] - 1) * 100:.1f}%"
    return {**base, "hit": hit, "state": state, "values": {"量比": round(vr, 2)}}


def s_rsi14_recovery(df: pd.DataFrame) -> dict:
    name = "RSI(14) 超卖回升"
    base = {"caliber": "日线", "desc": "近3日内 RSI(14) 自≤30 回升至>30 且收盘>SMA5", "logic": LOGIC[name], "values": {}}
    n = len(df)
    if n < 20:
        return {**base, "hit": False, "state": "数据不足（需至少 20 日）"}
    c = df["close"].to_numpy(float)
    rsi = _rsi_wilder_np(c, 14)
    ago = _cross_up_ago(rsi, 30.0, 3)
    sma5 = float(_sma_np(c, 5)[-1])
    above5 = c[-1] > sma5
    now = float(rsi[-1])
    hit = ago is not None and above5
    if hit:
        state = f"RSI(14) 于 {ago} 个交易日前自超卖区回升穿 30（当前 {now:.1f}），且收盘站上 SMA5（{sma5:.2f}）"
    elif ago is not None:
        state = f"RSI(14) 已回升穿 30（当前 {now:.1f}），但收盘未站上 SMA5（{sma5:.2f}），未确认"
    elif now <= 30:
        state = f"RSI(14) 当前 {now:.1f}，仍在 ≤30 超卖区，尚未回升"
    else:
        state = f"RSI(14) 当前 {now:.1f}，近 3 日未出现自 ≤30 回升穿越 30"
    return {**base, "hit": hit, "state": state, "values": {"RSI14": round(now, 1)}}


def s_adx_trend(df: pd.DataFrame) -> dict:
    name = "ADX 强趋势"
    base = {"caliber": "日线", "desc": "ADX(14)≥25 且 +DI>−DI", "logic": LOGIC[name], "values": {}}
    dmi = _dmi_last_np(df["high"].to_numpy(float), df["low"].to_numpy(float),
                       df["close"].to_numpy(float))
    if dmi is None:
        return {**base, "hit": False, "state": "数据不足（ADX 需至少 28 日）"}
    pdi, mdi, adx = dmi
    hit = adx >= 25 and pdi > mdi
    state = (f"ADX(14) {adx:.1f} ≥25 强趋势，+DI {pdi:.1f} > −DI {mdi:.1f}（多头方向）" if hit
             else f"ADX(14) {adx:.1f}（需 ≥25），+DI {pdi:.1f} / −DI {mdi:.1f}" + ("，趋势虽强但方向为空头" if adx >= 25 and pdi <= mdi else ""))
    return {**base, "hit": hit, "state": state,
            "values": {"ADX": round(adx, 1), "+DI": round(pdi, 1), "-DI": round(mdi, 1)}}


def _stoch_kd(c, h, l, p=14):
    n = len(c)
    kS = np.full(n, np.nan)
    dS = np.full(n, np.nan)
    k = d = 50.0
    for i in range(p - 1, n):
        hh = h[i - p + 1:i + 1].max()
        ll = l[i - p + 1:i + 1].min()
        rsv = (c[i] - ll) / (hh - ll) * 100 if hh > ll else 50.0
        k = (2 / 3) * k + (1 / 3) * rsv
        d = (2 / 3) * d + (1 / 3) * k
        kS[i], dS[i] = k, d
    return kS, dS


def s_stoch_cross(df: pd.DataFrame) -> dict:
    name = "随机指标超卖金叉"
    base = {"caliber": "日线", "desc": "近3日内 K 在≤20 超卖区上穿 D（随机指标口径，站内 KDJ 同源）",
            "logic": LOGIC[name], "values": {}}
    n = len(df)
    if n < 20:
        return {**base, "hit": False, "state": "数据不足（需至少 20 日）"}
    c = df["close"].to_numpy(float)
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    kS, dS = _stoch_kd(c, h, l)
    ago = None
    for back in range(3):
        i = n - 1 - back
        if i < 1:
            break
        if np.isnan(kS[i - 1]) or np.isnan(kS[i]):
            continue
        if kS[i - 1] <= dS[i - 1] and kS[i] > dS[i] and kS[i - 1] <= 20:
            ago = back
            break
    state = (f"K 于 {ago} 个交易日前在超卖区（≤20）上穿 D；当前 K {kS[-1]:.1f} / D {dS[-1]:.1f}" if ago is not None
             else f"近 3 日无超卖区金叉；当前 K {kS[-1]:.1f} / D {dS[-1]:.1f}" + ("（K 仍在超卖区）" if kS[-1] <= 20 else ""))
    return {**base, "hit": ago is not None, "state": state,
            "values": {"K": round(float(kS[-1]), 1), "D": round(float(dS[-1]), 1)}}


def s_wr_recovery(df: pd.DataFrame) -> dict:
    name = "威廉指标极值回升"
    base = {"caliber": "日线", "desc": "近3日内 Williams %R 自≤−80 回升穿越 −80", "logic": LOGIC[name], "values": {}}
    n = len(df)
    if n < 17:
        return {**base, "hit": False, "state": "数据不足（需至少 17 日）"}
    c = df["close"].to_numpy(float)
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    wr = np.full(n, np.nan)
    for i in range(13, n):
        hh = h[i - 13:i + 1].max()
        ll = l[i - 13:i + 1].min()
        wr[i] = (hh - c[i]) / (hh - ll) * -100 if hh > ll else -50.0
    ago = _cross_up_ago(wr, -80.0, 3)
    now = float(wr[-1])
    if ago is not None:
        state = f"Williams %R 于 {ago} 个交易日前自 ≤−80 回升穿越 −80（当前 {now:.1f}）"
    elif now <= -80:
        state = f"Williams %R 当前 {now:.1f}，仍在 ≤−80 极值区，尚未回升"
    else:
        state = f"Williams %R 当前 {now:.1f}，近 3 日未出现自 ≤−80 回升穿越"
    return {**base, "hit": ago is not None, "state": state, "values": {"WR": round(now, 1)}}


def s_cci_recovery(df: pd.DataFrame) -> dict:
    name = "CCI 反转回升"
    base = {"caliber": "日线", "desc": "近3日内 CCI(20) 自<−100 回升穿越 −100", "logic": LOGIC[name], "values": {}}
    n = len(df)
    if n < 23:
        return {**base, "hit": False, "state": "数据不足（需至少 23 日）"}
    tp = (df["high"] + df["low"] + df["close"]).to_numpy(float) / 3
    cci = np.full(n, np.nan)
    for i in range(19, n):
        w = tp[i - 19:i + 1]
        m = w.mean()
        md = np.abs(w - m).mean()
        cci[i] = (tp[i] - m) / (0.015 * md) if md > 0 else 0.0
    ago = None
    for back in range(3):
        i = n - 1 - back
        if i < 1:
            break
        if np.isnan(cci[i - 1]) or np.isnan(cci[i]):
            continue
        if cci[i - 1] < -100 and cci[i] >= -100:
            ago = back
            break
    now = float(cci[-1])
    if ago is not None:
        state = f"CCI(20) 于 {ago} 个交易日前自 <−100 回升穿越 −100（当前 {now:.1f}）"
    elif now < -100:
        state = f"CCI(20) 当前 {now:.1f}，仍在 −100 下方，尚未回升"
    else:
        state = f"CCI(20) 当前 {now:.1f}，近 3 日未出现自 <−100 回升穿越"
    return {**base, "hit": ago is not None, "state": state, "values": {"CCI20": round(now, 1)}}


def s_obv_newhigh(df: pd.DataFrame) -> dict:
    name = "OBV 量价新高"
    base = {"caliber": "日线", "desc": "OBV 创60日新高且收盘距20日高点≤5%", "logic": LOGIC[name], "values": {}}
    n = len(df)
    if n < 61:
        return {**base, "hit": False, "state": "数据不足（需至少 61 日）"}
    c = df["close"].to_numpy(float)
    h = df["high"].to_numpy(float)
    v = df["volume"].to_numpy(float)
    obv = np.concatenate([[0.0], np.cumsum(np.where(np.diff(c) > 0, v[1:],
                                                    np.where(np.diff(c) < 0, -v[1:], 0.0)))])
    is_high = obv[-1] >= obv[-60:].max()
    high20 = float(h[-20:].max())
    dist = (high20 - c[-1]) / high20 * 100 if high20 > 0 else 0.0
    hit = is_high and dist <= 5
    if hit:
        state = f"OBV 创 60 日新高，且收盘距 20 日高点仅 {dist:.1f}%（≤5%），量价同步"
    elif not is_high:
        state = f"OBV 未创 60 日新高；收盘距 20 日高点 {dist:.1f}%"
    else:
        state = f"OBV 已创 60 日新高，但收盘距 20 日高点 {dist:.1f}%（>5%），量价位置不合"
    return {**base, "hit": hit, "state": state, "values": {}}


def s_boll_squeeze2(df: pd.DataFrame) -> dict:
    name = "布林带宽挤压蓄势"
    base = {"caliber": "日线", "desc": "布林带宽≤近120日10%分位且收盘>布林中轨（蓄势观察）",
            "logic": LOGIC[name], "values": {}}
    n = len(df)
    if n < 40:
        return {**base, "hit": False, "state": "数据不足（需至少 40 日）"}
    c = df["close"].to_numpy(float)
    ma20 = _sma_np(c, 20)
    sd = pd.Series(c).rolling(20).std(ddof=0).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        bw = np.where(ma20 > 0, 4 * sd / ma20 * 100, np.nan)
    win = bw[-120:]
    win = win[~np.isnan(win)]
    if np.isnan(bw[-1]) or len(win) < 30:
        return {**base, "hit": False, "state": "数据不足（带宽序列不足 30 个可算点）"}
    p10 = float(np.sort(win)[min(len(win) - 1, int(len(win) * 0.1))])
    above_mid = c[-1] > ma20[-1]
    hit = bw[-1] <= p10 and above_mid
    state = (f"布林带宽 {bw[-1]:.1f}% ≤ 近 {len(win)} 日 10% 分位 {p10:.1f}%，且收盘在中轨（{ma20[-1]:.2f}）上方，偏多蓄势"
             if hit else
             f"布林带宽 {bw[-1]:.1f}%，近 {len(win)} 日 10% 分位 {p10:.1f}%；收盘{'在' if above_mid else '未站上'}中轨（{ma20[-1]:.2f}）")
    return {**base, "hit": hit, "state": state, "values": {"带宽%": round(float(bw[-1]), 1)}}


def _missing3() -> list:
    return [
        {"name": "内部人增持 Form 4", "hit": None, "caliber": "公告",
         "state": "需解析 SEC Form 4 交易明细（公开市场买入 P 码及股数）才能判定增持；本站现有 SEC 管线只取 8-K（PEAD 用），Form 4 明细未接入，暂无法判定——不以『有 Form 4 申报』冒充增持",
         "desc": "高管/董事公开市场买入（Form 4 交易代码 P）增持信号", "values": {},
         "logic": LOGIC["内部人增持 Form 4"]},
        {"name": "逼空观察", "hit": None, "caliber": "另类数据",
         "state": "需 FINRA 空头持仓占比/空头成交量数据（空头兴趣高＋放量上涨才构成逼空观察），本站无此数据管线，暂无法判定",
         "desc": "空头持仓占比高 + 放量上涨的逼空观察", "values": {},
         "logic": LOGIC["逼空观察"]},
        {"name": "机构持仓变化 13F", "hit": None, "caliber": "公告",
         "state": "需 SEC 13F 机构季度持仓数据并做季度环比，本站无此数据管线，暂无法判定",
         "desc": "13F 机构季度持仓新进/增持", "values": {},
         "logic": LOGIC["机构持仓变化 13F"]},
    ]


# ---------------- A股条件移植 17（口径与 A股工作台 condHit 逐条对齐） ----------------

def _cond_ctx(df: pd.DataFrame) -> dict:
    C = df["close"].to_numpy(float)
    O = df["open"].to_numpy(float)
    H = df["high"].to_numpy(float)
    L = df["low"].to_numpy(float)
    V = df["volume"].to_numpy(float)
    n = len(C)
    ma5, ma10, ma20, ma24, ma60 = (_sma_np(C, p) for p in (5, 10, 20, 24, 60))
    dif = _ema_np(C, 12) - _ema_np(C, 26)
    dea = _ema_np(dif, 9)
    hist = dif - dea
    rsi6 = _rsi_wilder_np(C, 6)
    kS = np.empty(n)
    dS = np.empty(n)
    jS = np.empty(n)
    pk = pd_ = 50.0
    for i in range(n):
        seg_h = H[max(0, i - 8):i + 1]
        seg_l = L[max(0, i - 8):i + 1]
        hh, ll = seg_h.max(), seg_l.min()
        rsv = (C[i] - ll) / (hh - ll) * 100 if hh > ll else 50.0
        pk = (2 / 3) * pk + (1 / 3) * rsv
        pd_ = (2 / 3) * pd_ + (1 / 3) * pk
        kS[i], dS[i], jS[i] = pk, pd_, 3 * pk - 2 * pd_
    obv = np.concatenate([[0.0], np.cumsum(np.where(np.diff(C) > 0, V[1:],
                                                    np.where(np.diff(C) < 0, -V[1:], 0.0)))])
    tp = (H + L + C) / 3
    cci = np.full(n, np.nan)
    for i in range(13, n):
        w = tp[i - 13:i + 1]
        m = w.mean()
        md = np.abs(w - m).mean()
        cci[i] = (tp[i] - m) / (0.015 * md) if md > 0 else 0.0
    wr = np.full(n, np.nan)
    for i in range(9, n):
        hh = H[i - 9:i + 1].max()
        ll = L[i - 9:i + 1].min()
        wr[i] = (hh - C[i]) / (hh - ll) * 100 if hh > ll else 50.0
    with np.errstate(invalid="ignore", divide="ignore"):
        bias24 = np.where(ma24 > 0, (C - ma24) / ma24 * 100, np.nan)
    tr = np.empty(n)
    tr[0] = H[0] - L[0]
    for i in range(1, n):
        tr[i] = max(H[i] - L[i], abs(H[i] - C[i - 1]), abs(L[i] - C[i - 1]))
    atr_sma = _sma_np(tr, 14)
    with np.errstate(invalid="ignore", divide="ignore"):
        atr_pct = np.where(C > 0, atr_sma / C, np.nan)
    atr_pct[:13] = np.nan
    sd20 = pd.Series(C).rolling(20).std(ddof=0).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        bw = np.where(ma20 > 0, 4 * sd20 / ma20, np.nan)
    return {"C": C, "O": O, "H": H, "L": L, "V": V, "ma5": ma5, "ma10": ma10,
            "ma20": ma20, "ma24": ma24, "ma60": ma60, "dif": dif, "dea": dea,
            "hist": hist, "rsi6": rsi6, "kS": kS, "dS": dS, "jS": jS,
            "obv": obv, "cci": cci, "wr": wr, "bias24": bias24,
            "atrPct": atr_pct, "bw": bw,
            "expma5": _ema_np(C, 5), "expma10": _ema_np(C, 10)}


def _pct_rank(vals: np.ndarray, i: int, win: int):
    cur = vals[i]
    if np.isnan(cur):
        return None
    seg = vals[max(0, i - win + 1):i + 1]
    seg = seg[~np.isnan(seg)]
    if len(seg) < 30:
        return None
    return float((seg <= cur).sum()) / len(seg)


def _cond_hit(ctx: dict, key: str) -> bool:
    C, O, H, L, V = ctx["C"], ctx["O"], ctx["H"], ctx["L"], ctx["V"]
    i = len(C) - 1
    if key == "bollSqueeze":
        r = _pct_rank(ctx["bw"], i, 120)
        m = ctx["ma20"][i]
        return r is not None and r <= 0.1 and not np.isnan(m) and C[i] > m
    if key == "rsiRebound":
        if i < 5:
            return False
        recent = ctx["rsi6"][i - 4:i + 1]
        return np.nanmin(recent) < 25 and ctx["rsi6"][i - 1] <= 30 and ctx["rsi6"][i] > 30
    if key == "volBreakout":
        if i < 60:
            return False
        hi_prev = H[i - 60:i].max()
        v_avg = V[i - 5:i].mean()
        chg = (C[i] / C[i - 1] - 1) * 100 if C[i - 1] > 0 else 0.0
        return C[i] > hi_prev and v_avg > 0 and V[i] >= 1.8 * v_avg and 2 <= chg <= 8
    if key == "lifeLine":
        if i < 60:
            return False
        m20, m20p, m60, m10 = ctx["ma20"][i], ctx["ma20"][i - 5], ctx["ma60"][i], ctx["ma10"][i]
        if any(np.isnan(x) for x in (m20, m20p, m60, m10)):
            return False
        touch = any(not np.isnan(ctx["ma20"][j]) and ctx["ma20"][j] > 0
                    and abs(L[j] - ctx["ma20"][j]) / ctx["ma20"][j] <= 0.01
                    for j in range(max(0, i - 2), i + 1))
        return m20 > m20p and C[i] > m60 and touch and C[i] > O[i] and C[i] > m10
    if key == "dryVolume":
        if i < 61:
            return False
        dry = False
        for j in range(i - 9, i):
            if j < 60:
                continue
            base = V[j - 60:j].min()
            if base > 0 and V[j] <= 1.2 * base and V[i] >= 2 * V[j]:
                dry = True
        return dry and C[i] > O[i]
    if key == "macdDiverge":
        if i < 119:
            return False
        idx_a = i - 119 + int(np.argmin(C[i - 119:i - 59]))
        idx_b = i - 59 + int(np.argmin(C[i - 59:i + 1]))
        if idx_b < i - 10 or not C[idx_b] < C[idx_a]:
            return False
        dif_div = ctx["dif"][idx_b] > ctx["dif"][idx_a]

        def area(lo, hi):
            return float(np.minimum(ctx["hist"][lo:hi + 1], 0).sum())

        area_a = area(max(0, idx_a - 15), min(i, idx_a + 15))
        area_b = area(max(0, idx_b - 15), idx_b)
        shrink = area_a < 0 and area_b > area_a * 0.7
        return (dif_div or shrink) and ctx["dif"][i] > ctx["dif"][i - 1]
    if key == "macdUnderCross":
        if i < 2:
            return False
        cross = any(ctx["dif"][k - 1] <= ctx["dea"][k - 1] and ctx["dif"][k] > ctx["dea"][k]
                    for k in (i, i - 1) if k >= 1)
        return ctx["dif"][i] < 0 and ctx["dea"][i] < 0 and cross and ctx["dif"][i] > ctx["dif"][i - 1]
    if key == "kdjOversold":
        if i < 2:
            return False
        kS, dS, jS = ctx["kS"], ctx["dS"], ctx["jS"]
        cross_low = any(kS[k - 1] <= dS[k - 1] and kS[k] > dS[k] and kS[k] < 20 and dS[k] < 20
                        for k in (i, i - 1) if k >= 1)
        j_back = np.min(jS[max(0, i - 4):i + 1]) < 0 and kS[i] > dS[i] and kS[i] > kS[i - 1]
        return cross_low or j_back
    if key == "maGlue":
        if i < 60:
            return False

        def glue_at(k):
            ms = [ctx["ma5"][k], ctx["ma10"][k], ctx["ma20"][k], ctx["ma60"][k]]
            if any(np.isnan(x) for x in ms):
                return False
            return C[k] > 0 and (max(ms) - min(ms)) / C[k] <= 0.02

        if not (glue_at(i) or glue_at(i - 1) or glue_at(i - 2)):
            return False
        cross = ctx["ma5"][i - 1] <= ctx["ma10"][i - 1] and ctx["ma5"][i] > ctx["ma10"][i]
        ms = [ctx["ma5"][i], ctx["ma10"][i], ctx["ma20"][i], ctx["ma60"][i]]
        above_all = all(not np.isnan(x) for x in ms) and C[i] > max(ms)
        return cross or above_all
    if key == "obvDiverge":
        if i < 119:
            return False
        idx_a = i - 119 + int(np.argmin(C[i - 119:i - 59]))
        idx_b = i - 59 + int(np.argmin(C[i - 59:i + 1]))
        if idx_b < i - 10 or not C[idx_b] < C[idx_a]:
            return False
        obv_hold = ctx["obv"][idx_b] >= ctx["obv"][idx_a]
        vol_shrink = V[idx_a] > 0 and V[idx_b] <= 0.7 * V[idx_a]
        return obv_hold or vol_shrink
    if key == "obvHigh":
        if i < 119:
            return False
        obv_max = ctx["obv"][i - 119:i + 1].max()
        hi_max = H[i - 119:i + 1].max()
        return ctx["obv"][i] >= obv_max and hi_max > 0 and C[i] >= hi_max * 0.9
    if key == "cciReversal":
        if i < 10:
            return False
        seg = ctx["cci"][i - 9:i + 1]
        seg = seg[~np.isnan(seg)]
        if len(seg) < 8:
            return False
        return seg.min() < -200 and ctx["cci"][i - 1] <= -100 and ctx["cci"][i] > -100
    if key == "wrRebound":
        if i < 5:
            return False
        seg = ctx["wr"][i - 4:i + 1]
        seg = seg[~np.isnan(seg)]
        if len(seg) < 4:
            return False
        return seg.max() > 95 and ctx["wr"][i] < 90 and C[i] > O[i]
    if key == "biasRepair":
        if i < 10:
            return False
        seg = ctx["bias24"][i - 9:i + 1]
        seg = seg[~np.isnan(seg)]
        if len(seg) < 8:
            return False
        m5 = ctx["ma5"][i]
        return seg.min() < -10 and ctx["bias24"][i] > ctx["bias24"][i - 1] and not np.isnan(m5) and C[i] > m5
    if key == "tdBottom":
        def td_count(k):
            cnt = 0
            j = k
            while j >= 4 and C[j] < C[j - 4]:
                cnt += 1
                j -= 1
            return cnt

        up = C[i] > O[i]
        return (td_count(i) == 9 and up) or (i >= 1 and td_count(i - 1) == 9 and up)
    if key == "atrSqueeze":
        r = _pct_rank(ctx["atrPct"], i, 120)
        m = ctx["ma20"][i]
        return r is not None and r <= 0.1 and not np.isnan(m) and C[i] > m
    if key == "expmaCross":
        if i < 1:
            return False
        return (ctx["expma5"][i - 1] <= ctx["expma10"][i - 1]
                and ctx["expma5"][i] > ctx["expma10"][i] and C[i] > ctx["expma5"][i])
    return False


PORTED_DEFS = [
    ("volBreakout", "放量突破平台式", 61, "放量突破近60日最高价，涨幅在 2%~8% 之间",
     "股价放量突破近 60 日最高价、涨幅控制在 2%~8%：突破平台说明上方套牢盘被吃掉，涨幅没失控（涨太多容易追高被套），量要达到近 5 日均量的 1.8 倍确认有资金真买。"),
    ("lifeLine", "回踩生命线式", 61, "上升趋势回踩 MA20 不破，收阳站回 MA10",
     "MA20 是 A 股常说的「生命线」。上升趋势里股价回踩到 MA20 附近 1% 以内不破、收阳且站回 MA10，说明回调在生命线被接住、趋势没坏，是趋势跟随的低吸位。"),
    ("dryVolume", "地量见底式", 62, "近10日见60日地量，今日放量收阳",
     "近 10 日出现过 60 日地量（卖盘枯竭到极致），今天放量到地量日的 2 倍以上并收阳，说明抛压耗尽后买盘开始进场，常见于阶段底部。"),
    ("macdDiverge", "MACD底背离式", 120, "股价新低而 DIF 未新低或绿柱面积收窄，DIF 拐头向上",
     "股价创了新低，但 MACD 的 DIF 没跟着创低、或绿柱面积明显收窄，说明下跌动能在衰竭（底背离）；再等 DIF 拐头向上确认。背离是动能先于价格转向的信号。"),
    ("macdUnderCross", "MACD水下金叉式", 35, "DIF/DEA 在零轴下方金叉，DIF 拐头向上",
     "DIF/DEA 都在零轴下方（水下）时发生金叉，说明空头区域里短线动能先翻多，常见于超跌反弹的起点；水下金叉可靠度低于水上，通常当反弹信号看。"),
    ("kdjOversold", "KDJ超卖金叉式", 20, "K、D 在 20 下方金叉（或 J 跌破 0 后回升金叉）",
     "K、D 都在 20 下方的超卖区金叉，或 J 值跌破 0 后回升且 K 上穿 D：跌到极端便宜区后出现短线拐头。KDJ 反应快，适合找反弹起点，但假信号也多。"),
    ("maGlue", "均线粘合发散式", 61, "四线粘合 ≤2% 后 MA5 上穿 MA10 或收盘站上四线",
     "MA5/10/20/60 四条均线挤在收盘价 2% 以内（粘合），说明多空成本趋于一致、变盘临近；随后 MA5 上穿 MA10 或收盘站上四线，是粘合后向上发散的启动信号。"),
    ("obvDiverge", "量价底背离式", 120, "股价新低而 OBV 未新低或低点量萎缩 ≥30%",
     "股价创了新低，但 OBV 没创低（资金没跟着撤），或新低日的成交量比前低日萎缩三成以上（卖盘枯竭）：价格新低但量能不配合，下跌动能衰竭的底部信号。"),
    ("obvHigh", "OBV新高式", 120, "OBV 创近120日新高，价格距高点回撤 ≤10%",
     "OBV 创近 120 日新高、且股价离 120 日高点回撤不超过 10%：累积资金流先创出新高，价格还在高位附近，量价同步走强，资金先行确认。"),
    ("cciReversal", "CCI极值反转式", 24, "CCI 近10日曾低于 -200，今日回升上穿 -100",
     "CCI 近 10 日曾跌破 −200（极端超卖），今天回升穿回 −100 上方：价格过度偏离常态后的修复拐点。−200 是比常用 −100 更极端的门槛，触发更少、更偏左侧。"),
    ("wrRebound", "WR超卖回升式", 15, "WR(10) 近5日曾高于 95，今日回落至 90 下方收阳",
     "WR(10)（0~100 正数口径）近 5 日曾高于 95（贴近 10 日最低、极端超卖），今天回落到 90 下方并收阳：卖压极端后的回升确认。"),
    ("biasRepair", "BIAS超卖修复式", 34, "BIAS(24) 曾低于 -10，今日回升且站回 MA5",
     "BIAS(24) 曾低于 −10（价格比 24 日均线低一成以上，跌过头），今天 BIAS 回升且收盘站回 MA5：超卖开始修复的信号。"),
    ("tdBottom", "神奇九转见底式", 14, "TD 买入结构 9 完成，完成日或次日收阳",
     "TD 买入结构：连续 9 根 K 线收盘都低于 4 根前的收盘（下跌动能持续衰减的计数），第 9 根完成当天或次日收阳，视为阶段见底信号（通达信神奇九转口径）。"),
    ("atrSqueeze", "ATR收缩待发式", 60, "ATR/收盘价压到近120日最低一成，收盘站上 MA20",
     "ATR 占收盘价的比例缩到近 120 日最低的一成，说明波动被压到极低、股价在蓄势；再要求收盘站上 MA20（偏多方向待发）。"),
    ("rsiRebound", "RSI超卖回升式", 20, "RSI(6) 近5日曾低于 25，今日上穿 30",
     "RSI(6)（短周期口径）近 5 日曾低于 25、昨天还在 30 下方、今天上穿 30：短线超卖后的回升确认。6 日口径比 14 日更灵敏，节奏更快。"),
    ("expmaCross", "EXPMA金叉式", 15, "EXPMA(5) 上穿 EXPMA(10)，收盘站上 EXPMA(5)",
     "EXPMA(5) 上穿 EXPMA(10)、且收盘站上 EXPMA(5)：指数均线对近期价格权重更高，金叉反应比普通均线快，站上短线是确认。"),
]


def s_chip_condense(df: pd.DataFrame) -> dict:
    name = "筹码集中待发式"
    logic = ("按日线成交量分布估算成本筹码（美股口径：成交量分布按约 23 个交易日半衰期衰减，"
             "非 Level-2）：获利盘 ≥75% 且 90% 成本区集中度 (P95−P5)/(P95+P5) ≤15%（与 A 股"
             "同名条件同定义），说明筹码高度集中、大部分人浮盈，上方抛压结构较轻。")
    base = {"caliber": "日线模型估算（美股口径）", "desc": "获利盘≥75% 且 90%成本区集中度≤15%（成交量分布模型估算）",
            "logic": logic, "values": {}}
    n = len(df)
    if n < 130:
        return {**base, "hit": None, "state": f"历史不足（筹码估算需至少 130 日，现有 {n} 日），暂无法判定"}
    d = df.tail(250).reset_index(drop=True)
    H = d["high"].to_numpy(float)
    L = d["low"].to_numpy(float)
    C = d["close"].to_numpy(float)
    V = d["volume"].to_numpy(float)
    m = len(d)
    lo, hi = float(L.min()), float(H.max())
    if not hi > lo > 0:
        return {**base, "hit": None, "state": "价格区间异常，筹码估算无法判定"}
    bins = 100
    edges = np.linspace(lo, hi, bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    chips = np.zeros(bins)
    decay = 0.5 ** (1 / 23)
    for i in range(m):
        chips *= decay
        if V[i] <= 0:
            continue
        tp = (H[i] + L[i] + C[i]) / 3
        w = np.where(centers <= tp, (centers - L[i]) / max(tp - L[i], 1e-9),
                     (H[i] - centers) / max(H[i] - tp, 1e-9))
        w = np.clip(w, 0, None)
        s = w.sum()
        if s > 0:
            chips += V[i] * w / s
    total = chips.sum()
    if total <= 0:
        return {**base, "hit": None, "state": "回溯期无有效成交，筹码估算无法判定"}
    weights = chips / total
    cur = float(C[-1])
    profit = float(weights[centers <= cur].sum()) * 100
    cum = np.cumsum(weights)
    p5 = float(centers[min(int(np.searchsorted(cum, 0.05)), bins - 1)])
    p95 = float(centers[min(int(np.searchsorted(cum, 0.95)), bins - 1)])
    conc = (p95 - p5) / (p95 + p5) if (p95 + p5) > 0 else 1.0
    hit = profit >= 75 and conc <= 0.15
    state = (f"获利盘 {profit:.1f}%（≥75%），90% 成本区 {p5:.2f}~{p95:.2f}，集中度 {conc * 100:.1f}%（≤15%），筹码集中"
             if hit else
             f"获利盘 {profit:.1f}%（需 ≥75%），90% 成本区集中度 {conc * 100:.1f}%（需 ≤15%），未同时满足")
    return {**base, "hit": hit, "state": state,
            "values": {"获利盘%": round(profit, 1), "成本区集中度%": round(conc * 100, 1)}}


def s_ported_rows(df: pd.DataFrame) -> list:
    n = len(df)
    ctx = _cond_ctx(df) if n >= 15 else None
    rows = []
    for key, name, min_bars, note, logic in PORTED_DEFS:
        base = {"name": name, "caliber": "日线", "desc": note, "logic": logic, "values": {}}
        if ctx is None or n < min_bars:
            rows.append({**base, "hit": False,
                         "state": f"数据不足（该条件需至少 {min_bars} 日历史，现有 {n} 日）"})
            continue
        try:
            hit = bool(_cond_hit(ctx, key))
        except Exception:  # noqa: BLE001
            hit = False
        rows.append({**base, "hit": hit,
                     "state": f"今日触发（{note}）" if hit else f"今日未触发（{note}）"})
    rows.append({"name": "筹码集中待发式", **s_chip_condense(df)})
    return rows


STRATEGY_NAMES = ["52周新高突破", "EMA缎带趋势跟踪", "VWAP回踩续涨",
                  "缺口延续 Gap & Go", "RSI(2) 均值回归", "TTM挤压突破",
                  "开盘区间突破 ORB", "财报后漂移 PEAD",
                  "相对强度跑赢大盘", "黄金交叉 Golden Cross", "MACD 金叉",
                  "20日通道放量突破", "RSI(14) 超卖回升", "ADX 强趋势",
                  "随机指标超卖金叉", "威廉指标极值回升", "CCI 反转回升",
                  "OBV 量价新高", "布林带宽挤压蓄势",
                  "内部人增持 Form 4", "逼空观察", "机构持仓变化 13F",
                  "放量突破平台式", "回踩生命线式", "地量见底式", "MACD底背离式",
                  "MACD水下金叉式", "KDJ超卖金叉式", "均线粘合发散式",
                  "量价底背离式", "OBV新高式", "CCI极值反转式", "WR超卖回升式",
                  "BIAS超卖修复式", "神奇九转见底式", "ATR收缩待发式",
                  "RSI超卖回升式", "EXPMA金叉式", "筹码集中待发式"]


def run_strategies(df: pd.DataFrame, us_ind: dict | None = None,
                   structure: dict | None = None,
                   bench: pd.DataFrame | None = None) -> dict:
    """跑美股策略集（39 条：原生 8 + 扩展 11 + 特色缺失 3 + A股移植 17）。
    structure 参数保留接口兼容（当前策略不依赖）；bench 为 SPY 日线
    （相对强度用），缺失时该行如实标缺失。"""
    fns = [
        ("52周新高突破", lambda: s_high52(df)),
        ("EMA缎带趋势跟踪", lambda: s_ema_ribbon(df)),
        ("VWAP回踩续涨", lambda: s_vwap_pullback(df, us_ind)),
        ("缺口延续 Gap & Go", lambda: s_gap_go(df)),
        ("RSI(2) 均值回归", lambda: s_rsi2(df)),
        ("TTM挤压突破", lambda: s_squeeze(df)),
        ("开盘区间突破 ORB", s_orb_placeholder),
        ("财报后漂移 PEAD", s_pead_placeholder),
        ("相对强度跑赢大盘", lambda: s_rel_strength(df, bench)),
        ("黄金交叉 Golden Cross", lambda: s_golden_cross(df)),
        ("MACD 金叉", lambda: s_macd_cross(df)),
        ("20日通道放量突破", lambda: s_channel20(df)),
        ("RSI(14) 超卖回升", lambda: s_rsi14_recovery(df)),
        ("ADX 强趋势", lambda: s_adx_trend(df)),
        ("随机指标超卖金叉", lambda: s_stoch_cross(df)),
        ("威廉指标极值回升", lambda: s_wr_recovery(df)),
        ("CCI 反转回升", lambda: s_cci_recovery(df)),
        ("OBV 量价新高", lambda: s_obv_newhigh(df)),
        ("布林带宽挤压蓄势", lambda: s_boll_squeeze2(df)),
    ]
    results = []
    for name, fn in fns:
        try:
            r = fn()
        except Exception as e:  # noqa: BLE001
            r = {"hit": False, "caliber": "日线", "state": f"计算失败: {e}",
                 "values": {}, "desc": ""}
        if "logic" not in r and name in LOGIC:
            r["logic"] = LOGIC[name]
        results.append({"name": name, **r})
    results.extend(_missing3())
    try:
        results.extend(s_ported_rows(df))
    except Exception as e:  # noqa: BLE001
        results.append({"name": "A股条件移植组", "hit": False, "caliber": "日线",
                        "state": f"计算失败: {e}", "values": {}, "desc": "", "logic": ""})
    # hit 归一化：部分策略的比较结果是 numpy.bool_，json 无法序列化
    # （2026-12-10 daily-site #17/#18 构建 5 秒挂于此），且 `is True`
    # 也会漏判。统一转原生 bool，None（缺失口径）保留。
    for r in results:
        if r.get("hit") is not None:
            r["hit"] = bool(r["hit"])
    hits = [r["name"] for r in results if r["hit"] is True]
    return {"total": len(results), "hits": hits, "hit_count": len(hits),
            "details": results}
