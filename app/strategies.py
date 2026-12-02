"""策略体系：九式命名战法，条件定义全部按公开技术分析常识自研。
（引擎思路移植自 duowei-quant 仓库，本仓复制后独立维护，不跨仓 import。）

每式输出 hit（命中与否）+ key_values（命中的关键数值）+ desc（条件说明）。
战法只做形态/量价结构识别，是研究筛选工具，不构成买卖建议。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .indicators import td_sequential
from .patterns import bottom_patterns


def _vr(df: pd.DataFrame) -> float:
    """量比：最新量 / 前 5 日均量。"""
    v = df["volume"]
    return float(v.iloc[-1] / v.iloc[-6:-1].mean()) if len(v) > 6 else 1.0


def _chg(df: pd.DataFrame) -> float:
    return float(df["close"].pct_change().iloc[-1] * 100)


def s_trend_breakout(df: pd.DataFrame) -> dict:
    prior_high = float(df["high"].iloc[-61:-1].max()) if len(df) >= 61 else float(df["high"].iloc[:-1].max())
    close = float(df["close"].iloc[-1])
    vr = _vr(df)
    hit = close > prior_high and vr >= 1.5
    return {"hit": bool(hit), "values": {"前60日高点": round(prior_high, 2), "收盘": round(close, 2), "量比": round(vr, 2)},
            "desc": "收盘突破近60日高点且量比≥1.5"}


def s_volume_surge(df: pd.DataFrame) -> dict:
    v = df["volume"]
    quiet_vol = v.iloc[-40:-10].mean()
    base_vol = v.iloc[-70:-40].mean() if len(df) >= 70 else v.iloc[:-40].mean()
    seg = df.iloc[-30:-1]
    narrow = (seg["high"].max() - seg["low"].min()) / seg["close"].iloc[-1] < 0.12
    vr = _vr(df)
    chg = _chg(df)
    hit = quiet_vol < base_vol * 0.85 and narrow and vr >= 2.0 and chg > 3
    return {"hit": bool(hit), "values": {"缩量比": round(float(quiet_vol / base_vol), 2), "30日振幅%": round(float((seg["high"].max() - seg["low"].min()) / seg["close"].iloc[-1] * 100), 1), "量比": round(vr, 2), "涨幅%": round(chg, 2)},
            "desc": "长期缩量+波动收窄后放量上涨（量比≥2、涨幅>3%）"}


def s_oversold_rebound(df: pd.DataFrame) -> dict:
    td = td_sequential(df)
    no_new_low = float(df["low"].iloc[-1]) >= float(df["low"].iloc[-2])
    hit = td["buy_done"] and no_new_low
    return {"hit": bool(hit), "values": {"TD买入计数": td["buy_count"], "TD Setup完成": td["buy_done"], "今日未创新低": bool(no_new_low)},
            "desc": "DeMark TD 买入 Setup 9 完成（近3日）且次日不创新低"}


def s_trend_confirm34(df: pd.DataFrame) -> dict:
    ma34 = df["close"].rolling(34).mean()
    above = float(df["close"].iloc[-1]) > float(ma34.iloc[-1])
    rising = float(ma34.iloc[-1]) > float(ma34.iloc[-6])
    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    macd_ok = float(dif.iloc[-1]) > float(dea.iloc[-1])
    ma_bull = float(df["close"].rolling(5).mean().iloc[-1]) > float(df["close"].rolling(10).mean().iloc[-1])
    hit = above and rising and (macd_ok or ma_bull)
    return {"hit": bool(hit), "values": {"MA34": round(float(ma34.iloc[-1]), 2), "站上MA34": bool(above), "MA34上行": bool(rising), "MACD多头": bool(macd_ok)},
            "desc": "站上34日均线且均线向上，MACD或短均线多头确认（34日信号过滤）"}


def s_limit_up(df: pd.DataFrame) -> dict:
    # 美股无涨跌停制度：原「涨停打板式」改作强势涨幅（单日 ≥7% 放量且非极端高位）
    chg = _chg(df)
    vr = _vr(df)
    seg = df.tail(120)
    pos = (float(df["close"].iloc[-1]) - seg["low"].min()) / max(seg["high"].max() - seg["low"].min(), 1e-9)
    hit = chg >= 7 and vr >= 1.2 and pos < 0.9
    return {"hit": bool(hit), "values": {"涨幅%": round(chg, 2), "量比": round(vr, 2), "120日位置": round(float(pos), 2)},
            "desc": "单日强势涨幅（≥7%）+量比≥1.2+非极端高位（120日位置<90%）"}


def s_platform_breakout(df: pd.DataFrame) -> dict:
    plat = df.iloc[-21:-1]
    width = (plat["high"].max() - plat["low"].min()) / plat["close"].iloc[-1]
    top = float(plat["high"].max())
    close = float(df["close"].iloc[-1])
    vr = _vr(df)
    hit = width <= 0.15 and close > top and vr >= 1.5
    return {"hit": bool(hit), "values": {"平台振幅%": round(float(width) * 100, 1), "平台上沿": round(top, 2), "量比": round(vr, 2)},
            "desc": "20日平台振幅≤15%，放量突破平台上沿"}


def s_relay_pullback(df: pd.DataFrame) -> dict:
    if len(df) < 60:
        return {"hit": False, "values": {}, "desc": "数据不足"}
    runup = df.iloc[-50:-10]
    gain = (runup["close"].iloc[-1] / runup["close"].iloc[0] - 1) * 100
    pull = df.iloc[-10:]
    ma20 = df["close"].rolling(20).mean()
    hold_ma20 = float(pull["close"].min()) >= float(ma20.iloc[-10:].min()) * 0.99
    shrink = float(pull["volume"].iloc[:-1].mean()) < float(df["volume"].iloc[-30:-10].mean())
    chg = _chg(df)
    restart = chg > 2 and float(df["volume"].iloc[-1]) > float(df["volume"].iloc[-2])
    hit = gain >= 15 and hold_ma20 and shrink and restart
    return {"hit": bool(hit), "values": {"前段涨幅%": round(float(gain), 1), "回踩守MA20": bool(hold_ma20), "回踩缩量": bool(shrink), "今日涨幅%": round(chg, 2)},
            "desc": "上涨≥15%后缩量回踩不破MA20，今日放量重启（涨幅>2%）"}


def s_arc_bottom(df: pd.DataFrame) -> dict:
    hits = bottom_patterns(df)
    arc = any(h["name"] == "圆弧底" for h in hits)
    vol_ok = float(df["volume"].tail(5).mean()) > float(df["volume"].tail(20).mean()) * 1.05
    return {"hit": bool(arc and vol_ok), "values": {"圆弧底形态": bool(arc), "量能温和放大": bool(vol_ok)},
            "desc": "圆弧底形态成立且近5日量能温和放大"}


def s_gap_up(df: pd.DataFrame) -> dict:
    prev_high = float(df["high"].iloc[-2])
    today_open = float(df["open"].iloc[-1])
    today_low = float(df["low"].iloc[-1])
    gap = today_open > prev_high
    unfilled = today_low >= prev_high
    vr = _vr(df)
    hit = gap and unfilled and _chg(df) > 0 and vr >= 1.2
    return {"hit": bool(hit), "values": {"缺口%": round((today_open / prev_high - 1) * 100, 2), "缺口未回补": bool(unfilled), "量比": round(vr, 2)},
            "desc": "向上跳空缺口当日不回补且量比≥1.2"}


STRATEGIES = [
    ("趋势突破式", s_trend_breakout),
    ("量价异动式", s_volume_surge),
    ("超跌反弹式", s_oversold_rebound),
    ("趋势确认式", s_trend_confirm34),
    ("强势涨幅式", s_limit_up),
    ("横盘突破式", s_platform_breakout),
    ("空中加油式", s_relay_pullback),
    ("圆弧底式", s_arc_bottom),
    ("缺口战法式", s_gap_up),
]


def run_strategies(df: pd.DataFrame) -> dict:
    results = []
    for name, fn in STRATEGIES:
        try:
            r = fn(df)
        except Exception as e:  # noqa: BLE001
            r = {"hit": False, "values": {}, "desc": f"计算失败: {e}"}
        results.append({"name": name, **r})
    hits = [r["name"] for r in results if r["hit"]]
    return {"total": len(STRATEGIES), "hits": hits, "hit_count": len(hits), "details": results}
