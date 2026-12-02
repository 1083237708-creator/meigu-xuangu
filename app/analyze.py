"""个股综合分析入口：analyze(ticker) → 结构化结果 dict。

组合：形态（蜡烛/均线/底部）+ 指标状态（pandas-ta-classic 注册表）+
四论（缠论/江恩/道氏/波浪）+ 九式战法 → 综合评分与共振（引擎思路移植自
duowei-quant）；另加美股专属 FVG（公允价值缺口）自算段。
SEC 内部人 / FINRA 做空为特色数据，不进 analyze（耗时，只在建站层给
评分榜 Top 50 后处理补算，见 app/special.py）。
"""
from __future__ import annotations

from . import data as data_mod
from .fvg import compute_fvg
from .indicators import compute_indicators
from .patterns import all_patterns
from .scoring import composite, key_levels, resonance
from .strategies import run_strategies
from .theories import all_theories
from .universe import BY_TICKER


def analyze(ticker: str, count: int = 400) -> dict:
    ticker = str(ticker).strip().upper()
    u = BY_TICKER.get(ticker) or {}
    df = data_mod.get_bars(ticker, count=count)
    patterns = all_patterns(df)
    indicators = compute_indicators(df)
    theories = all_theories(df)
    strategies = run_strategies(df)
    score = composite(patterns, indicators, theories, strategies, df,
                      capital_score=None)
    reson = resonance(df, patterns, indicators, theories, strategies, capital=None)
    levels = key_levels(df, theories)
    fvg = compute_fvg(df)

    last = df.iloc[-1]
    prev_close = float(df["close"].iloc[-2]) if len(df) > 1 else float(last["close"])
    return {
        "ticker": ticker,
        "name_cn": u.get("name_cn") or data_mod.get_name(ticker),
        "name_en": u.get("name_en", ""),
        "sector": u.get("sector", ""),
        "etf": bool(u.get("etf")),
        "date": last["date"].strftime("%Y-%m-%d"),
        "close": round(float(last["close"]), 2),
        "change_pct": round((float(last["close"]) / prev_close - 1) * 100, 2),
        "bars": len(df), "data_source": df.attrs.get("source", "tencent"),
        "score": score, "resonance": reson, "levels": levels,
        "patterns": {"candle_total": patterns["candle_total"],
                     "ma_total": patterns["ma_total"],
                     "bottom_total": patterns["bottom_total"],
                     "hits": patterns["hits"],
                     "bullish": patterns["bullish"],
                     "bearish": patterns["bearish"]},
        "indicators": indicators,
        "theories": theories,
        "strategies": strategies,
        "fvg": fvg,
    }
