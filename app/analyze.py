"""个股综合分析入口：analyze(ticker) → 结构化结果 dict。

组合（2026-12-02 改版，美股交易员主流体系）：形态（蜡烛/均线/底部）+
指标状态（pandas-ta-classic 注册表 + TV 社区指标）+ 结构层（SMC 市场
结构 + EMA/ADX/VWAP 趋势层）+ 美股指标补强（量价分布/斐波/背离/枢轴/
AVWAP）+ 美股原生策略集（app/strategies.py：52周新高/EMA缎带/VWAP
回踩/Gap & Go/Connors RSI(2)/TTM 挤压 + ORB 盘中占位 + PEAD 公告占位）
→ 综合评分（形态 30% + 技术 35% + 结构 35%）与共振。
原 A 股框架的理论层与策略层均已按用户指令与美股站分离、下架（理论层
文件已删除；策略层 2026-12-02 整体替换为美股原生策略集）。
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
from .structure import compute_structure
from .universe import BY_TICKER
from .us_indicators import compute_us_indicators


def analyze(ticker: str, count: int = 400) -> dict:
    ticker = str(ticker).strip().upper()
    u = BY_TICKER.get(ticker) or {}
    df = data_mod.get_bars(ticker, count=count)
    patterns = all_patterns(df)
    indicators = compute_indicators(df)
    fvg = compute_fvg(df)
    structure = compute_structure(df)
    us_ind = compute_us_indicators(df)
    bench = None
    if ticker != "SPY":
        try:
            bench = data_mod.get_bars("SPY", count=count)
        except Exception:  # noqa: BLE001
            bench = None
    else:
        bench = df
    strategies = run_strategies(df, us_ind=us_ind, structure=structure,
                                bench=bench)
    score = composite(patterns, indicators, structure, strategies, df)
    reson = resonance(df, patterns, indicators, structure, strategies, us_ind)
    levels = key_levels(df, structure, us_ind, fvg)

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
        "structure": structure,
        "us_ind": us_ind,
        "strategies": strategies,
        "fvg": fvg,
    }
