"""评分层：形态分 / 技术分 / 结构分 / 共振 / 综合评分 / 关键价位。
（2026-12-02 改版：美股站改用美股交易员主流体系——结构分量由 SMC 市场
结构 + 趋势层（app/structure.py）给出，替代原 A 股理论层；策略加分与
共振「策略」票挂 app/strategies.py 的美股原生策略集。）

综合评分 = 0.30×形态分 + 0.35×技术分 + 0.35×结构分。
共振 15 个投票源：SMC 市场结构、EMA 排列、5 个指标家族、形态、策略、
中期均线、20 日动量、量能趋势、VWAP 位置、价值区位置、Supertrend。
急跌封顶保留：近 5 日跌幅 ≥12% 时综合分封顶 52。
"""
from __future__ import annotations


def pattern_score(patterns: dict) -> int:
    score = 50.0
    for h in patterns["hits"]:
        w = {"蜡烛形态": 4, "均线形态": 6, "底部形态": 8}.get(h["kind"], 4)
        score += h["dir"] * w
    return int(max(0, min(100, round(score))))


def _family_dir(indicators: dict, fam: str) -> int:
    items = [i for i in indicators["list"] if i["family"] == fam]
    if not items:
        return 0
    s = sum(i["dir"] for i in items)
    return 1 if s > 0 else (-1 if s < 0 else 0)


def _ind_dir(indicators: dict, key: str) -> int:
    for i in indicators["list"]:
        if i["key"] == key:
            return int(i["dir"])
    return 0


def resonance(df, patterns: dict, indicators: dict, structure: dict,
              strategies: dict, us_ind: dict | None = None) -> dict:
    ma20 = df["close"].rolling(20).mean().iloc[-1]
    ma60 = df["close"].rolling(60).mean().iloc[-1]
    price = float(df["close"].iloc[-1])
    ma_trend = 1 if (price > ma20 > ma60) else (-1 if (price < ma20 < ma60) else 0)
    mom20 = float(df["close"].pct_change(20).iloc[-1])
    mom_dir = 1 if mom20 > 0.03 else (-1 if mom20 < -0.03 else 0)
    vol5, vol20 = df["volume"].tail(5).mean(), df["volume"].tail(20).mean()
    chg5 = float(df["close"].pct_change(5).iloc[-1])
    vol_dir = 1 if (vol5 > vol20 and chg5 > 0) else (-1 if (vol5 > vol20 and chg5 < 0) else 0)
    pat_dir = 1 if patterns["bullish"] > patterns["bearish"] else (-1 if patterns["bearish"] > patterns["bullish"] else 0)
    strat_dir = 1 if strategies["hit_count"] >= 1 else 0
    ema_align = (structure.get("ema") or {}).get("align", 0)
    ema_dir = 1 if ema_align > 0 else (-1 if ema_align < 0 else 0)
    vwap_dir = (structure.get("vwap") or {}).get("dir", 0)
    vp_dir = 0
    if us_ind and us_ind.get("vp"):
        pos = us_ind["vp"]["pos"]
        vp_dir = 1 if pos == "价值区上方" else (-1 if pos == "价值区下方" else 0)
    voters = {
        "市场结构SMC": structure.get("dir", 0),
        "EMA排列": ema_dir,
        "趋势家族": _family_dir(indicators, "趋势"), "动量家族": _family_dir(indicators, "动量"),
        "波动家族": _family_dir(indicators, "波动"), "量能家族": _family_dir(indicators, "量能"),
        "反转家族": _family_dir(indicators, "反转"),
        "形态": pat_dir, "策略": strat_dir, "中期均线": ma_trend,
        "20日动量": mom_dir, "量能趋势": vol_dir,
        "VWAP位置": vwap_dir, "价值区位置": vp_dir,
        "Supertrend": _ind_dir(indicators, "supertrend"),
    }
    bull = sum(1 for v in voters.values() if v > 0)
    bear = sum(1 for v in voters.values() if v < 0)
    return {"total": len(voters), "bull": bull, "bear": bear,
            "neutral": len(voters) - bull - bear, "voters": voters,
            "text": f"{bull} 多 / {bear} 空 / {len(voters) - bull - bear} 中性（共 {len(voters)} 源）"}


def key_levels(df, structure: dict | None = None, us_ind: dict | None = None,
               fvg: dict | None = None) -> dict:
    price = float(df["close"].iloc[-1])
    supports, resistances = [], []
    ma20 = float(df["close"].rolling(20).mean().iloc[-1])
    ma60 = float(df["close"].rolling(60).mean().iloc[-1])
    for label, val in [("MA20", ma20), ("MA60", ma60)]:
        (supports if val < price else resistances).append((label, round(val, 2)))
    extra: list[tuple[str, float]] = []
    if us_ind:
        piv = us_ind.get("pivots") or {}
        for label, key in [("枢轴S1", "s1"), ("枢轴S2", "s2"), ("枢轴R1", "r1"), ("枢轴R2", "r2")]:
            if piv.get(key):
                extra.append((label, piv[key]))
        vp = us_ind.get("vp") or {}
        for label, key in [("价值区下沿VAL", "val"), ("量价POC", "poc"), ("价值区上沿VAH", "vah")]:
            if vp.get(key):
                extra.append((label, vp[key]))
        fib = us_ind.get("fib") or {}
        for pct, val in (fib.get("levels") or []):
            if pct in (38.2, 50.0, 61.8):
                extra.append((f"斐波{pct}%", val))
        for a in (us_ind.get("avwap") or []):
            extra.append((f"AVWAP（锚{a['anchor']}）", a["avwap"]))
    if structure and structure.get("zone"):
        extra.append(("区间均衡线EQ", structure["zone"]["eq"]))
    if fvg:
        if fvg.get("nearest_bull"):
            extra.append(("看涨FVG上沿", fvg["nearest_bull"]["top"]))
        if fvg.get("nearest_bear"):
            extra.append(("看跌FVG下沿", fvg["nearest_bear"]["bottom"]))
    for label, val in extra:
        if val and abs(val / price - 1) < 0.30:
            (supports if val < price else resistances).append((label, round(float(val), 2)))
    recent = df.tail(60)
    supports.append(("近60日低点", round(float(recent["low"].min()), 2)))
    resistances.append(("近60日高点", round(float(recent["high"].max()), 2)))
    supports = sorted(set(supports), key=lambda x: -x[1])
    resistances = sorted(set(resistances), key=lambda x: x[1])
    sup = supports[0] if supports else (None, round(price * 0.92, 2))
    res_candidates = [r for r in resistances if r[1] >= price * 1.015] or resistances
    res = res_candidates[0] if res_candidates else (None, round(price * 1.08, 2))
    stop = round(sup[1] * 0.98, 2)
    rr = round((res[1] - price) / max(price - stop, 0.01), 2) if price > stop else None
    return {"support": {"label": sup[0], "price": sup[1]},
            "resistance": {"label": res[0], "price": res[1]},
            "stop_ref": stop, "target_ref": res[1], "risk_reward": rr,
            "all_supports": supports[:5], "all_resistances": resistances[:5]}


def composite(patterns: dict, indicators: dict, structure: dict, strategies: dict, df) -> dict:
    p_score = pattern_score(patterns)
    t_score = indicators["tech_score"]
    s_score = int(structure.get("score", 50))
    total = int(round(0.30 * p_score + 0.35 * t_score + 0.35 * s_score))
    if strategies["hit_count"] >= 2:
        total = min(100, total + 3)
    # 短线暴跌风控：近 5 日跌幅 ≥12% 时综合分封顶 52（结构未修复前不给偏多评级）
    risk_note = ""
    pct5 = float(df["close"].pct_change(5).iloc[-1] * 100) if len(df) > 5 else 0.0
    if pct5 <= -12:
        total = min(total, 52)
        risk_note = f"近5日跌幅 {pct5:.1f}%，触发短线暴跌风控，综合分封顶 52"
    if total >= 62:
        lean, action = "偏多", "研究关注（偏多结构）"
    elif total >= 55:
        lean, action = "中性偏多", "观察（结构略偏多）"
    elif total >= 45:
        lean, action = "中性", "观望（多空均衡）"
    elif total >= 38:
        lean, action = "中性偏空", "回避（结构略偏空）"
    else:
        lean, action = "偏空", "回避（偏空结构）"
    return {"pattern_score": p_score, "tech_score": t_score, "structure_score": s_score,
            "composite": total, "lean": lean, "action_ref": action, "risk_note": risk_note}
