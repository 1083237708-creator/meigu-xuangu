"""评分层：形态分 / 技术分 / 共振 / 综合评分 / 关键价位。
（引擎思路移植自 duowei-quant 仓库，本仓复制后独立维护，不跨仓 import。）

综合评分：无资金数据时 = 0.30×形态分 + 0.35×技术分 + 0.35×理论分（四论 dir 均值映射）；
v2 有资金分时 = 0.25×形态 + 0.30×技术 + 0.30×理论 + 0.15×资金——资金（新浪超大单口径）
与既有来源同量级（单一来源不主导结论），从其余三项等比例让出权重。
共振：14 个投票源（4 理论 + 5 指标家族 + 形态 + 战法 + 中期均线 + 20日动量 + 量能趋势），
v2 资金方向可用时 +1 = 15 源。
"""
from __future__ import annotations

import numpy as np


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


def resonance(df, patterns: dict, indicators: dict, theories: dict, strategies: dict,
              capital: dict | None = None) -> dict:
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
    voters = {
        "缠论": theories["chan"]["dir"], "江恩": theories["gann"]["dir"],
        "道氏": theories["dow"]["dir"], "波浪": theories["wave"]["dir"],
        "趋势家族": _family_dir(indicators, "趋势"), "动量家族": _family_dir(indicators, "动量"),
        "波动家族": _family_dir(indicators, "波动"), "量能家族": _family_dir(indicators, "量能"),
        "反转家族": _family_dir(indicators, "反转"),
        "形态": pat_dir, "战法": strat_dir, "中期均线": ma_trend,
        "20日动量": mom_dir, "量能趋势": vol_dir,
    }
    # v2：资金作为第 15 个共振来源（方向来自新浪超大单资金分；缺失则不计入，保持 14 源）
    if capital and capital.get("dir") is not None:
        voters["资金"] = capital["dir"]
    bull = sum(1 for v in voters.values() if v > 0)
    bear = sum(1 for v in voters.values() if v < 0)
    return {"total": len(voters), "bull": bull, "bear": bear,
            "neutral": len(voters) - bull - bear, "voters": voters,
            "text": f"{bull} 多 / {bear} 空 / {len(voters) - bull - bear} 中性（共 {len(voters)} 源）"}


def key_levels(df, theories: dict) -> dict:
    price = float(df["close"].iloc[-1])
    supports, resistances = [], []
    ma20 = float(df["close"].rolling(20).mean().iloc[-1])
    ma60 = float(df["close"].rolling(60).mean().iloc[-1])
    for label, val in [("MA20", ma20), ("MA60", ma60)]:
        (supports if val < price else resistances).append((label, round(val, 2)))
    chan, gann = theories["chan"], theories["gann"]
    if chan.get("zs"):
        for label, val in [("中枢下沿ZD", chan["zs"]["zd"]), ("中枢上沿ZG", chan["zs"]["zg"])]:
            (supports if val < price else resistances).append((label, val))
    if gann.get("line_1x1") and abs(gann["line_1x1"] / price - 1) < 0.25:
        (supports if gann["line_1x1"] < price else resistances).append(("江恩1x1线", gann["line_1x1"]))
    for k, val in (gann.get("eighths") or {}).items():
        (supports if val < price else resistances).append((f"八分法{k}", val))
    for th, val in (gann.get("sq9_support") or {}).items():
        if val and val < price:
            supports.append((f"九方图-{th}°", val))
    for th, val in (gann.get("sq9_resistance") or {}).items():
        if val and val > price:
            resistances.append((f"九方图+{th}°", val))
    recent = df.tail(60)
    supports.append(("近60日低点", round(float(recent["low"].min()), 2)))
    resistances.append(("近60日高点", round(float(recent["high"].max()), 2)))
    supports = sorted(set(supports), key=lambda x: -x[1])
    resistances = sorted(set(resistances), key=lambda x: x[1])
    sup = supports[0] if supports else (None, round(price * 0.92, 2))
    # 目标位跳过贴得太近的压力（<1.5%），取更有意义的下一档
    res_candidates = [r for r in resistances if r[1] >= price * 1.015] or resistances
    res = res_candidates[0] if res_candidates else (None, round(price * 1.08, 2))
    stop = round(sup[1] * 0.98, 2)
    rr = round((res[1] - price) / max(price - stop, 0.01), 2) if price > stop else None
    return {"support": {"label": sup[0], "price": sup[1]},
            "resistance": {"label": res[0], "price": res[1]},
            "stop_ref": stop, "target_ref": res[1], "risk_reward": rr,
            "all_supports": supports[:5], "all_resistances": resistances[:5]}


def composite(patterns: dict, indicators: dict, theories: dict, strategies: dict, df,
              capital_score: int | None = None) -> dict:
    p_score = pattern_score(patterns)
    t_score = indicators["tech_score"]
    theory_dirs = [theories[k]["dir"] for k in ("chan", "gann", "dow", "wave")]
    theory_score = int(round((float(np.mean(theory_dirs)) + 1) / 2 * 100))
    if capital_score is not None:
        # v2 四分量：资金占 0.15（与单一理论/家族同量级），其余三项等比例让权
        total = int(round(0.25 * p_score + 0.30 * t_score + 0.30 * theory_score
                          + 0.15 * capital_score))
    else:
        total = int(round(0.30 * p_score + 0.35 * t_score + 0.35 * theory_score))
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
    return {"pattern_score": p_score, "tech_score": t_score, "theory_score": theory_score,
            "capital_score": capital_score,
            "composite": total, "lean": lean, "action_ref": action, "risk_note": risk_note}
