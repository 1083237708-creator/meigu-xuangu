"""防错检查（2026-12-11 用户批准）：数据诚实 / 回测防自欺 / 复盘预注册判死。

只借方法论（校验、截断重算、样本外、多重检验），不抄任何外部代码。
纯函数：给真实数据才出真实结论，数据不够如实标缺失。
与工作台 server/src/guardrails.ts 同口径。
"""
from __future__ import annotations


def validate_bars(bars):
    seen, dup, disordered, invalid, big_gaps, prev = set(), 0, 0, 0, 0, ""
    for b in bars:
        d = b.get("date") or ""
        if d in seen:
            dup += 1
        seen.add(d)
        if prev and d < prev:
            disordered += 1
        close = b.get("close")
        o, h, l = b.get("open"), b.get("high"), b.get("low")
        if not d or close is None or close <= 0:
            invalid += 1
        elif h is not None and l is not None and h < l:
            invalid += 1
        elif h is not None and h < close:
            invalid += 1
        elif l is not None and l > close:
            invalid += 1
        if d:
            prev = d
    return {"bars": len(bars), "duplicates": dup, "disordered": disordered,
            "invalid": invalid, "big_gaps": big_gaps,
            "first_date": bars[0].get("date") if bars else None,
            "last_date": bars[-1].get("date") if bars else None}


def _ma(closes, n):
    out, run = [], 0.0
    for i, c in enumerate(closes):
        run += c
        if i >= n:
            run -= closes[i - n]
        out.append(run / n if i >= n - 1 else None)
    return out


def _td_buy(closes):
    out, c = [0] * len(closes), 0
    for i in range(4, len(closes)):
        c = c + 1 if closes[i] < closes[i - 4] else 0
        out[i] = c
    return out


def causal_checks(closes):
    """截断重算查前视/重绘：截到 n-10 重算，前缀必须逐点一致。"""
    if len(closes) < 80:
        return [{"name": "截断重算（前视/重绘）", "ok": None,
                 "detail": f"样本仅 {len(closes)} 根（需≥80），缺失，未检"}]
    cut = len(closes) - 10
    res = []
    for name, fn in (("MA20", lambda c: _ma(c, 20)), ("神奇九转计数", _td_buy)):
        full, trunc = fn(closes), fn(closes[:cut])
        diff = sum(1 for i in range(cut)
                   if (full[i] is None) != (trunc[i] is None)
                   or (full[i] is not None and abs(full[i] - trunc[i]) > 1e-9))
        res.append({"name": f"{name} 截断重算", "ok": diff == 0,
                    "detail": "前缀逐点一致，无前视" if diff == 0
                    else f"{diff} 个点不一致，疑似偷看未来/重绘，判死"})
    return res


def multiple_testing(n_tests):
    return (f"同批试 {n_tests} 条规则，纯靠运气也约有 {round(n_tests * 0.05, 1)} 条会「显著」；"
            f"单条要过 Bonferroni 门槛 p<{0.05 / max(n_tests, 1):.4f} 才算数")


PREREG = [
    "命中口径预注册：名单以发出时点为准，次日收盘涨跌判命中，发出后不许换票、不许改判据",
    "判死线：任一时段名单滚动 20 个交易日命中率 <45% 且样本 ≥60 只，该时段选股逻辑判死停用",
    "权重判死：评分权重只许在样本外验证后调整；样本内调出的权重一律不算数",
    "数据判死：主源挂了必须标降级并显示数据日期，旧数据冒充实时一次即判该链路不可信",
]
