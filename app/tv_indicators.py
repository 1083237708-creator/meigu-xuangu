"""TV 社区热门指标增补（小红书《TV 最受欢迎的 30 大社区指标》核对后的真增量）。

全部按公开出版定义用 Python 自行实现，不复制任何 Pine 源码：
1. Williams Vix Fix（Larry Williams 提出、Chris Moody 推广的公开公式）：
   WVF = (22 日最高收盘 − 当日最低价) / 22 日最高收盘 × 100；
   WVF 上穿其布林上轨（20, 2σ）= 恐慌见底候选（逆向看多信号）。
2. QQE MOD（Glaz 版 QQE 的公开算法）：RSI(14) 经 EMA5 平滑得 RSIMA；
   |RSIMA 逐日变化| 经双重 Wilder 平滑（周期 2×14−1）得 DAR；
   快线因子 4.236、慢线因子 2.618，各自维护多空轨带（longband/shortband
   的追踪逻辑为 QQE 标准公开实现）；状态由 RSIMA 相对轨带判定。
3. Ehlers Instantaneous Trendline（John Ehlers 公开 DSP 公式，α=0.07，
   源价取 (H+L)/2）：ITL 本线 + Trigger 线（2×ITL − ITL[2]），交叉定状态。
4. Ehlers MESA 自适应均线 MAMA/FAMA（Ehlers 公开论文公式：Hilbert 变换
   估周期 → DeltaPhase → α 自适应；fastLimit 0.5 / slowLimit 0.05）。
5. TEMA 带：TEMA(9) 与 TEMA(21) 两线 + 价格相对带的位置状态
   （TEMA = 3·EMA − 3·EMA(EMA) + EMA(EMA(EMA))）。
输出统一 {dir, text, value}，供 app/indicators.py 注册表调用。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _ema_np(x: np.ndarray, n: int) -> np.ndarray:
    k = 2 / (n + 1)
    out = np.empty_like(x, dtype=float)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = x[i] * k + out[i - 1] * (1 - k)
    return out


def _wilder_np(x: np.ndarray, n: int) -> np.ndarray:
    """Wilder 平滑（α=1/n 的 EMA）。"""
    out = np.empty_like(x, dtype=float)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = out[i - 1] + (x[i] - out[i - 1]) / n
    return out


# ---------------- 1. Williams Vix Fix ----------------

def williams_vix_fix(df: pd.DataFrame, length: int = 22, bb_len: int = 20,
                     bb_mult: float = 2.0) -> dict:
    c, l = df["close"], df["low"]
    hh = c.rolling(length).max()
    wvf = (hh - l) / hh * 100
    mid = wvf.rolling(bb_len).mean()
    sd = wvf.rolling(bb_len).std()
    upper = mid + bb_mult * sd
    val, up = float(wvf.iloc[-1]), float(upper.iloc[-1])
    rng_hi = float(wvf.tail(50).max())
    panic = val > up
    elevated = val >= rng_hi * 0.85
    if panic:
        d, t = 1, f"WVF {val:.2f} 突破布林上轨 {up:.2f}，恐慌抛售极值（逆向见底候选）"
    elif elevated:
        d, t = 0, f"WVF {val:.2f} 接近近 50 日极值 {rng_hi:.2f}，恐慌升温（未破上轨）"
    else:
        d, t = 0, f"WVF {val:.2f}（上轨 {up:.2f}），无恐慌极值"
    return {"dir": d, "text": t, "value": f"WVF={val:.2f}",
            "wvf": round(val, 2), "upper": round(up, 2), "panic": bool(panic)}


# ---------------- 2. QQE MOD ----------------

def _qqe_bands(rsima: np.ndarray, factor: float, wilder_len: int = 27):
    """QQE 标准轨带状态机（Glaz 公开算法的等价实现）：DAR = 双重 Wilder
    平滑的 |RSIMA 变化| × 因子；上行趋势中下轨（RSIMA−DAR）只上移、下行
    趋势中上轨（RSIMA+DAR）只下移；RSIMA 收盘穿越对侧轨带则趋势翻转。
    返回 (zero_line, trend)：zero 线 = 当前趋势侧的活动轨带。"""
    atr = np.abs(np.diff(rsima, prepend=rsima[0]))
    dar = _wilder_np(_wilder_np(atr, wilder_len), wilder_len) * factor
    n = len(rsima)
    lower = np.zeros(n)
    upper = np.zeros(n)
    trend = np.zeros(n, dtype=int)
    for i in range(n):
        lb, ub = rsima[i] - dar[i], rsima[i] + dar[i]
        if i == 0:
            lower[i], upper[i] = lb, ub
            continue
        trend[i] = trend[i - 1]
        lower[i] = max(lower[i - 1], lb) if trend[i - 1] == 1 else lb
        upper[i] = min(upper[i - 1], ub) if trend[i - 1] == -1 else ub
        if trend[i - 1] <= 0 and rsima[i] > upper[i - 1]:
            trend[i] = 1
            lower[i] = lb
        elif trend[i - 1] >= 0 and rsima[i] < lower[i - 1]:
            trend[i] = -1
            upper[i] = ub
        if trend[i] == 0:
            trend[i] = 1 if rsima[i] >= (lower[i] + upper[i]) / 2 else -1
    zero = np.where(trend == 1, lower, upper)
    return zero, trend


def qqe_mod(df: pd.DataFrame, rsi_len: int = 14, sf: int = 5) -> dict:
    close = df["close"]
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    ag = gain.ewm(alpha=1 / rsi_len, adjust=False).mean()
    al = loss.ewm(alpha=1 / rsi_len, adjust=False).mean().replace(0, np.nan)
    rsi = (100 - 100 / (1 + ag / al)).fillna(50).values
    rsima = _ema_np(rsi, sf)
    fast_zero, fast_trend = _qqe_bands(rsima, 4.236)
    slow_zero, slow_trend = _qqe_bands(rsima, 2.618)
    d = int(fast_trend[-1])
    cross = ""
    if len(fast_trend) > 1 and fast_trend[-1] != fast_trend[-2] and fast_trend[-1] != 0:
        cross = "，快线刚翻" + ("多" if d > 0 else "空")
    agree = "快慢同向" if fast_trend[-1] == slow_trend[-1] and d != 0 else "快慢分歧"
    t = (f"QQE 快线零轴 {fast_zero[-1]:.1f} / 慢线 {slow_zero[-1]:.1f}，RSIMA {rsima[-1]:.1f}，"
         f"{'多头' if d > 0 else '空头' if d < 0 else '无趋势'}（{agree}）{cross}")
    return {"dir": d, "text": t, "value": f"QQE={fast_zero[-1]:.1f}",
            "fast_zero": round(float(fast_zero[-1]), 2),
            "slow_zero": round(float(slow_zero[-1]), 2)}


# ---------------- 3. Ehlers Instantaneous Trendline ----------------

def ehlers_itl(df: pd.DataFrame, alpha: float = 0.07) -> dict:
    src = ((df["high"] + df["low"]) / 2).values.astype(float)
    n = len(src)
    it = np.zeros(n)
    a = alpha
    for i in range(n):
        s0 = src[i]
        s1 = src[i - 1] if i >= 1 else s0
        s2 = src[i - 2] if i >= 2 else s0
        p1 = it[i - 1] if i >= 1 else s0
        p2 = it[i - 2] if i >= 2 else s0
        it[i] = ((a - a * a / 4) * s0 + 0.5 * a * a * s1 - (a - 0.75 * a * a) * s2
                 + 2 * (1 - a) * p1 - (1 - a) ** 2 * p2)
    trig = np.array([2 * it[i] - (it[i - 2] if i >= 2 else it[i]) for i in range(n)])
    price = float(df["close"].iloc[-1])
    d = 1 if it[-1] > trig[-1] else -1
    cross = ""
    if (it[-2] - trig[-2]) * (it[-1] - trig[-1]) < 0:
        cross = "，刚发生" + ("金叉" if d > 0 else "死叉")
    t = (f"ITL {it[-1]:.2f} vs Trigger {trig[-1]:.2f}，价{'上' if price > it[-1] else '下'}趋势线{cross}")
    return {"dir": d, "text": t, "value": f"ITL={it[-1]:.2f}",
            "itl": round(float(it[-1]), 2), "trigger": round(float(trig[-1]), 2)}


# ---------------- 4. Ehlers MAMA / FAMA ----------------

def ehlers_mama(df: pd.DataFrame, fast_limit: float = 0.5,
                slow_limit: float = 0.05) -> dict:
    """MESA 自适应均线（Ehlers 公开公式）：Hilbert 变换估周期与相位，
    DeltaPhase 决定 α。序列需 ≥60 根才有意义。"""
    price = ((df["high"] + df["low"]) / 2).values.astype(float)
    n = len(price)
    smooth = np.zeros(n); det = np.zeros(n); q1 = np.zeros(n)
    i1 = np.zeros(n); ji = np.zeros(n); jq = np.zeros(n)
    i2 = np.zeros(n); q2 = np.zeros(n); re_ = np.zeros(n); im_ = np.zeros(n)
    period = np.zeros(n); sper = np.zeros(n); phase = np.zeros(n)
    mama = np.zeros(n); fama = np.zeros(n)
    for i in range(n):
        def g(arr, k):
            return arr[i - k] if i - k >= 0 else arr[0]
        smooth[i] = (4 * price[i] + 3 * g(price, 1) + 2 * g(price, 2) + g(price, 3)) / 10
        coef = 0.075 * (period[i - 1] if i >= 1 else 0) + 0.54
        det[i] = (0.0962 * smooth[i] + 0.5769 * g(smooth, 2) - 0.5769 * g(smooth, 4)
                  - 0.0962 * g(smooth, 6)) * coef
        q1[i] = (0.0962 * det[i] + 0.5769 * g(det, 2) - 0.5769 * g(det, 4)
                 - 0.0962 * g(det, 6)) * coef
        i1[i] = det[i - 3] if i >= 3 else det[i]
        ji[i] = (0.0962 * i1[i] + 0.5769 * g(i1, 2) - 0.5769 * g(i1, 4)
                 - 0.0962 * g(i1, 6)) * coef
        jq[i] = (0.0962 * q1[i] + 0.5769 * g(q1, 2) - 0.5769 * g(q1, 4)
                 - 0.0962 * g(q1, 6)) * coef
        i2v = i1[i] - jq[i]
        q2v = q1[i] + ji[i]
        i2[i] = 0.2 * i2v + 0.8 * (i2[i - 1] if i >= 1 else i2v)
        q2[i] = 0.2 * q2v + 0.8 * (q2[i - 1] if i >= 1 else q2v)
        rev = i2[i] * (i2[i - 1] if i >= 1 else i2[i]) + q2[i] * (q2[i - 1] if i >= 1 else q2[i])
        imv = i2[i] * (q2[i - 1] if i >= 1 else q2[i]) - q2[i] * (i2[i - 1] if i >= 1 else i2[i])
        re_[i] = 0.2 * rev + 0.8 * (re_[i - 1] if i >= 1 else rev)
        im_[i] = 0.2 * imv + 0.8 * (im_[i - 1] if i >= 1 else imv)
        prev = period[i - 1] if i >= 1 else 20.0
        if re_[i] != 0 and im_[i] != 0:
            per = 2 * np.pi / np.arctan(im_[i] / re_[i])
            if per <= 0:  # 象限外（比值负）时公开公式靠钳制处理，这里回退上期
                per = prev
        else:
            per = prev
        per = min(max(per, 0.67 * prev if prev else 6), 1.5 * prev if prev else 50)
        period[i] = min(max(per, 6), 50)
        sper[i] = 0.33 * period[i] + 0.67 * (sper[i - 1] if i >= 1 else period[i])
        if i1[i] != 0:
            phase[i] = np.degrees(np.arctan(q1[i] / i1[i]))
        else:
            phase[i] = phase[i - 1] if i >= 1 else 0
        dphase = (phase[i - 1] - phase[i]) if i >= 1 else 1.0
        if dphase < 1:
            dphase = 1.0
        alpha = fast_limit / dphase
        alpha = min(max(alpha, slow_limit), fast_limit)
        mama[i] = alpha * price[i] + (1 - alpha) * (mama[i - 1] if i >= 1 else price[i])
        fama[i] = 0.5 * alpha * mama[i] + (1 - 0.5 * alpha) * (fama[i - 1] if i >= 1 else mama[i])
    m, f = float(mama[-1]), float(fama[-1])
    price_now = float(df["close"].iloc[-1])
    d = 1 if m > f else -1
    cross = ""
    if (mama[-2] - fama[-2]) * (m - f) < 0:
        cross = "，刚发生" + ("金叉" if d > 0 else "死叉")
    t = (f"MAMA {m:.2f} vs FAMA {f:.2f}，价{'上' if price_now > m else '下'}MAMA，"
         f"估测周期 {sper[-1]:.0f} 日{cross}")
    return {"dir": d, "text": t, "value": f"MAMA={m:.2f}",
            "mama": round(m, 2), "fama": round(f, 2), "period": round(float(sper[-1]), 1)}


# ---------------- 5. TEMA 带 ----------------

def _tema(s: pd.Series, n: int) -> pd.Series:
    e1 = s.ewm(span=n, adjust=False).mean()
    e2 = e1.ewm(span=n, adjust=False).mean()
    e3 = e2.ewm(span=n, adjust=False).mean()
    return 3 * e1 - 3 * e2 + e3


def tema_band(df: pd.DataFrame) -> dict:
    c = df["close"]
    t9, t21 = float(_tema(c, 9).iloc[-1]), float(_tema(c, 21).iloc[-1])
    price = float(c.iloc[-1])
    if t9 > t21 and price > t9:
        d, pos = 1, "价在带上方（强势）"
    elif t9 < t21 and price < t9:
        d, pos = -1, "价在带下方（弱势）"
    elif t9 > t21:
        d, pos = 0, "带多头排列，价回带内"
    elif t9 < t21:
        d, pos = 0, "带空头排列，价回带内"
    else:
        d, pos = 0, "带粘合"
    return {"dir": d, "text": f"TEMA9 {t9:.2f} / TEMA21 {t21:.2f}，{pos}",
            "value": f"TEMA9={t9:.2f}", "tema9": round(t9, 2), "tema21": round(t21, 2)}
