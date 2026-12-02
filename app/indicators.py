"""指标层：以 pandas-ta-classic 指标库为底座，组织成家族体系。
（引擎思路移植自 duowei-quant 仓库，本仓复制后独立维护，不跨仓 import。）

每个注册指标输出：最新值摘要 + 状态判定（dir: 1 多 / 0 中性 / -1 空 + 一句话）。
技术分 = 全部成功计算的指标 dir 的加权平均映射到 0-100。
另含自研 DeMark Sequential（TD 序列，美国分析师 Tom DeMark 提出；
中文市场俗称「神奇九转」，本仓按来源标注为 DeMark Sequential）。
TV 社区热门指标增补（公开公式自实现，见 app/tv_indicators.py）：
Williams Vix Fix、QQE MOD、Ehlers ITL / MAMA-FAMA、TEMA 带。
底座库 pandas-ta-classic 官方指标总数 224 个；本模块实际计算并给出状态判定的
指标以运行时注册表成功数为准（见 count 字段），不虚报。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _last(s) -> float:
    try:
        v = s.iloc[-1] if hasattr(s, "iloc") else s[-1]
        return float(v)
    except Exception:
        return float("nan")


def _col(df: pd.DataFrame, prefix: str):
    for c in df.columns:
        if str(c).upper().startswith(prefix.upper()):
            return df[c]
    return None


# ---------------- DeMark Sequential（TD 序列，自研） ----------------

def td_sequential(df: pd.DataFrame) -> dict:
    """DeMark Sequential 的 Setup 计数（Tom DeMark，公开方法）：
    买入 Setup：连续 9 根收盘价 < 4 根前收盘价 → 计数到 9 完成；
    卖出 Setup：连续 9 根收盘价 > 4 根前收盘价 → 计数到 9 完成。
    完善判定（买入）：第 8 或第 9 根的最低价 <= 第 6、7 根最低价。
    """
    c = df["close"].values
    n = len(c)
    buy_cnt = np.zeros(n, dtype=int)
    sell_cnt = np.zeros(n, dtype=int)
    b = s = 0
    for i in range(4, n):
        b = b + 1 if c[i] < c[i - 4] else 0
        s = s + 1 if c[i] > c[i - 4] else 0
        buy_cnt[i], sell_cnt[i] = b, s
    last_buy, last_sell = int(buy_cnt[-1]), int(sell_cnt[-1])

    def completed_recently(cnt: np.ndarray, within: int = 3) -> bool:
        return bool((cnt[-within:] >= 9).any())

    buy_done = completed_recently(buy_cnt)
    sell_done = completed_recently(sell_cnt)
    perfected = False
    if buy_done:
        idx = int(np.where(buy_cnt >= 9)[0][-1])
        lows = df["low"].values
        if idx >= 8:
            perfected = bool(min(lows[idx], lows[idx - 1]) <= min(lows[idx - 3], lows[idx - 2]))
    if buy_done and not sell_done:
        d, txt = 1, f"TD 买入 Setup 完成（计数 {last_buy}）" + ("，且结构完善" if perfected else "") + "，下跌动能衰竭信号"
    elif sell_done and not buy_done:
        d, txt = -1, f"TD 卖出 Setup 完成（计数 {last_sell}），上涨动能衰竭信号"
    elif last_buy >= 5:
        d, txt = 0, f"TD 买入 Setup 进行中（{last_buy}/9）"
    elif last_sell >= 5:
        d, txt = 0, f"TD 卖出 Setup 进行中（{last_sell}/9）"
    else:
        d, txt = 0, f"TD 计数 买{last_buy}/卖{last_sell}，无 Setup 完成"
    return {"dir": d, "text": txt, "buy_count": last_buy, "sell_count": last_sell,
            "buy_done": buy_done, "sell_done": sell_done, "perfected": perfected}


# ---------------- 指标注册表 ----------------

def _reg(df: pd.DataFrame):
    import pandas_ta_classic as ta

    o, h, l, c, v = df["open"], df["high"], df["low"], df["close"], df["volume"]
    R = []  # (key, family, name, compute->(dir, text, value_str))

    def add(key, fam, name, fn):
        R.append((key, fam, name, fn))

    # 趋势类
    def f_macd():
        m = ta.macd(c)
        hist, sig = _last(_col(m, "MACDh")), _last(_col(m, "MACDs"))
        dif = _last(_col(m, "MACD_"))
        d = 1 if (dif > 0 and hist > 0) else (-1 if (dif < 0 and hist < 0) else 0)
        return d, f"DIF {dif:.3f}，柱 {hist:.3f}，" + ("多头动能" if d > 0 else "空头动能" if d < 0 else "动能 mixed/转折"), f"DIF={dif:.3f}"
    add("macd", "趋势", "MACD", f_macd)

    def f_adx():
        a = ta.adx(h, l, c)
        adx = _last(_col(a, "ADX"))
        d = 0
        return d, f"ADX {adx:.1f}，" + ("趋势强" if adx > 25 else "趋势弱/震荡" if adx < 20 else "趋势中等"), f"ADX={adx:.1f}"
    add("adx", "趋势", "ADX趋势强度", f_adx)

    def f_dmi():
        a = ta.adx(h, l, c)
        dmp, dmn = _last(_col(a, "DMP")), _last(_col(a, "DMN"))
        d = 1 if dmp > dmn else -1
        return d, f"+DI {dmp:.1f} vs -DI {dmn:.1f}，" + ("多方占优" if d > 0 else "空方占优"), f"+DI={dmp:.1f}/-DI={dmn:.1f}"
    add("dmi", "趋势", "DMI方向", f_dmi)

    def f_psar():
        p = ta.psar(h, l, c)
        long_ = _col(p, "PSARl")
        is_long = long_ is not None and not pd.isna(long_.iloc[-1])
        d = 1 if is_long else -1
        return d, "SAR 位于价格下方（多头持有）" if d > 0 else "SAR 位于价格上方（空头/止损触发）", ""
    add("psar", "趋势", "SAR抛物线", f_psar)

    def f_supertrend():
        s = ta.supertrend(h, l, c)
        d = int(_last(_col(s, "SUPERTd")))
        return d, "超级趋势向上" if d > 0 else "超级趋势向下", ""
    add("supertrend", "趋势", "Supertrend", f_supertrend)

    def f_bbands():
        b = ta.bbands(c)
        pctb = _last(_col(b, "BBP"))
        d = 1 if pctb > 0.5 else (-1 if pctb < 0.5 else 0)
        if pctb > 1:
            d, t = -1, f"%B {pctb:.2f}，突破上轨，短线过热"
        elif pctb < 0:
            d, t = 1, f"%B {pctb:.2f}，跌破下轨，短线超卖"
        else:
            t = f"%B {pctb:.2f}，带内" + ("偏上" if d > 0 else "偏下")
        return d, t, f"%B={pctb:.2f}"
    add("bbands", "趋势", "布林带%B", f_bbands)

    def f_kc():
        k = ta.kc(h, l, c)
        ue, le_ = _last(_col(k, "KCUe")), _last(_col(k, "KCLe"))
        price = _last(c)
        d = 1 if price > ue else (-1 if price < le_ else 0)
        return d, f"价 {price:.2f}，肯特纳上轨 {ue:.2f}/下轨 {le_:.2f}", ""
    add("kc", "趋势", "肯特纳通道", f_kc)

    def f_dc():
        dch = ta.donchian(h, l)
        u, lw = _last(_col(dch, "DCU")), _last(_col(dch, "DCL"))
        price = _last(c)
        pos = (price - lw) / (u - lw) if u > lw else 0.5
        d = 1 if pos > 0.8 else (-1 if pos < 0.2 else 0)
        return d, f"唐奇安通道位置 {pos:.0%}", f"pos={pos:.2f}"
    add("donchian", "趋势", "唐奇安通道", f_dc)

    def f_ichimoku():
        ichi = ta.ichimoku(h, l, c)
        if isinstance(ichi, tuple):
            ichi = ichi[0]
        ten, kij = _last(_col(ichi, "ITS")), _last(_col(ichi, "IKJ"))
        price = _last(c)
        d = 1 if (price > kij and ten > kij) else (-1 if (price < kij and ten < kij) else 0)
        return d, f"转换线 {ten:.2f}/基准线 {kij:.2f}，价{'上' if price > kij else '下'}基准线", ""
    add("ichimoku", "趋势", "一目均衡表", f_ichimoku)

    def f_aroon():
        a = ta.aroon(h, l)
        osc = _last(_col(a, "AROOOSC"))
        d = 1 if osc > 25 else (-1 if osc < -25 else 0)
        return d, f"Aroon 振荡 {osc:.0f}", f"OSC={osc:.0f}"
    add("aroon", "趋势", "Aroon", f_aroon)

    def f_vortex():
        vx = ta.vortex(h, l, c)
        p, m = _last(_col(vx, "VTXP")), _last(_col(vx, "VTXM"))
        d = 1 if p > m else -1
        return d, f"VI+ {p:.2f} vs VI- {m:.2f}", ""
    add("vortex", "趋势", "Vortex涡旋", f_vortex)

    def f_chop():
        ch = ta.chop(h, l, c)
        val = _last(ch)
        return 0, f"震荡指数 {val:.1f}，" + ("震荡市" if val > 61.8 else "趋势市" if val < 38.2 else "过渡"), f"CHOP={val:.1f}"
    add("chop", "趋势", "Chop震荡指数", f_chop)

    def f_linreg():
        lr = ta.linreg(c, length=34)
        slope = (_last(lr) - lr.iloc[-6]) / 5 / _last(c) * 100 if len(lr) > 6 else 0
        d = 1 if slope > 0.05 else (-1 if slope < -0.05 else 0)
        return d, f"34日回归斜率 {slope:+.3f}%/日", ""
    add("linreg", "趋势", "线性回归斜率(34)", f_linreg)

    for key, name, fn in [("hma", "HMA", lambda: ta.hma(c)), ("tema", "TEMA", lambda: ta.tema(c)),
                          ("dema", "DEMA", lambda: ta.dema(c)), ("zlma", "ZLMA", lambda: ta.zlma(c)),
                          ("alma", "ALMA", lambda: ta.alma(c)), ("vwma", "VWMA", lambda: ta.vwma(c, v)),
                          ("mcginley", "McGinley", lambda: ta.mcgd(c)), ("kama", "KAMA", lambda: ta.kama(c))]:
        def make(fn=fn, name=name):
            def f():
                line = _last(fn())
                price = _last(c)
                d = 1 if price > line else -1
                return d, f"价{'上' if d > 0 else '下'} {name} ({line:.2f})", f"{name}={line:.2f}"
            return f
        add(key, "趋势", f"{name}均线", make())

    def f_ema921():
        e9 = c.ewm(span=9, adjust=False).mean()
        e21 = c.ewm(span=21, adjust=False).mean()
        v9, v21, price = _last(e9), _last(e21), _last(c)
        d = 1 if v9 > v21 else -1
        cross = ""
        if len(c) > 2 and (e9.iloc[-2] - e21.iloc[-2]) * (v9 - v21) < 0:
            cross = "，刚" + ("金叉" if d > 0 else "死叉")
        return d, f"EMA9 {v9:.2f} {'上' if d > 0 else '下'} EMA21 {v21:.2f}，价{'上' if price > v9 else '下'}EMA9{cross}", f"EMA9={v9:.2f}"
    add("ema921", "趋势", "EMA 9/21", f_ema921)

    # TV 社区指标（公开公式自实现，app/tv_indicators.py）
    def f_itl():
        from .tv_indicators import ehlers_itl
        r = ehlers_itl(df)
        return r["dir"], r["text"], r["value"]
    add("itl", "趋势", "Ehlers瞬时趋势线ITL", f_itl)

    def f_mama():
        from .tv_indicators import ehlers_mama
        r = ehlers_mama(df)
        return r["dir"], r["text"], r["value"]
    add("mama", "趋势", "Ehlers MAMA/FAMA", f_mama)

    def f_tema_band():
        from .tv_indicators import tema_band
        r = tema_band(df)
        return r["dir"], r["text"], r["value"]
    add("tema_band", "趋势", "TEMA带(9/21)", f_tema_band)

    # 动量类
    def f_rsi():
        val = _last(ta.rsi(c))
        d = 1 if val > 55 else (-1 if val < 45 else 0)
        t = f"RSI {val:.1f}"
        if val > 70:
            t += "，超买"; d = -1
        elif val < 30:
            t += "，超卖"; d = 1
        return d, t, f"RSI={val:.1f}"
    add("rsi", "动量", "RSI", f_rsi)

    def f_kdj():
        s = ta.stoch(h, l, c)
        k_, d_ = _last(_col(s, "STOCHk")), _last(_col(s, "STOCHd"))
        j = 3 * k_ - 2 * d_
        d = 1 if k_ > d_ else -1
        t = f"K {k_:.0f}/D {d_:.0f}/J {j:.0f}"
        if k_ > 80 and k_ < d_:
            d, t = -1, t + "，高位死叉"
        elif k_ < 20 and k_ > d_:
            d, t = 1, t + "，低位金叉"
        return d, t, f"K={k_:.0f}"
    add("kdj", "动量", "KDJ(随机指标)", f_kdj)

    def f_stochrsi():
        s = ta.stochrsi(c)
        k_, d_ = _last(_col(s, "STOCHRSIk")), _last(_col(s, "STOCHRSId"))
        d = 1 if k_ > d_ else -1
        return d, f"StochRSI K {k_:.0f}/D {d_:.0f}", ""
    add("stochrsi", "动量", "StochRSI", f_stochrsi)

    def f_cci():
        val = _last(ta.cci(h, l, c))
        d = 1 if val > 0 else -1
        t = f"CCI {val:.0f}"
        if val > 150:
            t += "，强势区"
        elif val < -150:
            t += "，弱势/超卖区"; d = 0
        return d, t, f"CCI={val:.0f}"
    add("cci", "动量", "CCI", f_cci)

    def f_willr():
        val = _last(ta.willr(h, l, c))
        d = 1 if val > -50 else -1
        if val > -20:
            d = -1
        elif val < -80:
            d = 1
        return d, f"威廉 %R {val:.0f}", f"WR={val:.0f}"
    add("willr", "动量", "威廉指标%R", f_willr)

    def f_mfi():
        val = _last(ta.mfi(h, l, c, v))
        d = 1 if val > 50 else -1
        if val > 80:
            d, t = -1, f"MFI {val:.0f}，资金超买"
        elif val < 20:
            d, t = 1, f"MFI {val:.0f}，资金超卖"
        else:
            t = f"MFI {val:.0f}"
        return d, t, f"MFI={val:.0f}"
    add("mfi", "动量", "MFI资金流", f_mfi)

    def f_roc():
        val = _last(ta.roc(c))
        return (1 if val > 0 else -1), f"ROC(10) {val:+.2f}%", f"ROC={val:.2f}"
    add("roc", "动量", "ROC变动率", f_roc)

    def f_mom():
        val = _last(ta.mom(c))
        return (1 if val > 0 else -1), f"MOM(10) {val:+.2f}", ""
    add("mom", "动量", "MOM动量", f_mom)

    def f_tsi():
        t = ta.tsi(c)
        tsi_, sig = _last(_col(t, "TSI")), _last(_col(t, "TSIs"))
        d = 1 if tsi_ > sig else -1
        return d, f"TSI {tsi_:.1f} vs 信号 {sig:.1f}", ""
    add("tsi", "动量", "TSI真实强度", f_tsi)

    def f_cmo():
        val = _last(ta.cmo(c))
        d = 1 if val > 0 else -1
        if val > 50:
            d = -1
        elif val < -50:
            d = 1
        return d, f"CMO {val:.0f}", f"CMO={val:.0f}"
    add("cmo", "动量", "CMO钱德动量", f_cmo)

    def f_ppo():
        p = ta.ppo(c)
        ppo_, sig = _last(_col(p, "PPO")), _last(_col(p, "PPOs"))
        d = 1 if ppo_ > sig else -1
        return d, f"PPO {ppo_:.2f} vs 信号 {sig:.2f}", ""
    add("ppo", "动量", "PPO", f_ppo)

    def f_ao():
        val = _last(ta.ao(h, l))
        return (1 if val > 0 else -1), f"AO {val:.3f}", ""
    add("ao", "动量", "AO动量振荡", f_ao)

    def f_uo():
        val = _last(ta.uo(h, l, c))
        d = 1 if val > 50 else -1
        if val > 70:
            d = -1
        elif val < 30:
            d = 1
        return d, f"终极振荡 {val:.0f}", f"UO={val:.0f}"
    add("uo", "动量", "UO终极振荡", f_uo)

    def f_kst():
        k = ta.kst(c)
        kst_, sig = _last(_col(k, "KST")), _last(_col(k, "KSTs"))
        d = 1 if kst_ > sig else -1
        return d, f"KST {kst_:.2f} vs 信号 {sig:.2f}", ""
    add("kst", "动量", "KST", f_kst)

    def f_coppock():
        val = _last(ta.coppock(c))
        return (1 if val > 0 else -1), f"Coppock {val:.2f}（长周期）", ""
    add("coppock", "动量", "Coppock曲线", f_coppock)

    def f_fisher():
        fs = ta.fisher(h, l)
        f_, s_ = _last(_col(fs, "FISHT")), _last(_col(fs, "FISHERs"))
        d = 1 if f_ > s_ else -1
        if f_ > 1.5:
            d = -1
        elif f_ < -1.5:
            d = 1
        return d, f"Fisher {f_:.2f}", ""
    add("fisher", "动量", "Fisher变换", f_fisher)

    def f_qqe():
        from .tv_indicators import qqe_mod
        r = qqe_mod(df)
        return r["dir"], r["text"], r["value"]
    add("qqe", "动量", "QQE MOD", f_qqe)

    def f_rvi():
        r = ta.rvi(c, h, l, length=10)
        rvi_ = _last(_col(r, "RVI")) if hasattr(r, "columns") else _last(r)
        d = 1 if rvi_ > 0 else -1
        return d, f"RVI {rvi_:.2f}", ""
    add("rvi", "动量", "RVI相对活力", f_rvi)

    # 波动类
    def f_atr():
        val = _last(ta.atr(h, l, c))
        pct = val / _last(c) * 100
        prev = ta.atr(h, l, c).iloc[-6]
        trend = "扩张" if val > prev else "收缩"
        return 0, f"ATR {val:.3f}（{pct:.1f}%），波动{trend}", f"ATR%={pct:.1f}"
    add("atr", "波动", "ATR", f_atr)

    def f_natr():
        val = _last(ta.natr(h, l, c))
        return 0, f"NATR {val:.2f}%", f"NATR={val:.2f}"
    add("natr", "波动", "NATR", f_natr)

    def f_bbw():
        b = ta.bbands(c)
        bw = _last(_col(b, "BBB"))
        bw20 = _col(b, "BBB").tail(60).quantile(0.2)
        t = f"布林带宽 {bw:.1f}" + ("，处于近60日低位（挤压）" if bw <= bw20 else "")
        return 0, t, f"BBW={bw:.1f}"
    add("bbwidth", "波动", "布林带宽", f_bbw)

    def f_hv():
        rets = c.pct_change()
        hv = _last(rets.rolling(20).std() * np.sqrt(250) * 100)
        return 0, f"20日历史波动率 {hv:.1f}%", f"HV={hv:.1f}"
    add("hv", "波动", "历史波动率HV", f_hv)

    def f_mass():
        val = _last(ta.massi(h, l))
        d = -1 if val > 27 else 0
        return d, f"Mass Index {val:.1f}" + ("，>27 反转膨胀警戒" if val > 27 else ""), ""
    add("mass", "波动", "Mass Index", f_mass)

    def f_ulcer():
        val = _last(ta.ui(c))
        return 0, f"溃疡指数 {val:.2f}" + ("，回撤风险高" if val > 8 else ""), f"UI={val:.2f}"
    add("ulcer", "波动", "Ulcer溃疡指数", f_ulcer)

    def f_accbands():
        ab = ta.accbands(h, l, c)
        u, lw = _last(_col(ab, "ACCBU")), _last(_col(ab, "ACCBL"))
        price = _last(c)
        d = 1 if price > u else (-1 if price < lw else 0)
        return d, "价于加速带上轨外" if d > 0 else "价于加速带下轨外" if d < 0 else "价于加速带内", ""
    add("accbands", "波动", "加速带AccBands", f_accbands)

    def f_squeeze():
        sq = ta.squeeze(h, l, c)
        on_ = _col(sq, "SQZ_ON")
        mom_ = _last(_col(sq, "SQZ"))
        is_on = on_ is not None and _last(on_) == 1
        d = 0 if is_on else (1 if mom_ > 0 else -1)
        return d, ("挤压蓄势中（SQZ_ON）" if is_on else f"挤压释放，动量 {mom_:.3f}"), ""
    add("squeeze", "波动", "TTM Squeeze", f_squeeze)

    # 量能类
    def f_obv():
        obv = ta.obv(c, v)
        ma = obv.rolling(20).mean()
        d = 1 if _last(obv) > _last(ma) else -1
        return d, "OBV 位于其20日均线" + ("上方" if d > 0 else "下方"), ""
    add("obv", "量能", "OBV能量潮", f_obv)

    def f_cmf():
        val = _last(ta.cmf(h, l, c, v))
        d = 1 if val > 0.05 else (-1 if val < -0.05 else 0)
        return d, f"蔡金资金流 CMF {val:+.3f}", f"CMF={val:.3f}"
    add("cmf", "量能", "CMF蔡金资金流", f_cmf)

    def f_ad():
        ad = ta.ad(h, l, c, v)
        slope = _last(ad) - ad.iloc[-11]
        return (1 if slope > 0 else -1), "AD 累积派发线近10日" + ("上行" if slope > 0 else "下行"), ""
    add("ad", "量能", "AD累积派发线", f_ad)

    def f_efi():
        val = _last(ta.efi(c, v))
        return (1 if val > 0 else -1), f"EFI {val:.0f}", ""
    add("efi", "量能", "EFI长者强力", f_efi)

    def f_kvo():
        k = ta.kvo(h, l, c, v)
        kvo_, sig = _last(_col(k, "KVO")), _last(_col(k, "KVOs"))
        d = 1 if kvo_ > sig else -1
        return d, "KVO 量能振荡" + ("多头" if d > 0 else "空头"), ""
    add("kvo", "量能", "KVO量能振荡", f_kvo)

    def f_pvt():
        pvt = ta.pvt(c, v)
        slope = _last(pvt) - pvt.iloc[-11]
        return (1 if slope > 0 else -1), "PVT 近10日" + ("上行" if slope > 0 else "下行"), ""
    add("pvt", "量能", "PVT价量趋势", f_pvt)

    def f_vwap20():
        tp = (h + l + c) / 3
        vwap = (tp * v).rolling(20).sum() / v.rolling(20).sum()
        price, vw = _last(c), _last(vwap)
        d = 1 if price > vw else -1
        return d, f"价{'上' if d > 0 else '下'} 20日VWAP ({vw:.2f})", f"VWAP20={vw:.2f}"
    add("vwap20", "量能", "VWAP(20日)", f_vwap20)

    def f_volratio():
        vr = _last(v) / v.iloc[-6:-1].mean()
        chg = c.pct_change().iloc[-1]
        d = 1 if (vr > 1.2 and chg > 0) else (-1 if (vr > 1.2 and chg < 0) else 0)
        return d, f"量比 {vr:.2f}，当日涨跌 {chg:+.1%}", f"量比={vr:.2f}"
    add("volratio", "量能", "量比", f_volratio)

    def f_volma():
        v5, v20 = v.tail(5).mean(), v.tail(20).mean()
        d = 1 if v5 > v20 else -1
        return d, f"5日均量/20日均量 = {v5 / v20:.2f}", ""
    add("volma", "量能", "量能均线", f_volma)

    # 反转/摆动类
    def f_td9():
        r = td_sequential(df)
        return r["dir"], r["text"], f"买{r['buy_count']}/卖{r['sell_count']}"
    add("td9", "反转", "DeMark Sequential（TD 序列）", f_td9)

    def f_wvf():
        from .tv_indicators import williams_vix_fix
        r = williams_vix_fix(df)
        return r["dir"], r["text"], r["value"]
    add("wvf", "反转", "Williams Vix Fix", f_wvf)

    def f_bias():
        ma20 = c.rolling(20).mean()
        bias = (_last(c) - _last(ma20)) / _last(ma20) * 100
        if bias > 6:
            d, t = -1, f"BIAS(20) {bias:+.1f}%，短线乖离过大"
        elif bias < -6:
            d, t = 1, f"BIAS(20) {bias:+.1f}%，负乖离过大"
        else:
            d, t = 0, f"BIAS(20) {bias:+.1f}%"
        return d, t, f"BIAS={bias:.1f}"
    add("bias", "反转", "BIAS乖离率", f_bias)

    return R


def compute_indicators(df: pd.DataFrame) -> dict:
    """执行全部注册指标，返回 {registered, computed, families, list, tech_score}。"""
    reg = _reg(df)
    items = []
    for key, fam, name, fn in reg:
        try:
            d, text, val = fn()
            items.append({"key": key, "family": fam, "name": name,
                          "dir": int(d), "text": text, "value": val})
        except Exception:
            continue
    if items:
        mean_dir = float(np.mean([i["dir"] for i in items]))
        score = int(round((mean_dir + 1) / 2 * 100))
    else:
        score = 50
    fams: dict[str, dict] = {}
    for i in items:
        f = fams.setdefault(i["family"], {"bull": 0, "bear": 0, "neutral": 0})
        f["bull" if i["dir"] > 0 else "bear" if i["dir"] < 0 else "neutral"] += 1
    return {"registered": len(reg), "computed": len(items), "families": fams,
            "list": items, "tech_score": score,
            "bull": sum(1 for i in items if i["dir"] > 0),
            "bear": sum(1 for i in items if i["dir"] < 0),
            "neutral": sum(1 for i in items if i["dir"] == 0)}


# ---------------- 台面展示集（用户 2026-12-03 定） ----------------
# 原则：评分/计算用全注册表（维度多多益善，一项不删）；详情页「指标状态」
# 只展示美股市场主流、用户看得懂的指标，其余只参与评分、不单独展示，
# 页面以真实计数注明「另有 N 项辅助指标参与综合评分」。
# 顺序即页面展示顺序。
DISPLAY_ORDER = [
    "macd", "ema921", "adx", "dmi", "psar", "supertrend", "bbands",
    "rsi", "kdj", "cci", "willr", "mfi", "roc",
    "atr", "hv", "squeeze",
    "obv", "vwap20", "volratio", "volma",
    "td9",
]

IND_HINTS = {
    "macd": "看趋势动能：DIF 在信号线上方偏多、下方偏空，柱子放大动能增强",
    "ema921": "短线均线组合：EMA9 在 EMA21 上方短线偏多，金叉/死叉看转折",
    "adx": "只看趋势强弱不分方向：>25 趋势明确，<20 多为震荡",
    "dmi": "看多空方向：+DI 在上多方占优，-DI 在上空方占优",
    "psar": "抛物线转向点：点在价下方偏多、上方偏空，也常作移动止损",
    "supertrend": "超级趋势线：价在线上方偏多、下方偏空，翻线即趋势切换",
    "bbands": "布林带：看价格在通道中的位置，触上轨偏热、触下轨偏冷",
    "rsi": "看动能强弱：>70 超买、<30 超卖，50 上方偏强",
    "kdj": "随机指标：看短线超买超卖，K 上穿 D 为金叉",
    "cci": "看价格偏离常态的程度：>+100 偏强、<-100 偏弱",
    "willr": "威廉指标：-20 以上超买、-80 以下超卖",
    "mfi": "带成交量的 RSI：看资金进出热度，>80 资金超买、<20 超卖",
    "roc": "变动率：看价格涨跌的速度，为正动能向上",
    "atr": "平均真实波幅：看波动大小，常用来定止损距离",
    "hv": "历史波动率：过去 20 天涨跌的剧烈程度（年化）",
    "squeeze": "TTM 挤压：布林带缩进肯特纳通道＝波动压缩蓄势，等释放方向",
    "obv": "能量潮：用量价配合看资金流入还是流出",
    "vwap20": "20 日成交量加权均价：机构成本参考，价在其上方偏强",
    "volratio": "量比：当日成交量相对近 5 日均量的倍数",
    "volma": "量能均线：5 日均量大于 20 日均量＝量能趋势向上",
    "td9": "DeMark 序列：连续同向计数到 9，提示一波动能衰竭、留意转折",
}
