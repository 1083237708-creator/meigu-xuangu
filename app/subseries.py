"""指标副图序列：为详情页副图提供与 K 线同窗口的逐日指标序列。

口径与引擎指标状态（app/indicators.py）同源同参（同一 pandas_ta_classic）：
MACD(12,26,9)、RSI(14)、KDJ = stoch(14,3,3) 且 J = 3K − 2D、CCI(14)、
BOLL(20, 2σ)、ATR(14)、OBV、MFI(14)、威廉 %R(14)、ROC(10)、
Supertrend(10, 3.0)（与 app/us_indicators.supertrend_value 同参）。
2026-12-10 扩容（与工作台副图库对齐，共 25 项）：另加成交量、换手率
（成交量/总股本×100，美股口径，股本缺失为 None）、SAR(0.02/0.2)、
DMI(14)、BIAS(24)、MTM(10)+MTMMA(6)、EXPMA(12/50)、CMF(21)、
慢速随机 (14,3,3)、BBI、DMA(10,50,10)、TRIX(12)+TRMA(20)、
CR(26)+MA10、VR(26)。单指标计算失败只缺该指标（None），不拖累整组。
"""
from __future__ import annotations


def compute_sub_series(df, shares: float | None = None) -> dict:
    """df: date/open/close/high/low/volume → {key: Series 或 {子键: Series}}。

    shares 为总股本（股）：给出且为正时计算换手率，否则换手率为 None。
    """
    import pandas as pd
    import pandas_ta_classic as ta

    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
    out: dict = {}

    def safe(key, fn):
        try:
            out[key] = fn()
        except Exception:  # noqa: BLE001
            out[key] = None

    def _macd():
        m = ta.macd(c)
        return {"dif": m["MACD_12_26_9"], "dea": m["MACDs_12_26_9"],
                "hist": m["MACDh_12_26_9"]}

    def _kdj():
        s = ta.stoch(h, l, c)
        k, d = s["STOCHk_14_3_3"], s["STOCHd_14_3_3"]
        return {"k": k, "d": d, "j": 3 * k - 2 * d}

    def _boll():
        b = ta.bbands(c, length=20, std=2)
        return {"u": b["BBU_20_2.0"], "m": b["BBM_20_2.0"],
                "l": b["BBL_20_2.0"]}

    def _st():
        s = ta.supertrend(h, l, c, length=10, multiplier=3)
        return {"line": s["SUPERT_10_3.0"], "dir": s["SUPERTd_10_3.0"]}

    def _sar():
        s = ta.psar(h, l, c)
        lo = s[[col for col in s.columns if col.startswith("PSARl")][0]]
        hi = s[[col for col in s.columns if col.startswith("PSARs")][0]]
        return lo.fillna(hi)

    def _dmi():
        s = ta.adx(h, l, c)
        return {"pdi": s["DMP_14"], "mdi": s["DMN_14"], "adx": s["ADX_14"]}

    def _bias():
        ma = c.rolling(24).mean()
        return (c - ma) / ma * 100

    def _mtm():
        m = c - c.shift(10)
        return {"mtm": m, "ma": m.rolling(6).mean()}

    def _expma():
        return {"e12": ta.ema(c, length=12), "e50": ta.ema(c, length=50)}

    def _cmf():
        rng = (h - l).replace(0, pd.NA)
        mfm = ((c - l) - (h - c)) / rng
        mfv = (mfm * v).fillna(0)
        return mfv.rolling(21).sum() / v.rolling(21).sum()

    def _slowstoch():
        s = ta.stoch(h, l, c)
        sk = s["STOCHk_14_3_3"].rolling(3).mean()
        return {"k": sk, "d": sk.rolling(3).mean()}

    def _bbi():
        return (c.rolling(3).mean() + c.rolling(6).mean()
                + c.rolling(12).mean() + c.rolling(24).mean()) / 4

    def _dma():
        ddd = c.rolling(10).mean() - c.rolling(50).mean()
        return {"ddd": ddd, "ama": ddd.rolling(10).mean()}

    def _trix():
        e1 = c.ewm(span=12, adjust=False).mean()
        e2 = e1.ewm(span=12, adjust=False).mean()
        e3 = e2.ewm(span=12, adjust=False).mean()
        t = (e3 / e3.shift(1) - 1) * 100
        return {"trix": t, "ma": t.rolling(20).mean()}

    def _cr():
        ym = ((h + l + c) / 3).shift(1)
        p1 = (h - ym).clip(lower=0).rolling(26).sum()
        p2 = (ym - l).clip(lower=0).rolling(26).sum()
        cr = p1 / p2.replace(0, pd.NA) * 100
        return {"cr": cr, "ma": cr.rolling(10).mean()}

    def _vr():
        chg = c.diff()
        up = v.where(chg > 0, 0)
        dn = v.where(chg < 0, 0)
        flat = v.where(chg == 0, 0) / 2
        num = (up + flat).rolling(26).sum()
        den = (dn + flat).rolling(26).sum()
        return num / den.replace(0, pd.NA) * 100

    def _turnover():
        if not shares or shares <= 0:
            return None
        return v / shares * 100

    safe("vol", lambda: v)
    safe("turnover", _turnover)
    safe("macd", _macd)
    safe("rsi", lambda: ta.rsi(c))
    safe("kdj", _kdj)
    safe("cci", lambda: ta.cci(h, l, c))
    safe("boll", _boll)
    safe("atr", lambda: ta.atr(h, l, c))
    safe("obv", lambda: ta.obv(c, v))
    safe("mfi", lambda: ta.mfi(h, l, c, v))
    safe("wr", lambda: ta.willr(h, l, c))
    safe("roc", lambda: ta.roc(c))
    safe("st", _st)
    safe("sar", _sar)
    safe("dmi", _dmi)
    safe("bias", _bias)
    safe("mtm", _mtm)
    safe("expma", _expma)
    safe("cmf", _cmf)
    safe("slowstoch", _slowstoch)
    safe("bbi", _bbi)
    safe("dma", _dma)
    safe("trix", _trix)
    safe("cr", _cr)
    safe("vr", _vr)
    return out
