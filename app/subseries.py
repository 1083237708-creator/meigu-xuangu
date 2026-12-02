"""指标副图序列：为详情页副图提供与 K 线同窗口的逐日指标序列。

口径与引擎指标状态（app/indicators.py）同源同参（同一 pandas_ta_classic）：
MACD(12,26,9)、RSI(14)、KDJ = stoch(14,3,3) 且 J = 3K − 2D、CCI(14)、
BOLL(20, 2σ)、ATR(14)、OBV、MFI(14)、威廉 %R(14)、ROC(10)、
Supertrend(10, 3.0)（与 app/us_indicators.supertrend_value 同参）。
单指标计算失败只缺该指标（None），不拖累整组。
"""
from __future__ import annotations


def compute_sub_series(df) -> dict:
    """df: date/open/close/high/low/volume → {key: Series 或 {子键: Series}}。"""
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
    return out
