"""分钟线数据层（多周期分时）：Yahoo v8 chart 路线，纯 stdlib + requests。

数据源实测（2026-12-02，本机出口）：
- 腾讯 fqkline 的 m1/m5/m30/m60 对美股只返回 1 根「日期粒度」的日线行，
  minute/query 只给收盘一个点 —— 都不是真分钟数据，弃用（严禁用日线冒充分钟线）。
- Nasdaq chart API 本机可用（当日 1 分钟收盘价线，含盘前盘后），但无 OHLC/量，
  算不了 VWAP/ORB，只作记录、未启用。
- Yahoo v8 chart（query1/query2 双入口）：本机实测可用，1m(range=1d,
  含盘前盘后约 800+ 根）/ 5m(range=5d）原生 OHLCV 齐全。**与 app/data.py
  记录的「Yahoo 本机不可达」旧结论不同**——旧结论针对日线 quote/fqkline
  路线与当时的出口状态；本模块每次调用失败即判空缺失，Actions 出口若
  不可达同样自动降级，不编造。
周期口径：1m / 5m 为 Yahoo 原生；15m / 30m / 60m 由 5m 按美东时钟
重采样合成，数据里标注 resampled_from="5m"，不冒充原生抓取。
VWAP / ORB 一律常规时段（09:30–16:00 ET）口径，标注在 tf_note 中。
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, time as dtime

import requests

try:
    from zoneinfo import ZoneInfo

    ET = ZoneInfo("America/New_York")
except Exception:  # noqa: BLE001
    from datetime import timezone

    ET = timezone.utc

_HOSTS = ["https://query1.finance.yahoo.com", "https://query2.finance.yahoo.com"]
_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
_REG_OPEN, _REG_CLOSE = dtime(9, 30), dtime(16, 0)

TF_NOTE = ("分钟线源：Yahoo v8 chart（1m/5m 原生 OHLCV；15m/30m/60m 由 5m "
           "按美东时钟重采样，标注 resampled_from=5m）；VWAP 与开盘区间 ORB "
           "为常规时段（09:30–16:00 ET）口径；腾讯分钟端点对美股只回日线"
           "粒度，已实测弃用。")


def yahoo_symbol(ticker: str) -> str:
    return ticker.replace(".", "-")


def fetch_chart(ticker: str, interval: str, range_: str,
                prepost: bool = True, timeout: int = 20) -> list[dict] | None:
    """拉 Yahoo 分钟 bar：[{ts,o,h,l,c,v}]（ts=epoch 秒，升序）。失败返回 None。"""
    sym = yahoo_symbol(ticker)
    params = {"interval": interval, "range": range_,
              "includePrePost": "true" if prepost else "false"}
    for host in _HOSTS:
        for attempt in range(2):
            try:
                r = requests.get(f"{host}/v8/finance/chart/{sym}",
                                 params=params, headers=_HEADERS, timeout=timeout)
                if r.status_code != 200:
                    raise RuntimeError(f"HTTP {r.status_code}")
                res = (r.json().get("chart") or {}).get("result") or []
                if not res:
                    raise RuntimeError("空 result")
                node = res[0]
                ts_list = node.get("timestamp") or []
                q = ((node.get("indicators") or {}).get("quote") or [{}])[0]
                opens, highs = q.get("open") or [], q.get("high") or []
                lows, closes = q.get("low") or [], q.get("close") or []
                vols = q.get("volume") or []
                bars = []
                for i, ts in enumerate(ts_list):
                    c = closes[i] if i < len(closes) else None
                    if c is None:
                        continue
                    bars.append({
                        "ts": int(ts),
                        "o": float(opens[i]) if i < len(opens) and opens[i] is not None else float(c),
                        "h": float(highs[i]) if i < len(highs) and highs[i] is not None else float(c),
                        "l": float(lows[i]) if i < len(lows) and lows[i] is not None else float(c),
                        "c": float(c),
                        "v": float(vols[i]) if i < len(vols) and vols[i] is not None else 0.0,
                    })
                if bars:
                    return bars
                # 响应成功但零 bar（如 Yahoo 1m 偶发空响应）：不立即判缺失，
                # 抛错走重试路径（双 host × 2 次），全部为空才返回 None
                raise RuntimeError("空 bars")
            except Exception:  # noqa: BLE001
                time.sleep(0.5 * (attempt + 1))
    return None


def fetch_many(jobs: list[tuple[str, str, str]], workers: int = 12,
               deadline_s: float | None = None, timeout: int = 20) -> dict:
    """批量拉取：jobs=[(ticker, interval, range_)] → {(ticker, interval): bars|None}。

    deadline_s：整体时间预算（秒）。Yahoo 限流/变慢时若无上限，308 个任务
    ×（双 host × 2 次 × 20s 超时）足以拖过快照工作流的 20 分钟时限、整班
    无产出（2026-12-02 盘中快照长时间停更的教训）。到预算即停：未完成的
    任务记 None（上层按缺失降级），已拿到的照常返回，保证整班能发布。
    """
    def one(job):
        t, iv, rg = job
        return (t, iv), fetch_chart(t, iv, rg, timeout=timeout)
    out: dict = {}
    ex = ThreadPoolExecutor(max_workers=workers)
    try:
        futs = {ex.submit(one, job): job for job in jobs}
        try:
            for f in as_completed(futs, timeout=deadline_s):
                key, bars = f.result()
                out[key] = bars
        except TimeoutError:
            pass  # 到预算：未完成任务在下面统一记 None
        for f, job in futs.items():
            if not f.done():
                f.cancel()
                out.setdefault((job[0], job[1]), None)
    finally:
        ex.shutdown(wait=False, cancel_futures=True)
    return out


# ---------------- 纯计算工具（无 pandas 依赖） ----------------

def _et(ts: int) -> datetime:
    return datetime.fromtimestamp(ts, ET)


def resample(bars: list[dict], minutes: int) -> list[dict]:
    """按美东时钟把细周期 bar 重采样到 minutes 周期（桶界对齐整点）。"""
    if minutes <= 1:
        return list(bars)
    out: list[dict] = []
    cur: dict | None = None
    cur_key = None
    for b in bars:
        dt = _et(b["ts"])
        key = (dt.date(), dt.hour, dt.minute // minutes)
        if cur is None or key != cur_key:
            if cur is not None:
                out.append(cur)
            cur = {"ts": b["ts"], "o": b["o"], "h": b["h"], "l": b["l"],
                   "c": b["c"], "v": b["v"]}
            cur_key = key
        else:
            cur["h"] = max(cur["h"], b["h"])
            cur["l"] = min(cur["l"], b["l"])
            cur["c"] = b["c"]
            cur["v"] += b["v"]
    if cur is not None:
        out.append(cur)
    return out


def ema(values: list[float], n: int) -> list[float]:
    if not values:
        return []
    k = 2 / (n + 1)
    out = [values[0]]
    for v in values[1:]:
        out.append(v * k + out[-1] * (1 - k))
    return out


def trend_dir(closes: list[float]) -> int | None:
    """EMA9/21 方向：1 多 / -1 空 / None 数据不足（<25 根）。"""
    if len(closes) < 25:
        return None
    e9, e21 = ema(closes, 9)[-1], ema(closes, 21)[-1]
    if e9 > e21:
        return 1
    if e9 < e21:
        return -1
    return 0


def rsi_last(closes: list[float], n: int = 14) -> float | None:
    """Wilder RSI 最新值。"""
    if len(closes) < n + 2:
        return None
    gains, losses = [], []
    for i in range(1, len(closes)):
        d = closes[i] - closes[i - 1]
        gains.append(max(d, 0.0))
        losses.append(max(-d, 0.0))
    ag = sum(gains[:n]) / n
    al = sum(losses[:n]) / n
    for i in range(n, len(gains)):
        ag = (ag * (n - 1) + gains[i]) / n
        al = (al * (n - 1) + losses[i]) / n
    if al == 0:
        return 100.0
    return round(100 - 100 / (1 + ag / al), 1)


def _regular(bars: list[dict], day=None) -> list[dict]:
    """筛常规时段 bar（09:30–16:00 ET）；day 给定则只取该 ET 日期。"""
    out = []
    for b in bars:
        dt = _et(b["ts"])
        if day is not None and dt.date() != day:
            continue
        if _REG_OPEN <= dt.time() < _REG_CLOSE or dt.time() == _REG_CLOSE:
            out.append(b)
    return out


def session_vwap(bars: list[dict]) -> float | None:
    """最新交易日常规时段 VWAP（典型价×量累计）。bars 为任一周期（同日口径一致）。"""
    if not bars:
        return None
    last_day = _et(bars[-1]["ts"]).date()
    reg = _regular(bars, day=last_day)
    if not reg:
        return None
    pv = sum(((b["h"] + b["l"] + b["c"]) / 3) * b["v"] for b in reg)
    vv = sum(b["v"] for b in reg)
    return pv / vv if vv > 0 else None


def orb_status(bars5: list[dict], price: float, now_et: datetime) -> dict:
    """开盘区间（ORB）：常规时段前 15/30 分钟高低点（以 5m bar 计）+ 突破状态。

    状态：盘前=时段外（盘前未开盘）；OR30 尚未形成完（<10:00 ET 且数据未满
    6 根）=形成中；现价 > OR30 高=上破；< OR30 低=下破；其余=区间内。
    盘后/夜盘以当日收盘判定并标注「收盘后判定」。
    """
    out = {"h15": None, "l15": None, "h30": None, "l30": None,
           "status": "缺失", "note": ""}
    if not bars5:
        out["note"] = "5m 数据缺失"
        return out
    last_day = _et(bars5[-1]["ts"]).date()
    reg = _regular(bars5, day=last_day)
    if len(reg) < 3:
        out["status"] = "时段外"
        out["note"] = "当日常规时段数据不足（盘前或数据缺失）"
        return out
    first3, first6 = reg[:3], reg[:6]
    out["h15"] = round(max(b["h"] for b in first3), 2)
    out["l15"] = round(min(b["l"] for b in first3), 2)
    out["h30"] = round(max(b["h"] for b in first6), 2)
    out["l30"] = round(min(b["l"] for b in first6), 2)
    t_now = now_et.time()
    if now_et.date() == last_day and t_now < dtime(10, 0) and len(reg) < 6:
        out["status"] = "形成中"
        out["note"] = "OR30 尚未形成完（10:00 ET 后判定）"
    elif price > out["h30"]:
        out["status"] = "上破"
    elif price < out["l30"]:
        out["status"] = "下破"
    else:
        out["status"] = "区间内"
    if t_now >= dtime(16, 0) or now_et.date() != last_day:
        out["note"] = "收盘后判定（以当日收盘价对 OR30）"
    return out


def tf_signal(bars_by_tf: dict[str, list[dict] | None], price: float) -> dict:
    """单只多周期信号：各档趋势灯 + 现价相对各档 VWAP/EMA9 位置。

    bars_by_tf: {"1m": bars|None, "5m": ..., "15m": ..., "30m": ..., "60m": ...}
    VWAP 用该周期最新日常规时段 bar 计算（口径与周期无关、数值应一致附近）。
    """
    out: dict = {}
    for tf in ("1m", "5m", "15m", "30m", "60m"):
        bars = bars_by_tf.get(tf)
        if not bars or len(bars) < 5:
            out[tf] = None
            continue
        closes = [b["c"] for b in bars]
        d = trend_dir(closes)
        vw = session_vwap(bars)
        e9 = ema(closes, 9)[-1] if len(closes) >= 9 else None
        out[tf] = {
            "dir": d,
            "above_vwap": (price > vw) if vw else None,
            "vwap": round(vw, 2) if vw else None,
            "above_ema9": (price > e9) if e9 else None,
        }
    ups = sum(1 for tf in out.values() if tf and tf["dir"] == 1)
    dns = sum(1 for tf in out.values() if tf and tf["dir"] == -1)
    out["up_count"] = ups
    out["down_count"] = dns
    return out


def cross_up_recent(closes: list[float], within: int = 6) -> bool:
    """EMA9 在最近 within 根内上穿 EMA21（5m 转强判定）。"""
    if len(closes) < 30:
        return False
    e9, e21 = ema(closes, 9), ema(closes, 21)
    for i in range(max(1, len(closes) - within), len(closes)):
        if e9[i - 1] <= e21[i - 1] and e9[i] > e21[i]:
            return True
    return False


def trim_series(bars: list[dict], max_bars: int, regular_only: bool = False) -> dict:
    """图表用紧凑序列：{t:[HH:MM...], o,h,l,c,v}，价格 2 位小数。"""
    bs = _regular(bars) if regular_only else list(bars)
    bs = bs[-max_bars:]
    return {
        "t": [_et(b["ts"]).strftime("%m-%d %H:%M") for b in bs],
        "o": [round(b["o"], 2) for b in bs], "h": [round(b["h"], 2) for b in bs],
        "l": [round(b["l"], 2) for b in bs], "c": [round(b["c"], 2) for b in bs],
        "v": [int(b["v"]) for b in bs],
    }


# ---------------- ICT Killzones / Silver Bullet（公开口径，美东时间） ----------------
# 杀戮区（ICT 公开定义）：亚洲 20:00–00:00 / 伦敦 02:00–05:00 /
# 纽约上午 08:30–11:00 / 纽约下午 13:30–16:00（均为 ET）。
# Silver Bullet 窗口（ICT 公开定义）：03:00–04:00（伦敦）/ 10:00–11:00
# （纽约上午）/ 14:00–15:00（纽约下午）。
KILLZONES = [
    ("亚洲杀戮区", dtime(20, 0), dtime(0, 0)),
    ("伦敦杀戮区", dtime(2, 0), dtime(5, 0)),
    ("纽约上午杀戮区", dtime(8, 30), dtime(11, 0)),
    ("纽约下午杀戮区", dtime(13, 30), dtime(16, 0)),
]
SILVER_BULLETS = [
    ("伦敦 Silver Bullet", dtime(3, 0), dtime(4, 0)),
    ("纽约上午 Silver Bullet", dtime(10, 0), dtime(11, 0)),
    ("纽约下午 Silver Bullet", dtime(14, 0), dtime(15, 0)),
]


def _in_window(t: dtime, start: dtime, end: dtime) -> bool:
    if start <= end:
        return start <= t < end
    return t >= start or t < end  # 跨午夜（亚洲时段）


def killzone_of(ts: int) -> dict | None:
    """bar 时间戳（epoch）→ 所属杀戮区 {name, silver}，不在任何区返回 None。"""
    t = _et(ts).time()
    name = None
    for nm, s, e in KILLZONES:
        if _in_window(t, s, e):
            name = nm
            break
    if name is None:
        return None
    silver = None
    for nm, s, e in SILVER_BULLETS:
        if _in_window(t, s, e):
            silver = nm
            break
    return {"name": name, "silver": silver}


def minute_fvg(bars: list[dict], limit: int = 4) -> list[dict]:
    """最新交易日 5m FVG（ICT 三烛口径，同 app/fvg.py 日线逻辑）+
    杀戮区标注：在杀戮区内形成的未回补 FVG 才输出（分时信号用）。"""
    if not bars or len(bars) < 10:
        return []
    last_day = _et(bars[-1]["ts"]).date()
    day = [b for b in bars if _et(b["ts"]).date() == last_day]
    out = []
    for i in range(2, len(day)):
        kz = killzone_of(day[i - 1]["ts"])
        if kz is None:
            continue
        kind, top, bot = None, None, None
        if day[i]["l"] > day[i - 2]["h"]:
            kind, top, bot = "bull", day[i]["l"], day[i - 2]["h"]
        elif day[i]["h"] < day[i - 2]["l"]:
            kind, top, bot = "bear", day[i - 2]["l"], day[i]["h"]
        if kind is None:
            continue
        # 回补判定（形成之后的日内 bar）
        filled = False
        for j in range(i + 1, len(day)):
            if kind == "bull" and day[j]["l"] <= bot:
                filled = True
                break
            if kind == "bear" and day[j]["h"] >= top:
                filled = True
                break
        if filled:
            continue
        out.append({"type": kind, "top": round(top, 2), "bottom": round(bot, 2),
                    "time": _et(day[i - 1]["ts"]).strftime("%H:%M"),
                    "kz": kz["name"], "silver": kz["silver"]})
    return out[-limit:]
