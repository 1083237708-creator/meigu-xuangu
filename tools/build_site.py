"""静态站生成器（美股版）：跑 us-quant 引擎 → 生成静态站。

范围：app/universe.py 写死的美股龙头精选池（149 只个股 + SPY/QQQ/IWM/DIA/
VIXY 五个 ETF 代理，共 154 个标的），非全市场，页面与产物均注明。
产物：
  site/data/<TICKER>.json  每只一个独立文件（快照 + 130 日 K 线含 FVG 区间
                            标注、量价分布 POC/VAH/VAL 与斐波位叠加层、RVOL
                            量柱分档 + 综合评分/分项/共振/形态/策略/SMC 结构/
                            关键价位 + FVG 列表 + 量价分布/斐波与背离/枢轴/
                            AVWAP + 当日分时 tf 段（Yahoo 1m 常规时段价格线/
                            累计 VWAP 均价线/量，详情页分时图）；评分榜
                            Top 50 另有 insider 内部人交易汇总、
                            short 做空量占比、news 近 30 天 8-K 申报列表）
  site/index.json          搜索索引（代码/中英文名/评分/现价/涨跌幅）+
                            评分榜 Top 50 + 指数条（ETF 代理）数据
  site/market.json         市场层三件套（第二批）：市值热力图数据（腾讯市值）/
                            自研恐慌贪婪指数（5 因子 + 历史留存，线上文件
                            追加累积）/ 宏观条（FRED 优先、发布机构官方源
                            兜底）；另有个股 K 线内嵌 sub 指标副图序列
                            （app/subseries.py，与引擎同参同源）
  site/gex.json            GEX 期权墙总览（app/gex.py：CBOE 延迟链自算
                            Call/Put Wall、净 GEX、Gamma 翻转点；覆盖标的的
                            明细同时写回各自 data/<TICKER>.json 的 gex 段）
  site/index.html          搜索优先的手机单页站（模板 tools/site_index_template.html）
  site/intraday.json       盘中页的收盘快照（mode=close；盘中由 intraday-snapshot
                            工作流单独刷新，两边部署互不冲掉对方文件）
特色数据（app/special.py）：SEC EDGAR Form 4 近 30 天内部人买卖汇总、
FINRA Reg SHO 最近 5 个交易日做空成交量占比；只给 Top 50 算，拉不到标缺失。
指标台面（2026-12-03）：详情 JSON 的 inds 只含主流展示集（app/indicators.py
的 DISPLAY_ORDER，附人话说明），其余指标只参与评分，inds_hidden 记隐藏数，
页面如实注明；fib 段含扩展位/时间窗，fibchan 为斐波通道（自动锚定口径）。
多进程并行（进程数 = CPU 核数），单只失败跳过计数、不中断。
数据为当日收盘后静态快照，非实时行情（K 线源：腾讯美股前复权日线）。
用法：python tools/build_site.py [--out site] [--limit N] [--procs N]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys  # noqa: E402

sys.path.insert(0, ROOT)

try:
    from zoneinfo import ZoneInfo

    ET = ZoneInfo("America/New_York")
except Exception:  # noqa: BLE001
    from datetime import timezone

    ET = timezone.utc

CHART_DAYS = 130
SPECIAL_TOP_N = 50  # 特色数据（内部人/做空）只覆盖评分榜前 N 只（不含 ETF）

TF_NOTE_DAY = ("分钟线源：Yahoo v8 chart 1m 原生 OHLCV（常规时段 09:30–16:00 "
               "美东时间）；均价线 = 当日累计 VWAP（典型价 (H+L+C)/3 × 成交量"
               "累计，与本站 session_vwap 同口径）；盘前/盘后不在此图（延长"
               "时段价见盘中页）；腾讯分钟端点对美股只回日线粒度，已实测弃用。")


def _r2(x) -> float | None:
    try:
        return round(float(x), 2)
    except Exception:  # noqa: BLE001
        return None


def _pct(close_series, n: int) -> float | None:
    if len(close_series) <= n:
        return None
    return _r2((float(close_series.iloc[-1]) / float(close_series.iloc[-1 - n]) - 1) * 100)


def _build_chart(data_mod, ticker: str, fvg_zones: list[dict]) -> dict | None:
    df = data_mod.get_bars(ticker, count=CHART_DAYS + 80)
    if len(df) < 30:
        return None
    df = df.reset_index(drop=True)
    ma = {n: df["close"].rolling(n).mean() for n in (5, 10, 20, 60)}
    tail = df.tail(CHART_DAYS)
    idx = tail.index
    full_dates = [d.strftime("%Y-%m-%d") for d in tail["date"]]
    date_to_i = {d: i for i, d in enumerate(full_dates)}

    def arr(series):
        return [(_r2(series.loc[i]) if series.loc[i] == series.loc[i] else None) for i in idx]

    # FVG 标注：未/部分回补区间 → 图内起始下标（形成日 middle 烛）到图尾
    fvgz = []
    for z in fvg_zones:
        fvgz.append({"t": z["type"], "top": z["top"], "bottom": z["bottom"],
                     "from": date_to_i.get(z["date"], 0), "status": z["status"]})
    # RVOL（相对成交量）：当日量 / 此前 20 日均量（量柱分档着色用，≥2 倍异色）
    vol = df["volume"]
    base = vol.rolling(20).mean().shift(1)
    rvol = (vol / base).where(base > 0)
    # 指标副图序列（与图同 df 计算、按图窗口 tail 对齐；单指标失败缺失）
    sub = None
    try:
        from app.subseries import compute_sub_series

        shares = None
        try:
            from app.chips import shares_outstanding

            shares = shares_outstanding(ticker)
        except Exception:  # noqa: BLE001
            shares = None
        raw = compute_sub_series(df, shares=shares)

        def sarr(series):
            if series is None:
                return None
            return [(_r2(series.loc[i]) if series.loc[i] == series.loc[i]
                     else None) for i in idx]

        def sobv(series):
            if series is None:
                return None
            return [(int(series.loc[i]) if series.loc[i] == series.loc[i]
                     else None) for i in idx]

        sub = {}
        for key, val in raw.items():
            if val is None:
                sub[key] = None
            elif isinstance(val, dict):
                sub[key] = {kk: (sobv(vv) if key == "obv" else sarr(vv))
                            for kk, vv in val.items()}
            else:
                sub[key] = sobv(val) if key == "obv" else sarr(val)
    except Exception:  # noqa: BLE001
        sub = None
    return {
        "d": [d.strftime("%Y-%m-%d") for d in tail["date"]],
        "o": [_r2(x) for x in tail["open"]], "h": [_r2(x) for x in tail["high"]],
        "l": [_r2(x) for x in tail["low"]], "c": [_r2(x) for x in tail["close"]],
        "v": [int(x) for x in tail["volume"]],
        "rvol": [(_r2(rvol.loc[i]) if rvol.loc[i] == rvol.loc[i] else None) for i in idx],
        "ma5": arr(ma[5]), "ma10": arr(ma[10]), "ma20": arr(ma[20]), "ma60": arr(ma[60]),
        "fvgz": fvgz,
        "sub": sub,
    }


def _agg_chart(df, period: str, keep: int) -> dict | None:
    """日线聚合周/月线（日构建侧）：按 ISO 周 / 自然月分组，o=首开、
    h=最高、l=最低、c=末收、v=量和、d=组内最后交易日；MA5/10/20/60
    在聚合后收盘序列上滚动计算。数据不足（<8 根）返回 None（前端回退
    日线并标注）。"""
    try:
        import pandas as pd

        d = df.copy()
        if period == "W":
            key = d["date"].dt.strftime("%G-%V")
        else:
            key = d["date"].dt.strftime("%Y-%m")
        g = d.groupby(key, sort=True)
        agg = pd.DataFrame({
            "d": g["date"].last(), "o": g["open"].first(),
            "h": g["high"].max(), "l": g["low"].min(),
            "c": g["close"].last(), "v": g["volume"].sum(),
        }).tail(keep)
        if len(agg) < 8:
            return None
        out = {"d": [x.strftime("%Y-%m-%d") for x in agg["d"]],
               "o": [_r2(x) for x in agg["o"]],
               "h": [_r2(x) for x in agg["h"]],
               "l": [_r2(x) for x in agg["l"]],
               "c": [_r2(x) for x in agg["c"]],
               "v": [int(x) for x in agg["v"]]}
        for n in (5, 10, 20, 60):
            ma = agg["c"].rolling(n).mean()
            out[f"ma{n}"] = [(_r2(x) if x == x else None) for x in ma]
        return out
    except Exception:  # noqa: BLE001
        return None


def _build_agg_charts(data_mod, ticker: str):
    """周/月线 payload（详情页 K 线周期切换）：由 400 日日线聚合。"""
    try:
        df = data_mod.get_bars(ticker, count=400)
        if len(df) < 60:
            return None, None
        df = df.reset_index(drop=True)
        return _agg_chart(df, "W", 90), _agg_chart(df, "M", 36)
    except Exception:  # noqa: BLE001
        return None, None


def _display_inds(ind_list: list[dict]) -> list[dict]:
    """台面展示过滤：只输出 DISPLAY_ORDER 内的指标（附人话说明 h），
    其余指标只参与评分、不进详情 JSON（计数走 inds_hidden 如实注明）。"""
    from app.indicators import DISPLAY_ORDER, IND_HINTS

    by_key = {i["key"]: i for i in ind_list}
    out = []
    for k in DISPLAY_ORDER:
        i = by_key.get(k)
        if i:
            out.append({"n": i["name"], "f": i["family"], "d": i["dir"],
                        "txt": i["text"], "h": IND_HINTS.get(k, "")})
    return out


def _process_one(ticker: str):
    """worker：分析一只股票，返回 (ticker, record|None, err|None)。"""
    try:
        from app import data as data_mod
        from app.analyze import analyze

        r = analyze(ticker, count=400)
        disp_inds = _display_inds(r["indicators"]["list"])
        df = data_mod.get_bars(ticker, count=400)
        last = df.iloc[-1]
        st = r["structure"]
        ui = r["us_ind"]
        fvg = r["fvg"]
        rec = {
            "code": ticker, "name": r["name_cn"], "name_en": r["name_en"],
            "sector": r["sector"], "etf": r["etf"],
            "date": r["date"], "close": r["close"], "chg": r["change_pct"],
            "open": _r2(last["open"]), "high": _r2(last["high"]),
            "low": _r2(last["low"]), "vol": int(last["volume"]),
            "chg5": _pct(df["close"], 5), "chg20": _pct(df["close"], 20),
            "score": {"c": r["score"]["composite"], "p": r["score"]["pattern_score"],
                      "t": r["score"]["tech_score"], "st": r["score"]["structure_score"],
                      "lean": r["score"]["lean"], "action": r["score"]["action_ref"],
                      "risk": r["score"].get("risk_note", "")},
            "res": {"bull": r["resonance"]["bull"], "bear": r["resonance"]["bear"],
                    "neu": r["resonance"]["neutral"], "total": r["resonance"]["total"],
                    "text": r["resonance"]["text"], "voters": r["resonance"]["voters"]},
            "lvl": {"sup": r["levels"]["support"], "res": r["levels"]["resistance"],
                    "stop": r["levels"]["stop_ref"], "target": r["levels"]["target_ref"],
                    "rr": r["levels"]["risk_reward"],
                    "all_sup": r["levels"]["all_supports"],
                    "all_res": r["levels"]["all_resistances"]},
            "pats": [{"n": h["name"], "k": h["kind"], "d": h["dir"], "ago": h.get("ago", 0),
                      "g": h.get("group", "")}
                     for h in r["patterns"]["hits"]],
            "pat_bull": r["patterns"]["bullish"], "pat_bear": r["patterns"]["bearish"],
            "strats": r["strategies"]["hits"],
            "strat_details": [
                {"n": d["name"], "hit": d["hit"], "cal": d.get("caliber", "日线"),
                 "state": d.get("state", ""), "desc": d.get("desc", ""),
                 "logic": d.get("logic", ""),
                 "vals": " · ".join(f"{k} {v}" for k, v in
                                    (d.get("values") or {}).items()
                                    if v is not None)}
                for d in r["strategies"]["details"]],
            "smc": {"d": st["dir"], "score": st["score"], "state": st["state"],
                    "summary": st["summary"],
                    "event": st["event"], "sweep": st["sweep"], "zone": st["zone"],
                    "ema": st["ema"], "adx": st["adx"], "vwap": st["vwap"],
                    "obs": st["order_blocks"]},
            "vp": ui["vp"],
            "fib": ui["fib"],
            "fibchan": ui.get("fib_channel"),
            "div": ui["div"],
            "piv": ui["pivots"],
            "avwap": ui["avwap"],
            "rvol": ui["rvol"],
            "st_line": (ui["supertrend"] or {}).get("line"),
            "inds": disp_inds,
            "inds_hidden": len(r["indicators"]["list"]) - len(disp_inds),
            "fvg": {"list": fvg["list"], "counts": fvg["counts"],
                    "nearest_bull": ({k: fvg["nearest_bull"][k] for k in
                                      ("top", "bottom", "date", "status", "dist_pct")}
                                     if fvg["nearest_bull"] else None),
                    "nearest_bear": ({k: fvg["nearest_bear"][k] for k in
                                      ("top", "bottom", "date", "status", "dist_pct")}
                                     if fvg["nearest_bear"] else None)},
            "k": _build_chart(data_mod, ticker, fvg["zones"]),
        }
        # K 线周/月周期：由日线在构建侧聚合（前端日/周/月切换用）
        kw, km = _build_agg_charts(data_mod, ticker)
        if kw is not None:
            rec["kw"] = kw
        if km is not None:
            rec["km"] = km
        # 筹码峰（换手衰减成本分布，与 A 股 chips.py 同源算法）：股本取
        # 腾讯行情总市值÷现价推算；取不到 → available=False，页面回退量价分布
        try:
            from app.chips import chip_distribution

            rec["chips"] = chip_distribution(df, ticker)
        except Exception as e:  # noqa: BLE001
            rec["chips"] = {"available": False,
                            "note": f"筹码计算异常：{str(e)[:80]}"}
        if rec["k"] is not None:
            # 图表叠加层数据：量价分布线与斐波位（模板图层开关控制显隐）
            if ui["vp"]:
                rec["k"]["vp"] = {"poc": ui["vp"]["poc"], "vah": ui["vp"]["vah"],
                                  "val": ui["vp"]["val"]}
            if ui["fib"]:
                rec["k"]["fib"] = [lv for _pct, lv in ui["fib"]["levels"]
                                   if _pct in (23.6, 38.2, 50.0, 61.8, 78.6)]
        if rec["k"] is None:
            return ticker, None, "K线不足"
        return ticker, rec, None
    except Exception as e:  # noqa: BLE001
        return ticker, None, str(e)[:120]


def _insider_one(ticker: str):
    """worker：单只 SEC Form 4 汇总（异常吞掉返回缺失标注）。"""
    try:
        from app.special import insider_summary

        return ticker, insider_summary(ticker, days=30)
    except Exception as e:  # noqa: BLE001
        return ticker, {"available": False, "source": "SEC EDGAR Form 4",
                        "note": f"内部人数据异常（缺失）：{str(e)[:80]}"}


def _news_one(ticker: str):
    """worker：单只近 30 天 8-K 列表（详情页「新闻与公告」，异常吞掉标缺失）。"""
    try:
        from app.special import edgar_recent_8k

        return ticker, edgar_recent_8k(ticker, days=30, limit=8)
    except Exception as e:  # noqa: BLE001
        return ticker, {"available": False, "source": "SEC EDGAR 8-K",
                        "items": [],
                        "note": f"新闻数据异常（缺失）：{str(e)[:80]}"}


def _day_tf_payload(bars, generated_at: str) -> dict:
    """当日分时 payload（详情页分时图）：Yahoo 1m bar → 最新交易日常规时段
    （09:30–16:00 ET）的每分钟收盘价线 + 累计 VWAP 均价线 + 每分钟成交量。

    VWAP 口径与 app/intraday.py::session_vwap 一致：典型价 (H+L+C)/3 × 量
    累计 ÷ 量累计（Yahoo 分钟 bar 无成交额字段，只能用典型价口径，不冒充
    真实成交额 VWAP）。均价偏离现价过半视为单位口径异常、回落现价（仿
    A 股图表轮的 sanity 兜底），绝不画离谱线。数据不足如实标缺失。
    """
    from app import intraday as tfm

    if not bars:
        return {"available": False,
                "note": "分时数据缺失（Yahoo 分钟线未返回）"}
    last_day = tfm._et(bars[-1]["ts"]).date()
    reg = tfm._regular(bars, day=last_day)
    if len(reg) < 10:
        return {"available": False,
                "note": f"分时数据缺失（常规时段分钟线仅 {len(reg)} 根）"}
    t, c, a, v = [], [], [], []
    pv = vv = 0.0
    last_a = None
    for b in reg:
        pv += ((b["h"] + b["l"] + b["c"]) / 3) * b["v"]
        vv += b["v"]
        ai = pv / vv if vv > 0 else last_a
        if ai is None:
            ai = b["c"]
        if b["c"] > 0 and abs(ai / b["c"] - 1) > 0.5:
            ai = b["c"]  # 单位口径异常兜底（仿 A 股图表轮）
        last_a = ai
        t.append(tfm._et(b["ts"]).strftime("%H:%M"))
        c.append(round(b["c"], 2))
        a.append(round(ai, 2))
        v.append(int(b["v"]))
    return {"available": True, "date": last_day.isoformat(),
            "t": t, "c": c, "a": a, "v": v, "prev": None, "n": len(reg),
            "generated_at": generated_at, "note": TF_NOTE_DAY}


def _prev_close_for(data_mod, ticker: str, tf_date: str, rec: dict,
                    ref: float | None = None):
    """分时图昨收参考线：优先日线序列中 tf_date 的前一交易日收盘（腾讯
    日线文件缓存口径）；对不上时以详情里的涨跌幅反推，再不行返回 None
    （前端不画昨收线）。

    理智兜底：候选昨收与当日分时价位（ref）偏离 >35% 视为日线序列口径
    异常（如拆股未复权断层，实测 SMH 腾讯日线昨收 133.62 vs 当日价
    ~420），弃用——宁可不画昨收线，也不让错误参考线把图量程撑坏。"""
    def sane(p) -> bool:
        return p is not None and (not ref or abs(p / ref - 1) <= 0.35)

    prev = None
    try:
        df = data_mod.get_bars(ticker, count=60)
        dates = [d.strftime("%Y-%m-%d") for d in df["date"]]
        if tf_date in dates:
            i = dates.index(tf_date)
            if i >= 1:
                prev = _r2(df["close"].iloc[i - 1])
        elif dates and tf_date > dates[-1]:
            prev = _r2(df["close"].iloc[-1])
    except Exception:  # noqa: BLE001
        prev = None
    if not sane(prev):
        prev = None
        chg, close = rec.get("chg"), rec.get("close")
        if chg is not None and close:
            cand = _r2(close / (1 + chg / 100))
            if sane(cand):
                prev = cand
    return prev


def _build_index(data_mod, ticker: str, name: str) -> dict | None:
    df = data_mod.get_bars(ticker, count=60)
    if len(df) < 2:
        return None
    close, prev = float(df["close"].iloc[-1]), float(df["close"].iloc[-2])
    return {"code": ticker, "name": name, "close": _r2(close),
            "chg": _r2((close / prev - 1) * 100),
            "spark": [_r2(x) for x in df["close"].tail(30)]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "site"))
    ap.add_argument("--limit", type=int, default=0, help="只跑股票池前 N 只（子集验证用）")
    ap.add_argument("--procs", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--skip-gex", action="store_true",
                    help="跳过 GEX 期权墙步骤（子集验证加速用）")
    args = ap.parse_args()
    t0 = time.time()

    from app import data as data_mod
    from app.universe import BY_TICKER, INDEX_BAR, tickers

    codes = tickers()
    if args.limit:
        codes = codes[: args.limit]
    data_dir = os.path.join(args.out, "data")
    os.makedirs(data_dir, exist_ok=True)
    print(f"[info] 股票池 {len(codes)} 只，进程数 {args.procs}，开始分析…", flush=True)

    search_idx: list[dict] = []
    failed: list[str] = []
    done = 0
    with Pool(args.procs) as pool:
        for ticker, rec, err in pool.imap_unordered(_process_one, codes, chunksize=2):
            done += 1
            if rec is None:
                failed.append(ticker)
                print(f"[warn] {ticker} 失败跳过：{err}", flush=True)
                continue
            with open(os.path.join(data_dir, f"{ticker}.json"), "w",
                      encoding="utf-8") as f:
                json.dump(rec, f, ensure_ascii=False, separators=(",", ":"))
            search_idx.append({
                "c": ticker, "s": ticker, "n": rec["name"], "en": rec["name_en"],
                "sec": rec["sector"], "etf": rec["etf"],
                "p": rec["close"], "chg": rec["chg"], "vol": rec["vol"],
                "chg5": rec["chg5"], "chg20": rec["chg20"],
                "sc": rec["score"]["c"], "lean": rec["score"]["lean"],
            })
            if done % 40 == 0:
                el = time.time() - t0
                print(f"[info] {done}/{len(codes)}，成功 {len(search_idx)}，"
                      f"失败 {len(failed)}，已用 {el:.0f}s", flush=True)

    indices = []
    for t in INDEX_BAR:
        try:
            ix = _build_index(data_mod, t, BY_TICKER[t]["name_cn"])
            if ix:
                indices.append(ix)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] 指数代理 {t} 失败跳过：{e}", flush=True)

    # —— 特色数据：评分榜 Top 50（不含 ETF）补 SEC 内部人 + FINRA 做空 ——
    ranked = sorted((e for e in search_idx if not e["etf"]),
                    key=lambda x: -x["sc"])
    top_special = [e["c"] for e in ranked[:SPECIAL_TOP_N]]
    insider_ok = 0
    if top_special:
        try:
            with Pool(min(4, args.procs)) as pool:
                for ticker, ins in pool.imap_unordered(_insider_one, top_special):
                    p = os.path.join(data_dir, f"{ticker}.json")
                    with open(p, encoding="utf-8") as f:
                        rec = json.load(f)
                    rec["insider"] = ins
                    with open(p, "w", encoding="utf-8") as f:
                        json.dump(rec, f, ensure_ascii=False, separators=(",", ":"))
                    if ins.get("available"):
                        insider_ok += 1
            print(f"[info] SEC 内部人完成：Top {len(top_special)} 中 "
                  f"{insider_ok} 只可用", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] SEC 内部人步骤异常（不中断）：{str(e)[:120]}", flush=True)
    short_ok = 0
    if top_special:
        try:
            from app.special import finra_short_map

            smap = finra_short_map(top_special, avg_days=5)
            for ticker, sdata in smap.items():
                p = os.path.join(data_dir, f"{ticker}.json")
                with open(p, encoding="utf-8") as f:
                    rec = json.load(f)
                rec["short"] = sdata
                with open(p, "w", encoding="utf-8") as f:
                    json.dump(rec, f, ensure_ascii=False, separators=(",", ":"))
                short_ok += 1
            print(f"[info] FINRA 做空完成：{short_ok}/{len(top_special)} 只有数据",
                  flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] FINRA 做空步骤异常（不中断）：{str(e)[:120]}", flush=True)

    # —— 个股新闻：Top 50 补近 30 天 SEC 8-K 列表（公告口径） ——
    news_ok = 0
    if top_special:
        try:
            with Pool(min(4, args.procs)) as pool:
                for ticker, ndata in pool.imap_unordered(_news_one, top_special):
                    p = os.path.join(data_dir, f"{ticker}.json")
                    with open(p, encoding="utf-8") as f:
                        rec = json.load(f)
                    rec["news"] = ndata
                    # PEAD（财报后漂移）：用刚拿到的 8-K 列表在建站层补算
                    # 策略段的公告口径占位（app/strategies.py::pead_status）
                    try:
                        from app.strategies import pead_status

                        df_pead = data_mod.get_bars(ticker, count=400)
                        pead = pead_status(df_pead, ndata)
                        entry = {"n": pead["name"], "hit": pead["hit"],
                                 "cal": pead.get("caliber", "公告"),
                                 "state": pead.get("state", ""),
                                 "desc": pead.get("desc", ""),
                                 "vals": " · ".join(
                                     f"{k} {v}" for k, v in
                                     (pead.get("values") or {}).items()
                                     if v is not None)}
                        rec["strat_details"] = [
                            entry if d.get("n") == pead["name"] else d
                            for d in rec.get("strat_details", [])]
                        if pead["hit"] is True and pead["name"] not in rec["strats"]:
                            rec["strats"] = rec["strats"] + [pead["name"]]
                    except Exception as e:  # noqa: BLE001
                        print(f"[warn] {ticker} PEAD 补算失败（不中断）："
                              f"{str(e)[:80]}", flush=True)
                    with open(p, "w", encoding="utf-8") as f:
                        json.dump(rec, f, ensure_ascii=False, separators=(",", ":"))
                    if ndata.get("available"):
                        news_ok += 1
            print(f"[info] 个股新闻（8-K）完成：Top {len(top_special)} 中 "
                  f"{news_ok} 只可用", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] 个股新闻步骤异常（不中断）：{str(e)[:120]}", flush=True)

    # GEX 期权墙步骤在 main() 末尾（ETF 专栏会重写部分 data/<T>.json，
    # GEX 注入必须是最后一笔写，见末尾步骤）；此处先占位计数。
    gex_ok = 0

    top_ranked = [e["s"] for e in sorted(search_idx, key=lambda x: -x["sc"])[:50]]
    trade_date = ""
    if search_idx:
        sample = os.path.join(data_dir, f"{search_idx[0]['c']}.json")
        with open(sample, encoding="utf-8") as f:
            trade_date = json.load(f).get("date", "")
    elapsed = time.time() - t0
    index = {
        "generated_at": datetime.now(ET).strftime("%Y-%m-%d %H:%M ET"),
        "trade_date": trade_date,
        "indices": indices,
        "top": top_ranked,
        "search": sorted(search_idx, key=lambda x: x["c"]),
        "stats": {"total": len(codes), "ok": len(search_idx), "failed": failed,
                  "elapsed_s": round(elapsed, 1),
                  "per_stock_s": round(elapsed / max(len(codes), 1), 3),
                  "special_top_n": SPECIAL_TOP_N,
                  "insider_stocks": insider_ok, "short_stocks": short_ok,
                  "news_stocks": news_ok, "gex_stocks": gex_ok,
                  "tf_stocks": 0,
                  "pool_note": "美股龙头精选池（标普/纳指核心，149 只个股）+ 5 个 ETF 代理，共 154 个标的，非全市场"},
    }
    with open(os.path.join(args.out, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, separators=(",", ":"))
    # 防错检查（2026-12-11）：构建时校验搜索索引重复代码，写 guardrails.json
    try:
        from app.guardrails import PREREG as _PREREG, multiple_testing as _mt
        _codes = [e.get("s") or e.get("c") for e in search_idx]
        _dup = len(_codes) - len(set(_codes))
        with open(os.path.join(args.out, "guardrails.json"), "w", encoding="utf-8") as _f:
            json.dump({"generated_at": index.get("generated_at"), "trade_date": index.get("trade_date"),
                       "checks": [{"name": "搜索索引重复代码", "status": "fail" if _dup else "pass",
                                   "detail": f"{len(_codes)} 只，重复 {_dup}"},
                                  {"name": "多重检验提醒", "status": "warn", "detail": _mt(39)}],
                       "prereg": _PREREG}, _f, ensure_ascii=False)
        print(f"[info] guardrails.json 已生成（重复代码 {_dup}）", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[warn] guardrails.json 失败（不中断）：{str(e)[:100]}", flush=True)


    tpl = os.path.join(ROOT, "tools", "site_index_template.html")
    with open(tpl, encoding="utf-8") as f:
        html = f.read()
    with open(os.path.join(args.out, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)

    # —— 盘中页收盘快照：全量部署是整站替换，必须同时产出 intraday.json ——
    try:
        sys.path.insert(0, os.path.join(ROOT, "tools"))
        import build_intraday as bi

        snap = bi.build_snapshot()
        snap["mode"] = "close"
        bi.write_snapshot(snap, os.path.join(args.out, "intraday.json"))
        print("[info] intraday.json 收盘快照已生成（实时行情口径）", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[warn] intraday 收盘快照拉行情失败，改用 index 数据派生："
              f"{str(e)[:100]}", flush=True)
        rows = [{"c": x["c"], "s": x["s"], "n": x["n"], "p": x["p"],
                 "pct": x["chg"],
                 "amount": int(x["p"] * x["vol"]) if x.get("vol") else None,
                 "volume": x["vol"]} for x in search_idx]
        by_pct = sorted(rows, key=lambda r: -(r["pct"] or 0))
        from datetime import datetime as _dt

        snap = {
            "generated_at": index["generated_at"], "mode": "close",
            "generated_at_bj": _dt.now(bi.BJ).strftime("%Y-%m-%d %H:%M:%S 北京"),
            "session": bi.session_info(),
            "news": {"items": [], "note": "收盘派生快照未附新闻流（缺失），"
                                          "新闻见盘中快照与个股详情"},
            "tf": {}, "tf_series": {}, "tf_boards": {},
            "tf_note": "收盘派生快照未附分时数据（缺失），分时见盘中快照",
            "indices": [{"code": i["code"], "name": i["name"],
                         "close": i["close"], "chg": i["chg"]} for i in indices],
            "breadth": {"total": len(rows),
                        "up": sum(1 for r in rows if (r["pct"] or 0) > 0),
                        "down": sum(1 for r in rows if (r["pct"] or 0) < 0),
                        "flat": sum(1 for r in rows if (r["pct"] or 0) == 0)},
            "surge_up": sum(1 for r in rows if (r["pct"] or 0) >= 5),
            "surge_down": sum(1 for r in rows if (r["pct"] or 0) <= -5),
            "top_gainers": by_pct[:20], "top_losers": by_pct[-20:][::-1],
            "top_amount": sorted((r for r in rows if r["amount"]),
                                 key=lambda r: -r["amount"])[:50],
            "top_volume": sorted((r for r in rows if r["volume"]),
                                 key=lambda r: -r["volume"])[:30],
            "quotes": {x["c"]: [x["p"], x["chg"]] for x in search_idx},
            "quote_note": "派生口径收盘快照（K 线收盘价），盘中快照以 intraday 工作流为准",
        }
        with open(os.path.join(args.out, "intraday.json"), "w",
                  encoding="utf-8") as f:
            json.dump(snap, f, ensure_ascii=False, separators=(",", ":"))
        print("[info] intraday.json 收盘快照已生成（index 派生口径）", flush=True)

    # —— ETF 专栏（日构建）：清单+分类+行情+spark+Top30 详情 → etf.json ——
    try:
        sys.path.insert(0, os.path.join(ROOT, "tools"))
        import build_etf

        build_etf.build_etf_section(args.out, with_details=True)
    except Exception as e:  # noqa: BLE001
        print(f"[warn] ETF 专栏日构建失败（不影响个股站）：{str(e)[:120]}",
              flush=True)

    # —— 市场层三件套（第二批）→ market.json：市值热力图 / 自研恐慌贪婪
    #    （含历史留存）/ 宏观条。整段独立兜底，失败不拖累日构建。——
    try:
        from app import market as mkt

        all_tickers = [e["c"] for e in search_idx]
        caps = {}
        try:
            caps = mkt.market_caps(all_tickers)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] 市值拉取失败（热力图走成交额代理）：{str(e)[:100]}",
                  flush=True)
        hm_rows = []
        cap_ok = 0
        for e in search_idx:
            cap = (caps.get(e["c"]) or {}).get("cap")
            amt = (e["p"] * e["vol"] / 1e8) if e.get("vol") else None
            if cap:
                cap_ok += 1
            # 换手率（日构建口径）：总股本 = 总市值（亿美元）×1e8 ÷ 现价，
            # 换手率% = 当日成交量 ÷ 总股本 × 100；市值/量缺失不写字段
            if cap and e.get("vol") and e.get("p"):
                shares = cap * 1e8 / e["p"]
                if shares > 0:
                    e["to"] = round(e["vol"] / shares * 100, 2)
            hm_rows.append({"c": e["c"], "n": e["n"], "sec": e["sec"],
                            "etf": e["etf"], "chg": e["chg"], "cap": cap,
                            "size": cap if cap else amt,
                            "cap_ok": bool(cap)})
        # 换手率回写 index.json 的 search 条目（index.json 已先行写出，
        # 按代码对齐回填 to 字段，口径同盘中快照的 top_turnover）
        try:
            ipath0 = os.path.join(args.out, "index.json")
            if os.path.exists(ipath0):
                with open(ipath0, encoding="utf-8") as f:
                    idx0 = json.load(f)
                to_map = {e["c"]: e["to"] for e in search_idx
                          if e.get("to") is not None}
                for e in idx0.get("search", []):
                    if e.get("c") in to_map:
                        e["to"] = to_map[e["c"]]
                with open(ipath0, "w", encoding="utf-8") as f:
                    json.dump(idx0, f, ensure_ascii=False,
                              separators=(",", ":"))
                print(f"[info] 换手率回填 index.json：{len(to_map)} 只",
                      flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] 换手率回填失败（不中断）：{str(e)[:100]}",
                  flush=True)
        coverage = cap_ok / max(len(hm_rows), 1)
        heatmap = {
            "rows": hm_rows, "cap_coverage": round(coverage, 3),
            "size_note": ("块面积 ∝ 总市值（腾讯美股行情口径，亿美元）；"
                          "无市值标的以当日成交额代理"
                          if coverage >= 0.8 else
                          "市值覆盖不足，块面积 ∝ 当日成交额（价×量，亿美元）"),
            "sample_note": f"本站 {len(hm_rows)} 只精选池样本，非全市场"
                           "（Finviz 原版热力图为标普 500 全量）",
        }
        # 恐慌贪婪：池内日线走 workers 已预热的缓存；TLT 仅作股债因子输入
        bars_map: dict = {}
        for t in all_tickers + ["TLT"]:
            try:
                bars_map[t] = data_mod.get_bars(t, count=400)
            except Exception:  # noqa: BLE001
                pass
        from app.universe import ETF_TICKERS

        fg = mkt.fear_greed(bars_map, all_tickers, set(ETF_TICKERS))
        # 历史留存：拉线上现行 market.json 的 history 追加今日（同日不重复）
        history: list = []
        for src_url in ("https://1083237708-creator.github.io/meigu-xuangu/"
                        "market.json",):
            try:
                import requests as _rq

                rr = _rq.get(src_url, timeout=15,
                             headers={"User-Agent": "Mozilla/5.0"})
                if rr.status_code == 200:
                    history = ((rr.json().get("fear_greed") or {})
                               .get("history") or [])
                if history:
                    break
            except Exception:  # noqa: BLE001
                pass
        if not history:
            local_mj = os.path.join(args.out, "market.json")
            if os.path.exists(local_mj):
                try:
                    with open(local_mj, encoding="utf-8") as f:
                        history = ((json.load(f).get("fear_greed") or {})
                                   .get("history") or [])
                except Exception:  # noqa: BLE001
                    history = []
        if fg.get("score") is not None and trade_date:
            if not history or history[-1].get("d") != trade_date:
                history.append({"d": trade_date, "v": fg["score"]})
            history = history[-60:]
        fg["history"] = history
        macro = mkt.macro_strip()
        market_doc = {"generated_at": index["generated_at"],
                      "trade_date": trade_date, "heatmap": heatmap,
                      "fear_greed": fg, "macro": macro}
        with open(os.path.join(args.out, "market.json"), "w",
                  encoding="utf-8") as f:
            json.dump(market_doc, f, ensure_ascii=False,
                      separators=(",", ":"))
        print(f"[info] market.json 完成：热力图 {len(hm_rows)} 只"
              f"（市值覆盖 {coverage:.0%}）、恐慌贪婪 {fg.get('score')}、"
              f"宏观 {sum(1 for i in macro['items'] if i['available'])}/"
              f"{len(macro['items'])} 项可用", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[warn] market.json 构建失败（不影响个股站）：{str(e)[:150]}",
              flush=True)

    # —— 当日分时（详情页分时图）：Yahoo 1m 常规时段序列 + 累计 VWAP
    #    均价线，写回每只详情 JSON 的 tf 段。注入顺序约束同 GEX：必须排在
    #    ETF 专栏之后（ETF 会用 _process_one 重写部分详情 JSON）。整段
    #    独立兜底：Yahoo 不可达时逐只标缺失，不拖累日构建。——
    tf_ok = 0
    try:
        from app import intraday as tfm

        gen_at = datetime.now(ET).strftime("%Y-%m-%d %H:%M ET")
        tf_targets = [e["c"] for e in search_idx]
        # ETF 专栏 Top30 详情与个股同等对待：其代码不在精选池 search_idx
        # 里，从刚写出的 etf.json 取 det 名单一并注入当日分时（否则 ETF
        # 详情页分时恒缺失——本轮修复点之一）
        det_tf: list = []
        try:
            epath = os.path.join(args.out, "etf.json")
            if os.path.exists(epath):
                with open(epath, encoding="utf-8") as f:
                    edoc = json.load(f)
                pool_codes = set(tf_targets)
                det_tf = [r["c"] for r in edoc.get("rows", [])
                          if r.get("det") and r["c"] not in pool_codes]
        except Exception as e:  # noqa: BLE001
            print(f"[warn] ETF det 名单读取失败（分时注入跳过 ETF）："
                  f"{str(e)[:100]}", flush=True)
        det_tf_set = set(det_tf)
        tf_targets += det_tf
        jobs = [(t, "1m", "1d") for t in tf_targets]
        fetched_tf = tfm.fetch_many(jobs, workers=12, deadline_s=600,
                                    timeout=12)
        det_tf_ok = 0
        for t in tf_targets:
            p = os.path.join(data_dir, f"{t}.json")
            if not os.path.exists(p):
                continue
            with open(p, encoding="utf-8") as f:
                rec = json.load(f)
            payload = _day_tf_payload(fetched_tf.get((t, "1m")), gen_at)
            if payload.get("available"):
                payload["prev"] = _prev_close_for(
                    data_mod, t, payload["date"], rec,
                    ref=payload["c"][-1] if payload["c"] else None)
                if t in det_tf_set:
                    det_tf_ok += 1
                else:
                    tf_ok += 1
            rec["tf"] = payload
            with open(p, "w", encoding="utf-8") as f:
                json.dump(rec, f, ensure_ascii=False, separators=(",", ":"))
        # index.json 已先行写出，回填 stats.tf_stocks（同 GEX 的回填法）
        ipath = os.path.join(args.out, "index.json")
        if os.path.exists(ipath):
            with open(ipath, encoding="utf-8") as f:
                idx_doc = json.load(f)
            idx_doc.setdefault("stats", {})["tf_stocks"] = tf_ok
            with open(ipath, "w", encoding="utf-8") as f:
                json.dump(idx_doc, f, ensure_ascii=False,
                          separators=(",", ":"))
        print(f"[info] 当日分时注入完成：{tf_ok}/{len(search_idx)} 只可用"
              f"；ETF det {det_tf_ok}/{len(det_tf)} 只可用", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[warn] 当日分时步骤异常（不中断）：{str(e)[:150]}",
              flush=True)

    # —— GEX 期权墙（app/gex.py）：CBOE 延迟链自算 Call/Put Wall、净 GEX、
    #    Gamma 翻转点；写回覆盖标的的详情 JSON（rec["gex"]）并产出站点级
    #    gex.json 总览。必须排在 ETF 专栏之后：ETF 专栏会用 _process_one
    #    重写其 Top 详情 ETF 的 data/<T>.json（SPY/QQQ/IWM 在内），GEX 注入
    #    若排在前面会被覆盖（gex-verify 首验实测 SPY/QQQ/IWM 详情丢 gex）。
    #    整段独立兜底：CBOE 不可达时只记缺失，不拖累日构建。口径标注
    #    「CBOE 延迟数据 · 模型估算，非实时」随 payload 入库。——
    if not args.skip_gex:
        try:
            sys.path.insert(0, os.path.join(ROOT, "tools"))
            import build_gex as bg

            gex_res = bg.run()
            for ticker, payload in gex_res["payloads"].items():
                p = os.path.join(data_dir, f"{ticker}.json")
                if not os.path.exists(p):
                    continue
                with open(p, encoding="utf-8") as f:
                    rec = json.load(f)
                rec["gex"] = payload
                with open(p, "w", encoding="utf-8") as f:
                    json.dump(rec, f, ensure_ascii=False,
                              separators=(",", ":"))
                gex_ok += 1
            bg.write_gex_json(gex_res, args.out)
            # index.json 已先行写出，回填 stats.gex_stocks
            ipath = os.path.join(args.out, "index.json")
            if os.path.exists(ipath):
                with open(ipath, encoding="utf-8") as f:
                    idx_doc = json.load(f)
                idx_doc.setdefault("stats", {})["gex_stocks"] = gex_ok
                with open(ipath, "w", encoding="utf-8") as f:
                    json.dump(idx_doc, f, ensure_ascii=False,
                              separators=(",", ":"))
            print(f"[info] GEX 期权墙完成：覆盖 {gex_ok} 只"
                  f"（候选 {len(gex_res['overview']['covered']) + len(gex_res['overview']['missing'])}，"
                  f"缺失 {len(gex_res['overview']['missing'])}）", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] GEX 期权墙步骤异常（不中断）：{str(e)[:150]}",
                  flush=True)

    # —— 「论坛」栏（tools/build_forum.py，与踏平纳指工作台同口径）：
    # ARK 每日持仓+两日差分调仓 / SEC 13F 12 人季度持仓与增减 /
    # 多空·分析师（FINRA做空量+StockAnalysis空头余额/一致预期）/
    # StockTwits 热度。昨日 ARK 持仓与 13F 缓存取自线上上一版
    # forum.json；抓取失败保留上一版并标注。整段独立兜底，不拖累
    # 日构建；不进选股评分。——
    try:
        sys.path.insert(0, os.path.join(ROOT, "tools"))
        import build_forum as bf

        forum_doc = bf.run(args.out)
        ark_funds = (forum_doc.get("ark") or {}).get("funds", [])
        f13_people = (forum_doc.get("f13") or {}).get("people", [])
        print(f"[info] 论坛栏完成：ARK {len(ark_funds)} 只基金 / "
              f"13F {sum(1 for p in f13_people if p.get('status') == 'ok')}"
              f"/{len(f13_people)} 人 / 多空分析师 "
              f"{(forum_doc.get('sentiment') or {}).get('coveredShort')}"
              f"/{(forum_doc.get('sentiment') or {}).get('pool')} 只 / StockTwits "
              f"{len((forum_doc.get('stocktwits') or {}).get('rows', []))} 条"
              f"（errors={forum_doc.get('errors')}）", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[warn] 论坛栏步骤异常（不中断）：{str(e)[:150]}", flush=True)

    print(f"[done] 成功 {len(search_idx)}/{len(codes)}（失败 {len(failed)}），"
          f"耗时 {elapsed:.0f}s，单只均 {elapsed / max(len(codes), 1):.2f}s"
          f"（{args.procs} 进程墙钟）→ {args.out}", flush=True)


if __name__ == "__main__":
    main()
