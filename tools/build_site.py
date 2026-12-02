"""静态站生成器（美股版）：跑 us-quant 引擎 → 生成静态站。

范围：app/universe.py 写死的美股龙头精选池（149 只个股 + SPY/QQQ/IWM/DIA/
VIXY 五个 ETF 代理，共 154 个标的），非全市场，页面与产物均注明。
产物：
  site/data/<TICKER>.json  每只一个独立文件（快照 + 130 日 K 线含 FVG 区间
                            标注 + 综合评分/分项/共振/形态/战法/四论/关键价位
                            + FVG 列表；评分榜 Top 50 另有 insider 内部人
                            交易汇总、short 做空量占比、news 近 30 天 8-K
                            申报列表三段特色数据）
  site/index.json          搜索索引（代码/中英文名/评分/现价/涨跌幅）+
                            评分榜 Top 50 + 指数条（ETF 代理）数据
  site/index.html          搜索优先的手机单页站（模板 tools/site_index_template.html）
  site/intraday.json       盘中页的收盘快照（mode=close；盘中由 intraday-snapshot
                            工作流单独刷新，两边部署互不冲掉对方文件）
特色数据（app/special.py）：SEC EDGAR Form 4 近 30 天内部人买卖汇总、
FINRA Reg SHO 最近 5 个交易日做空成交量占比；只给 Top 50 算，拉不到标缺失。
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
    return {
        "d": [d.strftime("%m-%d") for d in tail["date"]],
        "o": [_r2(x) for x in tail["open"]], "h": [_r2(x) for x in tail["high"]],
        "l": [_r2(x) for x in tail["low"]], "c": [_r2(x) for x in tail["close"]],
        "v": [int(x) for x in tail["volume"]],
        "ma5": arr(ma[5]), "ma10": arr(ma[10]), "ma20": arr(ma[20]), "ma60": arr(ma[60]),
        "fvgz": fvgz,
    }


def _process_one(ticker: str):
    """worker：分析一只股票，返回 (ticker, record|None, err|None)。"""
    try:
        from app import data as data_mod
        from app.analyze import analyze

        r = analyze(ticker, count=400)
        df = data_mod.get_bars(ticker, count=400)
        last = df.iloc[-1]
        th = r["theories"]
        fvg = r["fvg"]
        rec = {
            "code": ticker, "name": r["name_cn"], "name_en": r["name_en"],
            "sector": r["sector"], "etf": r["etf"],
            "date": r["date"], "close": r["close"], "chg": r["change_pct"],
            "open": _r2(last["open"]), "high": _r2(last["high"]),
            "low": _r2(last["low"]), "vol": int(last["volume"]),
            "chg5": _pct(df["close"], 5), "chg20": _pct(df["close"], 20),
            "score": {"c": r["score"]["composite"], "p": r["score"]["pattern_score"],
                      "t": r["score"]["tech_score"], "th": r["score"]["theory_score"],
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
            "th": [
                {"k": "缠论", "d": th["chan"]["dir"], "txt": th["chan"].get("summary", ""),
                 "x": " · ".join(x for x in [
                     f"买卖点：{th['chan']['bsp']['type']}" if th["chan"].get("bsp") else "",
                     f"中枢 {th['chan']['zs']['zd']}~{th['chan']['zs']['zg']}" if th["chan"].get("zs") else ""] if x)},
                {"k": "江恩", "d": th["gann"]["dir"], "txt": th["gann"].get("summary", ""),
                 "x": " · ".join(x for x in [
                     f"下一变盘窗口约 {th['gann']['next_window_date']}" if th["gann"].get("next_window_date") else "",
                     f"九方图关键位 压力 {th['gann']['sq9_key_resistance']} / 支撑 {th['gann']['sq9_key_support']}"
                     if th["gann"].get("sq9_key_resistance") or th["gann"].get("sq9_key_support") else "",
                     f"八分法 50% 位 {th['gann']['mid_50pct']}" if th["gann"].get("mid_50pct") else ""] if x)},
                {"k": "道氏", "d": th["dow"]["dir"], "txt": th["dow"].get("summary", ""),
                 "x": " · ".join(x for x in [
                     f"结构：{th['dow']['state']}" if th["dow"].get("state") else "",
                     f"反转触发位 {th['dow']['reversal_price']}" if th["dow"].get("reversal_price") else ""] if x)},
                {"k": "波浪", "d": th["wave"]["dir"], "txt": th["wave"].get("label", "")},
            ],
            "inds": [{"n": i["name"], "f": i["family"], "d": i["dir"], "txt": i["text"]}
                     for i in r["indicators"]["list"]],
            "fvg": {"list": fvg["list"], "counts": fvg["counts"],
                    "nearest_bull": ({k: fvg["nearest_bull"][k] for k in
                                      ("top", "bottom", "date", "status", "dist_pct")}
                                     if fvg["nearest_bull"] else None),
                    "nearest_bear": ({k: fvg["nearest_bear"][k] for k in
                                      ("top", "bottom", "date", "status", "dist_pct")}
                                     if fvg["nearest_bear"] else None)},
            "k": _build_chart(data_mod, ticker, fvg["zones"]),
        }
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
                    with open(p, "w", encoding="utf-8") as f:
                        json.dump(rec, f, ensure_ascii=False, separators=(",", ":"))
                    if ndata.get("available"):
                        news_ok += 1
            print(f"[info] 个股新闻（8-K）完成：Top {len(top_special)} 中 "
                  f"{news_ok} 只可用", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] 个股新闻步骤异常（不中断）：{str(e)[:120]}", flush=True)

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
                  "news_stocks": news_ok,
                  "pool_note": "美股龙头精选池（标普/纳指核心，149 只个股）+ 5 个 ETF 代理，共 154 个标的，非全市场"},
    }
    with open(os.path.join(args.out, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, separators=(",", ":"))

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
            "indices": [{"code": i["code"], "name": i["name"],
                         "close": i["close"], "chg": i["chg"]} for i in indices],
            "breadth": {"total": len(rows),
                        "up": sum(1 for r in rows if (r["pct"] or 0) > 0),
                        "down": sum(1 for r in rows if (r["pct"] or 0) < 0),
                        "flat": sum(1 for r in rows if (r["pct"] or 0) == 0)},
            "surge_up": sum(1 for r in rows if (r["pct"] or 0) >= 5),
            "surge_down": sum(1 for r in rows if (r["pct"] or 0) <= -5),
            "top_gainers": by_pct[:50], "top_losers": by_pct[-30:][::-1],
            "top_amount": sorted((r for r in rows if r["amount"]),
                                 key=lambda r: -r["amount"])[:50],
            "top_volume": sorted((r for r in rows if r["volume"]),
                                 key=lambda r: -r["volume"])[:30],
            "quote_note": "派生口径收盘快照（K 线收盘价），盘中快照以 intraday 工作流为准",
        }
        with open(os.path.join(args.out, "intraday.json"), "w",
                  encoding="utf-8") as f:
            json.dump(snap, f, ensure_ascii=False, separators=(",", ":"))
        print("[info] intraday.json 收盘快照已生成（index 派生口径）", flush=True)

    print(f"[done] 成功 {len(search_idx)}/{len(codes)}（失败 {len(failed)}），"
          f"耗时 {elapsed:.0f}s，单只均 {elapsed / max(len(codes), 1):.2f}s"
          f"（{args.procs} 进程墙钟）→ {args.out}", flush=True)


if __name__ == "__main__":
    main()
