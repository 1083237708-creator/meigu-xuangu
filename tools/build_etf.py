#!/usr/bin/env python3
"""ETF 专栏构建：全市场 ETF 清单 + 名称规则分类 + 腾讯行情 → <out>/etf.json。

两种模式（都由既有构建入口调用，不新造部署体系）：
  · 盘中（build_intraday.main 调用，with_details=False）：只刷新行情；
    <out> 已有 etf.json（日构建基底）时沿用其中的 spark/det，只更新
    价格字段，详情与迷你走势不丢。清单与分类每轮重拉（源失败自动
    落到下一级，见 app/etf_universe.fetch_etf_list）。
  · 日构建（build_site.main 调用，with_details=True）：行情 + 成交额
    Top 300 的近 60 日迷你走势 + 成交额 Top 30 的完整详情
    （复用 build_site._process_one，写 <out>/data/<代码>.json，
    与个股详情同格式同页面；PEAD/内部人/做空等不适用项不生成，
    模板按缺失口径呈现）。

行情：腾讯美股批量通道（qt.gtimg.cn，60 只/批、20 线程）——
2026-12-02 本机实测 5,806 只清单覆盖 5,789 只（99.7%）。
CLI：python3 tools/build_etf.py --out site [--details]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

BJ = ZoneInfo("Asia/Shanghai")
SPARK_TOP = 300      # 出近 60 日迷你走势的只数（按成交额）
DETAIL_TOP = 30      # 出完整详情的只数（按成交额）
SPARK_N = 62         # 迷你走势根数（近 60 个交易日 + 余量）


def _now_bj() -> str:
    return datetime.now(BJ).strftime("%Y-%m-%d %H:%M:%S 北京")


def _probe_suffix(ticker: str, exchange: str = "") -> str | None:
    """探测腾讯 K 线后缀：交易所映射优先，其余按 AM/OQ/N 轮换。

    直接调 _fetch_kline 探测（不写 get_bars 的 60 根缓存，
    免得详情构建只拿到 60 根日线）。
    """
    from app import data as data_mod
    from app.etf_universe import EXCHANGE_SUFFIX

    cand: list[str] = []
    suf = EXCHANGE_SUFFIX.get((exchange or "").strip().upper())
    if suf:
        cand.append(suf)
    for s in ("AM", "OQ", "N"):
        if s not in cand:
            cand.append(s)
    for s in cand:
        try:
            df = data_mod._fetch_kline(f"us{ticker}.{s}", 40)
            if df is not None and len(df) >= 30:
                return s
        except Exception:  # noqa: BLE001
            continue
    return None


def _spark_one(job):
    """worker：探测后缀并取近 60 日收盘 → (ticker, suffix, [close...])。"""
    ticker, exchange = job
    try:
        from app import data as data_mod

        suf = _probe_suffix(ticker, exchange)
        if not suf:
            return ticker, None, None
        df = data_mod._fetch_kline(f"us{ticker}.{suf}", SPARK_N)
        closes = [round(float(x), 4) for x in df["close"].tail(60)]
        return ticker, suf, closes if len(closes) >= 10 else None
    except Exception:  # noqa: BLE001
        return ticker, None, None


def _detail_one(job):
    """worker：把 ETF 临时注册进 BY_TICKER（etf=True），复用个股分析全套
    生成详情记录并写 data/<代码>.json。返回 (ticker, ok, err)。"""
    ticker, suffix, name_en, name_cn, sector, data_dir = job
    try:
        import build_site as bs
        from app import universe as uni_mod

        uni_mod.BY_TICKER[ticker] = {
            "ticker": ticker, "name_cn": name_cn or ticker,
            "name_en": name_en, "sector": sector,
            "tencent": f"us{ticker}.{suffix}", "etf": True,
        }
        _t, rec, err = bs._process_one(ticker)
        if rec is None:
            return ticker, False, err or "无记录"
        with open(os.path.join(data_dir, f"{ticker}.json"), "w",
                  encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, separators=(",", ":"))
        return ticker, True, ""
    except Exception as e:  # noqa: BLE001
        return ticker, False, str(e)[:120]


def build_etf_section(out_dir: str | Path, with_details: bool = False) -> dict | None:
    """构建 etf.json 并写入 out_dir。失败返回 None（调用方不中断主流程）。"""
    import build_intraday as bi
    from app.etf_universe import CN_NAMES, classify, fetch_etf_list

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    lst, source_label = fetch_etf_list()
    if not lst:
        print("[etf] 清单源全部不可达，本轮跳过（保留基底 etf.json）", flush=True)
        return None
    info = {}
    for e in lst:
        cat, lev, lab = classify(e.get("name", ""))
        info[e["ticker"]] = {**e, "cat": cat, "lev": lev, "lab": lab}

    # 行情：腾讯批量（60/批）。复用 build_intraday.fetch_quotes 的解析，
    # 线程数放大走它内部实现的两倍并发等价路径——直接调用其批次函数。
    tickers = [e["ticker"] for e in lst]
    quotes = _fetch_quotes_wide(tickers)

    base_rows: dict[str, dict] = {}
    base_path = out_dir / "etf.json"
    if base_path.exists():
        try:
            with open(base_path, encoding="utf-8") as f:
                for r in json.load(f).get("rows", []):
                    base_rows[r["c"]] = r
        except Exception:  # noqa: BLE001
            base_rows = {}

    rows: list[dict] = []
    quoted = 0
    for t in tickers:
        e = info[t]
        tp = quotes.get(t)
        price = bi._f(tp[3]) if tp else None
        prev = bi._f(tp[4]) if tp else None
        base = base_rows.get(t, {})
        if price and prev:
            quoted += 1
            p, pct = price, (price / prev - 1) * 100
            vol = bi._f(tp[6])
            amt = bi._f(tp[37]) if len(tp) > 37 else None
            cn = CN_NAMES.get(t) or (tp[1] if len(tp) > 1 and tp[1] else "")
        else:  # 本轮没拉到 → 沿用基底价格（不冒充新价，generated_at 为基底轮次的页面会整体刷新；此处至少不丢行）
            p = base.get("p")
            pct = base.get("pct")
            vol = base.get("vol")
            amt = base.get("amt")
            cn = base.get("cn") or CN_NAMES.get(t) or ""
        row = {"c": t, "n": e.get("name", ""), "cn": cn,
               "cat": e["cat"], "lev": e["lev"], "lab": e["lab"],
               "p": round(p, 4) if p else None,
               "pct": round(pct, 2) if pct is not None else None,
               "vol": int(vol) if vol else None,
               "amt": int(amt) if amt else None}
        if base.get("spark"):
            row["spark"] = base["spark"]
        if base.get("det"):
            row["det"] = True
        rows.append(row)
    rows.sort(key=lambda r: -(r["amt"] or 0))

    spark_n = sum(1 for r in rows if r.get("spark"))
    det_n = sum(1 for r in rows if r.get("det"))
    if with_details:
        spark_n, det_n = _enrich_details(rows, info, out_dir)

    cats = {"plain": 0, "lev": 0, "inv": 0}
    for e in info.values():
        cats[e["cat"]] += 1
    payload = {
        "generated_at_bj": _now_bj(),
        "list_source": source_label,
        "list_count": len(lst),
        "quote_count": quoted,
        "cats": cats,
        "spark_count": spark_n,
        "detail_count": det_n,
        "caliber": "分类为名称规则口径：普通（宽基/行业/主题/债券/商品等）/"
                   "杠杆做多（Ultra/UltraPro/Bull/明示倍数>1 等）/"
                   "反向做空（Short/Inverse/Bear/UltraShort/明示负倍数 等），"
                   "倍数按名称解析与发行商惯例标注，非官方分类",
        "note": "ETF 专栏与个股 154 只精选池严格分开，ETF 不参与个股综合评分榜",
        "rows": rows,
    }
    with open(base_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
    print(f"[etf] 清单 {len(lst)} 只（{source_label[:24]}…），行情 {quoted} 只，"
          f"分类 普通{cats['plain']}/杠杆{cats['lev']}/反向{cats['inv']}，"
          f"spark {spark_n}，详情 {det_n}，耗时 {time.time() - t0:.0f}s",
          flush=True)
    return payload


def _fetch_quotes_wide(tickers: list[str]) -> dict:
    """腾讯批量行情：60 只/批、20 线程（build_intraday.fetch_quotes 是
    8 线程、为 154 只池调的；5,800 只量级下加宽并发）。"""
    import build_intraday as bi
    import requests as _rq

    batches = [tickers[i:i + 60] for i in range(0, len(tickers), 60)]

    def one(batch):
        try:
            return bi._fetch_batch(_rq.Session(), batch)
        except Exception:  # noqa: BLE001
            return {}

    out: dict = {}
    with ThreadPoolExecutor(max_workers=20) as ex:
        for part in ex.map(one, batches):
            out.update(part)
    return out


def _enrich_details(rows: list[dict], info: dict, out_dir: Path) -> tuple[int, int]:
    """日构建增强：成交额 Top 300 补 spark、Top 30 生成详情。

    rows 已按成交额降序。先并行探测后缀+spark（Top 300），
    详情（Top 30）复用探到的后缀，探不到的在详情 worker 前再探一次。
    """
    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    by_t = {r["c"]: r for r in rows}
    top_spark = [r["c"] for r in rows[:SPARK_TOP] if r["p"]]
    suffix: dict[str, str] = {}
    spark_n = 0
    if top_spark:
        jobs = [(t, info[t].get("exchange", "")) for t in top_spark]
        with Pool(8) as pool:
            for t, suf, closes in pool.imap_unordered(_spark_one, jobs,
                                                      chunksize=4):
                if suf:
                    suffix[t] = suf
                if closes:
                    by_t[t]["spark"] = closes
                    spark_n += 1
        print(f"[etf] spark 完成 {spark_n}/{len(top_spark)}", flush=True)

    top_det = [r["c"] for r in rows[:DETAIL_TOP] if r["p"]]
    det_n = 0
    if top_det:
        jobs = []
        for t in top_det:
            suf = suffix.get(t) or _probe_suffix(t, info[t].get("exchange", ""))
            if not suf:
                print(f"[etf] {t} K线后缀探测失败，跳过详情", flush=True)
                continue
            e = info[t]
            r = by_t[t]
            jobs.append((t, suf, e.get("name", ""), r.get("cn") or "",
                         f"ETF · {e['lab']}", str(data_dir)))
        if jobs:
            with Pool(4) as pool:
                for t, ok, err in pool.imap_unordered(_detail_one, jobs,
                                                      chunksize=1):
                    if ok:
                        by_t[t]["det"] = True
                        det_n += 1
                    else:
                        print(f"[etf] {t} 详情失败：{err}", flush=True)
        print(f"[etf] 详情完成 {det_n}/{len(top_det)}", flush=True)
    return spark_n, det_n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "site"))
    ap.add_argument("--details", action="store_true",
                    help="日构建模式：补 spark + Top 30 详情")
    args = ap.parse_args()
    payload = build_etf_section(args.out, with_details=args.details)
    if payload is None:
        raise SystemExit(1)
    print(f"[done] etf.json → {os.path.join(args.out, 'etf.json')}", flush=True)


if __name__ == "__main__":
    main()
