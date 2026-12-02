"""盘中快照生成器：只拉行情、不做分析 → intraday.json。

腾讯美股批量行情（qt.gtimg.cn/q=us{TICKER}）拉股票池全部代码（约 130 只）。
字段口径（~分隔，实测 73 字段）：[1]名称 [3]现价 [4]昨收 [6]成交量(股)
[32]涨跌幅% [37]成交额(美元) [46]英文名；涨跌幅以现价/昨收自算为准。
产物 intraday.json：
  generated_at 生成时间（美东）/ mode 快照类型（live 盘中 / close 收盘）
  indices      SPY/QQQ/IWM/DIA/VIXY 现值与涨跌
  breadth      {total, up, down, flat} 池内涨跌家数
  surge_up / surge_down  强势/弱势家数（美股无涨跌停，以 ±5% 计）
  top_gainers  涨幅榜 Top 50 / top_losers 跌幅榜 Top 30
  top_amount   成交额榜 Top 50 / top_volume 成交量榜 Top 30
  每条：{c 代码, s 代码, n 名称, p 现价, pct 涨跌幅%, amount 成交额(美元),
         volume 成交量(股)}
数据护栏：解析到的股票 < MIN_COUNT（默认 80）只 → 报错退出、不写文件。
用法：python tools/build_intraday.py [--out site] [--min-count 80]
可被 build_site.py import：build_snapshot() 返回 dict，write_snapshot() 落盘。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime

import requests

try:
    from zoneinfo import ZoneInfo

    ET = ZoneInfo("America/New_York")
except Exception:  # noqa: BLE001
    from datetime import timezone

    ET = timezone.utc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.universe import BY_TICKER, INDEX_BAR, UNIVERSE  # noqa: E402

_HEADERS = {"Referer": "https://gu.qq.com/", "User-Agent": "Mozilla/5.0"}
BATCH = 60
MIN_COUNT = 80
SURGE_PCT = 5.0

QUOTE_NOTE = ("行情源：腾讯美股行情（qt.gtimg.cn），可能较交易所延迟约 15 分钟；"
              "美股无涨跌停制度，强势/弱势家数以单日 ±5% 计；"
              "成交额缺失时以现价×成交量近似。")


def _f(x) -> float | None:
    try:
        return float(x)
    except Exception:  # noqa: BLE001
        return None


def _fetch_batch(session: requests.Session, tickers: list[str]) -> dict[str, list[str]]:
    """拉一批腾讯美股行情，返回 {ticker: 字段列表}。"""
    url = "https://qt.gtimg.cn/q=" + ",".join("us" + t for t in tickers)
    last_err = None
    for _ in range(2):
        try:
            r = session.get(url, headers=_HEADERS, timeout=45)
            text = r.content.decode("gbk", errors="ignore")
            out: dict[str, list[str]] = {}
            for line in text.split(";"):
                line = line.strip()
                if not line.startswith("v_") or '="' not in line:
                    continue
                sym = line[2:line.index("=")]  # usAAPL
                body = line[line.index('="') + 2:].rstrip('"')
                parts = body.split("~")
                if len(parts) > 37:
                    out[sym[2:]] = parts
            return out
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(1)
    raise RuntimeError(f"批次拉取失败（{len(tickers)} 只）：{last_err}")


def fetch_quotes(tickers: list[str]) -> dict[str, list[str]]:
    from concurrent.futures import ThreadPoolExecutor

    batches = [tickers[i:i + BATCH] for i in range(0, len(tickers), BATCH)]

    def one(batch: list[str]):
        try:
            return _fetch_batch(requests.Session(), batch)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] {e}，该批跳过", flush=True)
            return {}

    all_q: dict[str, list[str]] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for part in ex.map(one, batches):
            all_q.update(part)
    return all_q


def build_snapshot() -> dict:
    """拉全池行情并组装快照 dict。解析数不足 MIN_COUNT 时抛 RuntimeError。"""
    tickers = [u["ticker"] for u in UNIVERSE]
    t0 = time.time()
    quotes = fetch_quotes(tickers)
    rows: list[dict] = []
    for t in tickers:
        p = quotes.get(t)
        if not p:
            continue
        price, prev = _f(p[3]), _f(p[4])
        if price is None or price <= 0 or not prev:
            continue
        pct = (price / prev - 1) * 100
        vol = _f(p[6])
        amt = _f(p[37])
        if amt is None and vol is not None:
            amt = price * vol
        u = BY_TICKER.get(t) or {}
        rows.append({
            "c": t, "s": t, "n": u.get("name_cn") or p[1], "p": round(price, 2),
            "pct": round(pct, 2),
            "amount": int(amt) if amt is not None else None,
            "volume": int(vol) if vol is not None else None,
        })
    if len(rows) < MIN_COUNT:
        raise RuntimeError(f"解析到 {len(rows)} 只 < {MIN_COUNT}，数据不足，放弃生成")
    up = sum(1 for r in rows if r["pct"] > 0)
    down = sum(1 for r in rows if r["pct"] < 0)
    by_t = {r["c"]: r for r in rows}
    indices = [{"code": t, "name": (BY_TICKER.get(t) or {}).get("name_cn", t),
                "close": by_t[t]["p"], "chg": by_t[t]["pct"]}
               for t in INDEX_BAR if t in by_t]
    by_pct = sorted(rows, key=lambda r: -r["pct"])
    snap = {
        "generated_at": datetime.now(ET).strftime("%Y-%m-%d %H:%M:%S ET"),
        "mode": "live",
        "indices": indices,
        "breadth": {"total": len(rows), "up": up, "down": down,
                    "flat": len(rows) - up - down},
        "surge_up": sum(1 for r in rows if r["pct"] >= SURGE_PCT),
        "surge_down": sum(1 for r in rows if r["pct"] <= -SURGE_PCT),
        "top_gainers": by_pct[:50],
        "top_losers": by_pct[-30:][::-1],
        "top_amount": sorted((r for r in rows if r["amount"] is not None),
                             key=lambda r: -r["amount"])[:50],
        "top_volume": sorted((r for r in rows if r["volume"] is not None),
                             key=lambda r: -r["volume"])[:30],
        "quote_note": QUOTE_NOTE,
    }
    print(f"[info] 快照完成：解析 {len(rows)} 只，涨 {up} / 跌 {down}，"
          f"强势 {snap['surge_up']} / 弱势 {snap['surge_down']}，"
          f"耗时 {time.time() - t0:.0f}s", flush=True)
    return snap


def write_snapshot(snap: dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(snap, f, ensure_ascii=False, separators=(",", ":"))


def main() -> None:
    global MIN_COUNT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "site"),
                    help="输出目录（写入 <out>/intraday.json）")
    ap.add_argument("--min-count", type=int, default=MIN_COUNT)
    args = ap.parse_args()
    MIN_COUNT = args.min_count
    path = os.path.join(args.out, "intraday.json")
    snap = build_snapshot()  # 数据不足会抛错 → 非零退出、不写文件
    write_snapshot(snap, path)
    print(f"[done] intraday.json → {path}", flush=True)


if __name__ == "__main__":
    main()
