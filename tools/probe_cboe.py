"""一次性探针：从当前出口（GitHub Actions）复核 CBOE 延迟期权链端点可达性。

背景：2026-12-03 本机曾可达 cdn.cboe.com 延迟期权端点；有第三方说法称
Cboe 自 2026-11-20 起封应用直连。本机出口现测：cdn.cboe.com 307 跳
cdn-api.cboe.com 后 403（Cloudflare 拦截页）。本探针在 Actions 出口重测，
结果写入 probe/cboe_probe_result.json 由工作流回提交仓库，作为 GEX 功能
是否开工的硬门槛证据。

测法：对 SPY、AAPL 两个样本，分别请求
  1) https://cdn.cboe.com/api/global/delayed_quotes/options/<SYM>.json（跟随跳转）
  2) https://cdn-api.cboe.com/api/global/delayed_quotes/options/<SYM>.json（直连）
记录状态码、最终 URL、Content-Type、JSON 是否可解析、options 条数、
首条合约字段名、gamma/open_interest/iv 是否存在、标的现价字段。
退出码：任一样本拿到可解析且含 options 的 JSON → 0，否则 1。
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request
import urllib.error
from datetime import datetime, timezone

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
HOSTS = [
    "https://cdn.cboe.com/api/global/delayed_quotes/options/{s}.json",
    "https://cdn-api.cboe.com/api/global/delayed_quotes/options/{s}.json",
]
SYMBOLS = ["SPY", "AAPL"]
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "probe", "cboe_probe_result.json")


def probe(url: str) -> dict:
    rec: dict = {"url": url}
    req = urllib.request.Request(url, headers={
        "User-Agent": UA,
        "Accept": "application/json,text/plain,*/*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.cboe.com/delayed_quotes/",
    })
    try:
        with urllib.request.urlopen(req, timeout=45) as r:
            body = r.read()
            rec["status"] = r.status
            rec["final_url"] = r.geturl()
            rec["content_type"] = r.headers.get("Content-Type", "")
            rec["bytes"] = len(body)
    except urllib.error.HTTPError as e:
        body = e.read() if hasattr(e, "read") else b""
        rec["status"] = e.code
        rec["final_url"] = e.geturl() if hasattr(e, "geturl") else url
        rec["content_type"] = (e.headers.get("Content-Type", "")
                               if e.headers else "")
        rec["bytes"] = len(body)
    except Exception as e:  # noqa: BLE001
        rec["status"] = None
        rec["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        rec["bytes"] = 0
        return rec
    try:
        doc = json.loads(body.decode("utf-8", "replace"))
    except Exception:  # noqa: BLE001
        rec["json_ok"] = False
        rec["body_head"] = body[:200].decode("utf-8", "replace")
        return rec
    rec["json_ok"] = True
    data = doc.get("data") or {}
    opts = data.get("options") or []
    rec["data_keys"] = sorted(data.keys())[:30]
    rec["options_count"] = len(opts)
    rec["symbol"] = data.get("symbol")
    rec["current_price"] = data.get("current_price")
    if opts:
        first = opts[0]
        rec["option_fields"] = sorted(first.keys())
        for f in ("gamma", "open_interest", "iv", "delta", "bid", "ask"):
            rec[f"has_{f}"] = f in first and first.get(f) is not None
        rec["sample_option"] = {k: first.get(k) for k in
                                ("option", "bid", "ask", "open_interest",
                                 "volume", "iv", "delta", "gamma")
                                if k in first}
    return rec


def main() -> int:
    result = {
        "probed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "runner": os.environ.get("RUNNER_OS", "local"),
        "attempts": [],
    }
    ok = False
    for sym in SYMBOLS:
        for tmpl in HOSTS:
            rec = probe(tmpl.format(s=sym))
            rec["symbol_requested"] = sym
            result["attempts"].append(rec)
            print(f"[probe] {sym} {rec['url']} -> status={rec.get('status')} "
                  f"json_ok={rec.get('json_ok')} "
                  f"options={rec.get('options_count')}", flush=True)
            if rec.get("json_ok") and (rec.get("options_count") or 0) > 0:
                ok = True
    result["reachable"] = ok
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print(f"[probe] reachable={ok} -> {OUT}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
