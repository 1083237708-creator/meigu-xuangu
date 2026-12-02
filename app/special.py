"""特色数据层：SEC Form 4 内部人交易汇总 + FINRA Reg SHO 做空量占比。

路线参考 ~/workspace/custom-skills/global-stock-data 技能的实测口径，本仓独立实现：
- SEC EDGAR：company_tickers.json 取 CIK → data.sec.gov/submissions 取近 30 天
  Form 4 列表 → 逐份解析 Archives 原始 XML 的非衍生品交易表。
  请求头必须带 SEC_CONTACT（SEC 硬性要求声明 User-Agent），速率自律 ≤5 次/秒。
  汇总只统计公开市场买入 P / 卖出 S（内部人自掏腰包的方向最有信息量），
  其余代码（授予 A / 行权 M / 扣税 F 等）只计笔数。修订版 4/A 跳过；
  申报人即发行人本人的 Form 4（issuerCik ≠ 本公司）跳过。
- FINRA Reg SHO：cdn.finra.org 每日全市场文件 CNMSshvol{YYYYMMDD}.txt
  （竖线分隔：日期|代码|空头量|空头豁免量|总量|市场），一次下载全市场，
  取最近 5 个可得交易日，对池内代码算最新日占比与 5 日量加权平均占比。
  注意口径：short volume 是当日卖出成交中被标记为空头的部分 ≠ 未平仓空头余额。
只给评分榜 Top 50 计算（建站层控制）；ETF 无内部人 Form 4，跳过。
任何一步失败返回 available=False + note，绝不编造。
"""
from __future__ import annotations

import json
import os
import time
import xml.etree.ElementTree as ET
from datetime import date, timedelta

import requests

SEC_CONTACT = "Wang Qilin 1083237708@qq.com"
_SEC_H = {"User-Agent": SEC_CONTACT, "Accept-Encoding": "gzip, deflate",
          "Host": "www.sec.gov"}
_SEC_H_DATA = {"User-Agent": SEC_CONTACT, "Accept-Encoding": "gzip, deflate",
               "Host": "data.sec.gov"}
_CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "cache")
os.makedirs(_CACHE_DIR, exist_ok=True)

_F4_LABELS = {"P": "公开市场买入", "S": "公开市场卖出", "A": "公司授予",
              "M": "期权行权转股", "F": "缴税扣股", "G": "赠与", "D": "卖回给公司",
              "C": "衍生品转换", "J": "其他", "L": "小额买入"}


def _sec_get(url: str, data_host: bool = False, timeout: int = 25) -> requests.Response:
    h = _SEC_H_DATA if data_host else _SEC_H
    r = requests.get(url, headers=h, timeout=timeout)
    r.raise_for_status()
    time.sleep(0.15)  # SEC 公平访问自律（≤10 次/秒）
    return r


_CIK_MAP: dict[str, str] | None = None


def cik_map() -> dict[str, str]:
    """ticker → 10 位 CIK（SEC company_tickers.json，文件缓存 24 小时）。"""
    global _CIK_MAP
    if _CIK_MAP is not None:
        return _CIK_MAP
    path = os.path.join(_CACHE_DIR, "sec_tickers.json")
    raw = None
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < 24 * 3600:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    else:
        raw = _sec_get("https://www.sec.gov/files/company_tickers.json").json()
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(raw, f)
        except Exception:  # noqa: BLE001
            pass
    _CIK_MAP = {row["ticker"].upper(): str(row["cik_str"]).zfill(10)
                for row in raw.values()}
    return _CIK_MAP


def _f(el, path: str):
    v = el.findtext(path) if el is not None else None
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def insider_summary(ticker: str, days: int = 30, max_filings: int = 12) -> dict:
    """近 days 天 Form 4 汇总（按申报日）。失败/无数据返回 available=False。"""
    out = {"available": False, "source": "SEC EDGAR Form 4", "days": days}
    try:
        cik = cik_map().get(ticker.upper())
        if not cik:
            out["note"] = "SEC 公司代码表无此 ticker（缺失）"
            return out
        sub = _sec_get(f"https://data.sec.gov/submissions/CIK{cik}.json",
                       data_host=True).json()
        out["company"] = sub.get("name", "")
        recent = (sub.get("filings") or {}).get("recent") or {}
        forms = recent.get("form") or []
        dates = recent.get("filingDate") or []
        accs = recent.get("accessionNumber") or []
        docs = recent.get("primaryDocument") or []
        since = (date.today() - timedelta(days=days)).isoformat()
        targets = []
        for i, form in enumerate(forms):
            if form == "4" and i < len(dates) and dates[i] >= since:
                doc = (docs[i] or "").rsplit("/", 1)[-1]
                if accs[i] and doc.lower().endswith(".xml"):
                    targets.append((dates[i], accs[i], doc))
        out["filings_in_window"] = len(targets)
        if not targets:
            out["available"] = True
            out["note"] = f"近 {days} 天无 Form 4 申报"
            out.update({"buy_trades": 0, "sell_trades": 0, "other_trades": 0,
                        "buy_shares": 0, "sell_shares": 0,
                        "buy_value": 0, "sell_value": 0, "net_value": 0,
                        "recent": [], "asof": None})
            return out
        buy_n = sell_n = other_n = 0
        buy_sh = sell_sh = buy_val = sell_val = 0.0
        recent_trades = []
        scanned = 0
        for filed, acc, doc in targets[:max_filings]:
            url = (f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/"
                   f"{acc.replace('-', '')}/{doc}")
            try:
                root = ET.fromstring(_sec_get(url).content)
            except Exception:  # noqa: BLE001
                continue
            scanned += 1
            issuer = (root.findtext("issuer/issuerCik") or "").strip()
            if not issuer.isdigit() or int(issuer) != int(cik):
                continue  # 该 CIK 在这份表里是申报人而非发行人
            owners = [(o.findtext("reportingOwnerId/rptOwnerName") or "").strip()
                      for o in root.findall("reportingOwner")]
            owner = " / ".join(o for o in owners if o)
            for t in root.findall("nonDerivativeTable/nonDerivativeTransaction"):
                code = (t.findtext("transactionCoding/transactionCode") or "").strip()
                shares = _f(t, "transactionAmounts/transactionShares/value")
                price = _f(t, "transactionAmounts/transactionPricePerShare/value")
                value = shares * price if shares is not None and price is not None else None
                if code == "P":
                    buy_n += 1
                    buy_sh += shares or 0
                    buy_val += value or 0
                elif code == "S":
                    sell_n += 1
                    sell_sh += shares or 0
                    sell_val += value or 0
                else:
                    other_n += 1
                if code in ("P", "S") and len(recent_trades) < 5:
                    recent_trades.append({
                        "date": t.findtext("transactionDate/value") or filed,
                        "owner": owner, "code": code,
                        "label": _F4_LABELS.get(code, code),
                        "shares": shares, "price": price,
                        "value": round(value, 2) if value is not None else None})
        out.update({
            "available": True, "filings_scanned": scanned,
            "buy_trades": buy_n, "sell_trades": sell_n, "other_trades": other_n,
            "buy_shares": int(buy_sh), "sell_shares": int(sell_sh),
            "buy_value": round(buy_val, 2), "sell_value": round(sell_val, 2),
            "net_value": round(buy_val - sell_val, 2),
            "recent": recent_trades,
            "asof": targets[0][0] if targets else None,
        })
        return out
    except Exception as e:  # noqa: BLE001
        out["note"] = f"SEC 拉取失败（缺失）：{str(e)[:100]}"
        return out


# ---------------- FINRA Reg SHO ----------------
def _finra_file(day: date) -> dict[str, tuple[float, float]] | None:
    """拉某日 CNMS 全市场空头量文件 → {symbol: (short, total)}；无文件返回 None。"""
    url = (f"https://cdn.finra.org/equity/regsho/daily/"
           f"CNMSshvol{day.strftime('%Y%m%d')}.txt")
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=40)
    if r.status_code != 200 or len(r.content) < 1000:
        return None
    out: dict[str, tuple[float, float]] = {}
    for line in r.text.splitlines()[1:]:
        p = line.split("|")
        if len(p) < 5:
            continue
        try:
            out[p[1].strip()] = (float(p[2]), float(p[4]))
        except ValueError:
            continue
    return out or None


def finra_short_map(tickers: list[str], avg_days: int = 5) -> dict[str, dict]:
    """最近 avg_days 个可得交易日的做空量占比：最新日 + 量加权平均。

    返回 {ticker: {available, date, short, total, ratio_pct, avg_ratio_pct,
    days_used, source}}；整源不可用时返回 {}（上层标缺失）。
    """
    want = {t.upper() for t in tickers}
    acc: dict[str, dict] = {}
    days_used = 0
    latest_date = None
    day = date.today()
    scanned = 0
    while days_used < avg_days and scanned < 12:
        day -= timedelta(days=1)
        scanned += 1
        if day.weekday() >= 5:
            continue
        try:
            rows = _finra_file(day)
        except Exception:  # noqa: BLE001
            rows = None
        if not rows:
            continue
        days_used += 1
        if latest_date is None:
            latest_date = day.isoformat()
        for t in want:
            if t in rows:
                s, tot = rows[t]
                a = acc.setdefault(t, {"short": 0.0, "total": 0.0,
                                       "latest": None})
                a["short"] += s
                a["total"] += tot
                if a["latest"] is None:
                    a["latest"] = {"date": day.isoformat(), "short": int(s),
                                   "total": int(tot),
                                   "ratio_pct": round(s / tot * 100, 2) if tot else None}
    out: dict[str, dict] = {}
    for t, a in acc.items():
        if a["latest"] is None:
            continue
        out[t] = {"available": True, "source": "FINRA Reg SHO 每日空头成交量",
                  "date": a["latest"]["date"], "short": a["latest"]["short"],
                  "total": a["latest"]["total"],
                  "ratio_pct": a["latest"]["ratio_pct"],
                  "avg_ratio_pct": round(a["short"] / a["total"] * 100, 2) if a["total"] else None,
                  "days_used": days_used}
    return out


# ---------------- SEC EDGAR 8-K（新闻与公告） ----------------

def _filing_url(cik: str, acc: str, doc: str) -> str:
    return (f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/"
            f"{acc.replace('-', '')}/{doc}")


def edgar_recent_8k(ticker: str, days: int = 30, limit: int = 8) -> dict:
    """单只近 days 天 8-K 列表（详情页「新闻与公告」个股部分，公告口径）。

    数据走 data.sec.gov/submissions 的 recent 表（一次请求），不逐份下载。
    返回 {available, source, items:[{date, form, title, items, url}], note?}。
    """
    out = {"available": False, "source": "SEC EDGAR 8-K", "items": []}
    try:
        cik = cik_map().get(ticker.upper())
        if not cik:
            out["note"] = "SEC 公司代码表无此 ticker（缺失）"
            return out
        sub = _sec_get(f"https://data.sec.gov/submissions/CIK{cik}.json",
                       data_host=True).json()
        recent = (sub.get("filings") or {}).get("recent") or {}
        forms = recent.get("form") or []
        dates = recent.get("filingDate") or []
        accs = recent.get("accessionNumber") or []
        docs = recent.get("primaryDocument") or []
        items_col = recent.get("items") or []
        since = (date.today() - timedelta(days=days)).isoformat()
        rows = []
        for i, form in enumerate(forms):
            if form != "8-K" or i >= len(dates) or dates[i] < since:
                continue
            items = items_col[i] if i < len(items_col) else ""
            title = "8-K 当期报告" + (f" · 事项 {items}" if items else "")
            rows.append({"date": dates[i], "form": "8-K", "title": title,
                         "items": items or "",
                         "url": _filing_url(cik, accs[i], docs[i])
                         if i < len(accs) and i < len(docs) else ""})
            if len(rows) >= limit:
                break
        out["available"] = True
        out["items"] = rows
        if not rows:
            out["note"] = f"近 {days} 天无 8-K 申报"
        return out
    except Exception as e:  # noqa: BLE001
        out["note"] = f"SEC 拉取失败（缺失）：{str(e)[:100]}"
        return out


def edgar_market_stream(tickers: list[str], count: int = 100) -> list[dict]:
    """全市场最新 8-K 实时流 → 只保留池内公司的条目（盘中页新闻流·公告）。

    走 browse-edgar getcurrent Atom（本机实测可达）。标题格式
    "8-K - COMPANY NAME (0001234567) (Filer)"，用 CIK 反查池内 ticker。
    返回 [{ticker, company, title, url, ts(epoch), time_et}]，失败返回 []。
    """
    import re
    import xml.etree.ElementTree as XET
    from datetime import datetime as _dt

    try:
        inv = {v: k for k, v in cik_map().items()}
        url = ("https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent"
               f"&type=8-K&company=&dateb=&owner=include&count={count}"
               "&output=atom")
        r = _sec_get(url)
        text = r.content.decode("utf-8", errors="ignore")
        if "<feed" not in text:
            return []
        root = XET.fromstring(text)
        ns = {"a": "http://www.w3.org/2005/Atom"}
        want = {t.upper() for t in tickers}
        out: list[dict] = []
        for e in root.findall("a:entry", ns):
            title = (e.findtext("a:title", "", ns) or "").strip()
            m = re.search(r"\((\d{6,10})\)", title)
            if not m:
                continue
            ticker = inv.get(m.group(1).zfill(10))
            if not ticker or ticker not in want:
                continue
            company = re.sub(r"^8-K(/A)?\s*-\s*", "", title)
            company = re.sub(r"\s*\(\d{6,10}\)\s*\(Filer\)\s*$", "", company)
            form = "8-K/A" if title.startswith("8-K/A") else "8-K"
            upd = e.findtext("a:updated", "", ns) or ""
            try:
                ts = _dt.fromisoformat(upd).timestamp()
            except Exception:  # noqa: BLE001
                ts = 0
            link_el = e.find("a:link", ns)
            out.append({"ticker": ticker, "company": company.strip(),
                        "title": f"{ticker} {form} 当期报告",
                        "url": link_el.get("href") if link_el is not None
                        else "",
                        "ts": ts})
        return out
    except Exception:  # noqa: BLE001
        return []
