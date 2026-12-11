#!/usr/bin/env python3
"""「论坛」栏数据构建（与踏平纳指工作台 forum.ts 同口径，stdlib 移植）。

三块免费免登录公开源：
1. ARK 六只基金每日持仓 CSV（石头姐）——相邻两日股数差分重构调仓，
   申赎漂移用中位股数比过滤。昨日持仓取自线上上一版 forum.json
   （构建管线无持久状态，线上文件即状态存储）；首日无昨日快照时
   trades 为空并如实标注，次日构建起出真实差分。
2. SEC EDGAR 13F 12 位大佬——季末快照、申报滞后 45 天起；13F-NT
   跟随 otherManager 取明细（阿克曼→Pershing Square Inc.）；accession
   与线上上一版相同则复用缓存，不重复抓信息表。
3. StockTwits 热度榜 Top20——散户关注度，非持仓。
4. 多空/分析师（149 只个股池）——FINRA Reg SHO 做空量占比 +
   StockAnalysis 空头余额/占流通/回补天数与分析师一致预期；
   借券费率无免费源标缺失。口径见 build_sentiment 上方注释。

任一块抓取失败：保留线上上一版该块数据并标注 stale 日期；无上一版
则该块标 missing。绝不编造持仓/调仓。不进选股评分。
"""
import csv
import io
import json
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

SEC_UA = "Wang Qilin 1083237708@qq.com"
LIVE_FORUM = "https://1083237708-creator.github.io/meigu-xuangu/forum.json"

ARK_FUNDS = [
    ("ARKK", "ARK_INNOVATION_ETF_ARKK", "颠覆式创新"),
    ("ARKW", "ARK_NEXT_GENERATION_TECHNOLOGY_ETF_ARKW", "下一代互联网"),
    ("ARKQ", "ARK_AUTONOMOUS_TECH._&_ROBOTICS_ETF_ARKQ", "自动驾驶与机器人"),
    ("ARKG", "ARK_GENOMIC_REVOLUTION_ETF_ARKG", "基因革命"),
    ("ARKF", "ARK_FINTECH_INNOVATION_ETF_ARKF", "金融科技"),
    ("ARKX", "ARK_SPACE_EXPLORATION_&_INNOVATION_ETF_ARKX", "太空探索"),
]

F13_PEOPLE = [
    ("buffett", "巴菲特", "Warren Buffett", "Berkshire Hathaway", "1067983", "价值投资图腾，持仓最受关注"),
    ("ackman", "阿克曼", "Bill Ackman", "Pershing Square", "1336528", "激进派，极集中（十几只）"),
    ("druckenmiller", "德鲁肯米勒", "Stanley Druckenmiller", "Duquesne Family Office", "1536411", "宏观传奇，索罗斯前大将，调仓快"),
    ("tepper", "泰珀", "David Tepper", "Appaloosa", "1656456", "困境/宏观大手笔，重仓科技与中概"),
    ("dalio", "达里奥", "Ray Dalio", "Bridgewater", "1350694", "全球最大对冲基金创始人，全天候"),
    ("lilu", "李录", "Li Lu", "Himalaya Capital", "1709323", "芒格唯一外部托付人，极集中价值派"),
    ("klarman", "克拉曼", "Seth Klarman", "Baupost Group", "1061768", "安全边际教父，事件驱动"),
    ("loeb", "勒布", "Dan Loeb", "Third Point", "1040273", "激进派，公开信闻名"),
    ("soros", "索罗斯", "George Soros", "Soros Fund Management", "1029160", "量子基金创始人（现家族办公室）"),
    ("griffin", "格里芬", "Ken Griffin", "Citadel Advisors", "1423053", "最赚钱对冲基金之一，持仓海量（做市对冲混杂，参考价值打折）"),
    ("cohen", "科恩", "Steve Cohen", "Point72", "1603466", "选股派传奇，持仓海量"),
    ("gates", "盖茨", "Bill Gates", "Gates Foundation Trust", "1166559", "基金会信托，慢速集中（重仓伯克希尔）"),
]


def fetch_text(url, headers=None, timeout=30):
    req = urllib.request.Request(url, headers=headers or {"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def num(s):
    try:
        return float(re.sub(r"[$,%\s]", "", s or ""))
    except ValueError:
        return 0.0


# ---------------- ARK ----------------

def parse_ark_csv(text, fund):
    rows = [r for r in csv.reader(io.StringIO(text.lstrip("\ufeff"))) if any(c.strip() for c in r)]
    if len(rows) < 2:
        return None
    holdings, date = [], ""
    for c in rows[1:]:
        if len(c) < 8:
            continue
        d, _fund, company, ticker, cusip, shares, value, weight = c[:8]
        if not date and d:
            m = re.match(r"(\d{1,2})/(\d{1,2})/(\d{4})", d.strip())
            if m:
                date = f"{m.group(3)}-{int(m.group(1)):02d}-{int(m.group(2)):02d}"
        sh = num(shares)
        if sh <= 0:
            continue
        holdings.append({"ticker": ticker.strip(), "company": company.strip(),
                         "cusip": cusip.strip(), "shares": sh,
                         "value": num(value), "weight": num(weight)})
    if not date or not holdings:
        return None
    holdings.sort(key=lambda h: -h["weight"])
    return {"fund": fund, "date": date, "holdings": holdings}


def fetch_ark_one(spec):
    fund, fname, _label = spec
    try:
        text = fetch_text(
            f"https://assets.ark-funds.com/fund-documents/funds-etf-csv/{fname}_HOLDINGS.csv",
            timeout=20)
        return fund, parse_ark_csv(text, fund)
    except Exception:
        return fund, None


def diff_ark(cur, prev):
    key = lambda h: h["cusip"] or h["ticker"] or h["company"]
    prev_by = {key(h): h for h in prev["holdings"]}
    cur_keys = {key(h) for h in cur["holdings"]}
    ratios = sorted(h["shares"] / prev_by[key(h)]["shares"]
                    for h in cur["holdings"]
                    if key(h) in prev_by and prev_by[key(h)]["shares"] > 0)
    drift = ratios[len(ratios) // 2] if ratios else 1.0
    trades = []
    for h in cur["holdings"]:
        p = prev_by.get(key(h))
        if not p:
            trades.append({"ticker": h["ticker"], "company": h["company"], "kind": "new",
                           "sharesDelta": h["shares"], "sharesNow": h["shares"],
                           "weightNow": h["weight"], "weightPrev": 0})
            continue
        adj = h["shares"] - p["shares"] * drift
        if abs(adj) < max(1, p["shares"] * 0.005):
            continue
        trades.append({"ticker": h["ticker"], "company": h["company"],
                       "kind": "add" if adj > 0 else "trim",
                       "sharesDelta": round(h["shares"] - p["shares"]),
                       "sharesNow": h["shares"],
                       "weightNow": h["weight"], "weightPrev": p["weight"]})
    for p in prev["holdings"]:
        if key(p) in cur_keys:
            continue
        trades.append({"ticker": p["ticker"], "company": p["company"], "kind": "exit",
                       "sharesDelta": -p["shares"], "sharesNow": 0,
                       "weightNow": 0, "weightPrev": p["weight"]})
    trades.sort(key=lambda t: -abs(t["weightNow"] - t["weightPrev"]))
    return trades


def build_ark(prev_forum):
    prev_funds = {}
    if prev_forum:
        for f in (prev_forum.get("ark") or {}).get("funds", []):
            if f.get("holdings"):
                prev_funds[f["fund"]] = f
    with ThreadPoolExecutor(max_workers=6) as ex:
        results = dict(ex.map(fetch_ark_one, ARK_FUNDS))
    funds, failed = [], []
    for fund, _fname, label in ARK_FUNDS:
        day = results.get(fund)
        if not day:
            failed.append(fund)
            if fund in prev_funds:  # 抓取失败保留上一版并标注
                old = dict(prev_funds[fund])
                old["stale"] = True
                funds.append(old)
            continue
        prev = prev_funds.get(fund)
        if prev and prev.get("date") and prev["date"] < day["date"]:
            day["prevDate"] = prev["date"]
            day["trades"] = diff_ark(day, prev)
        elif prev and prev.get("date") == day["date"]:
            day["prevDate"] = prev.get("prevDate")
            day["trades"] = prev.get("trades", [])
        else:
            day["prevDate"] = None
            day["trades"] = []
        day["label"] = label
        day["stale"] = False
        funds.append(day)
    if not funds:
        raise RuntimeError("ARK 持仓文件全部抓取失败且无上一版")
    return {"funds": funds, "failed": failed,
            "note": "调仓记录由相邻两日持仓股数差分重构，已过滤基金申赎造成的整体漂移；"
                    "文件日期为美股交易日，ARKF/ARKX 文件可能滞后，如实标注。"}


# ---------------- SEC 13F ----------------

_sec_last = [0.0]


def sec_fetch(url, timeout=30):
    wait = _sec_last[0] + 0.16 - time.time()
    if wait > 0:
        time.sleep(wait)
    _sec_last[0] = time.time()
    return fetch_text(url, {"User-Agent": SEC_UA}, timeout)


def list_13f(cik):
    data = json.loads(sec_fetch(
        f"https://data.sec.gov/submissions/CIK{cik.zfill(10)}.json", 25))
    r = (data.get("filings") or {}).get("recent") or {}
    out = []
    for i, form in enumerate(r.get("form", [])):
        if not form.startswith("13F-"):
            continue
        out.append({"form": form,
                    "filingDate": r["filingDate"][i],
                    "reportDate": r["reportDate"][i],
                    "accession": r["accessionNumber"][i],
                    "primaryDocument": r["primaryDocument"][i]})
    return out


def archive_base(cik, accession):
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}"


def nt_other_manager(cik, f):
    doc = f["primaryDocument"].split("/")[-1] or "primary_doc.xml"
    xml = sec_fetch(f"{archive_base(cik, f['accession'])}/{doc}", 25)
    m = re.search(r"<otherManager>.*?<cik>(\d+)</cik>.*?<name>([^<]+)</name>", xml, re.S)
    if not m:
        return None
    return {"cik": str(int(m.group(1))), "name": m.group(2).strip()}


def xml_field(block, tag):
    m = re.search(rf"<(?:\w+:)?{tag}>([^<]*)</(?:\w+:)?{tag}>", block)
    s = m.group(1) if m else ""
    for a, b in [("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">"),
                 ("&quot;", '"'), ("&apos;", "'")]:
        s = s.replace(a, b)
    return s.strip()


def parse_info_table(xml):
    by_key = {}
    for block in re.findall(r"<(?:\w+:)?infoTable>.*?</(?:\w+:)?infoTable>", xml, re.S):
        cusip = xml_field(block, "cusip").upper()
        if not cusip:
            continue
        put_call = xml_field(block, "putCall") or None
        k = f"{cusip}|{put_call or ''}"
        if k in by_key:
            by_key[k]["value"] += num(xml_field(block, "value"))
            by_key[k]["shares"] += num(xml_field(block, "sshPrnamt"))
        else:
            by_key[k] = {"cusip": cusip, "name": xml_field(block, "nameOfIssuer"),
                         "value": num(xml_field(block, "value")),
                         "shares": num(xml_field(block, "sshPrnamt")),
                         "putCall": put_call}
    return list(by_key.values())


def fetch_positions(cik, f):
    base = archive_base(cik, f["accession"])
    index = json.loads(sec_fetch(f"{base}/index.json", 25))
    items = [it for it in (index.get("directory") or {}).get("item", [])
             if it["name"].lower().endswith(".xml") and it["name"] != "primary_doc.xml"]
    items.sort(key=lambda it: -int(it.get("size") or 0))
    if not items:
        raise RuntimeError("13F 信息表 XML 未找到")
    positions = parse_info_table(sec_fetch(f"{base}/{items[0]['name']}", 45))
    if not positions:
        raise RuntimeError("13F 信息表解析为空")
    return positions


def pick_quarters(filings):
    by_q = {}
    for f in filings:
        if f["form"].startswith("13F-HR") and f["reportDate"] and f["reportDate"] not in by_q:
            by_q[f["reportDate"]] = f
    quarters = sorted(by_q.values(), key=lambda f: f["reportDate"], reverse=True)
    latest_nt = next((f for f in filings if f["form"].startswith("13F-NT")), None)
    return (quarters[0] if quarters else None,
            quarters[1] if len(quarters) > 1 else None, latest_nt)


def build_result(person, cur, prev, cur_pos, prev_pos, note):
    raw_total = sum(p["value"] for p in cur_pos)
    scale = 1000 if 0 < raw_total < 100_000_000 else 1
    if scale != 1:
        for p in cur_pos:
            p["value"] *= scale
        for p in prev_pos or []:
            p["value"] *= scale
    total = raw_total * scale
    top = [{"cusip": p["cusip"], "ticker": None, "name": p["name"],
            "value": p["value"], "shares": p["shares"],
            "weight": p["value"] / total * 100 if total else 0,
            "putCall": p["putCall"]}
           for p in sorted(cur_pos, key=lambda p: -p["value"])[:15]]
    changes = []
    if prev_pos:
        key = lambda p: f"{p['cusip']}|{p['putCall'] or ''}"
        prev_by = {key(p): p for p in prev_pos}
        cur_keys = {key(p) for p in cur_pos}
        for p in cur_pos:
            q = prev_by.get(key(p))
            if not q:
                changes.append({"cusip": p["cusip"], "ticker": None, "name": p["name"],
                                "kind": "new", "sharesDelta": p["shares"],
                                "valueDelta": p["value"], "sharesNow": p["shares"],
                                "valueNow": p["value"], "putCall": p["putCall"]})
            elif p["shares"] != q["shares"]:
                changes.append({"cusip": p["cusip"], "ticker": None, "name": p["name"],
                                "kind": "add" if p["shares"] > q["shares"] else "trim",
                                "sharesDelta": p["shares"] - q["shares"],
                                "valueDelta": p["value"] - q["value"],
                                "sharesNow": p["shares"], "valueNow": p["value"],
                                "putCall": p["putCall"]})
        for q in prev_pos:
            if key(q) not in cur_keys:
                changes.append({"cusip": q["cusip"], "ticker": None, "name": q["name"],
                                "kind": "exit", "sharesDelta": -q["shares"],
                                "valueDelta": -q["value"], "sharesNow": 0,
                                "valueNow": 0, "putCall": q["putCall"]})
        changes.sort(key=lambda c: -abs(c["valueDelta"]))
    return {"personId": person[0], "accession": cur["accession"] or None,
            "status": "ok", "note": note,
            "reportDate": cur["reportDate"] or None,
            "filedDate": cur["filingDate"] or None,
            "prevReportDate": prev["reportDate"] if prev else None,
            "totalValue": total, "positions": len(cur_pos),
            "top": top, "changes": changes[:20], "changesTotal": len(changes)}


def empty_result(person, status, note):
    return {"personId": person[0], "accession": None, "status": status,
            "note": note, "reportDate": None, "filedDate": None,
            "prevReportDate": None, "totalValue": None, "positions": None,
            "top": [], "changes": [], "changesTotal": 0}


def fetch_13f_person_once(person, cached):
    cik = person[4]
    filings = list_13f(cik)
    cur, prev, latest_nt = pick_quarters(filings)
    if latest_nt and (not cur or latest_nt["reportDate"] > cur["reportDate"]):
        try:
            other = nt_other_manager(cik, latest_nt)
        except Exception:
            other = None
        if not other:
            r = empty_result(person, "nt-missing",
                             "本期为通知表（13F-NT），明细由关联主体申报，暂未取到")
            r["reportDate"] = latest_nt["reportDate"] or None
            r["filedDate"] = latest_nt["filingDate"] or None
            return r
        o_cur, o_prev, _ = pick_quarters(list_13f(other["cik"]))
        if not o_cur or o_cur["reportDate"] < latest_nt["reportDate"]:
            r = empty_result(person, "nt-missing",
                             f"本期为通知表（13F-NT），明细由关联主体 {other['name']} 申报，暂未取到")
            r["reportDate"] = latest_nt["reportDate"] or None
            r["filedDate"] = latest_nt["filingDate"] or None
            return r
        if cached and cached.get("status") == "ok" and cached.get("accession") == o_cur["accession"]:
            return cached
        cur_pos = fetch_positions(other["cik"], o_cur)
        try:
            prev_pos = fetch_positions(other["cik"], o_prev) if o_prev else None
        except Exception:
            prev_pos = None
        return build_result(person, o_cur, o_prev, cur_pos, prev_pos,
                            f"本期明细由关联主体 {other['name']} 申报（本人主体为通知表 13F-NT）")
    if not cur:
        return empty_result(person, "error", "EDGAR 未找到 13F 持仓申报")
    if cached and cached.get("status") == "ok" and cached.get("accession") == cur["accession"]:
        return cached
    cur_pos = fetch_positions(cik, cur)
    try:
        prev_pos = fetch_positions(cik, prev) if prev else None
    except Exception:
        prev_pos = None
    return build_result(person, cur, prev, cur_pos, prev_pos, None)


def fetch_13f_person(person, cached):
    try:
        r = fetch_13f_person_once(person, cached)
        if r["status"] != "error":
            return r
    except Exception as e:
        r = empty_result(person, "error", f"抓取失败：{e}")
    time.sleep(2)
    try:
        return fetch_13f_person_once(person, cached)
    except Exception as e:
        return empty_result(person, "error", f"抓取失败：{e}")


def map_cusips(cusips, cache):
    missing = [c for c in dict.fromkeys(cusips)
               if c not in cache and re.fullmatch(r"[0-9A-Z]{9}", c)]
    for i in range(0, min(len(missing), 140), 10):
        batch = missing[i:i + 10]
        try:
            req = urllib.request.Request(
                "https://api.openfigi.com/v3/mapping",
                data=json.dumps([{"idType": "ID_CUSIP", "idValue": c}
                                 for c in batch]).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode())
        except Exception:
            return
        for cusip, entry in zip(batch, data):
            entries = entry.get("data") or []
            pick = next((e for e in entries if e.get("exchCode") == "US" and e.get("ticker")),
                        next((e for e in entries if e.get("ticker")), None))
            cache[cusip] = (pick or {}).get("ticker") or ""
        time.sleep(0.35)


def build_13f(prev_forum):
    prev_people = {}
    cusip_cache = {}
    if prev_forum:
        for p in (prev_forum.get("f13") or {}).get("people", []):
            prev_people[p["personId"]] = p
        cusip_cache = dict((prev_forum.get("f13") or {}).get("cusipCache") or {})
    people = []
    for person in F13_PEOPLE:
        cached = prev_people.get(person[0])
        r = fetch_13f_person(person, cached)
        if r["status"] == "error" and cached and cached.get("status") == "ok":
            r = dict(cached)
            r["stale"] = True
        else:
            r["stale"] = False
        r.update({"nameCn": person[1], "nameEn": person[2],
                  "firm": person[3], "blurb": person[5]})
        people.append(r)
    cusips = [h["cusip"] for p in people for h in p["top"] + p["changes"]]
    map_cusips(cusips, cusip_cache)
    for p in people:
        for h in p["top"] + p["changes"]:
            h["ticker"] = cusip_cache.get(h["cusip"]) or None
    return {"people": people, "cusipCache": cusip_cache,
            "note": "为什么滞后这么久？SEC 规定 13F 在季末后 45 天内申报即可——"
                    "是制度性滞后，不是抓取慢：三季度末（9月30日）的持仓最晚 11 月中旬"
                    "才公开，看到时已是上个季末的快照、不是实时仓位。仅多头股票/期权，"
                    "不报空头（空头看多空·分析师栏）；季度增减为相邻两季股数差。"
                    "仅供研究，不跟单。"}


# ---------------- StockTwits ----------------

def build_stocktwits(prev_forum):
    try:
        text = fetch_text("https://api.stocktwits.com/api/2/trending/symbols.json",
                          {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}, 15)
        symbols = json.loads(text).get("symbols") or []
        rows = [{"rank": s.get("rank") if isinstance(s.get("rank"), int) else i + 1,
                 "symbol": s["symbol"], "title": s.get("title") or "",
                 "watchers": s.get("watchlist_count") or 0,
                 "score": s.get("trending_score") or 0}
                for i, s in enumerate(symbols) if s.get("symbol")][:20]
        if not rows:
            raise RuntimeError("StockTwits 热度榜返回为空")
        return {"rows": rows, "stale": False,
                "note": "StockTwits 散户讨论热度，是情绪/关注度，不是持仓。"}
    except Exception:
        prev = (prev_forum or {}).get("stocktwits")
        if prev and prev.get("rows"):
            prev = dict(prev)
            prev["stale"] = True
            return prev
        raise



# ---------------- 多空 / 分析师 ----------------
# 与工作台 forum.ts 第 4 节同口径（2026-12-11 实测）：
# - FINRA Reg SHO 每日空头量文件：最新日做空量占比 + 5 日均值
#   （当日卖出成交中标记为空头的比例 ≠ 未平仓空头余额）。
# - StockAnalysis 统计页：空头余额/上期/占总股本/占流通/回补天数 +
#   分析师平均目标价/空间/一致评级/人数。双周结算口径，页面不标
#   结算日、可能滞后一期——如实标注，不编造日期。
# - 借券费率无免费免key源，标缺失。Finnhub 分析师接口需密钥，
#   GitHub 构建管线读不到保险库，不接入。
# 不进选股评分。

BROWSER_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")


def _scaled(s):
    if not s:
        return None
    m = re.fullmatch(r"(-?[\d.]+)([KMBT])?", s.replace(",", ""), re.I)
    if not m:
        return None
    mult = {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}.get((m.group(2) or "").upper(), 1)
    return float(m.group(1)) * mult


def _html_text(html):
    html = re.sub(r"<script.*?</script>", " ", html, flags=re.S | re.I)
    html = re.sub(r"<style.*?</style>", " ", html, flags=re.S | re.I)
    html = re.sub(r"<[^>]+>", " ", html)
    for a, b in [("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">"),
                 ("&quot;", '"'), ("&#39;", "'"), ("&apos;", "'"), ("&nbsp;", " ")]:
        html = html.replace(a, b)
    return re.sub(r"\s+", " ", html)


def parse_sa_stats(html):
    t = _html_text(html)

    def grab(pat):
        m = re.search(pat, t)
        return m.group(1) if m else None

    def pct(pat):
        v = grab(pat)
        try:
            return float(v) if v is not None else None
        except ValueError:
            return None

    return {
        "shortShares": _scaled(grab(r"Short Interest ([\d.,]+[KMBT]?)")),
        "shortPrevShares": _scaled(grab(r"Short Previous Month ([\d.,]+[KMBT]?)")),
        "shortPctOut": pct(r"Short % of Shares Out (-?[\d.]+)%"),
        "shortPctFloat": pct(r"Short % of Float (-?[\d.]+)%"),
        "daysToCover": pct(r"Short Ratio \(days to cover\) ([\d.]+)"),
        "analystTarget": _scaled(grab(r"Price Target \$([\d.,]+)")),
        "analystTargetDiffPct": pct(r"Price Target Difference (-?[\d.]+)%"),
        "analystConsensus": (grab(r"Analyst Consensus ([A-Za-z ]+?) Analyst Count") or "").strip() or None,
        "analystCount": pct(r"Analyst Count (\d+)"),
    }


def fetch_sa_stats(symbol):
    slug = symbol.lower().replace(".", "-")
    html = fetch_text(f"https://stockanalysis.com/stocks/{slug}/statistics/",
                      {"User-Agent": BROWSER_UA, "Accept": "text/html"}, 15)
    stats = parse_sa_stats(html)
    if stats["shortShares"] is None and stats["analystTarget"] is None:
        raise RuntimeError("统计页无空头/分析师字段")
    return stats


def fetch_finra_short_volume(symbols, want_days=5):
    from datetime import datetime, timedelta, timezone
    acc = {}
    days = 0
    latest_date = None
    anchor = datetime.now(timezone.utc) - timedelta(hours=5)
    for back in range(14):
        if days >= want_days:
            break
        day = anchor - timedelta(days=back)
        if day.weekday() >= 5:
            continue
        ymd = day.strftime("%Y-%m-%d")
        try:
            text = fetch_text(
                "https://cdn.finra.org/equity/regsho/daily/"
                f"CNMSshvol{day.strftime('%Y%m%d')}.txt",
                {"User-Agent": BROWSER_UA}, 30)
        except Exception:
            continue
        lines = text.splitlines()
        if len(lines) < 1000:
            continue
        days += 1
        if latest_date is None:
            latest_date = ymd
        for line in lines[1:]:
            p = line.split("|")
            if len(p) < 5:
                continue
            sym = p[1].strip().replace("/", ".")  # FINRA 写 BRK/B
            if sym not in symbols:
                continue
            try:
                short, total = float(p[2]), float(p[4])
            except ValueError:
                continue
            if total <= 0:
                continue
            a = acc.setdefault(sym, {"short": 0.0, "total": 0.0,
                                     "latestDate": ymd,
                                     "latestRatioPct": short / total * 100})
            a["short"] += short
            a["total"] += total
    by_symbol = {sym: {"latestDate": a["latestDate"],
                       "latestRatioPct": a["latestRatioPct"],
                       "avgRatioPct": a["short"] / a["total"] * 100 if a["total"] else 0,
                       "days": days}
                 for sym, a in acc.items()}
    return by_symbol, latest_date, days


def build_sentiment(prev_forum):
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if root not in sys.path:
        sys.path.insert(0, root)
    from app.universe import UNIVERSE
    pool = [(u["ticker"], u["name_cn"]) for u in UNIVERSE if not u["etf"]]
    prev_rows = {r["symbol"]: r for r in
                 ((prev_forum or {}).get("sentiment") or {}).get("rows", [])}
    try:
        finra, finra_date, finra_days = fetch_finra_short_volume({s for s, _ in pool})
    except Exception:
        finra, finra_date, finra_days = {}, None, 0

    def one(entry):
        symbol, name = entry
        f = finra.get(symbol) or {}
        row = {"symbol": symbol, "name": name,
               "shortShares": None, "shortPrevShares": None,
               "shortPctOut": None, "shortPctFloat": None, "daysToCover": None,
               "finraDate": f.get("latestDate"),
               "finraRatioPct": f.get("latestRatioPct"),
               "finraAvgRatioPct": f.get("avgRatioPct"),
               "finraDays": f.get("days", 0),
               "analystTarget": None, "analystTargetDiffPct": None,
               "analystConsensus": None, "analystCount": None,
               "stale": False, "missing": None}
        last_err = None
        for attempt in range(2):
            try:
                row.update(fetch_sa_stats(symbol))
                return row
            except Exception as e:
                last_err = e
                if attempt == 0:
                    time.sleep(1.5)
        prev = prev_rows.get(symbol)
        if prev and (prev.get("shortShares") is not None
                     or prev.get("analystTarget") is not None):
            kept = dict(prev)
            kept["name"] = name
            kept["stale"] = True
            kept["missing"] = None
            for k in ("finraDate", "finraRatioPct", "finraAvgRatioPct", "finraDays"):
                if row[k]:
                    kept[k] = row[k]
            return kept
        row["missing"] = f"空头余额/分析师数据暂缺（{str(last_err)[:60]}）"
        return row

    with ThreadPoolExecutor(max_workers=12) as ex:
        rows = list(ex.map(one, pool))
    if all(r["shortShares"] is None and r["analystTarget"] is None
           and r["finraRatioPct"] is None for r in rows):
        raise RuntimeError("多空/分析师数据源全部抓取失败")
    return {"rows": rows, "finraDate": finra_date, "finraDays": finra_days,
            "pool": len(pool),
            "coveredShort": sum(1 for r in rows if r["shortShares"] is not None),
            "coveredAnalyst": sum(1 for r in rows if r["analystTarget"] is not None),
            "coveredFinra": sum(1 for r in rows if r["finraRatioPct"] is not None),
            "note": "空头余额/占流通比/回补天数与分析师目标价、一致评级来自 StockAnalysis "
                    "汇总（S&P Global 分析师poll）：空头余额为交易所双周结算口径，页面不标"
                    "结算日、可能滞后一期。FINRA做空量占比为当日卖出成交中标记为空头的比例"
                    "（≠未平仓空头余额）。借券费率无免费数据源，如实标缺失。"
                    "只做多空对照，不跟单、不进选股评分。"}


# ---------------- 主入口 ----------------

def load_prev():
    try:
        return json.loads(fetch_text(LIVE_FORUM, timeout=20))
    except Exception:
        return None


def run(out_dir):
    prev = load_prev()
    doc = {"generated_at": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())}
    errors = {}
    for name, fn in [("ark", build_ark), ("f13", build_13f),
                     ("sentiment", build_sentiment),
                     ("stocktwits", build_stocktwits)]:
        try:
            doc[name] = fn(prev)
        except Exception as e:
            errors[name] = str(e)[:150]
            old = (prev or {}).get(name)
            if old:
                old = dict(old)
                old["stale"] = True
                doc[name] = old
            else:
                doc[name] = None
    doc["errors"] = errors
    path = os.path.join(out_dir, "forum.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, separators=(",", ":"))
    return doc


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "site"
    os.makedirs(out, exist_ok=True)
    doc = run(out)
    ark = doc.get("ark") or {}
    print("ARK:", [(f["fund"], f["date"], len(f.get("trades", [])))
                   for f in ark.get("funds", [])], "failed:", ark.get("failed"))
    print("13F:", [(p["nameCn"], p["status"], p["reportDate"],
                    len(p["top"]), p["changesTotal"])
                   for p in (doc.get("f13") or {}).get("people", [])])
    sent = doc.get("sentiment") or {}
    print("SENTIMENT: pool", sent.get("pool"), "short", sent.get("coveredShort"),
          "analyst", sent.get("coveredAnalyst"), "finra", sent.get("coveredFinra"),
          sent.get("finraDate"))
    print("ST:", len((doc.get("stocktwits") or {}).get("rows", [])),
          "errors:", doc["errors"])
