"""盘中页市场新闻流：Nasdaq RSS（媒体）+ SEC EDGAR 8-K 实时流（公告）双源。

两源均于 2026-12-02 在本机实测可达（Yahoo RSS 本机不可达，故未采用；
Actions 环境如需第三源可再加）。利好标记只看英文标题关键词
（beats / raises guidance / FDA approval / contract / buyback /
dividend increase / upgrade / record revenue / partnership 等），
命中给中文小注；这是标题关键词法，公司消息以 SEC 申报为准，
页面与产物都带此口径声明。8-K 条目是申报标题、无新闻标题，
不做关键词利好判定（bullish=False），只标「公告」。
任何一源失败只降级该源，两源全失败返回空 items + note，不抛错。
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as XET
from datetime import datetime
from email.utils import parsedate_to_datetime

import requests

try:
    from zoneinfo import ZoneInfo

    ET = ZoneInfo("America/New_York")
except Exception:  # noqa: BLE001
    from datetime import timezone

    ET = timezone.utc

_RSS_URLS = [
    ("Nasdaq", "https://www.nasdaq.com/feed/rssoutbound?category=Markets"),
    ("Nasdaq", "https://www.nasdaq.com/feed/rssoutbound?category=Stocks"),
]
_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                          "AppleWebKit/537.36 (KHTML, like Gecko) "
                          "Chrome/120.0 Safari/537.36"}

# (正则, 中文小注)：顺序即优先级，先命中先注
_BULLISH_RULES = [
    (r"fda\s+approval|fda\s+approves|approved\s+by\s+(the\s+)?fda", "FDA 获批"),
    (r"raises?\s+(its\s+)?(full[- ]year\s+|fiscal\s+)?(guidance|outlook|forecast)",
     "上调业绩指引"),
    (r"guidance\s+(raise|raised|increase|boost)", "上调业绩指引"),
    (r"record\s+(quarterly\s+)?(revenue|sales|earnings|profit)", "业绩创新高"),
    (r"\bbeats?\b|\bbeat\b.{0,30}\bestimates?\b", "业绩超预期"),
    (r"dividend\s+increase|raises?\s+(its\s+)?dividend|increases?\s+(its\s+)?dividend",
     "提高股息"),
    (r"buyback|share\s+repurchase|repurchase\s+program", "回购"),
    (r"\bcontract\b|\baward(ed)?\b", "签约/中标"),
    (r"partnership|partners\s+with|strategic\s+collaboration", "达成合作"),
    (r"\bupgrade[ds]?\b|price\s+target\s+(raise|raised|increase)", "评级/目标价上调"),
    (r"\bapproval\b|\bapproved\b|\bclearance\b", "获批"),
]
_BULLISH_RES = [(re.compile(p, re.I), note) for p, note in _BULLISH_RULES]

# 重大关键词（宏观/政策/系统性事件）：媒体条目命中即判高重要度
_MAJOR_RE = re.compile(
    r"federal\s+reserve|\bfed\b|fomc|powell|rate\s+(cut|hike|decision)|"
    r"interest\s+rate|\bcpi\b|inflation|payrolls?|jobs\s+report|"
    r"unemployment|\bgdp\b|recession|tariff|treasury\s+yield|"
    r"government\s+shutdown|debt\s+ceiling", re.I)

NEWS_NOTE = ("利好标记仅按英文标题关键词判定（超预期/上调指引/获批/回购等），"
             "不代表全文结论；公司消息以 SEC 申报原文为准。"
             "「公告」= SEC EDGAR 8-K 实时申报流（池内公司）；「媒体」= Nasdaq RSS。"
             "重要度口径：imp=3 为池内公司 8-K 公告；imp=2 为媒体命中重大"
             "（联储/利率/CPI/就业/关税等）或利好关键词；其余 imp=1。"
             "总览页只轮换 imp≥2 的高重要度新闻。")


def bullish_tag(title: str) -> tuple[bool, str]:
    """标题关键词利好判定 → (是否利好, 中文小注)。"""
    for rx, note in _BULLISH_RES:
        if rx.search(title or ""):
            return True, note
    return False, ""


def _fmt_ts(ts: float) -> str:
    if not ts:
        return ""
    return datetime.fromtimestamp(ts, ET).strftime("%m-%d %H:%M ET")


def _nasdaq_items(limit: int = 40) -> list[dict]:
    out: list[dict] = []
    seen: set[str] = set()
    for source, url in _RSS_URLS:
        try:
            r = requests.get(url, headers=_HEADERS, timeout=20)
            if r.status_code != 200 or b"<rss" not in r.content[:200].lower() \
                    and b"<channel" not in r.content:
                continue
            root = XET.fromstring(r.content)
            for it in root.iter("item"):
                title = (it.findtext("title") or "").strip()
                link = (it.findtext("link") or "").strip()
                pub = it.findtext("pubDate") or ""
                if not title or title in seen:
                    continue
                seen.add(title)
                try:
                    ts = parsedate_to_datetime(pub).timestamp() if pub else 0
                except Exception:  # noqa: BLE001
                    ts = 0
                bull, note = bullish_tag(title)
                major = bool(_MAJOR_RE.search(title))
                imp = 2 if (bull or major) else 1
                out.append({"title": title, "url": link, "source": source,
                            "kind": "媒体", "ticker": None, "ts": ts or 0,
                            "time": _fmt_ts(ts), "bullish": bull,
                            "note": note, "imp": imp,
                            "imp_tag": ("重大关键词" if major else
                                        ("利好关键词" if bull else ""))})
                if len(out) >= limit:
                    break
        except Exception:  # noqa: BLE001
            continue
    return out


def market_news(tickers: list[str], limit: int = 30) -> dict:
    """合并双源新闻流 → {items: [...按时间倒序], note}。失败降级不抛错。

    配额：公告（8-K）保底 10 条、媒体 20 条再合并排序——防止媒体流
    24 小时滚动把公告（多为盘后集中申报、时间较旧）挤出榜外。
    """
    media: list[dict] = []
    filings: list[dict] = []
    try:
        media = _nasdaq_items()
    except Exception:  # noqa: BLE001
        pass
    try:
        from app.special import edgar_market_stream

        for e in edgar_market_stream(tickers):
            filings.append({"title": e["title"], "url": e["url"],
                            "source": "SEC EDGAR", "kind": "公告",
                            "ticker": e["ticker"], "ts": e["ts"],
                            "time": _fmt_ts(e["ts"]), "bullish": False,
                            "note": e.get("company", ""), "imp": 3,
                            "imp_tag": "池内公司 8-K 公告"})
    except Exception:  # noqa: BLE001
        pass
    media.sort(key=lambda x: -x["ts"])
    filings.sort(key=lambda x: -x["ts"])
    items = media[: max(0, limit - 10)] + filings[:10]
    items.sort(key=lambda x: -x["ts"])
    items = items[:limit]
    # 高重要度子集（总览轮换专用）：imp≥2、按时间倒序，最多 12 条
    hot = sorted((x for x in media + filings if (x.get("imp") or 1) >= 2),
                 key=lambda x: -x["ts"])[:12]
    return {"items": items, "note": NEWS_NOTE, "hot": hot,
            "bullish_count": sum(1 for x in items if x["bullish"])}
