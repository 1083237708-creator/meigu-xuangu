"""全市场 ETF 清单 + 名称规则分类（美股 ETF 专栏数据源）。

清单来源（实测 2026-12-02，本机出口）：
  ① NASDAQ 官方 symdir 文件 nasdaqtraded.txt + otherlisted.txt
     （有 ETF 列、含测试证券标记）——本机出口代理连不上
     nasdaqtraded.com（ProxyError），GitHub Actions 出口未验证；
  ② NYSE 官方 quotes filter API（www.nyse.com/api/quotes/filter，
     instrumentType=EXCHANGE_TRADED_FUND）——本机实测可用：
     5,867 行 / 5,806 个唯一代码，抽查普通股（IBM/XOM/JPM 等）
     均不在内、知名 ETF（SPY/QQQ/SQQQ/TQQQ/VOO/UVXY/SPXS/BITO）
     均在内。口径为 NYSE 的 ETP 名录：绝大多数为 ETF，含极少数
     ETN / 商品池等其他交易所交易产品，页面如实标注。
  ③ 两源都失败时用仓库内快照 tools/etf_list_fallback.json 兜底
     （标注快照日期，不冒充实时清单）。
fetch_etf_list() 按 ① → ② → ③ 顺序尝试，返回 (清单, 来源标注)。

分类（名称规则口径，页面注明）：按英文名关键词分三类——
  plain 普通 / lev 杠杆做多 / inv 反向做空；
杠杆倍数尽量从名称解析（2x/3x/-1x/-2x/-3x、Ultra=2、UltraPro=3、
UltraShort=-2 等发行商惯例）。先剔除 "Short-Term / Short Duration"
（久期用语，非做空）再判反向，避免 VIXY（VIX Short-Term Futures）
这类误判。分类只是名称规则推断，不代表官方分类。
"""
from __future__ import annotations

import json
import os
import re

import requests

_UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                     "AppleWebKit/537.36 (KHTML, like Gecko) "
                     "Chrome/120.0 Safari/537.36"}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FALLBACK_PATH = os.path.join(ROOT, "tools", "etf_list_fallback.json")

_NASDAQ_FILES = [
    "https://www.nasdaqtraded.com/dynamic/symdir/nasdaqtraded.txt",
    "https://www.nasdaqtraded.com/dynamic/symdir/otherlisted.txt",
]
_NYSE_API = "https://www.nyse.com/api/quotes/filter"

# 交易所字母 → 腾讯行情后缀（详情 K 线用；探不到时构建层还有兜底轮换）
EXCHANGE_SUFFIX = {"Q": "OQ", "N": "N", "A": "AM", "P": "AM", "Z": "AM",
                   "I": "OQ", "V": "OQ"}

# 热门 ETF 中文名（清单只有英文名时给头部标的补中文，其余留空）
CN_NAMES = {
    "SPY": "标普500ETF", "VOO": "标普500ETF(先锋)", "QQQ": "纳指100ETF",
    "IWM": "罗素2000ETF", "DIA": "道指ETF", "VIXY": "VIX短期期货ETF",
    "UVXY": "1.5倍做多VIX期货", "SVXY": "-0.5倍做空VIX期货",
    "TQQQ": "三倍做多纳指100", "SQQQ": "三倍做空纳指100",
    "UPRO": "三倍做多标普500", "SPXU": "三倍做空标普500",
    "SPXL": "三倍做多标普500(德雷克申)", "SPXS": "三倍做空标普500(德雷克申)",
    "SOXL": "三倍做多半导体", "SOXS": "三倍做空半导体",
    "TECL": "三倍做多科技", "TECS": "三倍做空科技",
    "LABU": "三倍做多生物科技", "LABD": "三倍做空生物科技",
    "FNGU": "三倍做多FANG+", "FNGD": "三倍做空FANG+",
    "TNA": "三倍做多罗素2000", "TZA": "三倍做空罗素2000",
    "GLD": "黄金ETF", "SLV": "白银ETF", "USO": "原油ETF",
    "UNG": "天然气ETF", "TLT": "20年+美债ETF", "IEF": "7-10年美债ETF",
    "SHY": "1-3年美债ETF", "BIL": "短期国债ETF", "AGG": "综合债券ETF",
    "BND": "总债券市场ETF", "HYG": "高收益债ETF", "LQD": "投资级公司债ETF",
    "XLK": "科技板块ETF", "XLF": "金融板块ETF", "XLE": "能源板块ETF",
    "XLV": "医疗板块ETF", "XLI": "工业板块ETF", "XLY": "可选消费ETF",
    "XLP": "必需消费ETF", "XLB": "材料板块ETF", "XLU": "公用事业ETF",
    "XLRE": "房地产板块ETF", "XLC": "通信板块ETF", "SMH": "半导体ETF",
    "SOXX": "半导体ETF(安硕)", "ARKK": "ARK创新ETF", "BITO": "比特币期货ETF",
    "IBIT": "比特币现货ETF(贝莱德)", "FBTC": "比特币现货ETF(富达)",
    "ETHA": "以太坊现货ETF", "KWEB": "中概互联网ETF", "FXI": "中国大盘ETF",
    "EEM": "新兴市场ETF", "EFA": "发达市场ETF", "SCHD": "红利ETF(嘉信)",
    "JEPI": "标普备兑期权收益ETF", "DIAX": "", "QLD": "二倍做多纳指100",
    "SSO": "二倍做多标普500", "SDS": "二倍做空标普500",
    "QID": "二倍做空纳指100", "PSQ": "做空纳指100", "SH": "做空标普500",
    "DOG": "做空道指", "TMF": "三倍做多20年美债", "TMV": "三倍做空20年美债",
    "ERX": "二倍做多能源", "GDX": "金矿股ETF", "GDXJ": "小型金矿股ETF",
    "NUGT": "二倍做多金矿", "DUST": "二倍做空金矿",
    "BOIL": "二倍做多天然气", "KOLD": "二倍做空天然气",
    "UCO": "二倍做多原油", "SCO": "二倍做空原油",
    "AGQ": "二倍做多白银", "ZSL": "二倍做空白银",
    "UGL": "二倍做多黄金", "GLL": "二倍做空黄金",
    "CURE": "三倍做多医疗", "YINN": "三倍做多富时中国50",
    "YANG": "三倍做空富时中国50", "CHAU": "二倍做多沪深300",
    "FXP": "二倍做空富时中国50", "EDC": "三倍做多新兴市场",
    "EDZ": "三倍做空新兴市场", "INDL": "二倍做多印度",
    "BRZU": "二倍做多巴西", "EWZ": "巴西ETF", "RSX": "",
    "VXX": "VIX短期期货ETN", "VIXM": "VIX中期期货ETF",
    "BNDX": "国际债券ETF", "EMB": "新兴市场债券ETF",
    "DIA": "道指ETF", "ONEQ": "纳斯达克综合ETF",
    "SCHX": "大盘ETF(嘉信)", "VV": "大盘ETF(先锋)",
    "ITOT": "全市场ETF", "VTI": "全市场ETF(先锋)",
    "ACWI": "全球股票ETF", "VT": "全球股票ETF(先锋)",
    "XBI": "生物科技ETF", "IBB": "生物科技ETF(纳指)",
    "KRE": "区域银行ETF", "XHB": "住宅建筑ETF",
    "ITB": "住宅建筑ETF(道琼斯)", "OIH": "油服ETF",
    "XOP": "油气勘探ETF", "XME": "金属矿业ETF",
    "PAVE": "基建ETF", "JETS": "航空ETF", "HACK": "网络安全ETF",
    "BOTZ": "机器人AI ETF", "LIT": "锂电ETF", "URA": "铀矿ETF",
    "COPX": "铜矿ETF", "REMX": "稀土ETF", "PPLT": "铂金ETF",
    "PALL": "钯金ETF", "CPER": "铜ETF", "WEAT": "小麦ETF",
    "CORN": "玉米ETF", "SOYB": "大豆ETF", "COW": "",
    "MOO": "农业ETF", "DBA": "农业基金ETF", "DBC": "商品指数ETF",
    "GSG": "商品ETF(标普GSCI)", "BNO": "布伦特原油基金",
    "USL": "美国12月原油基金", "UYM": "", "DIG": "二倍做多油气",
    "DUG": "二倍做空油气", "DDM": "二倍做多道指", "DXD": "二倍做空道指",
    "MZZ": "", "MVV": "", "SAA": "", "UWM": "二倍做多罗素2000",
    "SDD": "", "TWM": "二倍做空罗素2000", "RWM": "做空罗素2000",
    "MYY": "", "EFZ": "做空MSCI EAFE", "EFU": "二倍做多MSCI EAFE",
    "EFO": "", "EPV": "二倍做空MSCI欧洲", "UPV": "二倍做多MSCI欧洲",
    "EZJ": "二倍做多MSCI日本", "EWV": "二倍做空MSCI日本",
    "SJB": "做空高收益债", "UBT": "二倍做多20年美债",
    "UST": "二倍做多7-10年美债", "PST": "二倍做空7-10年美债",
    "TBT": "二倍做空20年美债", "TBF": "做空20年美债",
    "TTT": "", "TYO": "三倍做空7-10年美债", "TYD": "三倍做多7-10年美债",
    "STIP": "", "SHV": "短期国债ETF(安硕)", "SGOV": "0-3月国债ETF",
    "TFLO": "", "USFR": "浮动利率国债ETF", "FLOT": "浮动利率债券ETF",
    "MINT": "增强短期ETF", "JPST": "超短期收益ETF",
    "ICSH": "超短期债券ETF", "NEAR": "短期收益ETF",
    "VGSH": "短期国债ETF(先锋)", "VGIT": "中期国债ETF(先锋)",
    "VGLT": "长期国债ETF(先锋)", "BNDW": "全球债券ETF",
    "BWX": "国际国债ETF", "IGOV": "国际国债ETF(安硕)",
    "PCY": "新兴市场主权债ETF", "VWOB": "新兴市场政府债ETF",
    "SRLN": "", "BKLN": "优先贷款ETF", "FLBL": "",
    "ANGL": "堕落天使高收益债ETF", "FALN": "堕落天使ETF(安硕)",
    "USHY": "广泛高收益债ETF", "SJNK": "短期高收益债ETF",
    "SHYG": "0-5年高收益债ETF", "HYLB": "高收益债ETF(德银)",
    "JNK": "高收益债ETF(SPDR)", "BAB": "", "PZA": "",
    "MUB": "市政债ETF", "HYD": "高收益市政债ETF",
    "TFI": "市政债ETF(SPDR)", "SUB": "短期市政债ETF",
    "PFF": "优先股ETF", "PGX": "优先股ETF(景顺)",
    "PSK": "", "VRP": "可变利率优先股ETF",
    "DIV": "超级红利ETF", "SDIV": "全球超级红利ETF",
    "DVY": "精选红利ETF", "HDV": "高红利ETF",
    "VYM": "高红利收益ETF", "SCHV": "大盘价值ETF(嘉信)",
    "SCHG": "大盘成长ETF(嘉信)", "SCHM": "中盘ETF(嘉信)",
    "SCHB": "全市场ETF(嘉信)", "SCHA": "小盘ETF(嘉信)",
    "IWB": "罗素1000ETF", "IWD": "罗素1000价值ETF",
    "IWF": "罗素1000成长ETF", "IWO": "罗素2000成长ETF",
    "IWN": "罗素2000价值ETF", "IJH": "标普中盘400ETF",
    "IJR": "标普小盘600ETF", "MDY": "标普中盘400ETF(SPDR)",
    "SLY": "", "VO": "中盘ETF(先锋)", "VB": "小盘ETF(先锋)",
    "VBR": "小盘价值ETF", "VBK": "小盘成长ETF",
    "VOO": "标普500ETF(先锋)", "IVV": "标普500ETF(安硕)",
    "RSP": "标普500等权ETF", "SPLG": "标普500ETF(低费率)",
    "DIA": "道指ETF",
}
CN_NAMES = {k: v for k, v in CN_NAMES.items() if v}


def _parse_nasdaq_files() -> list[dict] | None:
    """NASDAQ 官方 symdir 两文件：ETF=Y 且非测试证券。失败返回 None。"""
    out: dict[str, dict] = {}
    for url in _NASDAQ_FILES:
        try:
            r = requests.get(url, headers=_UA, timeout=30)
            if r.status_code != 200 or "|" not in r.text[:200]:
                return None
            lines = [ln for ln in r.text.splitlines() if "|" in ln]
            head = lines[0].split("|")
            i_sym = 0
            i_name = 1
            i_etf = head.index("ETF")
            i_test = head.index("Test Issue")
            i_exch = head.index("Exchange") if "Exchange" in head else None
            for ln in lines[1:]:
                p = ln.split("|")
                if len(p) <= max(i_etf, i_test):
                    continue
                if p[i_etf].strip() != "Y" or p[i_test].strip() != "N":
                    continue
                sym = p[i_sym].strip().upper()
                if not sym or not re.fullmatch(r"[A-Z0-9.\-]{1,6}", sym):
                    continue
                out[sym] = {"ticker": sym, "name": p[i_name].strip(),
                            "exchange": p[i_exch].strip() if i_exch is not None
                            and len(p) > i_exch else ""}
        except Exception:  # noqa: BLE001
            return None
    return list(out.values()) if out else None


def _parse_nyse_api() -> list[dict] | None:
    """NYSE 官方 quotes filter（EXCHANGE_TRADED_FUND 口径）。失败返回 None。"""
    headers = dict(_UA)
    headers.update({"Accept": "application/json",
                    "Referer": "https://www.nyse.com/listings/etfs",
                    "Origin": "https://www.nyse.com"})
    out: dict[str, dict] = {}
    page = 1
    try:
        while page <= 12:
            body = {"instrumentType": "EXCHANGE_TRADED_FUND",
                    "pageNumber": page, "sortColumn": "NORMALIZED_TICKER",
                    "sortOrder": "ASC", "maxResultsPerPage": 1000,
                    "filterToken": ""}
            r = requests.post(_NYSE_API, headers=headers, json=body,
                              timeout=40)
            if r.status_code != 200:
                return None
            rows = r.json()
            if not rows:
                break
            for x in rows:
                sym = (x.get("normalizedTicker") or "").strip().upper()
                name = (x.get("instrumentName") or "").strip()
                if sym and re.fullmatch(r"[A-Z0-9.\-]{1,6}", sym):
                    out.setdefault(sym, {"ticker": sym, "name": name,
                                         "exchange": ""})
            if len(rows) < 1000:
                break
            page += 1
    except Exception:  # noqa: BLE001
        return None
    return list(out.values()) if out else None


def fetch_etf_list() -> tuple[list[dict], str]:
    """拉全市场 ETF 清单 → ([{ticker, name, exchange}], 来源标注)。

    顺序：NASDAQ 官方 symdir → NYSE 官方 filter API → 仓库快照兜底。
    """
    lst = _parse_nasdaq_files()
    if lst:
        return lst, "NASDAQ 官方 symdir 清单（ETF 列口径）"
    lst = _parse_nyse_api()
    if lst:
        return lst, ("NYSE 官方 quotes filter 清单（EXCHANGE_TRADED_FUND "
                     "口径，含极少数 ETN/商品池等其他 ETP）")
    try:
        with open(FALLBACK_PATH, encoding="utf-8") as f:
            snap = json.load(f)
        return snap["list"], f"仓库快照兜底（{snap.get('date', '日期未知')}，" \
                             f"来源：{snap.get('source', '未知')}；实时清单源暂不可达）"
    except Exception:  # noqa: BLE001
        return [], "清单源全部不可达（缺失）"


# ---------------- 名称规则分类 ----------------

_MULT_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*[xX](?![a-zA-Z])")
# 久期短语整体剔除（Ultra Short Income/Term/Bond 等是短久期债基，非做空；
# 要求久期词紧跟其后，ProShares UltraShort S&P500 / UltraShort 7-10 Year
# Treasury（真反向）不会被误剔）
_DURATION_RE = re.compile(
    r"ULTRA[-\s]?SHORT[-\s]?(TERM|DURATION|INCOME|BOND|MUNICIPAL|MUNI|FIXED)\b"
    r"|SHORT[-\s](TERM|DURATION|MATURITY|MUNI|MUNICIPAL)\b"
    r"|LONG[/\s\-]SHORT\b")
_INV_RE = re.compile(r"\b(SHORT|INVERSE|BEAR)\b")
_LEV_RE = re.compile(r"\b(LEVERAGED|LEVERAGE|ULTRAPRO|ULTRA PRO|ULTRA|BULL)\b")


def classify(name: str) -> tuple[str, float | None, str]:
    """按英文名分三类 → (cat, lev, 标签)。cat: plain/lev/inv。

    lev 为名义倍数（做多正、反向负；解析不出为 None）。
    先剔除久期用语（Short-Term / Ultra Short Income 等）再判反向，
    避免 VIXY（VIX Short-Term Futures）、JPST（Ultra-Short Income）
    这类普通债基/期货产品误判；反向判定优先于杠杆做多
    （UltraShort 含 Ultra、Bear 3X 含倍数）。裸 LONG 不作杠杆词
    （Long Term/长久期债基会误判，杠杆做多产品几乎都明示倍数）。
    """
    raw = f" {name.upper()} "
    probe = _DURATION_RE.sub(" ", raw)
    m = _MULT_RE.search(probe)
    mult = float(m.group(1)) if m else None
    is_inv = (bool(_INV_RE.search(probe)) or "ULTRASHORT" in probe
              or "ULTRA SHORT" in probe
              or (mult is not None and mult < 0))
    if is_inv:
        lev = mult if (mult is not None and mult < 0) else None
        if lev is None:
            if "ULTRAPRO SHORT" in probe or "ULTRA PRO SHORT" in probe:
                lev = -3.0
            elif "ULTRASHORT" in probe or "ULTRA SHORT" in probe:
                lev = -2.0
            elif mult is not None:  # 名称写正倍数但含反向词（如 Bear 3X）
                lev = -abs(mult)
        lab = f"反向做空{(' ' + _fmt_lev(lev)) if lev else ''}".strip()
        return "inv", lev, lab
    is_lev = bool(_LEV_RE.search(probe)) or (mult is not None and mult > 1)
    if is_lev:
        lev = mult if (mult is not None and mult > 1) else None
        if lev is None:
            if "ULTRAPRO" in probe or "ULTRA PRO" in probe:
                lev = 3.0
            elif re.search(r"\bULTRA\b", probe):
                lev = 2.0
        lab = f"杠杆做多{(' ' + _fmt_lev(lev)) if lev else ''}".strip()
        return "lev", lev, lab
    return "plain", None, "普通"


def _fmt_lev(lev: float) -> str:
    v = abs(lev)
    s = f"{v:g}"
    return f"{'-' if lev < 0 else ''}{s}x"
