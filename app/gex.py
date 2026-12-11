"""GEX 期权墙：CBOE 延迟期权链 → 自算 Gamma 敞口关键价位。

数据源：CBOE delayed quotes 公开端点
  https://cdn.cboe.com/api/global/delayed_quotes/options/<TICKER>.json
（307 跳 cdn-api.cboe.com；本机出口被 Cloudflare 403，GitHub Actions 出口
2026-12-08 探针实测 200 可达，见 probe/cboe_probe_result.json。）
每条合约自带 gamma / open_interest / iv / delta（CBOE 模型值，延迟口径）。

口径（页面与产物均标注「CBOE 延迟数据 · 模型估算，非实时」）：
- 单合约美元 Gamma 敞口（标的每波动 1% 的美元敞口，业界通用式）：
    GEX_i = gamma_i × OI_i × 100（合约乘数）× S² × 0.01
  符号用「朴素做市商假设」：Call 记 +、Put 记 −（假设做市商因客户流
  净多 Call / 净空 Put，与 SpotGamma 等公开看板的默认口径一致；
  这是模型假设，不是交易所披露的真实持仓）。
- 现价处净 GEX 与分行权价聚合：gamma 用 CBOE 给定值。
- Call Wall = Call 未平仓量（OI）最大的行权价；Put Wall 同理（Put 侧）。
- Gamma 翻转点（zero gamma level）：在假设现价网格上用 Black-Scholes
  按每条合约的 IV 重算 gamma（r=4%、q=0 的简化口径，T 按到期日历天数
  /365、0DTE 取 0.5 天下限），找净 GEX 变号、离现价最近的价位；
  IV≤0 的合约不进翻转曲线（仍以 CBOE gamma 进现价口径），网格
  [0.75S, 1.30S] 内无变号则记 None 并注明。
覆盖范围：股票池 154 只全量逐只计算（2026-12-11 起去掉旧链规模门槛，
拉到即算）；无期权/拉取失败如实记入 missing 并标原因，不编造。
数据源经 provider 接口隔离（默认 CboeDelayedProvider，延迟约15分钟），
秒级源调研落地后只换 provider，计算与展示层不动。
"""
from __future__ import annotations

import math
import re
import time
from datetime import date, datetime

import requests

try:
    from zoneinfo import ZoneInfo

    ET = ZoneInfo("America/New_York")
except Exception:  # noqa: BLE001
    from datetime import timezone

    ET = timezone.utc

CBOE_URL = "https://cdn.cboe.com/api/global/delayed_quotes/options/{t}.json"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
CONTRACT_MULT = 100
R_FREE = 0.04  # 翻转点 BS 重算的无风险利率近似（口径注明）
MIN_OPTIONS = 800        # 个股纳入 GEX 覆盖的最低合约数
MIN_TOTAL_OI = 50_000    # 个股纳入 GEX 覆盖的最低总未平仓量
TOP_STRIKES = 14         # 详情页简图保留的行权价档数（按 |净GEX| 取）

INDEX_ETFS = ["SPY", "QQQ", "IWM", "DIA"]
CANDIDATE_STOCKS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "GOOG", "META", "TSLA",
    "AVGO", "AMD", "NFLX", "PLTR", "MU", "QCOM", "INTC", "CRM", "ORCL",
    "COST", "JPM", "BAC", "XOM", "CVX", "WMT", "HD", "MA", "V", "UNH",
    "LLY", "COIN", "MSTR", "SMCI", "ARM", "MRVL", "UBER", "PYPL",
]
def _pool_tickers():
    try:
        from app.universe import UNIVERSE
        return [u["ticker"] for u in UNIVERSE]
    except Exception:
        return INDEX_ETFS + CANDIDATE_STOCKS

GEX_CANDIDATES = _pool_tickers()  # 154只全量

_OCC_RE = re.compile(r"^(.+?)(\d{6})([CP])(\d{8})$")

CALIBER = ("OI 日频不变 · IV 为 CBOE 延迟约15分钟口径 · 现价秒级（腾讯）"
           "每约5秒重算 Gamma Flip；净 GEX 符号为朴素做市商假设"
           "（Call+ / Put−），翻转点为 BS 简化重算（r=4%、q=0）；"
           "统计带为现价 0.5–2.0 倍行权价（剔除拆股调整等非标准系列）")


def parse_occ(sym: str):
    """OCC 期权代码 → (到期日 date, 'C'/'P', 行权价 float)；解析失败 None。

    从右侧切分，兼容 B1SPY 这类带前缀的根代码。
    """
    m = _OCC_RE.match((sym or "").strip())
    if not m:
        return None
    yymmdd, cp, strike8 = m.group(2), m.group(3), m.group(4)
    try:
        exp = date(2000 + int(yymmdd[0:2]), int(yymmdd[2:4]), int(yymmdd[4:6]))
        strike = int(strike8) / 1000.0
    except Exception:  # noqa: BLE001
        return None
    return exp, cp, strike


def _norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_gamma(S: float, K: float, T: float, sigma: float,
             r: float = R_FREE, q: float = 0.0) -> float:
    """Black-Scholes gamma（现货口径）；参数非法返回 0。"""
    if S <= 0 or K <= 0 or T <= 0 or sigma <= 0:
        return 0.0
    sqrtT = math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * sqrtT)
    pdf = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    return math.exp(-q * T) * pdf / (S * sigma * sqrtT)


class CboeDelayedProvider:
    """可替换数据源接口：fetch(ticker)->原始链dict（data.current_price/options）。
    当前 CBOE 延迟约15分钟；秒级源接入时实现同接口替换 PROVIDER 即可。"""
    name = "CBOE delayed quotes（延迟约15分钟）"
    delay_label = "延迟约15分钟 · 非实时"

    def fetch(self, ticker: str, timeout: int = 60) -> dict:
        # 符号变体（2026-12-11 缺失33只整改）：CBOE 类别股用点号
        # （BRK.B 实测 200），主形 403/404 可能是形制不符而非无链，
        # 依次试 点->横线 / 去点；返回空 options 是真实无链，立即停。
        forms = list(dict.fromkeys(
            [ticker, ticker.replace(".", "-"), ticker.replace(".", "")]))
        last = None
        for form in forms:
            url = CBOE_URL.format(t=form)
            for attempt in range(3):  # 403/429/5xx 瞬时失败退避重试
                try:
                    r = requests.get(url, timeout=timeout, headers={
                        "User-Agent": UA,
                        "Accept": "application/json,text/plain,*/*",
                        "Referer": "https://www.cboe.com/delayed_quotes/",
                    })
                    if r.status_code in (403, 429):
                        last = ValueError(
                            f"源拦截/限流（CBOE HTTP {r.status_code}，已重试，"
                            "下次构建自动再拉）")
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    if r.status_code == 404:
                        last = ValueError(
                            "CBOE 无此符号期权链（HTTP 404"
                            + ("，符号变体已试" if len(forms) > 1 else "") + "）")
                        break  # 换变体形制
                    r.raise_for_status()
                    doc = r.json()
                    if not (doc.get("data") or {}).get("options"):
                        raise ValueError(
                            "无期权链（CBOE 返回空 options，该标的无上市"
                            "期权或源未覆盖）")
                    return doc
                except ValueError:
                    raise
                except Exception as e:  # noqa: BLE001
                    last = ValueError(
                        f"源失败（CBOE 拉取失败：{str(e)[:80]}，已重试）")
                    if attempt < 2:
                        time.sleep(1.5 * (attempt + 1))
        raise last

PROVIDER = CboeDelayedProvider()

def fetch_chain(ticker: str, timeout: int = 60) -> dict:
    return PROVIDER.fetch(ticker, timeout=timeout)


def _r2(x):
    try:
        return round(float(x), 2)
    except Exception:  # noqa: BLE001
        return None


def compute_gex(ticker: str, doc: dict, today: date | None = None) -> dict:
    """由 CBOE 原始 JSON 算一只标的的期权墙 payload（纯计算，可单测）。"""
    import numpy as np

    if today is None:
        today = datetime.now(ET).date()
    data = doc.get("data") or {}
    spot = float(data.get("current_price") or 0)
    raw_opts = data.get("options") or []
    if spot <= 0:
        raise ValueError(f"{ticker}: CBOE 现价缺失")

    contracts = []  # (strike, type, oi, gamma_cboe, iv, T_years)
    expiries = set()
    n_band_out = 0
    for o in raw_opts:
        parsed = parse_occ(o.get("option", ""))
        if not parsed:
            continue
        exp, cp, strike = parsed
        # 带外剔除：只统计现价 [0.5×, 2.0×] 带内的行权价——拆股/特别股息
        # 产生的调整系列（非标准交割）行权价常远离现价，会污染墙位与敞口；
        # 带外合约计数入 payload 如实披露。
        if not (0.5 * spot <= strike <= 2.0 * spot):
            n_band_out += 1
            continue
        try:
            oi = float(o.get("open_interest") or 0)
            gamma = float(o.get("gamma") or 0)
            iv = float(o.get("iv") or 0)
        except Exception:  # noqa: BLE001
            continue
        days = (exp - today).days
        if days < 0:
            continue
        expiries.add(exp)
        contracts.append((strike, cp, oi, gamma, iv, max(days, 0.5) / 365.0))
    if not contracts:
        raise ValueError(f"{ticker}: 无可解析合约")

    mult = CONTRACT_MULT * spot * spot * 0.01  # 每 1% 波动的美元敞口系数
    by_strike: dict[float, dict] = {}
    call_oi = put_oi = 0.0
    net_gex = 0.0
    n_oi = 0
    for strike, cp, oi, gamma, iv, T in contracts:
        if oi <= 0:
            continue
        n_oi += 1
        g = gamma * oi * mult
        row = by_strike.setdefault(strike, {"k": strike, "call_oi": 0.0,
                                            "put_oi": 0.0, "net_gex": 0.0})
        if cp == "C":
            call_oi += oi
            row["call_oi"] += oi
            row["net_gex"] += g
            net_gex += g
        else:
            put_oi += oi
            row["put_oi"] += oi
            row["net_gex"] -= g
            net_gex -= g

    rows = sorted(by_strike.values(), key=lambda r: r["k"])
    call_wall = max(rows, key=lambda r: r["call_oi"]) if rows else None
    put_wall = max(rows, key=lambda r: r["put_oi"]) if rows else None

    # —— Gamma 翻转点：BS 按 IV 在假设现价网格上重算净 GEX 变号点 ——
    flip = None
    flip_note = ""
    fc = [(k, cp, oi, iv, T) for (k, cp, oi, g0, iv, T) in contracts
          if oi > 0 and iv > 0.01]
    if fc:
        K = np.array([c[0] for c in fc], dtype=float)
        sgn = np.array([1.0 if c[1] == "C" else -1.0 for c in fc])
        OI = np.array([c[2] for c in fc], dtype=float)
        IV = np.array([c[3] for c in fc], dtype=float)
        TT = np.array([c[4] for c in fc], dtype=float)
        grid = np.linspace(0.75 * spot, 1.30 * spot, 111)
        vals = []
        for s in grid:
            sqrtT = np.sqrt(TT)
            d1 = (np.log(s / K) + (R_FREE + 0.5 * IV * IV) * TT) / (IV * sqrtT)
            pdf = np.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
            gam = pdf / (s * IV * sqrtT)
            vals.append(float(np.sum(sgn * gam * OI) * CONTRACT_MULT
                              * s * s * 0.01))
        vals = np.array(vals)
        crossings = []
        for i in range(len(grid) - 1):
            if vals[i] == 0:
                crossings.append(float(grid[i]))
            elif vals[i] * vals[i + 1] < 0:
                t = abs(vals[i]) / (abs(vals[i]) + abs(vals[i + 1]))
                crossings.append(float(grid[i] + t * (grid[i + 1] - grid[i])))
        if crossings:
            flip = round(min(crossings, key=lambda x: abs(x - spot)), 2)
        else:
            flip_note = f"现价 ±25%/+30% 区间内净 GEX 未变号（全程{'正' if vals[len(vals)//2] > 0 else '负'} Gamma）"
    else:
        flip_note = "IV 数据不足，翻转点未计算"

    # 简图行权价：现价 ±15% 内按 |净GEX| 取前 TOP_STRIKES，再按价排序；
    # Call/Put Wall 若在窗外则补入（标 wall 旗）。
    near = [r for r in rows if 0.85 * spot <= r["k"] <= 1.15 * spot]
    near.sort(key=lambda r: -abs(r["net_gex"]))
    keep = {r["k"] for r in near[:TOP_STRIKES]}
    for w in (call_wall, put_wall):
        if w:
            keep.add(w["k"])
    chart_rows = []
    for r in rows:
        if r["k"] in keep:
            chart_rows.append({
                "k": _r2(r["k"]), "call_oi": int(r["call_oi"]),
                "put_oi": int(r["put_oi"]), "net_gex": round(r["net_gex"]),
                "wall": ("C" if call_wall and r["k"] == call_wall["k"] else
                         "P" if put_wall and r["k"] == put_wall["k"] else ""),
            })

    total_oi = call_oi + put_oi
    # 秒级重算输入：按(行权价,方向,到期T)聚合 OI、OI加权 IV。
    # OI日频/IV延迟15分钟不变，前端用秒级现价重算 Flip（同BS口径）。
    agg = {}
    for k, cp, oi, g0, iv, T in contracts:
        if oi <= 0 or iv <= 0.01:
            continue
        key = (k, 1 if cp == "C" else -1, round(T, 4))
        a = agg.setdefault(key, [0.0, 0.0])
        a[0] += oi; a[1] += oi * iv
    flip_inputs = [[k, sgn, int(oi), round(ivw / oi, 4), T]
                   for (k, sgn, T), (oi, ivw) in sorted(agg.items())]
    return {
        "available": True,
        "source": "CBOE delayed quotes",
        "fetched_at": datetime.now(ET).strftime("%Y-%m-%d %H:%M ET"),
        "spot": _r2(spot),
        "contracts": len(contracts),
        "contracts_band_out": n_band_out,
        "contracts_oi": n_oi,
        "expiries": len(expiries),
        "nearest_expiry": min(expiries).isoformat() if expiries else None,
        "call_oi": int(call_oi),
        "put_oi": int(put_oi),
        "total_oi": int(total_oi),
        "pc_ratio": _r2(put_oi / call_oi) if call_oi > 0 else None,
        "net_gex": round(net_gex),
        "regime": "positive" if net_gex >= 0 else "negative",
        "call_wall": ({"strike": _r2(call_wall["k"]),
                       "oi": int(call_wall["call_oi"]),
                       "net_gex": round(call_wall["net_gex"])}
                      if call_wall else None),
        "put_wall": ({"strike": _r2(put_wall["k"]),
                      "oi": int(put_wall["put_oi"]),
                      "net_gex": round(put_wall["net_gex"])}
                     if put_wall else None),
        "flip": flip,
        "flip_note": flip_note,
        "by_strike": chart_rows,
        "flip_inputs": flip_inputs,
        "freshness": {"oi": "日频不变", "iv": "CBOE延迟约15分钟",
                      "spot": "腾讯秒级（约5秒）", "flip": "随现价重算"},
        "caliber": CALIBER,
    }


def build_gex(candidates: list[str] | None = None,
              sleep_s: float = 0.3) -> dict:
    """逐只拉链 + 计算；返回 {payloads, overview, missing}。
    154只全量拉到即算（无门槛）；单只失败记 missing 不中断。"""
    cands = candidates or GEX_CANDIDATES
    payloads: dict[str, dict] = {}
    missing: list[dict] = []
    for t in cands:
        try:
            doc = fetch_chain(t)
            p = compute_gex(t, doc)
            payloads[t] = p
            print(f"[gex] {t} OK：现价 {p['spot']}，净 GEX {p['net_gex']}，"
                  f"Call Wall {p['call_wall']['strike'] if p['call_wall'] else '—'}，"
                  f"Put Wall {p['put_wall']['strike'] if p['put_wall'] else '—'}，"
                  f"翻转 {p['flip']}", flush=True)
        except Exception as e:  # noqa: BLE001
            missing.append({"ticker": t, "reason": str(e)[:120]})
            print(f"[gex] {t} 失败跳过：{str(e)[:120]}", flush=True)
        time.sleep(sleep_s)

    # 二次扫（2026-12-11）：源拦截/超时类缺失多为瞬时限流，主扫后
    # 隔一轮再试一次，能补的补；无期权链/无此符号为真实缺失不重试。
    transient = [m for m in missing
                 if not m["reason"].startswith("无期权链")
                 and "无此符号" not in m["reason"]]
    if transient:
        print(f"[gex] 二次扫重试瞬时失败 {len(transient)} 只…", flush=True)
        time.sleep(5)
        still = []
        for m in transient:
            t = m["ticker"]
            try:
                p = compute_gex(t, fetch_chain(t))
                payloads[t] = p
                print(f"[gex] {t} 二次扫补齐：净 GEX {p['net_gex']}", flush=True)
            except Exception as e:  # noqa: BLE001
                still.append({"ticker": t, "reason": str(e)[:120]})
            time.sleep(sleep_s)
        missing = [m for m in missing if m not in transient] + still

    covered = []
    for t, p in payloads.items():
        covered.append({
            "c": t, "spot": p["spot"], "net_gex": p["net_gex"],
            "regime": p["regime"], "pc_ratio": p["pc_ratio"],
            "call_wall": p["call_wall"]["strike"] if p["call_wall"] else None,
            "put_wall": p["put_wall"]["strike"] if p["put_wall"] else None,
            "flip": p["flip"], "total_oi": p["total_oi"],
            "contracts": p["contracts"],
        })
    covered.sort(key=lambda x: -abs(x["net_gex"]))
    overview = {
        "generated_at": datetime.now(ET).strftime("%Y-%m-%d %H:%M ET"),
        "source": PROVIDER.name + "（cdn.cboe.com 延迟期权链）",
        "delay_label": PROVIDER.delay_label,
        "caliber": CALIBER,
        "thresholds": {"note": "154只池全量计算，无链规模门槛；缺失标原因"},
        "covered": covered,
        "missing": missing,
    }
    return {"payloads": payloads, "overview": overview,
            "details": payloads}
