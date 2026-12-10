"""GEX 期权墙独立生成器：拉 CBOE 延迟链 → 算关键价位 → 写 gex.json。

被两处共用同一代码路径：
  1) tools/build_site.py 每日构建的 GEX 步骤（import 本模块的 run()，
     把 payload 写回各标的详情 JSON，并把 gex.json 放进站点目录）；
  2) 命令行独立运行（本机出口被 CBOE 403 时只做代码自检；真实数据以
     GitHub Actions 构建为准）：
       python tools/build_gex.py --out /tmp/gexout [--tickers SPY,QQQ]
产物 gex.json：{generated_at, source, caliber, thresholds, covered[],
missing[], details{ticker: payload}}。covered 按 |净 GEX| 降序。
注意：build_site.py 的 GEX 步骤排在 ETF 专栏之后执行（ETF 专栏会重写
部分详情 JSON，GEX 注入必须是最后一笔写，见 build_site.py 末尾步骤）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def run(tickers: list[str] | None = None) -> dict:
    """拉链 + 计算，返回 app.gex.build_gex 的结果 dict。"""
    from app.gex import build_gex

    return build_gex(tickers)


def write_gex_json(result: dict, out_dir: str) -> str:
    """把结果写成 <out_dir>/gex.json（总览 + 明细），返回文件路径。"""
    os.makedirs(out_dir, exist_ok=True)
    doc = dict(result["overview"])
    # 总览 gex.json 不带 flip_inputs（154只会过大）；秒级重算输入只进个股详情JSON
    doc["details"] = {t: {k: v for k, v in p.items() if k != "flip_inputs"}
                      for t, p in result["payloads"].items()}
    path = os.path.join(out_dir, "gex.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, separators=(",", ":"))
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="gex.json 输出目录")
    ap.add_argument("--tickers", default="",
                    help="逗号分隔的标的清单（缺省 = 全部候选）")
    args = ap.parse_args()
    tickers = [t.strip() for t in args.tickers.split(",") if t.strip()] or None
    result = run(tickers)
    path = write_gex_json(result, args.out)
    ov = result["overview"]
    print(f"[gex] 覆盖 {len(ov['covered'])}/{len(ov['covered']) + len(ov['missing'])}"
          f" 只，缺失 {len(ov['missing'])} 只 -> {path}", flush=True)
    for m in ov["missing"]:
        print(f"[gex] missing {m['ticker']}: {m['reason']}", flush=True)


if __name__ == "__main__":
    main()
