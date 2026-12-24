"""[v3.2] 汇总 `--bp-shop-mix` A/B 三路的 eval（每路取全部 DEV-200 金注 eval 的均值）。

用法（远端）： python src/_remote_ab_agg.py
读：runs/v32/ab2_shop{0,25,50}/metrics.jsonl 里带 eval_win_rate 的行（也兼容 logs/ab2_shop*.out 的 EVAL 行）
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARMS = [("0.0", "ab2_shop0", "ab2_shop0.out"),
        ("0.25", "ab2_shop25", "ab2_shop25.out"),
        ("0.5", "ab2_shop50", "ab2_shop50.out")]
RE = re.compile(r"win=([\d.]+)%.*?mean_ante=([\d.]+)")


def arm_evals(rd: str, log: str) -> tuple[list[float], list[float], int]:
    """返回 (win%, ante) 列表 + 最后 step。优先读 metrics.jsonl 的 eval_win_rate。"""
    mf = ROOT / "runs" / "v32" / rd / "metrics.jsonl"
    wins: list[float] = []
    antes: list[float] = []
    last_step = 0
    if mf.exists():
        for ln in mf.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            last_step = max(last_step, int(r.get("step", 0) or 0))
            w = r.get("eval_win_rate")
            if w is not None:
                wins.append(100.0 * float(w))
                antes.append(float(r.get("eval_mean_ante", 0.0) or 0.0))
    if not wins:
        lf = ROOT / "logs" / log
        if lf.exists():
            for ln in lf.read_text(encoding="utf-8", errors="replace").splitlines():
                if "EVAL" in ln:
                    m = RE.search(ln)
                    if m:
                        wins.append(float(m.group(1)))
                        antes.append(float(m.group(2)))
    return wins, antes, last_step


def main() -> int:
    print(f"{'bp-shop-mix':>12}{'n_eval':>8}{'win 均值':>12}{'±SE':>8}{'ante 均值':>12}{'最后 win':>10}{'末 step':>14}")
    rows = []
    for tag, rd, log in ARMS:
        wins, antes, step = arm_evals(rd, log)
        if not wins:
            print(f"{tag:>12}{'—':>8}  （还没出 eval）  末 step={step:,}")
            continue
        mean = sum(wins) / len(wins)
        se = (math.sqrt(sum((w - mean) ** 2 for w in wins) / max(1, len(wins) - 1) / len(wins))
              if len(wins) > 1 else 0.0)
        am = sum(antes) / len(antes)
        rows.append((tag, len(wins), mean, se, am))
        print(f"{tag:>12}{len(wins):>8}{mean:>11.2f}%{se:>7.2f}{am:>12.2f}{wins[-1]:>9.1f}%{step:>14,}")
    if len(rows) > 1:
        best = max(rows, key=lambda r: r[2])
        print(f"\n最好的一项是 bp-shop-mix={best[0]}（均值 {best[2]:.2f}% ± {best[3]:.2f}）")
        for tag, n, mean, se, _ in rows:
            d = mean - best[2]
            print(f"  {tag:>5}: {d:+.2f}pp   （差值的标准误 ~{math.sqrt(se ** 2 + best[3] ** 2):.2f}pp）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
