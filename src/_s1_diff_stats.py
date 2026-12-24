"""S1 到底差不差：v3 干净重跑 vs v1/v2 的显著性计算。"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
F = {
    "v1": ROOT / "runs" / "stage1" / "metrics.jsonl",
    "v2": ROOT / "runs" / "v2" / "b_red" / "stage1" / "metrics.jsonl",
    "v3干净": ROOT / "logs" / "metrics_v3_stage1_run2.jsonl",
    "v3第一跑": ROOT / "logs" / "metrics_v3_stage1.jsonl",
}
N = {"v1": 64, "v2": 200, "v3干净": 200, "v3第一跑": 200}
MATCH = (40, 80, 120, 160, 200, 240, 280)


def load(p: Path) -> list[dict]:
    out = []
    for l in p.read_text(encoding="utf-8").splitlines():
        l = l.strip()
        if not l:
            continue
        try:
            out.append(json.loads(l))
        except Exception:
            pass
    return out


data = {k: load(p) for k, p in F.items()}

ev = {}
for k, rows in data.items():
    ev[k] = {int(r["update"]): r["eval_win_rate"] for r in rows if "eval_win_rate" in r}

print("== 同 update 的 eval 胜率（dev500）==")
print("upd  " + "".join(f"{k:>12s}" for k in data))
for u in MATCH:
    print(f"{u:3d}  " + "".join(f"{100 * ev[k].get(u, float('nan')):11.1f}%" for k in data))


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


print("\n== 7 个对齐 eval 的均值 / 最后 3 个（200,240,280）的均值 ==")
for k in data:
    v = [ev[k][u] for u in MATCH if u in ev[k]]
    t = [ev[k][u] for u in (200, 240, 280) if u in ev[k]]
    print(f"  {k:8s} 7点均值 {100 * mean(v):5.1f}%   末3点 {100 * mean(t):5.1f}%")


def se(p, n):
    return math.sqrt(max(p * (1 - p), 1e-9) / n)


print("\n== 差值的显著性（双样本比例，v3干净 对 各自）==")
for other in ("v1", "v2", "v3第一跑"):
    d = []
    for u in MATCH:
        if u in ev["v3干净"] and u in ev[other]:
            a, b = ev["v3干净"][u], ev[other][u]
            d.append((u, a - b, math.sqrt(se(a, N["v3干净"]) ** 2 + se(b, N[other]) ** 2)))
    md = mean(x[1] for x in d)
    print(f"  vs {other:7s} 平均差 {100 * md:+5.1f}pp  "
          + "  ".join(f"u{u}:{100 * x:+.1f}pp(z={x / s:+.1f})" for u, x, s in d))

print("\n== 到达 eval 60% / 70% 需要多少步 ==")
for k, rows in data.items():
    e = sorted((int(r["update"]), r["eval_win_rate"]) for r in rows if "eval_win_rate" in r)
    h60 = next((u for u, v in e if v >= 0.60), None)
    h70 = next((u for u, v in e if v >= 0.70), None)
    print(f"  {k:8s} ≥60%: {h60}  (≈{h60 * 65536 / 1e6:.1f}M 步)" if h60 else f"  {k:8s} ≥60%: —",
          end="")
    print(f"   ≥70%: {h70}" if h70 else "   ≥70%: —")

print("\n== train win：后 4 个 40-update 区间的均值（200–320）==")
for k, rows in data.items():
    sel = [r["train_win_rate"] for r in rows if 201 <= int(r["update"]) <= 320]
    print(f"  {k:8s} {100 * mean(sel):5.1f}%  (n_updates={len(sel)})")
