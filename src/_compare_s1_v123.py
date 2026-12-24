"""v1 / v2 / v3(第一跑) / v3(干净重跑) 的 stage1 对比。"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = {
    "v1": ROOT / "runs" / "stage1" / "metrics.jsonl",
    "v2": ROOT / "runs" / "v2" / "b_red" / "stage1" / "metrics.jsonl",
    "v3r1": ROOT / "logs" / "metrics_v3_stage1.jsonl",
    "v3r2": ROOT / "logs" / "metrics_v3_stage1_run2.jsonl",
}
V3R1_RESTARTS = [138, 184, 285]
NS = {"v1": 64, "v2": 200, "v3r1": 200, "v3r2": 200}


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


data = {k: load(p) for k, p in FILES.items() if p.exists()}


def clean(rows: list[dict], restarts: list[int]) -> list[dict]:
    return [r for r in rows
            if not any(s < int(r["update"]) <= s + 15 for s in restarts)]


def smooth(rows: list[dict], key: str, win: int = 5) -> list[tuple[int, float]]:
    vals = [(int(r["update"]), float(r[key])) for r in rows]
    return [(vals[i + win // 2][0], sum(v for _, v in vals[i:i + win]) / win)
            for i in range(len(vals) - win + 1)]


print("== 每 40 update 的平均 ==")
print("区间 | " + " | ".join(f"{k:>22s}" for k in data))
for lo in range(1, 320, 40):
    hi = lo + 39
    cells = []
    for k, rows in data.items():
        rr = clean(rows, V3R1_RESTARTS) if k == "v3r1" else rows
        sel = [r for r in rr if lo <= int(r["update"]) <= hi]
        if not sel:
            cells.append(f"{'—':>22s}")
            continue
        cells.append(f"win={100 * sum(r['train_win_rate'] for r in sel) / len(sel):5.1f}% "
                     f"ante={sum(r['train_mean_ante'] for r in sel) / len(sel):5.2f}")
    print(f"{lo:3d}-{hi:3d} | " + " | ".join(f"{c:>22s}" for c in cells))

print("\n== 里程碑（需要第几个 update）==")
for label, key, targets in (
    ("train win", "train_win_rate", [0.2, 0.3, 0.4, 0.5]),
    ("train ante", "train_mean_ante", [3.0, 4.0, 5.0, 6.0, 7.0]),
):
    print(f"-- {label} --")
    for t in targets:
        row = []
        for k, rows in data.items():
            rr = clean(rows, V3R1_RESTARTS) if k == "v3r1" else rows
            hit = next((u for u, v in smooth(rr, key) if v >= t), None)
            row.append(f"{k}={hit if hit else '—'}")
        print(f"  ≥{t}: " + "  ".join(row))

print("\n== eval（dev500，n=各自）==")
for k, rows in data.items():
    ev = [r for r in rows if "eval_win_rate" in r]
    print(f"-- {k} (n={NS[k]}) --")
    print("   " + "  ".join(f"u{int(r['update'])}:{100 * r['eval_win_rate']:.1f}%" for r in ev))
    if ev:
        best = max(ev, key=lambda r: r["eval_win_rate"])
        se = 100 * 1.96 * (0.25 / NS[k] ** 0.5)
        print(f"   峰 {100 * best['eval_win_rate']:.1f}% @upd{int(best['update'])} (±{se:.1f}pp)")

print("\n== 吞吐 / 用时 ==")
for k, rows in data.items():
    tail = rows[-20:]
    print(f"  {k}: sps={sum(r['sps'] for r in tail) / len(tail):.0f} "
          f"roll={sum(r['t_roll'] for r in tail) / len(tail):.2f}s "
          f"upd={sum(r['t_upd'] for r in tail) / len(tail):.2f}s "
          f"updates={int(rows[-1]['update'])}")
