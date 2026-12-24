"""[只读] 租用机最近吞吐为什么变慢：按窗口看 sps / roll / upd / ante / rounds / 对局长回合数。"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

M = Path("/root/balatro-rl/runs/v32/b_red/stage7/metrics.jsonl")
rows = [json.loads(l) for l in M.read_text(encoding="utf-8").splitlines() if l.strip()]
print(f"总 {len(rows)} 行，最新 step={int(rows[-1]['step']):,}")
for n in (10, 20, 60, 200, 600):
    t = rows[-n:]
    print(
        f"  最近 {n:>4} upd: sps中位 {statistics.median(r['sps'] for r in t):5.0f} "
        f"| roll {statistics.mean(r['t_roll'] for r in t):5.2f}s "
        f"| upd {statistics.mean(r['t_upd'] for r in t):5.2f}s "
        f"| ante {statistics.mean(r['train_mean_ante'] for r in t):4.2f} "
        f"| rnd {statistics.mean(r['train_mean_rounds'] for r in t):5.2f} "
        f"| ep {statistics.mean(r['ep_count'] for r in t):5.0f}"
    )
