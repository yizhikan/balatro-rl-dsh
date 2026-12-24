"""[v3.1] 远端 metrics.jsonl 的趋势表：每 K 个 update 取一行，看指标有没有在退化。

用法（远端）： python src/_remote_trend.py runs/v31/b_red/stage4 120 12
    （跑目录、看最近多少个 update、每 12 个 update 打印一行）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

KEYS = [
    ("step", 0), ("train_mean_ante", 2), ("train_mean_rounds", 2), ("train_win_rate", 3),
    ("ent_tac", 2), ("ent_mac", 2), ("approx_kl", 4), ("v_loss", 3), ("pg_loss", 4),
    ("reroll_practice", 0), ("reroll_force", 0), ("env_panics", 0),
]


def main() -> int:
    rel = sys.argv[1] if len(sys.argv) > 1 else "runs/v31/b_red/stage4"
    how_many = int(sys.argv[2]) if len(sys.argv) > 2 else 120
    every = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    f = ROOT / rel / "metrics.jsonl"
    rows = [json.loads(ln) for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows = rows[-how_many:]
    head = " " * 12 + "".join(f"{k[:11]:>13}" for k, _ in KEYS)
    print(head)
    for r in rows[::every] + ([rows[-1]] if rows and (len(rows) - 1) % every else []):
        cells = []
        for k, nd in KEYS:
            v = r.get(k, float("nan"))
            if isinstance(v, (int, float)):
                cells.append(f"{v:>13,.{nd}f}" if nd else f"{v:>13,.0f}")
            else:
                cells.append(f"{str(v):>13}")
        print(f"upd={r.get('upd', -1):>5} " + "".join(cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
