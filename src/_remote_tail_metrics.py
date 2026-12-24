"""[v3.1] 看远端 metrics.jsonl 的最近 N 行（含 reroll/练习相关字段）。

用法（远端）： python src/_remote_tail_metrics.py <run-dir-相对路径> [N] [字段名...]
例： python src/_remote_tail_metrics.py runs/v31/b_red/stage4 5 step reroll_practice reroll_force
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    rel = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    keys = sys.argv[3:] or [
        "step", "train_mean_ante", "reroll_practice", "reroll_force", "boss_swap",
        "retry_ladder", "ent_tac", "ep_wins", "train_mean_rounds",
    ]
    mfile = ROOT / rel / "metrics.jsonl"
    lines = [ln for ln in mfile.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"== {mfile} （共 {len(lines)} 行，看最后 {n} 行）==")
    for ln in lines[-n:]:
        r = json.loads(ln)
        parts = []
        for k in keys:
            v = r.get(k, "—")
            if isinstance(v, float):
                parts.append(f"{k}={v:,.4g}")
            else:
                parts.append(f"{k}={v}")
        print("  " + "  ".join(parts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
