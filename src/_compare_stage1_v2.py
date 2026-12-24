"""[诊断] v1 / v2 / v3(新, mb4096) 的 stage1 前 40 个更新逐点对照（同样的更新数 = 同样优化步数）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def main() -> int:
    runs = {
        "v1": ROOT / "runs" / "stage1" / "metrics.jsonl",
        "v2": ROOT / "runs" / "v2" / "b_red" / "stage1" / "metrics.jsonl",
        "v3": ROOT / "runs" / "v3" / "b_red" / "seed42" / "stage1" / "metrics.jsonl",
    }
    data = {k: load(p) for k, p in runs.items() if p.exists()}
    print(f"{'upd':>5} | " + " | ".join(f"{k:>22}" for k in data))
    print("      | " + " | ".join(f"{'ante':>7}{'win':>7}{'kl':>8}" for _ in data))
    for i in (10, 20, 30, 36, 40, 60):
        row = [f"{i:>5} | "]
        for k, rows in data.items():
            if i - 1 < len(rows):
                r = rows[i - 1]
                row.append(f"{r['train_mean_ante']:7.2f}{100 * r['train_win_rate']:6.1f}%{r['approx_kl']:8.4f}")
            else:
                row.append(" " * 22)
        print(" | ".join(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
