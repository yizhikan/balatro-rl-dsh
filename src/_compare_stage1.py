"""[诊断] v2 vs v3 stage1 的指标轨迹对照（看 v3 是不是学得更慢、慢在哪）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def show(name: str, rows: list[dict], idxs: list[int]) -> None:
    for idx in idxs:
        if idx >= len(rows):
            continue
        r = rows[idx]
        print(
            f"  {name} upd{idx + 1:4d} step={int(r['step']):>11,} "
            f"ent_tac={r['ent_tac']:5.2f} ent_mac={r['ent_mac']:4.2f} "
            f"kl={r['approx_kl']:.4f} pg={r['pg_loss']:+.4f} v={r['v_loss']:6.3f} "
            f"train_win={100 * r['train_win_rate']:5.1f}% ante={r['train_mean_ante']:.2f} n={int(r['ep_count'])}"
        )


def main() -> int:
    v2 = load(ROOT / "runs" / "v2" / "b_red" / "stage1" / "metrics.jsonl")
    v3 = load(ROOT / "runs" / "v3" / "b_red" / "seed42" / "stage1" / "metrics.jsonl")
    print(f"v2 updates={len(v2)}  v3 updates={len(v3)}")
    idxs = [20, 60, 120, 200, 300, min(305, max(len(v2), len(v3)) - 1)]
    show("v2", v2, idxs)
    print()
    show("v3", v3, idxs)
    print()
    # 结果类指标：最后 20 次的均值
    def tail(rows: list[dict], k: str, n: int = 20) -> float:
        xs = [r[k] for r in rows[-n:] if k in r]
        return sum(xs) / max(1, len(xs))

    for k in ("train_win_rate", "train_mean_ante", "train_mean_rounds", "ent_tac", "ent_mac",
              "approx_kl", "clip_frac", "pg_loss", "v_loss", "sps"):
        print(f"  最后 20 次 {k:18s} v2={tail(v2, k):9.4f}   v3={tail(v3, k):9.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
