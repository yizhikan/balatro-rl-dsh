"""[诊断] v2 vs v3 stage2（同样 stakes all + 失败驱动）对照：学得慢不慢、吞吐掉多少。"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def main() -> int:
    v2 = load(ROOT / "runs" / "v2" / "b_red" / "stage2" / "metrics.jsonl")
    v3 = load(ROOT / "runs" / "v3" / "b_red" / "seed42" / "stage2" / "metrics.jsonl")
    print(f"v2 stage2 updates={len(v2)}  v3 stage2 updates={len(v3)}")
    for name, rows in (("v2", v2), ("v3", v3)):
        for idx in (60, 120, 240, 360, min(400, len(rows) - 1)):
            if idx < len(rows):
                r = rows[idx]
                print(f"  {name} upd{idx + 1:4d} step={int(r['step']):>11,} ent_tac={r['ent_tac']:5.2f} "
                      f"kl={r['approx_kl']:.4f} train_win={100 * r['train_win_rate']:5.1f}% "
                      f"ante={r['train_mean_ante']:.2f} n={int(r['ep_count'])}")
        sps = [r["sps"] for r in rows if not r.get("early_stop")]
        print(f"  {name} sps: median={st.median(sps):7.0f}  mean={sum(sps) / len(sps):7.0f}  n={len(sps)}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
