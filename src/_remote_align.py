"""[v3.x] 把两次训练的某个阶段**按「本阶段累计步数」对齐**后并排打印（公平对比）。

为什么需要：v3.2 的 S5 是从 `stage4/best.pt`（79.2M 那点？实际 94.37M）起步的，global_step
比 v3 的 S5 起点低 25.7M ⇒ 直接按 global_step 比是错的。

用法（远端）： python src/_remote_align.py <run1.metrics> <offset1> <run2.metrics> <offset2>
             offset = 该阶段起步时的 global_step
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

KEYS = [("train_win_rate", "%5.3f"), ("train_mean_ante", "%5.2f"), ("train_mean_rounds", "%5.2f"),
        ("ep_count", "%4.0f"), ("retry_count", "%4.0f"), ("ent_tac", "%5.2f"), ("ent_mac", "%5.2f"),
        ("approx_kl", "%7.4f"), ("v_loss", "%5.2f"), ("pg_loss", "%+.4f")]


def load(p: str, off: int) -> list[tuple[float, dict]]:
    f = Path(p)
    out = []
    for ln in f.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        out.append(((int(r["step"]) - off) / 1e6, r))
    return out


def main() -> int:
    a_file, a_off, b_file, b_off = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    tgt = float(sys.argv[5]) if len(sys.argv) > 5 else 13.3
    a = load(a_file, a_off)
    b = load(b_file, b_off)

    def nearest(rows: list[tuple[float, dict]], t: float):
        return min(rows, key=lambda x: abs(x[0] - t))

    print(f"对齐点：本阶段累计 ~{tgt:.1f}M 步")
    for tag, rows in (("A " + Path(a_file).parts[-3] + "/" + Path(a_file).parts[-2], a),
                      ("B " + Path(b_file).parts[-3] + "/" + Path(b_file).parts[-2], b)):
        want = [tgt - 3, tgt, tgt + 3]
        for t in want:
            if not rows:
                continue
            d, r = nearest(rows, t)
            cells = "  ".join(f"{k}={fmt % r[k]}" for k, fmt in KEYS if k in r and r[k] is not None)
            print(f"  {tag}  +{d:5.1f}M  {cells}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
