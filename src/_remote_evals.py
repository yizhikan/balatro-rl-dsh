"""[v3.x] 把各条链每个阶段的 eval 抽出来对比（首/末/最好）。

用法（远端）： python src/_remote_evals.py v32 v3 v31
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RE = re.compile(r"win=([\d.]+)%.*?mean_ante=([\d.]+).*?rounds=([\d.]+)")
STAGE = re.compile(r"stage(\d)\.log$")


def one(ver: str) -> None:
    print(f"=== {ver} ===")
    for n in range(1, 8):
        f = ROOT / "logs" / f"{ver}_b_red_stage{n}.log"
        if not f.exists():
            continue
        rows = []
        for ln in f.read_text(encoding="utf-8", errors="replace").splitlines():
            if "EVAL" not in ln:
                continue
            m = RE.search(ln)
            if m:
                rows.append((float(m.group(1)), float(m.group(2)), float(m.group(3))))
        if not rows:
            continue
        first, last = rows[0], rows[-1]
        best = max(rows, key=lambda r: r[0])
        print(f"  S{n}: n_eval={len(rows):>2}  首 {first[0]:5.1f}%/{first[1]:.2f}  "
              f"末 {last[0]:5.1f}%/{last[1]:.2f}  最好 {best[0]:5.1f}%/{best[1]:.2f}")


def main() -> int:
    vers = sys.argv[1:] or ["v32", "v3", "v31"]
    for v in vers:
        one(v)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
