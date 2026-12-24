"""[估算] v3 训练还要多久：按 stages_v3 的真实阶段步数 + 实测吞吐算。"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / "external" / "PRNT" / ".venv" / "Scripts" / "python.exe"


def stage_steps() -> list[tuple[int, int]]:
    out = subprocess.run(
        [str(PY), str(ROOT / "src" / "train_stages.py"),
         "--recipe", "v3", "--deck", "b_red", "--train-seeds", "1", "--dry-run"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    txt = out.stdout + out.stderr
    cur = None
    res: list[tuple[int, int]] = []
    for line in txt.splitlines():
        m = re.search(r"stage(\d)（dry-run", line)
        if m:
            cur = int(m.group(1))
            continue
        m = re.search(r"--total-steps\s+(\d+)", line)
        if m and cur is not None:
            res.append((cur, int(m.group(1))))
            cur = None
    return res


def main() -> int:
    steps = stage_steps()
    print("每个种子的阶段步数：")
    total = 0
    for n, s in steps:
        total += s
        print(f"  S{n}: {s / 1e6:8.1f} M")
    print(f"  ---- 单种子合计 {total / 1e9:.3f} B 步\n")

    updates = total / 65536.0
    print(f"{'sps':>7} | {'单种子':>10} | {'3 种子':>10} | 含 eval 开销(每 40 更新一次, ~10s)")
    for sps in (3500, 4000, 4500, 5000, 5500):
        train_h = total / sps / 3600.0
        eval_h = updates / 40.0 * 10.0 / 3600.0
        per_seed = train_h + eval_h
        print(f"{sps:>7} | {per_seed / 24:8.1f} 天 | {3 * per_seed / 24:8.1f} 天 | "
              f"{100 * eval_h / per_seed:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
