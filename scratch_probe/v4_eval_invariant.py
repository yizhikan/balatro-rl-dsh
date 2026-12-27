"""[只读] 用历史 eval 行验证「真通关」不变量：wins>0 ⇒ max_ante ≥ 9。

用法： python src/_remote_run.py scratch_probe/v4_eval_invariant.py
"""
from __future__ import annotations

import re
from pathlib import Path

RUNS = Path("/root/balatro-rl/runs/v4")
EVAL_RE = re.compile(
    r"win=([0-9.]+)%.*?(\d+)/200\) mean_ante=([0-9.]+) max_ante=(\d+) rounds=([0-9.]+)"
)


def main() -> int:
    tot = 0
    bad = 0
    rows = []
    for log in sorted(RUNS.glob("**/launch.log")):
        text = log.read_text(encoding="utf-8", errors="replace")
        for m in EVAL_RE.finditer(text):
            wins = int(m.group(2))
            max_ante = int(m.group(4))
            mean_ante = float(m.group(3))
            tot += 1
            if wins > 0 and max_ante < 9:
                bad += 1
                rows.append((log.parent.relative_to(RUNS).as_posix(), wins, mean_ante, max_ante))
    print(f"eval 行总数={tot}  可疑(wins>0 但 max_ante<=8)={bad}")
    for r in rows[:20]:
        print("  可疑:", r)
    # 也打印几条 win>0 的样例，看 max_ante 是什么
    shown = 0
    for log in sorted(RUNS.glob("**/launch.log")):
        text = log.read_text(encoding="utf-8", errors="replace")
        for m in EVAL_RE.finditer(text):
            if int(m.group(2)) > 0 and shown < 6:
                print(
                    f"样例 {log.parent.name}: win={m.group(2)}/200 "
                    f"mean_ante={m.group(3)} max_ante={m.group(4)}"
                )
                shown += 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
