"""[只读] 列出某个 stage 的**全部 eval**（带步数/更新次数/均值/置信区间）。

用法： python src/_remote_run.py scratch_probe/remote_stage_evals.py stageD_875gold_2000u
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

CHAIN = Path("/root/balatro-rl/runs/v4/v40_unfrozen_lowlr_chain_new1p3b")
STAGE = sys.argv[1] if len(sys.argv) > 1 else "stageD_875gold_2000u"

STEP_RE = re.compile(r"upd=(\d+)\s+step=([\d,]+)")
EVAL_RE = re.compile(
    r"win=([\d.]+)%\s*\(([\d.]+)%[–-]([\d.]+)%, (\d+)/200\)\s*mean_ante=([\d.]+)\s*max_ante=(\d+)"
)


def main() -> None:
    log = CHAIN / STAGE / "launch.log"
    if not log.is_file():
        print("没有日志:", log)
        return
    text = log.read_bytes().decode("utf-8", errors="replace")
    rows = []
    upd, step = "?", "?"
    best = 0.0
    for line in text.splitlines():
        m = STEP_RE.search(line)
        if m:
            upd, step = m.group(1), m.group(2)
        e = EVAL_RE.search(line)
        if e:
            win = float(e.group(1))
            rows.append((int(upd) if upd.isdigit() else 0, step, win,
                         f"{e.group(2)}–{e.group(3)}", int(e.group(4)),
                         float(e.group(5)), int(e.group(6)), win > best))
            best = max(best, win)
    print(f"=== {STAGE}：共 {len(rows)} 次 eval ===")
    print(f"{'#':>3} {'update':>7} {'step':>14} {'win%':>6} {'95%CI':>15} {'局数':>5} "
          f"{'均ante':>7} {'最高ante':>7}  best")
    for i, (u, st, win, ci, n, ma, xa, is_best) in enumerate(rows, 1):
        print(f"{i:>3} {u:>7} {st:>14} {win:>6.1f} {ci:>15} {n:>5} {ma:>7.2f} {xa:>7}  {'★' if is_best else ''}")
    if rows:
        wins = [r[2] for r in rows]
        print(f"\n均值 {sum(wins)/len(wins):.2f}% | 中位 {sorted(wins)[len(wins)//2]:.2f}% | "
              f"最高 {max(wins):.2f}% | 最低 {min(wins):.2f}%")
        print(f"前一半均值 {sum(wins[:len(wins)//2])/max(1,len(wins)//2):.2f}% → "
              f"后一半均值 {sum(wins[len(wins)//2:])/max(1,len(wins)-len(wins)//2):.2f}%")


if __name__ == "__main__":
    main()
