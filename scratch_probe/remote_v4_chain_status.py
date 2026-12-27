"""[只读] 看租用机 v4 全解冻低 LR 链的进度：各 stage 的 eval 成绩 + 当前步数。

用法： python src/_remote_run.py scratch_probe/remote_v4_chain_status.py
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

CHAIN = Path("/root/balatro-rl/runs/v4/v40_unfrozen_lowlr_chain_new1p3b")
STAGES = [
    ("stageA_50gold_800u", 838_860_800),
    ("stageB_625gold_1100u", 910_950_400),
    ("stageC_75gold_1500u", 1_009_254_400),
    ("stageD_875gold_2000u", 1_140_326_400),
    ("stageE_100gold_2436u", 1_299_972_096),
    ("stageF_100gold_tail786m", 2_086_404_096),
]

EVAL_RE = re.compile(r"EVAL[^\n]*?win=([0-9.]+)%[^\n]*?(\d+)/200\)[^\n]*?mean_ante=([0-9.]+)(?:[^\n]*?max_ante=(\d+))?")
WIN_RE = re.compile(r"win=([0-9.]+)%\s*\(n=(\d+)\)")
STEP_RE = re.compile(r"step=([0-9,]+)")


def main() -> None:
    print("链目录:", CHAIN)
    for name, target in STAGES:
        d = CHAIN / name
        if not d.is_dir():
            continue
        log = d / "launch.log"
        evals: list[tuple[float, str]] = []
        last_win = None
        last_step = None
        if log.is_file():
            text = log.read_text(encoding="utf-8", errors="replace")
            for line in text.splitlines():
                m = EVAL_RE.search(line)
                if m:
                    evals.append(
                        (
                            float(m.group(1)),
                            f"{m.group(1)}% ({m.group(2)}/200) ante {m.group(3)}",
                        )
                    )
                w = WIN_RE.search(line)
                if w and "EVAL" not in line:
                    last_win = (float(w.group(1)), int(w.group(2)))
                s = STEP_RE.search(line)
                if s:
                    last_step = s.group(1)
        best = d / "best.pt"
        print(f"\n=== {name} ===")
        if best.is_file():
            mt = time.strftime("%m-%d %H:%M", time.localtime(best.stat().st_mtime))
            print(f"  best.pt: {best.stat().st_size/1e6:.1f} MB, 改动 {mt}")
        print(f"  最新 step: {last_step}（目标 {target:,}）")
        if last_win:
            print(f"  近況 win={last_win[0]}% (n={last_win[1]})")
        if evals:
            wins = [w for w, _ in evals]
            print(f"  eval 次数 {len(evals)}；均值 {sum(wins)/len(wins):.1f}% 最高 {max(wins):.1f}%")
            print("  最近 6 次:", [f"{w:.1f}%" for w in wins[-6:]])
        else:
            print("  日志里没抓到 eval 行（可能格式不同）")

    ml = CHAIN / "master.log"
    if ml.is_file():
        print("\n=== master.log ===")
        print(ml.read_text(encoding="utf-8", errors="replace").strip())


if __name__ == "__main__":
    main()
