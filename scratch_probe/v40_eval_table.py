"""[只读] 导出全解冻低 LR 链的完整 eval 表（每发都对上 update / step）。"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path("/root/balatro-rl")
CHAIN = ROOT / "runs/v4/v40_unfrozen_lowlr_chain_new1p3b"
EVAL_RE = re.compile(
    r"win=([0-9.]+)% \(([0-9.]+)%–([0-9.]+)%, (\d+)/200\) mean_ante=([0-9.]+) max_ante=(\d+) rounds=([0-9.]+)"
)
STAGE_START = {
    "stageA_50gold_800u": 12001,
    "stageB_625gold_1100u": 12801,
    "stageC_75gold_1500u": 13801,
    "stageD_875gold_2000u": 15301,
    "stageE_100gold_2436u": 17301,
    "stageF_100gold_tail786m": 19737,
}


def main() -> int:
    print("| 阶段 | # | upd | step | 通关 | 95% CI | mean_ante | max_ante | rounds |")
    print("|---|---:|---:|---:|---:|---|---:|---:|---:|")
    for d in sorted(CHAIN.glob("stage*")):
        log = d / "launch.log"
        if not log.exists():
            continue
        text = log.read_text(encoding="utf-8", errors="replace")
        base = STAGE_START.get(d.name, 0)
        n = 0
        for m in EVAL_RE.finditer(text):
            n += 1
            upd = base + 49 + 50 * n - 1 if base else 0  # 第一发在 base+49 (=整 50 那个 update)
            upd = base + 50 * n - 1 if base else 0
            step = 65536 * upd
            print(
                f"| {d.name.split('_')[0]} | {n} | {upd:,} | {step:,} | "
                f"**{m.group(1)}%**（{m.group(4)}/200） | {m.group(2)}–{m.group(3)}% | "
                f"{m.group(5)} | {m.group(6)} | {m.group(7)} |"
            )
    print()
    print(subprocess.run(["bash", "-lc", "date '+现在 %m-%d %H:%M:%S'"], capture_output=True, text=True).stdout.strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
