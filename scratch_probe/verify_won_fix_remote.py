"""[只读] 验证训练机上「真通关」判定：源码 → 编译产物 → 进程 → eval 数字，一条链看完。

用法： python src/_remote_run.py scratch_probe/verify_won_fix_remote.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/root/balatro-rl")
ROUND_RS = ROOT / "external/jackdaw-v0.3.2/crates/jackdaw-core/src/round.rs"
RUN = ROOT / "runs/v4/v4fix_from0_to514m"


def sh(cmd: str) -> str:
    out = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True)
    return (out.stdout + out.stderr).strip()


def main() -> int:
    print("== 1. 引擎源码（won 只在真的打过 Ante-8 Boss 之后才置位）==")
    text = ROUND_RS.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    for i, line in enumerate(lines, 1):
        if "gs.won = true" in line:
            lo, hi = max(0, i - 10), min(len(lines), i + 2)
            print(f"  round.rs 命中 L{i}:")
            for j in range(lo, hi):
                print(f"    {j + 1:4d}| {lines[j]}")
    print(f"  round.rs mtime: {time.strftime('%m-%d %H:%M', time.localtime(ROUND_RS.stat().st_mtime))}")

    print("\n== 2. 编译产物（谁在给 Python 用）==")
    print(sh(
        "ls -l --time-style=+%m-%d_%H:%M " + str(ROOT) + "/external/PRNT/src/prnt/_fast*.so "
        + str(ROOT) + "/external/PRNT/.venv/lib/python*/site-packages/prnt/_fast*.so 2>/dev/null | head -5"
    ))
    print(sh(
        "cd " + str(ROOT) + " && /root/miniconda3/bin/python -c "
        "'import prnt._fast as f, os, time; p=getattr(f, \"__file__\", \"?\"); "
        "print(\"prnt._fast ->\", p); print(\"mtime\", time.strftime(\"%m-%d %H:%M\", time.localtime(os.stat(p).st_mtime)))' "
        "2>&1 | tail -3"
    ))

    print("\n== 3. 正在跑的训练进程 / eval 情况 ==")
    print(sh("ps -eo pid,etime,args | grep -E 'prnt[.]train|run_v40_from0' | grep -v grep | cut -c1-110"))
    for log in sorted(RUN.glob("stage*/launch.log")):
        txt = log.read_text(encoding="utf-8", errors="replace")
        evals = [ln.strip() for ln in txt.splitlines() if "EVAL EMA" in ln]
        print(f"  {log.parent.name}: 评测 {len(evals)} 次")
        for ln in evals[-3:]:
            print(f"    {ln}")
        tail = [ln for ln in txt.splitlines() if ln.startswith("upd=")]
        if tail:
            print(f"    最新: {tail[-1][:150]}")

    print("\n== 4. 老 run（修复后）真通关读数对照 ==")
    for name in ("full_v4_macro_heads_nofaildrive_from185_20u",):
        cfg = ROOT / "runs/v4" / name / "config.json"
        print(f"  {name}: {'有' if cfg.exists() else '无'}")

    print("\n== 5. 现场健康 ==")
    h = ROOT / "scratch_v4/health_v40_stage.py"
    out = subprocess.run(
        ["/root/miniconda3/bin/python", str(h), "--latest", str(RUN)],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    print(out.stdout.strip() or out.stderr.strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
