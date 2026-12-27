"""[只读] 当前 v4 全解冻低 LR 链的完整状态：分段 eval / 健康 / 进程 / GPU / 磁盘。"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path("/root/balatro-rl")
CHAIN = ROOT / "runs/v4/v40_unfrozen_lowlr_chain_new1p3b"
EVAL_RE = re.compile(r"win=([0-9.]+)%.*?(\d+)/200\) mean_ante=([0-9.]+) max_ante=(\d+) rounds=([0-9.]+)")


def sh(cmd: str) -> str:
    out = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True)
    return (out.stdout + out.stderr).strip()


def main() -> int:
    print("== 时间 ==", sh("date '+%m-%d %H:%M:%S'"))
    print("\n== 进程 ==")
    print(sh("ps -eo pid,etime,pcpu,args | grep -E 'run_v40_unfrozen|prnt[.]train' | grep -v grep | cut -c1-110"))

    print("\n== 各段 eval 汇总 ==")
    for d in sorted(CHAIN.glob("stage*")):
        log = d / "launch.log"
        if not log.exists():
            continue
        text = log.read_text(encoding="utf-8", errors="replace")
        rows = [(int(m.group(2)), float(m.group(3)), int(m.group(4)), float(m.group(5)))
                for m in EVAL_RE.finditer(text)]
        if not rows:
            print(f"  {d.name}: 还没 eval")
            continue
        wins = [r[0] for r in rows]
        ups = re.findall(r"upd=\s*([0-9]+)", text)
        print(
            f"  {d.name}: {len(rows)} 发 | 均值 {sum(wins) / len(wins):.1f}/200 "
            f"({sum(wins) / len(wins) / 2:.1f}%) | 最高 {max(wins)}/200 ({max(wins) / 2:.1f}%) | "
            f"最近 {wins[-1]}/200 ({wins[-1] / 2:.1f}%) | 末次 upd={ups[-1] if ups else '?'}"
        )
        print("    序列:", " ".join(f"{w / 2:.1f}" for w in wins))
        bi = wins.index(max(wins))
        print(f"    最好那发: #{bi + 1} win={rows[bi][0]}/200 ante={rows[bi][1]} rounds={rows[bi][3]}")

    cur = sorted(CHAIN.glob("stage*"))[-1]
    print(f"\n== 当前段 {cur.name} 尾行 ==")
    tail = [ln for ln in (cur / "launch.log").read_text(encoding="utf-8", errors="replace").splitlines() if ln.startswith("upd=")]
    for ln in tail[-2:]:
        print("  " + ln[:190])

    print("\n== health（--latest）==")
    print(subprocess.run(["/root/miniconda3/bin/python", str(ROOT / "scratch_v4/health_v40_stage.py"), "--latest", str(CHAIN)],
                         capture_output=True, text=True, cwd=str(ROOT)).stdout.strip())

    print("\n== GPU / 磁盘 ==")
    print(sh("nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader; df -h /root | tail -1"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
