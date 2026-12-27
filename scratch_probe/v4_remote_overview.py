"""[只读] 租用机 v4 概览：进程 / runs/v4 各 run / 最新 metrics / 日志尾。"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path("/root/balatro-rl")


def sh(c: str) -> str:
    try:
        return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"<err {e}>"


print("现在:", sh("date '+%F %T'"))
print("\n== GPU ==")
print(sh("nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader"))
print("\n== 主训练进程（排除 inductor 编译 worker）==")
print(sh("ps -eo pid,ppid,etimes,pcpu,rss,args --sort=-pcpu | grep -v 'compile_worker' | grep -E 'python|sh ' | grep -v grep | head -n 14 | cut -c1-200"))

print("\n== runs/v4 目录（最新 20）==")
print(sh("ls -lt --time-style=+%m-%d_%H:%M /root/balatro-rl/runs/v4 | head -n 21"))
print("\n== scratch_v4 ==")
print(sh("ls -lt --time-style=+%m-%d_%H:%M /root/balatro-rl/scratch_v4 | head -n 24"))

print("\n== logs 里的 v4 相关（最新 15）==")
print(sh("ls -lt --time-style=+%m-%d_%H:%M /root/balatro-rl/logs | grep -i v4 | head -n 15"))

# 找最近改动的 run
run_dirs = sorted(
    [p for p in (ROOT / "runs/v4").iterdir() if p.is_dir()],
    key=lambda p: p.stat().st_mtime, reverse=True)
print(f"\n== runs/v4 共 {len(run_dirs)} 个子目录；最新 8 个 ==")
for p in run_dirs[:8]:
    m = p / "metrics.jsonl"
    n = 0
    last = None
    if m.exists():
        for ln in m.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.strip():
                n += 1
                last = ln
    ck = sorted(f.name for f in p.glob("*.pt"))
    print(f"  {p.name:<34} metrics行={n:<6} ckpt={ck} last={str(last)[:200] if last else None}")
