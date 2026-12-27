"""[只读] 找 v4 的代码改动：scratch_v4 全清单 + remote PRNT 源码与本地比对（只读，不改远端）。"""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

ROOT = Path("/root/balatro-rl")


def sh(c: str, n: int = 6000) -> str:
    try:
        return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=60).stdout.strip()[:n]
    except Exception as e:  # noqa: BLE001
        return f"<err {e}>"


print("== scratch_v4 全部文件（按 mtime 倒序前 60）==")
print(sh("ls -lt --time-style=+%m-%d_%H:%M /root/balatro-rl/scratch_v4 | head -n 60"))
print("\n== scratch_v4 子目录 ==")
for d in ("models", "data", "results"):
    p = ROOT / "scratch_v4" / d
    if p.exists():
        n = len(list(p.iterdir()))
        sz = sh(f"du -sh {p} | cut -f1")
        print(f"  {d}: {n} 项, {sz}")
        print("   ", sh(f"ls -t {p} | head -n 12").replace("\n", "  "))

print("\n== 远端 PRNT src 的 mtime（找 Codex 改过的文件）==")
print(sh("ls -lt --time-style=+%m-%d_%H:%M /root/balatro-rl/external/PRNT/src/prnt | head -n 20"))
print("\n== 远端 crates/balatro-fast/src mtime ==")
print(sh("ls -lt --time-style=+%m-%d_%H:%M /root/balatro-rl/external/PRNT/crates/balatro-fast/src | head -n 12"))
print("\n== 远端 models/ 目录 ==")
print(sh("ls -lR --time-style=+%m-%d_%H:%M /root/balatro-rl/models | head -n 30"))

print("\n== 远端 train.py / model.py 大小 + md5（用来和本地对比）==")
print(sh("cd /root/balatro-rl/external/PRNT/src/prnt && md5sum train.py model.py env.py evaluate.py extremes.py 2>/dev/null; wc -l train.py model.py"))
