"""[只读训练 / 只往 /tmp 写] 把 v3.2 各阶段的检查点压成「只留 EMA 权重」的小文件（~21MB）。

不动 runs/ 下任何东西；输出全部写 /tmp/ck_export/。GPU 完全不碰，CPU 只用 nice 19 的单核。
用法： python remote_export_ckpts.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path("/root/balatro-rl")
OUT = Path("/tmp/ck_export")

# 要导出的 (阶段, 检查点) ；stage7 还在跑 → 取当前 best / latest
WANT = [(f"stage{i}", f) for i in range(1, 8) for f in ("best.pt", "latest.pt")]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # 先把 _slim_ckpt.py 送到 /tmp（不落进仓库目录）
    slim_src = (ROOT / "src/_slim_ckpt.py").read_text(encoding="utf-8")
    Path("/tmp/_slim_ckpt.py").write_text(slim_src, encoding="utf-8")

    for stage, fn in WANT:
        src = ROOT / f"runs/v32/b_red/{stage}/{fn}"
        dst = OUT / f"{stage}_{fn.replace('.pt', '')}_ema.pt"
        if not src.exists():
            print(f"  [skip] {src} 不存在")
            continue
        if dst.exists() and dst.stat().st_size > 10_000_000:
            print(f"  [have] {dst.name}  {dst.stat().st_size / 1e6:.1f} MB")
            continue
        # nice 19 + 单核，尽量不抢训练的 CPU
        r = subprocess.run(
            ["nice", "-n", "19", "taskset", "-c", "0",
             "/root/miniconda3/bin/python", "/tmp/_slim_ckpt.py", str(src), str(dst), "ema"],
            capture_output=True, text=True, timeout=300)
        msg = (r.stdout or r.stderr).strip().splitlines()[-1] if (r.stdout or r.stderr).strip() else "?"
        print(f"  {stage}/{fn}: {msg}")

    print("\n== 导出清单 ==")
    total = 0
    for p in sorted(OUT.glob("*.pt")):
        sz = p.stat().st_size
        total += sz
        print(f"  {p.name:<28} {sz / 1e6:6.1f} MB  {p.stat().st_mtime:.0f}")
    print(f"  合计 {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
