"""[只读] 确认租用机上 v4 链用的 `won`（通关）判定是不是「真打赢第 8 面 Boss」口径。

看法：jackdaw-core/src/round.rs 里 `gs.won = true` 是放在 `game_over` 提前 return 之前还是之后。
（放之前 = 旧口径：输给 Ante-8 Boss 也算 won → 胜率虚高；放之后 = 真通关。）

用法： python src/_remote_run.py scratch_probe/v4_won_semantics.py
"""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

ROOT = Path("/root/balatro-rl")
ROUND_RS = ROOT / "external/jackdaw-v0.3.2/crates/jackdaw-core/src/round.rs"


def sh(cmd: str) -> str:
    out = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True)
    return (out.stdout + out.stderr).strip()


def main() -> int:
    text = ROUND_RS.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    print("round.rs mtime:", time.strftime("%m-%d %H:%M", time.localtime(ROUND_RS.stat().st_mtime)),
          "| 行数", len(lines))
    for i, line in enumerate(lines, 1):
        if "gs.won = true" in line:
            lo, hi = max(0, i - 14), min(len(lines), i + 12)
            print(f"\n=== 命中 L{i}（±14 行）===")
            for j in range(lo, hi):
                mark = ">>" if j + 1 == i else "  "
                print(f"  {mark} {j + 1:5d}| {lines[j][:130]}")
            break
    print("\n--- 谁在给 Python 用（编译产物时间）---")
    print(sh("ls -l --time-style=+%m-%d_%H:%M %s/external/PRNT/src/prnt/_fast*.so "
             "%s/external/PRNT/.venv/lib/python*/site-packages/prnt/_fast*.so 2>/dev/null | head -6"
             % (ROOT, ROOT)))
    print(sh("cd %s && /root/miniconda3/bin/python -c 'import prnt._fast as f, os, time; "
             "p=f.__file__; print(\"prnt._fast ->\", p); "
             "print(\"mtime\", time.strftime(\"%%m-%%d %%H:%%M\", time.localtime(os.stat(p).st_mtime)))' "
             "2>&1 | tail -3" % ROOT))
    print("\n--- 正在跑的 v4 链进程 ---")
    print(sh("ps -eo pid,etime,cmd | grep -E 'prnt.train|run_v40' | grep -v grep | head -5"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
