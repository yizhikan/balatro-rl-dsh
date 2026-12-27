"""[只读] 续：看编译出来的 `_fast.so` 是什么时候编的（比 round.rs 的修复时间晚 = 用的就是修好的口径）。"""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

ROOT = "/root/balatro-rl"


def sh(cmd: str) -> str:
    out = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True)
    return (out.stdout + out.stderr).strip()


def main() -> int:
    print("--- _fast.so / _core.so 位置与时间 ---")
    print(sh(f"ls -l --time-style=+%m-%d_%H:%M {ROOT}/external/PRNT/src/prnt/_fast*.so {ROOT}/external/PRNT/.venv/lib/python*/site-packages/prnt/_fast*.so 2>/dev/null | head -6"))
    print(sh(
        f"cd {ROOT} && /root/miniconda3/bin/python - <<'PY'\n"
        "import os, time\n"
        "import prnt._fast as f\n"
        "p = f.__file__\n"
        "print('prnt._fast ->', p)\n"
        "print('mtime', time.strftime('%m-%d %H:%M', time.localtime(os.stat(p).st_mtime)))\n"
        "try:\n"
        "    import jackdaw._core as c\n"
        "    q = c.__file__\n"
        "    print('jackdaw._core ->', q)\n"
        "    print('mtime', time.strftime('%m-%d %H:%M', time.localtime(os.stat(q).st_mtime)))\n"
        "except Exception as e:\n"
        "    print('jackdaw._core ERR', e)\n"
        "PY"
    ))
    print("--- v4 链现在在跑什么 ---")
    print(sh("ps -eo pid,etime,cmd | grep -E 'prnt.train|run_v40' | grep -v grep | head -4"))
    print("--- v4 链目录的创建/启动时间 ---")
    print(sh(f"ls -ld --time-style=+%m-%d_%H:%M {ROOT}/runs/v4/v40_unfrozen_lowlr_chain_new1p3b {ROOT}/runs/v4/v40_unfrozen_lowlr_chain_new1p3b/master.log 2>/dev/null"))
    print(sh(f"stat -c '%n mtime=%y' {ROOT}/runs/v4/v40_unfrozen_lowlr_chain_new1p3b/master.log 2>/dev/null | head -2"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
