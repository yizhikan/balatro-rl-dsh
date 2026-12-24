"""[v3.1] 从远端训练日志里数「最近一次 resume 之后」的 panic / jackdaw-patch 次数。

用法（远端）： python src/_remote_check_panics.py logs/v31_b_red_stage4.log
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    rel = sys.argv[1] if len(sys.argv) > 1 else "logs/v31_b_red_stage4.log"
    p = ROOT / rel
    text = p.read_text(encoding="utf-8", errors="replace").splitlines()
    last_resume = 0
    for i, ln in enumerate(text):
        if "[resume]" in ln:
            last_resume = i
    seg = text[last_resume:]
    n_patch = sum(1 for ln in seg if "jackdaw-patch" in ln)
    n_panic = sum(1 for ln in seg if "panicked" in ln)
    n_pyerr = sum(1 for ln in seg if "Traceback" in ln)
    n_upd = sum(1 for ln in seg if ln.startswith("upd="))
    print(f"日志总行数 {len(text)}；最近一次 resume 在第 {last_resume + 1} 行")
    print(f"  resume 那一行: {text[last_resume][:110] if text else '—'}")
    print(f"  resume 之后的 update 行数: {n_upd}")
    print(f"  resume 之后 jackdaw-patch（兜底）: {n_patch}")
    print(f"  resume 之后 panicked: {n_panic}")
    print(f"  resume 之后 Traceback: {n_pyerr}")
    print(f"  最后一行: {text[-1][:150]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
