"""[v3.x] 把本地一个 .py 脚本丢到训练机上跑（只读探测用；不写 runs/ 下的任何东西）。

走 /tmp，不落进仓库目录，避免「打扰训练机」。
用法： python src/_remote_run.py scratch_probe/remote_status.py [args...]
"""
from __future__ import annotations

import base64
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _remote  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RPY = "/root/miniconda3/bin/python"


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    local = Path(sys.argv[1])
    if not local.is_absolute():
        local = ROOT / local
    src = local.read_text(encoding="utf-8")
    b64 = base64.b64encode(src.encode("utf-8")).decode("ascii")
    args = " ".join(shlex.quote(a) for a in sys.argv[2:])
    remote_name = f"/tmp/_dsh_{local.stem}.py"
    # 单行：解码 → 写 /tmp → 起 python（base64 收成一段字符串，免去所有引号地狱）
    cmd = (
        f"printf '%s' '{b64}' | base64 -d > {remote_name} && "
        f"cd /root/balatro-rl && {RPY} {remote_name} {args}"
    )
    return _remote.exec_cmd(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
