"""打一个上传包（排除 venv / tools / runs / 消融日志），并 SFTP 传到租用机。

    python src/_pack_upload.py [远端目录=/root]
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXCLUDE_DIRS = {".venv", "tools", "runs", ".secrets", "__pycache__", ".git", "target",
                "node_modules", "dashboard_static"}
EXCLUDE_SUFFIX = {".pyc", ".pyd", ".dll", ".log", ".zip"}
KEEP_LOGS = {"combos_verified.json", "joker_signatures.json", "growth_jokers.json",
             "setup_probe_v2.json", "joker_pick_probe_v2.json"}
OUT = ROOT / "upload.zip"


def want(p: Path) -> bool:
    parts = set(p.parts)
    if parts & EXCLUDE_DIRS:
        return False
    if p.suffix in EXCLUDE_SUFFIX:
        return False
    if "logs" in p.parts and p.name not in KEEP_LOGS:
        return False
    return True


def main() -> int:
    remote_dir = sys.argv[1] if len(sys.argv) > 1 else "/root"
    if OUT.exists():
        OUT.unlink()
    n = 0
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in ROOT.rglob("*"):
            if not p.is_file() or not want(p):
                continue
            z.write(p, Path("balatro-rl") / p.relative_to(ROOT))
            n += 1
    mb = OUT.stat().st_size / 1e6
    print(f"打包 {n} 个文件 → {OUT} ({mb:.1f} MB)")
    sys.path.insert(0, str(ROOT / "src"))
    from _remote import exec_cmd, put  # noqa: PLC0415

    put(str(OUT), f"{remote_dir}/upload.zip")
    # ⚠️ 绝对不能 `rm -rf balatro-rl`：远端 `runs/`（检查点）、`logs/`（state / 训练日志）不在包里，
    # 删掉就是几天白跑。用 `unzip -o` 覆盖同名文件即可。
    rc = exec_cmd(
        f"cd {remote_dir} && unzip -o -q upload.zip && du -sh balatro-rl && ls balatro-rl"
    )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
