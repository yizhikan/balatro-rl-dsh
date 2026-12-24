"""断点续传版 `get`：本地已有多少就接着拉多少（sftp.get 不支持续传，这里手动 seek）。

用法： python src/_remote_get_resume.py <远端路径> <本地路径>
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _remote import _connect  # noqa: E402

CHUNK = 1 << 16


def main() -> int:
    remote, local = sys.argv[1], sys.argv[2]
    lp = Path(local)
    lp.parent.mkdir(parents=True, exist_ok=True)
    cli = _connect()
    sftp = cli.open_sftp()
    try:
        size = sftp.stat(remote).st_size
        have = lp.stat().st_size if lp.exists() else 0
        if have > size:
            print(f"本地比远端还大（{have} > {size}），删掉重下")
            lp.unlink()
            have = 0
        print(f"远端 {size:,} 字节，本地已有 {have:,}，从 {have:,} 续")
        mode = "ab" if have else "wb"
        with sftp.open(remote, "rb") as rf, lp.open(mode) as lf:
            rf.seek(have)
            done = have
            while True:
                buf = rf.read(CHUNK)
                if not buf:
                    break
                lf.write(buf)
                done += len(buf)
        print(f"完成 {lp} → {done:,} / {size:,} 字节 "
              f"{'✅' if done == size else '⚠️ 不完整'}")
    finally:
        sftp.close()
        cli.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
