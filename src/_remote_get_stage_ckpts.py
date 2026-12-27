r"""[v3.2] 把训练机 /tmp/ck_export 里 14 个「阶段 EMA 权重」小检查点拉回本地。

支持断点续传（复用 _remote_get_resume 的 seek 逻辑），逐个计时。
用法： python src\_remote_get_stage_ckpts.py [--only stage6_best]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _remote import _connect  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REMOTE_DIR = "/tmp/ck_export"
LOCAL_DIR = ROOT / "models" / "v32_stages"
CHUNK = 1 << 18  # 256KB

WANT = [f"stage{i}_{f}_ema.pt" for i in range(1, 8) for f in ("best", "latest")]


def main() -> int:
    only = None
    if "--only" in sys.argv:
        only = sys.argv[sys.argv.index("--only") + 1]
    names = [n for n in WANT if only is None or n == only]

    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    cli = _connect()
    sftp = cli.open_sftp()
    try:
        t_all = time.time()
        for name in names:
            remote = f"{REMOTE_DIR}/{name}"
            local = LOCAL_DIR / name
            try:
                size = sftp.stat(remote).st_size
            except IOError:
                print(f"  [skip] 远端没有 {remote}")
                continue
            have = local.stat().st_size if local.exists() else 0
            if have == size:
                print(f"  [have] {name}  {size / 1e6:.1f} MB")
                continue
            if have > size:
                local.unlink()
                have = 0
            t0 = time.time()
            mode = "ab" if have else "wb"
            with sftp.open(remote, "rb") as rf, local.open(mode) as lf:
                rf.prefetch(size)
                rf.seek(have)
                done = have
                while True:
                    buf = rf.read(CHUNK)
                    if not buf:
                        break
                    lf.write(buf)
                    done += len(buf)
            dt = time.time() - t0
            mb = (size - have) / 1e6
            ok = "✅" if done == size else "⚠️ 不完整"
            print(f"  {name:<24} {mb:5.1f} MB  {dt:5.1f}s  {mb / max(dt, 0.001):5.2f} MB/s  {ok}",
                  flush=True)
        print(f"\n总耗时 {time.time() - t_all:.0f}s；目录 {LOCAL_DIR}")
        tot = 0
        for p in sorted(LOCAL_DIR.glob("*.pt")):
            tot += p.stat().st_size
            print(f"  {p.name:<24} {p.stat().st_size / 1e6:5.1f} MB")
        print(f"  合计 {tot / 1e6:.1f} MB")
    finally:
        sftp.close()
        cli.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
