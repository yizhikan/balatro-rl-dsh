"""SSH 小工具：连训练机跑命令 / 上传下载（paramiko，密码认证）。

凭据放 `.secrets/remote.json`（**不在仓库里**，自己填）：
    {"host":"<你的训练机地址>","port":<端口>,"user":"root","password":"<密码>"}

用法：
    python src/_remote.py exec "nvidia-smi; nproc"
    python src/_remote.py put  <本地> <远端>       # 文件或目录（目录递归）
    python src/_remote.py get  <远端> <本地>
"""
from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SECRET = ROOT / ".secrets" / "remote.json"


def _cfg() -> dict:
    if not SECRET.exists():
        raise SystemExit(f"缺凭据文件: {SECRET}")
    return json.loads(SECRET.read_text(encoding="utf-8"))


def _connect():
    import paramiko

    c = _cfg()
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(c["host"], port=int(c["port"]), username=c["user"], password=c["password"],
                timeout=30, banner_timeout=30, auth_timeout=30)
    return cli


def exec_cmd(cmd: str, timeout: int = 0) -> int:
    cli = _connect()
    try:
        stdin, stdout, stderr = cli.exec_command(cmd, timeout=timeout or None, get_pty=False)
        for line in stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
        err = stderr.read().decode(errors="replace")
        if err.strip():
            sys.stderr.write(err)
        rc = stdout.channel.recv_exit_status()
        return rc
    finally:
        cli.close()


def put(local: str, remote: str) -> int:
    cli = _connect()
    sftp = cli.open_sftp()
    lp = Path(local)
    n = 0
    try:
        if lp.is_dir():
            for p in lp.rglob("*"):
                if p.is_dir():
                    continue
                rel = p.relative_to(lp).as_posix()
                rp = f"{remote.rstrip('/')}/{rel}"
                mkdirs(sftp, os.path.dirname(rp))
                sftp.put(str(p), rp)
                n += 1
        else:
            mkdirs(sftp, os.path.dirname(remote))
            sftp.put(str(lp), remote)
            n = 1
    finally:
        sftp.close()
        cli.close()
    print(f"uploaded {n} file(s) → {remote}")
    return 0


def get(remote: str, local: str) -> int:
    cli = _connect()
    sftp = cli.open_sftp()
    try:
        Path(local).parent.mkdir(parents=True, exist_ok=True)
        sftp.get(remote, local)
        print(f"downloaded {remote} → {local}")
    finally:
        sftp.close()
        cli.close()
    return 0


def mkdirs(sftp, path: str) -> None:
    if not path or path == "/":
        return
    parts = path.strip("/").split("/")
    cur = ""
    for p in parts:
        cur += "/" + p
        try:
            sftp.stat(cur)
        except FileNotFoundError:
            try:
                sftp.mkdir(cur)
            except OSError:
                pass
        except OSError:
            pass


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    cmd = sys.argv[1]
    if cmd == "exec":
        return exec_cmd(sys.argv[2])
    if cmd == "put":
        return put(sys.argv[2], sys.argv[3])
    if cmd == "get":
        return get(sys.argv[2], sys.argv[3])
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
