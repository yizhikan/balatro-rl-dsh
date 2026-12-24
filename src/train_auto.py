"""断电可续训练启动器（PRNT）。

用法（在 PRNT 目录、用 PRNT 的 venv python）:
    python train_auto.py --run-dir runs/stage1 -- <prnt.train 的其他参数>

行为:
  1. 自动检测 <run-dir> 里已有的检查点（latest.pt → latest.bak.pt），自动加 --resume
  2. 子进程异常退出（崩溃 / 被杀 / 断电后重跑本脚本）→ 自动带 --resume 重试
  3. 退出码 0（训练完成）→ 结束
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

CHECKPOINT_ORDER = ("latest.pt", "latest.bak.pt")
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000


def _apply_below_normal() -> None:
    """把自己调到 BelowNormal（Windows），让 DSH / 桌面交互不被训练抢占 CPU。

    注意：必须显式声明 argtypes/restype —— `GetCurrentProcess()` 返回的伪句柄在
    64 位下会被 ctypes 默认的 c_int 截断，`SetPriorityClass` 会静默失败。
    """
    if os.name != "nt":
        return
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.SetPriorityClass.restype = wintypes.BOOL
        k32.SetPriorityClass(k32.GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:  # noqa: BLE001
        pass


def _child_creationflags(use_nice: bool) -> int:
    if use_nice and os.name == "nt":
        return BELOW_NORMAL_PRIORITY_CLASS
    return 0


def find_checkpoint(run_dir: Path) -> Path | None:
    for name in CHECKPOINT_ORDER:
        cand = run_dir / name
        if cand.exists():
            return cand
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="PRNT 断电可续训练启动器")
    parser.add_argument("--run-dir", required=True, help="训练运行目录（与 --run-dir 相同）")
    parser.add_argument("--max-retries", type=int, default=50, help="异常退出后的最大重试次数")
    parser.add_argument("--retry-delay", type=float, default=5.0, help="重试前等待秒数")
    parser.add_argument("--pid-file", default=None, help="把自己的 PID 写到这里，供 status/stop 脚本使用")
    parser.add_argument("--no-nice", action="store_true", help="不要把训练进程降到 BelowNormal 优先级")
    parser.add_argument(
        "--start-from",
        default=None,
        help="本目录还没有检查点时的起点检查点（例如上一阶段的 best.pt / latest.pt）",
    )
    parser.add_argument("train_args", nargs=argparse.REMAINDER, help="-- 之后的 prnt.train 参数")
    args = parser.parse_args()

    train_args = [a for a in args.train_args if a != "--"]
    run_dir = Path(args.run_dir)

    pid_path: Path | None = None
    if args.pid_file:
        pid_path = Path(args.pid_file)
        pid_path.parent.mkdir(parents=True, exist_ok=True)
        pid_path.write_text(str(os.getpid()), encoding="utf-8")
    if not args.no_nice:
        _apply_below_normal()

    try:
        for attempt in range(1, args.max_retries + 1):
            ckpt = find_checkpoint(run_dir)
            origin = ""
            if ckpt is None and args.start_from:
                sf = Path(args.start_from)
                if sf.exists():
                    ckpt = sf
                    origin = "（阶段起点）"
            cmd = [sys.executable, "-m", "prnt.train", "--run-dir", str(run_dir), *train_args]
            if ckpt is not None:
                cmd += ["--resume", str(ckpt)]
            print(
                f"\n[auto] 第 {attempt} 次启动 | "
                f"{'续训自 ' + str(ckpt) + origin if ckpt else '从零开始（无检查点）'}",
                flush=True,
            )
            rc = subprocess.call(cmd, creationflags=_child_creationflags(not args.no_nice))
            if rc == 0:
                print("[auto] 训练正常结束 ✅", flush=True)
                return 0
            print(
                f"[auto] 子进程异常退出（退出码 {rc}）；"
                f"{args.retry_delay:.0f}s 后自动续训（若已断电重启，重跑本脚本即可从最近检查点继续）",
                flush=True,
            )
            time.sleep(args.retry_delay)

        print(f"[auto] 已达到最大重试次数 {args.max_retries}", flush=True)
        return 1
    finally:
        if pid_path is not None and pid_path.exists():
            try:
                if pid_path.read_text(encoding="utf-8").strip() == str(os.getpid()):
                    pid_path.unlink()
            except OSError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
