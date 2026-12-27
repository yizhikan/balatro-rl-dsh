"""[只读] 租用机 v4 链：当前 stage 的日志尾巴 + 进程 + 步数进度。

用法： python src/_remote_run.py scratch_probe/remote_v4_tail.py
"""
from __future__ import annotations

import glob
import os
import subprocess
import time

CHAIN = "/root/balatro-rl/runs/v4/v40_unfrozen_lowlr_chain_new1p3b"


def tail(path: str, n: int = 12) -> list[str]:
    with open(path, "rb") as f:
        data = f.read()[-20000:]
    text = data.decode("utf-8", errors="replace")
    return text.splitlines()[-n:]


def main() -> None:
    print("时间:", time.strftime("%Y-%m-%d %H:%M:%S"))
    out = subprocess.run(["pgrep", "-af", "prnt.train"], capture_output=True, text=True)
    for line in out.stdout.splitlines():
        print("进程:", line[:110])
    out2 = subprocess.run(["pgrep", "-af", "run_v40"], capture_output=True, text=True)
    print("链脚本:", out2.stdout.strip()[:120] or "(没在跑)")

    stages = sorted(glob.glob(f"{CHAIN}/stage*"))
    print("\nstage 目录:")
    for d in stages:
        log = os.path.join(d, "launch.log")
        best = os.path.join(d, "best.pt")
        mt = time.strftime("%m-%d %H:%M", time.localtime(os.path.getmtime(log))) if os.path.exists(log) else "-"
        bmt = time.strftime("%m-%d %H:%M", time.localtime(os.path.getmtime(best))) if os.path.exists(best) else "-"
        print(f"  {os.path.basename(d)}: log {mt}, best.pt {bmt}")

    if stages:
        cur = stages[-1]
        log = os.path.join(cur, "launch.log")
        print(f"\n=== {os.path.basename(cur)} 日志尾巴 ===")
        for line in tail(log, 8):
            print("  " + line[:150])
        with open(log, "rb") as f:
            text = f.read().decode("utf-8", errors="replace")
        lines = text.splitlines()
        lr = [l for l in lines if "plateau" in l.lower() or "lr_scale" in l.lower()]
        print(f"\nlr 降档/plateau 记录 {len(lr)} 条:")
        for l in lr[-3:]:
            print("  " + l[:150])
        errs = [l for l in lines if "Traceback" in l or "Error" in l or "nan" in l.lower()]
        print(f"报错行 {len(errs)} 条:")
        for l in errs[-3:]:
            print("  " + l[:150])
        print("\n=== master.log ===")
        with open(f"{CHAIN}/master.log", "r", errors="replace") as f:
            for line in f.read().splitlines()[-3:]:
                print("  " + line[:150])


if __name__ == "__main__":
    main()
