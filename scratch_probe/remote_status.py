"""[只读] 训练机当前状态总览：进程 / 进度 / 速度 / ETA / 阶段状态 / 显存。"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path

ROOT = Path("/root/balatro-rl")
RUN = ROOT / "runs/v32/b_red"


def sh(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:  # pragma: no cover
        return f"<err {e}>"


def main() -> None:
    print("== 进程 ==")
    print(sh("ps -eo pid,etimes,pcpu,pmem,args | grep 'prnt[.]train' | grep -v grep") or "  （没有训练进程！）")

    print("\n== GPU ==")
    print(sh("nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw "
             "--format=csv,noheader"))

    print("\n== 阶段状态 ==")
    for st in sorted(RUN.glob("stage*")):
        if not st.is_dir():
            continue
        m = st / "metrics.jsonl"
        n = 0
        last = None
        if m.exists():
            for ln in m.read_text(encoding="utf-8", errors="replace").splitlines():
                if ln.strip():
                    n += 1
                    last = json.loads(ln)
        sizes = {f.name: round(f.stat().st_size / 1e6) for f in st.glob("*.pt")}
        print(f"  {st.name}: 行数={n} step={int(last['step']) if last else 0:,} "
              f"ckpt={sizes}")
        if last:
            keep = {k: last[k] for k in ("upd", "train_mean_ante", "approx_kl", "ent_tac", "ent_mac",
                                         "pg_loss", "v_loss", "env_panics", "eval_win_rate",
                                         "stake", "recipe") if k in last}
            print(f"     {keep}")

    print("\n== 速度 / ETA ==")
    m = RUN / "stage6/metrics.jsonl"
    rows = [json.loads(l) for l in m.read_text(encoding="utf-8").splitlines() if l.strip()]
    mb = RUN / "stage6/metrics_backup.jsonl"
    tail = rows[-40:]
    d_step = int(tail[-1]["step"]) - int(tail[0]["step"])
    n_rows = len(tail) - 1
    sps = d_step / (n_rows * 65536 / (d_step / max(1, n_rows)))  # placeholder
    per_upd = 65536
    # 用日志里的墙钟时间更准：读 metrics 里若有 elapsed
    keys = [k for k in tail[-1] if "time" in k or "elapsed" in k or "sps" in k or "sec" in k]
    print(f"  最近 {len(tail)} 行：step {int(tail[0]['step']):,} → {int(tail[-1]['step']):,}"
          f"（每行 {d_step / max(1, n_rows):,.0f} 步）")
    if keys:
        print("  时间字段:", {k: tail[-1][k] for k in keys})
    print("  日志尾部:")
    logs = sorted(ROOT.glob("logs/*v32*stage6*.log"), key=lambda p: p.stat().st_mtime)
    if logs:
        lines = logs[-1].read_text(encoding="utf-8", errors="replace").splitlines()
        for ln in lines[-8:]:
            print("   ", ln)

    print("\n== 守护 / 自动关机 ==")
    print(sh("ps -eo pid,args | grep -E 'auto_shutdown|autoshutdown|watch' | grep -v grep") or "  （没看到）")
    st = ROOT / "src/stages_v32_state.json"
    if st.exists():
        print("  state:", st.read_text(encoding="utf-8")[:600])

    print("\n== 磁盘 ==")
    print(sh("df -h /root | tail -1"))


if __name__ == "__main__":
    main()
