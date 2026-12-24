"""实测「采样 / 更新异步重叠」（`--async-rollout`）对吞吐的提升。

用 v3 的真实训练配置（4 层 / mb 1024 / 512 envs / T=128 / minibatch 8192 / --compile）各跑
若干次更新，比较同步 vs 异步的 `sps`：
  * 同步：sps = steps / (roll + upd)
  * 异步：sps = steps / (暴露等待 + upd)，roll 被 upd 掩盖的部分不再算钱

用法:
    python src/bench_async.py --updates 5
结果写 logs/bench_async.json。
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV_PY = ROOT / "external" / "PRNT" / ".venv" / "Scripts" / "python.exe"
LOGS = ROOT / "logs"

# v3 生产配置（与 train_stages.py 的 V3_MODEL + BASE_COMMON 一致）
COMMON = [
    "--num-envs", "512",
    "--num-threads", "16",
    "--rollout-steps", "128",
    "--ppo-epochs", "1",
    "--minibatch-size", "8192",
    "--microbatch-size", "1024",
    "--n-layers", "4",
    "--d-model", "256",
    "--ema-decay", "0.9994",
    "--aux-coef", "0.25",
    "--future-coef", "0.05",
    "--reward-mode", "milestone_ante",
    "--backs", "b_red",
    "--stakes", "1",
    "--lr-muon", "1e-3",
    "--lr-adam", "5e-4",
    "--ent-tac", "0.003",
    "--ent-mac", "0.005",
    "--compile",
    "--eval-every", "0",
    "--save-every", "0",
]

LINE = re.compile(r"upd=\s*(\d+) step=\s*([\d,]+) sps=\s*([\d,]+) \(roll=([\d.]+)s upd=([\d.]+)s\)")


def run_one(tag: str, updates: int, async_rollout: bool) -> dict:
    steps = updates * 512 * 128
    run_dir = LOGS / "bench" / tag
    if run_dir.exists():
        for f in run_dir.glob("*"):
            f.unlink()
    cmd = [
        str(VENV_PY), "-m", "prnt.train",
        *COMMON,
        "--total-steps", str(steps),
        "--run-dir", str(run_dir),
    ]
    if async_rollout:
        cmd.append("--async-rollout")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT / "external" / "PRNT"))
    wall = time.perf_counter() - t0
    rows = []
    for m in LINE.finditer(proc.stdout + proc.stderr):
        rows.append(
            dict(
                upd=int(m.group(1)),
                step=int(m.group(2).replace(",", "")),
                sps=float(m.group(3).replace(",", "")),
                roll=float(m.group(4)),
                upd_t=float(m.group(5)),
            )
        )
    # 丢掉前 2 次更新（torch.compile 预热 + 首批自动 reset 抖动）
    steady = rows[2:] or rows
    return dict(
        tag=tag,
        async_rollout=async_rollout,
        updates=updates,
        wall_s=round(wall, 1),
        rows=rows,
        steady_mean_sps=round(sum(r["sps"] for r in steady) / max(1, len(steady)), 1),
        steady_mean_roll=round(sum(r["roll"] for r in steady) / max(1, len(steady)), 2),
        steady_mean_upd=round(sum(r["upd_t"] for r in steady) / max(1, len(steady)), 2),
        returncode=proc.returncode,
        stderr_tail=(proc.stderr or "")[-800:],
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--updates", type=int, default=5)
    args = ap.parse_args()

    out: dict[str, dict] = {}
    for tag, flag in (("sync", False), ("async", True)):
        print(f"[bench] {tag} ...", flush=True)
        out[tag] = run_one(tag, args.updates, flag)
        r = out[tag]
        print(
            f"  {tag}: steady sps={r['steady_mean_sps']:,.0f} "
            f"(roll={r['steady_mean_roll']}s upd={r['steady_mean_upd']}s) "
            f"wall={r['wall_s']}s rc={r['returncode']}",
            flush=True,
        )
        for row in r["rows"]:
            print(f"    upd={row['upd']} sps={row['sps']:,.0f} roll={row['roll']} upd={row['upd_t']}", flush=True)

    s, a = out["sync"], out["async"]
    if s["steady_mean_sps"] > 0:
        out["speedup"] = round(a["steady_mean_sps"] / s["steady_mean_sps"], 3)
        print(f"\n[speedup] async/sync = {out['speedup']}×", flush=True)
    LOGS.mkdir(exist_ok=True)
    (LOGS / "bench_async.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"written {LOGS / 'bench_async.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
