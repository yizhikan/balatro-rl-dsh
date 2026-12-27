"""[只读] 审 Codex 的「全解冻 + 低 LR」链：进程 / 配置 / 启动日志 / eval / 健康 / 遗留。"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path("/root/balatro-rl")
CHAIN = ROOT / "runs/v4/v40_unfrozen_lowlr_chain_new1p3b"


def sh(cmd: str) -> str:
    out = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True)
    return (out.stdout + out.stderr).strip()


def main() -> int:
    stage_dirs = sorted(CHAIN.glob("stage*"))
    print("== stage dirs ==")
    for d in stage_dirs:
        print("  ", d.name, "files:", len(list(d.glob("*"))))
    cur = stage_dirs[0]
    log_path = cur / "launch.log"
    log = log_path.read_text(encoding="utf-8", errors="replace")

    print(f"\n== 启动日志前 14 行 ({cur.name}) ==")
    for ln in log.splitlines()[:14]:
        print("  " + ln[:170])

    print("\n== config.json 关键字段 ==")
    cfg = json.loads((cur / "config.json").read_text(encoding="utf-8"))
    for k in (
        "trainable_prefixes", "value_min", "value_max", "value_bins",
        "endless_train", "post_win_ante_cap", "post_win_reward_coef", "endless_aux_coef",
        "aux_coef", "future_coef", "money_coef", "expert_bc_coef",
        "ppo_epochs", "boss_practice_failure_driven",
        "lr_muon", "lr_adam", "stakes", "total_steps",
        "lr_plateau_patience", "lr_min_scale", "eval_stake", "eval_seeds", "save_every",
        "ema_decay", "seed", "compile",
    ):
        print(f"  {k} = {cfg.get(k)}")

    print("\n== eval 序列 ==")
    evals = [ln.strip() for ln in log.splitlines() if "EVAL EMA" in ln]
    for ln in evals:
        print("  " + ln[:150])
    print(f"  共 {len(evals)} 发")

    print("\n== 训练尾行 ==")
    tail = [ln for ln in log.splitlines() if ln.startswith("upd=")]
    for ln in tail[-2:]:
        print("  " + ln[:185])

    print("\n== health ==")
    print(
        subprocess.run(
            ["/root/miniconda3/bin/python", str(ROOT / "scratch_v4/health_v40_stage.py"), "--latest", str(CHAIN)],
            capture_output=True, text=True, cwd=str(ROOT),
        ).stdout.strip()
    )

    print("\n== 进程 / GPU / 磁盘 ==")
    print(sh("ps -eo pid,etime,pcpu,args | grep -E 'run_v40|prnt[.]train' | grep -v grep | cut -c1-110"))
    print(sh("nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader"))
    print(sh("df -h /root | tail -1; du -sh /root/balatro-rl/runs/v4/v40_unfrozen_lowlr_chain_new1p3b"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
