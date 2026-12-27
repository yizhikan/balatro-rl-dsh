"""[只读] 一条条核对「之前审计出的 bug」在当前 run 里是不是真的修完并生效。"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path("/root/balatro-rl")
RUN = ROOT / "runs/v4/v4fix_from0_to514m/stageA_50gold_lr125e4e_800u"


def sh(cmd: str) -> str:
    out = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True)
    return (out.stdout + out.stderr).strip()


def main() -> int:
    py = ROOT / "external/PRNT/src/prnt/train.py"
    code = py.read_text(encoding="utf-8", errors="replace")
    print("== A. train.py 里的四个修复都在（远端文件）==")
    for needle in (
        "def post_win_ante_gain(",
        "def frozen_loss_report(",
        "def _per_ante_reward(",
        "v_max = max(v_max, 9.04 + _per_ante_reward(cfg)",
        '[freeze warn]',
        '[value] HL-Gauss 值域=',
        'p.add_argument("--value-max"',
    ):
        print(f"  {'OK ' if needle in code else 'MISS'} {needle}")

    log = (RUN / "launch.log").read_text(encoding="utf-8", errors="replace")
    head = [ln for ln in log.splitlines()[:12]]
    print("\n== B. 当前 run 的启动日志 ==")
    for ln in head:
        print("  " + ln[:170])
    print("\n  含 [freeze] 行(应该没有):", "[freeze]" in log or "[freeze warn]" in log)
    print("  含 [v4 warn] 行(值域已修，应该没有):", "[v4 warn]" in log)
    print("  --trainable-prefixes 是否传了:", "--trainable-prefixes" in log)

    cfg = json.loads((RUN / "config.json").read_text(encoding="utf-8"))
    keys = [
        "trainable_prefixes", "value_min", "value_max", "endless_train",
        "post_win_ante_cap", "post_win_reward_coef", "endless_aux_coef",
        "aux_coef", "future_coef", "money_coef", "ante_aux_coef",
        "expert_bc_coef", "combo_file", "eval_stake", "ppo_epochs",
        "boss_practice_failure_driven",
    ]
    print("\n== C. 运行中的 config.json 关键字段 ==")
    for k in keys:
        v = cfg.get(k)
        if k == "combo_file":
            v = Path(str(v)).name if v else v
        print(f"  {k} = {v}")

    print("\n== D. metrics.jsonl：那些曾经没有梯度的损失，现在有数吗 ==")
    rows = [
        json.loads(ln)
        for ln in (RUN / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    last = rows[-1]
    for k in ("aux_loss", "future_loss", "money_loss", "ante_loss", "endless_loss", "v_loss", "pg_loss"):
        print(f"  {k:14s} = {last.get(k)}")
    first = rows[0]
    print(f"  v_loss 首行={first.get('v_loss')} → 末行={last.get('v_loss')}")

    print("\n== E. 进程 / 模型规模 ==")
    print(sh("ps -eo pid,etime,args | grep -E 'prnt[.]train|run_v40_from0' | grep -v grep | cut -c1-100"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
