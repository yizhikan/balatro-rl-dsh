"""[只读] 审 Codex 改回后的「冻结主干」1.3B 链：进程 / 配置 / 启动日志 / eval / 磁盘 / 遗留。"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path("/root/balatro-rl")
CHAIN = ROOT / "runs/v4/v40_frozen_chain_new1p3b"
STAGE_A = CHAIN / "stageA_50gold_800u"


def sh(cmd: str) -> str:
    out = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True)
    return (out.stdout + out.stderr).strip()


def main() -> int:
    print("== 1. 进程 ==")
    print(sh("ps -eo pid,ppid,etime,pcpu,args | grep -E 'prnt[.]train|run_v40' | grep -v grep | cut -c1-120"))
    print("\n== 2. 有没有「另一个还在等着的 master」（不该有）==")
    print(sh("pgrep -af 'run_v40_.*[.]sh' | head -5 || echo '(无)'"))

    print("\n== 3. 启动日志（前 12 行，看 freeze / value / warn）==")
    log = (STAGE_A / "launch.log").read_text(encoding="utf-8", errors="replace")
    for ln in log.splitlines()[:12]:
        print("  " + ln[:170])

    print("\n== 4. config.json 关键字段 ==")
    cfg = json.loads((STAGE_A / "config.json").read_text(encoding="utf-8"))
    for k in (
        "trainable_prefixes", "value_min", "value_max", "value_bins",
        "endless_train", "post_win_ante_cap", "post_win_reward_coef",
        "endless_aux_coef", "aux_coef", "future_coef", "money_coef",
        "expert_bc_coef", "expert_keys", "combo_file", "ppo_epochs",
        "boss_practice_failure_driven", "eval_stake", "eval_seeds",
        "total_steps", "lr_muon", "lr_adam", "stakes",
        "lr_plateau_patience", "lr_min_scale", "seed", "compile",
    ):
        v = cfg.get(k)
        if k in ("expert_keys", "combo_file") and v:
            v = f"<{len(v)} items>" if isinstance(v, (list, dict)) else Path(str(v)).name
        print(f"  {k} = {v}")

    print("\n== 5. 恢复信息 / 步数 ==")
    for ln in log.splitlines():
        if ln.startswith("[resume]") or ln.startswith("[freeze]") or ln.startswith("[value]") or ln.startswith("[ckpt]"):
            print("  " + ln[:170])

    print("\n== 6. eval ==")
    for ln in log.splitlines():
        if "EVAL EMA" in ln:
            print("  " + ln.strip()[:150])

    print("\n== 7. 训练尾行 ==")
    tail = [ln for ln in log.splitlines() if ln.startswith("upd=")]
    for ln in tail[-2:]:
        print("  " + ln[:175])

    print("\n== 8. 磁盘 / 目录 ==")
    print(sh(f"df -h /root | tail -1; du -sh {ROOT}/runs/v4 2>/dev/null; ls -l --time-style=+%m-%d_%H:%M {STAGE_A}/*.pt 2>/dev/null | awk '{{print $5, $6, $7}}'"))

    print("\n== 9. 上一代（全解冻）链是否已停干净 ==")
    print(sh(f"ls -d {ROOT}/runs/v4/v4fix_* {ROOT}/runs/v4/v4fix_warmstart* 2>/dev/null; ps -eo pid,args | grep -E 'v4fix_warmstart|v4fix_from0' | grep -v grep | head -3 || echo '(无残留进程)'"))

    print("\n== 10. 代码一致性（本地/远端 md5 由外面比，这里看远端）==")
    print(sh(f"cd {ROOT} && md5sum external/PRNT/src/prnt/train.py external/PRNT/src/prnt/model.py scratch_v4/health_v40_stage.py scratch_v4/run_v40_frozen_1p3b_chain.sh"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
