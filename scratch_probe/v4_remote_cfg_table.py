"""[只读] 租用机 runs/v4 下所有 run 的关键配方字段一览（对齐「从头训练」用）。"""
from __future__ import annotations

import json
from pathlib import Path

RUNS = Path("/root/balatro-rl/runs/v4")
KEYS = [
    "resume", "trainable_prefixes", "total_steps", "stakes", "lr_adam", "lr_muon",
    "ppo_epochs", "expert_bc_coef", "expert_bc_steps", "future_h", "lam_mac",
    "pool_max", "sub_attn", "ante_aux_coef", "endless_train", "endless_aux_coef",
    "post_win_reward_coef", "post_win_ante_cap", "boss_practice_prob",
    "boss_practice_failure_driven", "reroll_practice_prob", "sil_coef",
    "cf_bc_coef", "purchase_novelty_bonus", "growth_shaping",
]


def main() -> int:
    rows = []
    for cfg_path in sorted(RUNS.glob("**/config.json")):
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            print(f"[bad] {cfg_path}: {exc}")
            continue
        rel = cfg_path.parent.relative_to(RUNS).as_posix()
        rows.append((rel, cfg))
    print(f"runs={len(rows)}")
    for rel, cfg in rows:
        resume = cfg.get("resume") or ""
        resume = Path(str(resume)).name if resume else "<scratch>"
        tp = cfg.get("trainable_prefixes") or ""
        row = {
            "resume": resume,
            "freeze": "7macro" if tp else "-",
            "total": cfg.get("total_steps"),
            "stakes": ",".join(str(s) for s in (cfg.get("stakes") or [])),
            "adam": cfg.get("lr_adam"),
            "ppo": cfg.get("ppo_epochs"),
            "expert": cfg.get("expert_bc_coef"),
            "fut_h": cfg.get("future_h"),
            "endless": cfg.get("endless_train"),
            "ep": cfg.get("endless_aux_coef"),
            "pw": cfg.get("post_win_reward_coef"),
            "bpp": cfg.get("boss_practice_prob"),
            "fd": cfg.get("boss_practice_failure_driven"),
        }
        print(f"{rel}\n    {row}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
