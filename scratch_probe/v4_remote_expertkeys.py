"""[只读] 看 v4 各 run 到底有没有传 expert-keys / combo-file（专家 BC 是不是 inert）。"""
from __future__ import annotations

import json
from pathlib import Path

RUNS = Path("/root/balatro-rl/runs/v4")


def main() -> int:
    for cfg_path in sorted(RUNS.glob("**/config.json")):
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        rel = cfg_path.parent.relative_to(RUNS).as_posix()
        keys = cfg.get("expert_keys") or ""
        n_keys = len([k for k in str(keys).split(",") if k.strip()])
        print(
            f"{rel:70s} expert_keys={n_keys:3d} "
            f"bc_coef={cfg.get('expert_bc_coef')} bc_steps={cfg.get('expert_bc_steps')} "
            f"combo_file={Path(str(cfg.get('combo_file') or '')).name or '-'} "
            f"ppo={cfg.get('ppo_epochs')} ent=({cfg.get('ent_coef_tac')},{cfg.get('ent_coef_mac')})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
