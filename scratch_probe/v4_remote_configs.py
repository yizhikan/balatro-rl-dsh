"""[只读] 打印租用机上 v4 各 run 的 config.json 摘要，用来对齐「从头训练」的配方。

用法： python src/_remote_run.py scratch_probe/v4_remote_configs.py <run_dir ...>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

RUNS = Path("/root/balatro-rl/runs/v4")


def summarize(path: Path) -> None:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    print(f"\n=== {path.parent.name} ({path.parent.parent.name}) ===")
    defaults = {
        "aux_coef": 0.25, "future_coef": 0.05, "money_coef": 0.1,
    }
    for key in sorted(cfg):
        val = cfg[key]
        if val in (0, 0.0, False, None, "", []):
            continue
        if key in ("run_dir",):
            continue
        print(f"  {key} = {val!r}")
    _ = defaults


def main() -> int:
    targets = sys.argv[1:]
    if not targets:
        targets = [
            "final_v40_long_chain_refined_to1300m/stageA_50gold_lr6250e_800u",
            "full_v4_macro_heads_nofaildrive_from185_20u",
            "full_v4_long20m_r01",
            "final_v40_stage1_mix_lr625e_500u",
        ]
    for t in targets:
        p = RUNS / t / "config.json"
        if p.exists():
            summarize(p)
        else:
            print(f"[missing] {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
