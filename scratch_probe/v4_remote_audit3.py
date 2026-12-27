"""[只读] v4 结果 json 的关键数字 + 长链脚本头部（init 来源）。"""
from __future__ import annotations

import json
from pathlib import Path

R = Path("/root/balatro-rl/scratch_v4/results")
names = [
    "v4_macrohead_lr4x_best_endless_dev200.json",
    "v4_ensemble_s7_macrohead195_dev200.json",
    "v4_ensemble_old185_macrohead195_dev200.json",
    "v4_ensemble_s7_long18_best185_dev200.json",
    "v4_ensemble_macrohead39_macrohead37_dev200.json",
    "v4_ensemble_macrohead39_macrohead36_dev200.json",
    "v4_ensemble3_member15_w2525_dev200.json",
    "v41_s192_pure_win_planner_dev200.json",
]
for n in names:
    p = R / n
    if not p.exists():
        print(f"{n}: 缺")
        continue
    d = json.loads(p.read_text(encoding="utf-8"))
    keep = {k: v for k, v in d.items()
            if isinstance(v, (int, float, str, bool)) and "seed" not in k.lower()}
    print(f"{n}: {json.dumps(keep, ensure_ascii=False)[:300]}")

print("\n== run_v40_long_chain.sh 前 34 行 ==")
sh = Path("/root/balatro-rl/scratch_v4/run_v40_long_chain.sh")
print("\n".join(sh.read_text(encoding="utf-8", errors="replace").splitlines()[:34]))
