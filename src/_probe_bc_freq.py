"""[诊断] 专家/组合 BC 标签到底有多频繁触发（如果占比很大，BC 就会盖过 PPO）。"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRNT_SRC = ROOT / "external" / "PRNT" / "src"
if str(PRNT_SRC) not in sys.path:
    sys.path.insert(0, str(PRNT_SRC))
_VENV_PY = ROOT / "external" / "PRNT" / ".venv" / "Scripts" / "python.exe"
if _VENV_PY.exists() and Path(sys.executable).resolve() != _VENV_PY.resolve():
    raise SystemExit(subprocess.call([str(_VENV_PY), str(Path(__file__).resolve()), *sys.argv[1:]]))

import numpy as np  # noqa: E402

from prnt.env import FastBalatroVecEnv  # noqa: E402
from prnt.train import (  # noqa: E402
    EXPERT_CORE_JOKERS,
    EXPERT_GROWTH_JOKERS,
    combo_partner_map,
    expert_center_ids,
    expert_shop_labels,
)


def main() -> int:
    ids = expert_center_ids(tuple(EXPERT_GROWTH_JOKERS + EXPERT_CORE_JOKERS))
    combo = combo_partner_map(str(ROOT / "logs" / "combos_verified.json"))
    env = FastBalatroVecEnv(16, back_keys=["b_red"], stakes=[1], seed=3, num_threads=2)
    batch = env.reset()
    rng = np.random.default_rng(1)
    n_steps = 3000
    n_shop_steps = 0
    n_labeled = 0
    for _ in range(n_steps):
        lab = expert_shop_labels(batch, ids, combo)
        n_labeled += int((lab >= 0).sum())
        n_shop_steps += int(((np.argmax(batch.global_feats[:, :7], axis=1)) == 3).sum())
        acts = np.empty(16, dtype=np.int64)
        for i in range(16):
            legal = np.flatnonzero(batch.action_mask[i])
            acts[i] = int(rng.choice(legal)) if legal.size else 1274
        batch = env.step(acts)
    print(f"16 env × {n_steps} 步（金注随机策略）")
    print(f"  商店步数     : {n_shop_steps:,}  ({100 * n_shop_steps / (16 * n_steps):.1f}% of 所有步)")
    print(f"  拿到 BC 标签 : {n_labeled:,}  ({100 * n_labeled / (16 * n_steps):.2f}% of 所有步, "
          f"{100 * n_labeled / max(1, n_shop_steps):.1f}% of 商店步)")
    print(f"  专家名单 {len(ids)} 张 / 组合对 {sum(len(v) for v in combo.values()) // 2} 对")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
