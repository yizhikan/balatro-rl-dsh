"""环境自检：打印扩展版本维度，跑几步 env 确认可用（训练前/装完扩展后跑一次）。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "external" / "PRNT" / "src"))

from prnt.env import (  # noqa: E402
    D_GLOBAL, D_PRIV, D_PREVIEW, D_TOKEN, FastBalatroVecEnv,
)
from prnt import _fast  # noqa: E402

print(f"D_GLOBAL={D_GLOBAL} D_PRIV={D_PRIV} D_TOKEN={D_TOKEN} D_PREVIEW={D_PREVIEW}")
EXPECTED = (479, 86, 34, 18)  # [v3.3] +12 维「本局历史统计」g[467..479]（v3.1 时是 467）
assert (D_GLOBAL, D_PRIV, D_TOKEN, D_PREVIEW) == EXPECTED, (
    f"扩展版本不对（应为 {EXPECTED}）"
)

env = FastBalatroVecEnv(2, back_keys=["b_red"], stakes=[1], seed=1, num_threads=2)
b = env.reset()
import numpy as np  # noqa: E402

for _ in range(5):
    acts = np.array([int(np.flatnonzero(b.action_mask[i])[0]) for i in range(2)], dtype=np.int64)
    b = env.step(acts)
print("env ok | global", b.global_feats.shape, "| previews", b.play_previews.shape,
      "| tokens", b.tok_feats.shape)
print("consumable preview block g[312:342] max =", float(b.global_feats[:, 312:342].max()))
print("combo_probe:", _fast.combo_probe(["j_square"], 4, 1, "VERIFY", False)[:3])
print("OK")
