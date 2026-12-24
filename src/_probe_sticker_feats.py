"""[一次性] 抽查贴纸/毁牌组合特征是否真的会亮（金注下 Eternal/Perishable/Rental 才会刷）。"""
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


def main() -> int:
    env = FastBalatroVecEnv(8, back_keys=["b_red"], stakes=[8], seed=99, num_threads=2)
    batch = env.reset()
    rng = np.random.default_rng(3)
    mx = np.zeros(8)
    steps = 0
    for _ in range(1200):
        g = batch.global_feats
        mx = np.maximum(mx, g[:, 304:312].max(axis=0))
        acts = np.empty(8, dtype=np.int64)
        for i in range(8):
            legal = np.flatnonzero(batch.action_mask[i])
            acts[i] = int(rng.choice(legal)) if legal.size else 1274
        batch = env.step(acts)
        steps += 1
    names = ["永恒数", "易腐数", "租赁数", "易腐最少剩余/5", "非永恒数", "持Madness", "Madness纯赚", "Dagger安全"]
    print(f"{steps} 步随机 rollout（金注）里各维最大值：")
    for i, n in enumerate(names):
        print(f"  g[{304 + i}] {n:14s} max={mx[i]:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
