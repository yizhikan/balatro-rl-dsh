"""[诊断] `--growth-shaping` 的量级：同种子同动作跑两遍（k=0.03 vs k=0），
逐局对比 reward 总量 → 看 shaping 在总回报里占多大一块。"""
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


def run(k: float, steps: int = 3000, seed: int = 5, stake: int = 1) -> tuple[np.ndarray, int]:
    env = FastBalatroVecEnv(16, back_keys=["b_red"], stakes=[stake], seed=seed, num_threads=2,
                            auto_reset=True, growth_shaping=k, reward_mode="milestone_ante")
    batch = env.reset()
    rng = np.random.default_rng(11)
    tot = np.zeros(16, dtype=np.float64)
    for _ in range(steps):
        acts = np.empty(16, dtype=np.int64)
        for i in range(16):
            legal = np.flatnonzero(batch.action_mask[i])
            acts[i] = int(rng.choice(legal)) if legal.size else 1274
        batch = env.step(acts)
        tot += batch.rewards
    return tot, steps * 16


def main() -> int:
    a, n = run(0.03)
    b, _ = run(0.0)
    diff = a - b
    print(f"跑了 {n:,} 步（16 env × 3000 步，白注随机策略）")
    print(f"  k=0.03 总回报 mean={a.mean():+.3f}   k=0   总回报 mean={b.mean():+.3f}")
    print(f"  shaping 部分 mean={diff.mean():+.3f}  |shaping|/|总回报| = "
          f"{abs(diff.mean()) / max(1e-9, abs(a.mean())):.2%}")
    print(f"  shaping 每步均值={diff.mean() / 3000:+.6f}  最大单局={diff.max():+.3f} 最小单局={diff.min():+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
