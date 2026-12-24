"""[诊断] 新观测维度的统计（有没有 NaN / 越界 / 常数列 / 尺度过大）——CPU only，不占 GPU。"""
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

NEW_GLOBAL = {
    279: "利息/5", 280: "超cap闲置现金", 281: "星球数/4", 282: "塔罗数/4", 283: "幻灵数/4",
    284: "能成对子", 285: "能成双对", 286: "能成三条", 287: "能成顺子", 288: "能成同花",
    289: "能成葫芦", 290: "能成四条", 291: "能成同花顺", 292: "能成五条",
    293: "最优一手ratio/4", 294: "能否一手清", 295: "需手数/剩余手数",
    296: "同花距离", 297: "顺子距离", 298: "Σ叠筹码(对数)", 299: "Σ叠倍率(对数)",
    300: "DNA可触发", 301: "Φ_now/10", 302: "上一步ΔΦ", 303: "本手最好候选ΔΦ/2",
    304: "永恒数", 305: "易腐数", 306: "租赁数", 307: "易腐最少剩余/5", 308: "非永恒数",
    309: "持Madness", 310: "Madness纯赚", 311: "Dagger安全",
}


def main() -> int:
    stake = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    env = FastBalatroVecEnv(16, back_keys=["b_red"], stakes=[stake], seed=17, num_threads=4)
    batch = env.reset()
    rng = np.random.default_rng(4)
    cols: list[np.ndarray] = []
    pv16: list[np.ndarray] = []
    pv17: list[np.ndarray] = []
    for _ in range(1500):
        cols.append(batch.global_feats[:, 279:312].copy())
        prev = batch.play_previews
        pv16.append(prev[:, :, 16].max(axis=1).copy())
        pv17.append(prev[:, :, 17].max(axis=1).copy())
        acts = np.empty(16, dtype=np.int64)
        for i in range(16):
            legal = np.flatnonzero(batch.action_mask[i])
            acts[i] = int(rng.choice(legal)) if legal.size else 1274
        batch = env.step(acts)
    G = np.concatenate(cols, axis=0)
    print(f"stake={stake}  样本 {G.shape[0]:,} 行")
    print(f"{'idx':>4} {'含义':<20} {'min':>7} {'max':>7} {'mean':>7} {'std':>7} {'>0占比':>7}")
    for j, name in NEW_GLOBAL.items():
        c = G[:, j - 279]
        print(f"{j:>4} {name:<20} {c.min():7.3f} {c.max():7.3f} {c.mean():7.3f} {c.std():7.3f}"
              f" {100 * (c > 0).mean():6.1f}%")
    p16 = np.concatenate(pv16)
    p17 = np.concatenate(pv17)
    print(f"preview row16(每候选成长ΔΦ/2) max-of-candidates: max={p16.max():.3f} >0占比={100 * (p16 > 0).mean():.1f}%")
    print(f"preview row17(喂几个小丑/4)   max-of-candidates: max={p17.max():.3f} >0占比={100 * (p17 > 0).mean():.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
