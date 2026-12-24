"""Phase 0 差分测试 A 侧：PRNT 环境（jackdaw 0.3.2 + balatro-fast）状态导出。

用法:  <PRNT venv python> src/dump_prnt.py [种子数=20] [输出文件]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from prnt.env import FastBalatroVecEnv
from prnt.seeds import DEV_500

ACT_SELECT_BLIND = 1274  # 见 crates/balatro-fast/src/constants.rs


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("logs/phase0_prnt_states.json")

    seeds = list(DEV_500[:n])
    env = FastBalatroVecEnv(1, back_keys=["b_red"], stakes=[1], seed=0, num_threads=1)

    records: dict[str, dict[str, dict]] = {}
    for seed in seeds:
        env.reset(seeds=[seed])
        pre = json.loads(env.snapshot_env(0))
        env.step(np.array([ACT_SELECT_BLIND]))
        post = json.loads(env.snapshot_env(0))
        records[seed] = {"pre": pre, "post": post}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"side": "prnt (jackdaw 0.3.2)", "seeds": seeds, "states": records},
                   ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"PRNT 侧导出 {len(seeds)} 个种子 → {out_path}")


if __name__ == "__main__":
    main()
