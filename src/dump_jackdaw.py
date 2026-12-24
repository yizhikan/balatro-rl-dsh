"""Phase 0 差分测试 B 侧：独立 jackdaw 1.3.0 状态导出。

用法:  <jackdaw venv python> src/dump_jackdaw.py <A侧JSON> [输出文件]
注意: 必须在 balatro-rl 目录下运行，否则 external/jackdaw 的源码目录会遮蔽已安装的包。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from jackdaw.core import Game
from jackdaw.engine.actions import SelectBlind


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("需要传入 A 侧的 JSON（用于读取相同的种子列表）")
    src = Path(sys.argv[1])
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("logs/phase0_jackdaw_states.json")

    seeds: list[str] = json.loads(src.read_text(encoding="utf-8"))["seeds"]

    records: dict[str, dict[str, dict]] = {}
    for seed in seeds:
        game = Game.new(back="b_red", stake=1, seed=seed)
        pre = game.to_dict()
        game.step(SelectBlind())
        post = game.to_dict()
        records[seed] = {"pre": pre, "post": post}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"side": "jackdaw 1.3.0", "seeds": seeds, "states": records},
                   ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"jackdaw 侧导出 {len(seeds)} 个种子 → {out_path}")


if __name__ == "__main__":
    main()
