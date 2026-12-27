"""定位「助手影子跟丢」的那一步：打印 live vs shadow 的差异与最接近的候选动作。

用法： python copilot\\_debug_desync.py [--steps 130] [--seed 7AMAID6H]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jackdaw.core import Game, Legality  # noqa: E402

from copilot.advisor import Copilot, candidate_actions, _same_view  # noqa: E402
from copilot.test_copilot_offline import (  # noqa: E402
    FakeBalatroBot,
    model_advice_action,
    pick_default_checkpoint,
)


def diff_keys(a: dict, b: dict) -> list[str]:
    out = []
    for k in sorted(set(a) | set(b)):
        va, vb = a.get(k), b.get(k)
        if not _same_view({"v": va}, {"v": vb}):
            out.append(k)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=130)
    ap.add_argument("--seed", default="7AMAID6H")
    args = ap.parse_args()

    game = Game.new("b_red", 1, args.seed, None)
    copilot = Copilot(pick_default_checkpoint(), device="cpu", top_k=3, backend=FakeBalatroBot(game))
    copilot.attach()
    for step in range(args.steps):
        st = copilot.tick()
        if not st.advice:
            print("no advice", st.status, st.message)
            return 0
        act = model_advice_action(st.advice, game)
        if act is None:
            print(f"step {step}: 没有可执行建议，停")
            return 0
        before = game.bot_view()
        game.step(act)
        live = game.bot_view()
        st2 = copilot.tick()
        if st2.status == "sync_failed":
            print(f"\n=== 第 {step} 步跟丢：人做了 {type(act).__name__} {act} ===")
            print("影子 state:", before.get("state"), "→ live state:", live.get("state"))
            sh = copilot.shadow.bot_view()
            print("影子 vs live 差异键:", diff_keys(sh, live))
            for k in diff_keys(sh, live):
                print(f"  {k}: shadow={json.dumps(sh.get(k), ensure_ascii=False)[:200]}")
                print(f"  {' ' * len(k)}  live  ={json.dumps(live.get(k), ensure_ascii=False)[:200]}")
            # 找最接近的候选
            from jackdaw.bridge.viewdiff import diff_views

            best = []
            for cand in candidate_actions(copilot.shadow):
                try:
                    t = copilot.shadow.clone()
                    t.step(cand)
                except Exception:  # noqa: BLE001
                    continue
                d = diff_keys(t.bot_view(), live)
                dv = diff_views(t.bot_view(), live)
                rows = [(str(x.path), str(x.sim)[:60], str(x.live)[:60]) for x in dv.diffs]
                best.append((len(rows), len(d), type(cand).__name__, str(cand)[:70], rows[:6]))
            best.sort()
            print("\n最接近的候选动作（diff_views 差异数 / 原始差异键数）:")
            for row in best[:5]:
                print("  n_diff=%d n_keys=%d %s %s" % (row[0], row[1], row[2], row[3]))
                for r in row[4]:
                    print("      ", r)
            return 0
    print("全部跟随成功。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
