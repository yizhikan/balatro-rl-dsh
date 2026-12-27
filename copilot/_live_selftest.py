"""联调自测：把「人类」用脚本演出来（真游戏 + 真 BalatroBot），让助手跟着走一遍。

用途：验证助手在**真游戏**里能不能跟上每一步（尤其商店）。

用法（先让助手跑起来，比如 `python -m copilot --console`，它会自己开新局）：
    python copilot\\_live_selftest.py --moves 14 --sleep 3.0

行为：attach 到当前这局（必须还是开局未动），然后每步挑一个「安全」动作做：
  BLIND_SELECT  → 选盲注
  SELECTING_HAND → 打出前 3 张
  ROUND_EVAL    → 下一回合 / 收钱
  SHOP          → 先停一会（让助手算商店建议），再「进入下一回合」
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jackdaw.bridge.live import LiveAdapter  # noqa: E402
from jackdaw.core import Legality  # noqa: E402
from jackdaw.engine.actions import CashOut, NextRound, PlayHand, SelectBlind  # noqa: E402
from prnt.live_steam import UrllibLiveBackend  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--moves", type=int, default=14)
    ap.add_argument("--sleep", type=float, default=3.0)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=12346)
    args = ap.parse_args()

    backend = UrllibLiveBackend(host=args.host, port=args.port, timeout=20.0)
    adapter = LiveAdapter(backend, label="auto-human")
    view = adapter.attach()
    print(f"auto-human attached: seed={view.get('seed')} state={view.get('state')}", flush=True)
    game = adapter.game

    for i in range(args.moves):
        state = str(game.bot_view().get("state"))
        act = None
        if state == "BLIND_SELECT":
            legal = game.legal_actions(Legality.BALATROBOT)
            act = next((a for a in legal if isinstance(a, SelectBlind)), None)
        elif state == "SELECTING_HAND":
            n = min(3, len(game.hand))
            act = PlayHand(card_indices=tuple(range(n)))
        elif state == "ROUND_EVAL":
            act = NextRound()
        elif state == "SHOP":
            print(f"  [{i}] SHOP —— 等助手算建议（{max(args.sleep, 8):.0f}s）…", flush=True)
            time.sleep(max(args.sleep, 8.0))
            act = NextRound()
        if act is None:
            print(f"  [{i}] state={state} 没有可做的动作，跳过", flush=True)
            time.sleep(args.sleep)
            continue
        try:
            adapter.step(act)
            print(f"  [{i}] human: {type(act).__name__} → state={game.bot_view().get('state')}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"  [{i}] human 动作失败 {type(act).__name__}: {type(exc).__name__}: {exc}", flush=True)
        time.sleep(args.sleep)
    print("auto-human done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
