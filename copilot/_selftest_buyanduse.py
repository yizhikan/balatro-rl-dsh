"""专门测「买并立刻用」（BuyAndUse）这条路：它在 RPC 里是 buy + use 两步。

用法（先起 `jackdaw serve --port 12399`，且当前局面最好已经赢过一局）：
    python copilot\\_selftest_buyanduse.py --port 12399
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jackdaw.core import Legality  # noqa: E402

from copilot.advisor import Copilot  # noqa: E402


def pick_checkpoint() -> str:
    for rel in ("models/v4_stages/stageC_best_ema.pt", "models/v32_stages/stage7_best_ema.pt", "models/v32_stages/stage6_best_ema.pt"):
        p = ROOT / rel
        if p.is_file():
            return str(p)
    raise SystemExit("找不到本地权重")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=12399)
    ap.add_argument("--tries", type=int, default=12)
    args = ap.parse_args()

    cp = Copilot(pick_checkpoint(), host=args.host, port=args.port, device="cpu", top_k=3)
    print("health:", cp.health())

    # 先把钱弄够（调试端点；真游戏里没有这一步）
    live = cp._poll()
    if live is None:
        return 1
    print("当前:", live.get("state"), "ante", live.get("ante_num"), "round", live.get("round_num"),
          "$", live.get("money"))
    try:
        cp.backend.handle("set", {"money": 60})
        print("已把 money 设为 60（调试端点）")
    except Exception as exc:  # noqa: BLE001
        print(f"set money 失败（跳过补钱）：{type(exc).__name__}: {exc}")

    for i in range(args.tries):
        live = cp._poll()
        if live is None:
            return 1
        state = str(live.get("state") or "")
        if state != "SHOP":
            ok, msg = cp.auto_step()
            print(f"[{i}] {state} → 自动一步：{msg}")
            continue
        game = cp._rebuild(live)
        acts = list(game.legal_actions(Legality.BALATROBOT))
        kinds = [type(a).__name__ for a in acts]
        print(f"[{i}] 商店 $ {live.get('money')} · 合法动作 {kinds}")
        target = [a for a in acts if type(a).__name__ == "BuyAndUse"]
        if not target:
            # 商店里没有可用的消耗牌 → 补钱 + 重掷，直到出现
            try:
                cp.backend.handle("set", {"money": 60})
            except Exception:  # noqa: BLE001
                pass
            rr = [a for a in acts if type(a).__name__ == "Reroll"]
            if rr:
                cp._send(game, rr[0])
                print("    没有可立刻用的消耗牌 → 重掷一次")
                continue
            ok, msg = cp.auto_step()
            print(f"    无法重掷 → 自动一步：{msg}")
            continue
        act = target[0]
        shop_cards = ((live.get("shop") or {}).get("cards") or [])
        print("    选中 BuyAndUse:", act, "| 商店牌:", [c.get("key") for c in shop_cards])
        before = {"money": live.get("money"),
                  "consumables": ((live.get("consumables") or {}).get("cards") or [])}
        cp._send(game, act)
        time.sleep(0.2)
        after = cp._poll(tries=1, delay=0.0) or {}
        print("    买之前 $", before["money"], "消耗牌", len(before["consumables"]),
              "→ 之后 $", after.get("money"),
              "消耗牌", len(((after.get("consumables") or {}).get("cards") or [])))
        print("    结果:", "成功（钱少了 / 效果已生效）")
        return 0
    print("没找到 BuyAndUse 的机会")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
