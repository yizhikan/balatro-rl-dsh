"""离线测「买并立刻用」（BuyAndUse）：确认它被正确拆成 buy + use 两条 RPC。

不连真游戏：用 jackdaw 的 `Game` 当假游戏 + 一个把小 RPC 翻译成引擎动作的假后端。
用法： python copilot\\_selftest_buyanduse_offline.py
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jackdaw.core import Game, Legality  # noqa: E402
from jackdaw.engine.actions import (  # noqa: E402
    BuyAndUse,
    BuyCard,
    CashOut,
    Discard,
    NextRound,
    OpenBooster,
    PickPackCard,
    PlayHand,
    Reroll,
    SelectBlind,
    SkipBlind,
    SkipPack,
    UseConsumable,
)


class SimBackend:
    """把 BalatroBot 的 RPC 打到一局 sim 上（够用就行）。"""

    def __init__(self, game: Game) -> None:
        self.game = game
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def handle(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = dict(params or {})
        self.calls.append((method, params))
        if method == "health":
            return {"status": "ok"}
        if method == "gamestate":
            return self.game.bot_view()
        act: Any
        if method == "play":
            act = PlayHand(card_indices=tuple(params["cards"]))
        elif method == "discard":
            act = Discard(card_indices=tuple(params["cards"]))
        elif method == "use":
            targets = tuple(params.get("cards") or ())
            act = UseConsumable(card_index=int(params["consumable"]),
                                target_indices=targets or None)
        elif method == "buy":
            if "pack" in params:
                act = OpenBooster(card_index=int(params["pack"]))
            else:
                act = BuyCard(shop_index=int(params["card"]))
        elif method == "reroll":
            act = Reroll()
        elif method == "next_round":
            act = NextRound()
        elif method == "cash_out":
            act = CashOut()
        elif method == "select":
            act = SelectBlind()
        elif method == "skip":
            act = SkipBlind()
        elif method == "pack":
            targets = tuple(params.get("cards") or ())
            act = PickPackCard(card_index=int(params["card"]), target_indices=targets or None)
        elif method == "skip_pack":
            act = SkipPack()
        elif method == "rearrange":
            self._rearrange(params)
            return self.game.bot_view()
        elif method == "sell":
            raise AssertionError(f"假后端没实现 sell：{params}")
        else:
            raise AssertionError(f"假后端没实现这个 RPC：{method} {params}")
        self.game.step(act)
        return self.game.bot_view()

    def _rearrange(self, params: dict[str, Any]) -> None:
        """`rearrange` 给的是**下标排列**（新顺序里第 i 位 = 原来第 want[i] 张）→ 用一串 swap 实现。"""
        from jackdaw.engine.actions import SwapHandRight, SwapJokersRight

        for key, swap, area in (
            ("hand", SwapHandRight, "hand"),
            ("jokers", SwapJokersRight, "jokers"),
        ):
            perm = list(params.get(key) or [])
            if not perm:
                continue
            cur = [c["key"] for c in ((self.game.bot_view().get(area) or {}).get("cards") or [])]
            if len(perm) != len(cur):
                raise AssertionError(f"{key}: 顺序长度不对 {len(perm)} != {len(cur)}")
            want = [cur[i] for i in perm]
            guard = 0
            while cur != want and guard < len(cur) * len(cur) + 4:
                guard += 1
                for i in range(len(cur)):
                    if cur[i] == want[i]:
                        continue
                    j = cur.index(want[i])
                    self.game.step(swap(idx=j - 1))
                    cur[j - 1], cur[j] = cur[j], cur[j - 1]
                    break
            if cur != want:
                raise AssertionError(f"{key}: rearrange 没排成 {cur} != {want}")


def to_shop_with_consumable(seed: str = "DEMO0001") -> Game:
    """造一局「商店里有一张能立刻用掉的塔罗/星球」的局面。"""
    g = Game.new("b_red", 1, seed, None)
    g.step(SelectBlind())
    for _ in range(20):
        if g.phase == "round_eval":
            break
        best, bt = None, -1.0
        for k in range(1, min(5, len(g.hand)) + 1):
            for combo in itertools.combinations(range(len(g.hand)), k):
                try:
                    t = g.preview_play(list(combo)).total
                except Exception:  # noqa: BLE001
                    continue
                if t > bt:
                    bt, best = t, combo
        g.step(PlayHand(card_indices=best))
    if g.phase == "round_eval":
        g.step(CashOut())
    assert g.phase == "shop", g.phase
    g.debug_set(money=60)
    for _ in range(200):
        # 注意：`Legality.BALATROBOT` 里没有 BuyAndUse（它不是单条 RPC），要用 VANILLA 看
        acts = g.legal_actions(Legality.VANILLA)
        if any(isinstance(a, BuyAndUse) for a in acts):
            return g
        g.debug_restock_shop()
    raise SystemExit("重掷 200 次都没出现「买了就能用」的消耗牌")


def main() -> int:
    g = to_shop_with_consumable()
    backend = SimBackend(g)
    from copilot.advisor import Copilot

    ckpt = next(
        str(ROOT / rel)
        for rel in ("models/v4_stages/stageC_best_ema.pt", "models/v32_stages/stage7_best_ema.pt", "models/v32_stages/stage6_best_ema.pt")
        if (ROOT / rel).is_file()
    )
    cp = Copilot(ckpt, device="cpu", top_k=3, backend=backend)
    live = cp._poll()
    assert live is not None
    game = cp._rebuild(live)
    acts = list(game.legal_actions(Legality.VANILLA))
    targets = [a for a in acts if isinstance(a, BuyAndUse)]
    shop_keys = [c.get("key") for c in ((live.get("shop") or {}).get("cards") or [])]
    print("商店牌:", shop_keys)
    print("合法动作:", [type(a).__name__ for a in acts])
    if not targets:
        print("[FAIL] 这个商店局面里没有 BuyAndUse 合法动作")
        return 1
    target = targets[0]
    print("选中:", target)
    before_money = float(live.get("money") or 0)
    before_consumables = len(((live.get("consumables") or {}).get("cards") or []))
    backend.calls.clear()
    cp._send(game, target)
    after = backend.handle("gamestate", {})
    after_money = float(after.get("money") or 0)
    after_consumables = len(((after.get("consumables") or {}).get("cards") or []))
    print("RPC 顺序:", [(m, p) for m, p in backend.calls])
    print(f"钱 {before_money} → {after_money}；消耗牌 {before_consumables} → {after_consumables}")
    # 注意：像「皇帝」这种用完会造出新的塔罗，所以消耗牌数量不一定回到原数
    ok = (
        [m for m, _ in backend.calls if m in ("buy", "use")][:2] == ["buy", "use"]
        and after_money < before_money
    )
    print("[OK]" if ok else "[FAIL]", "buy + use 两条 RPC 正确" if ok else "拆解不对")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
