"""防空转自检：模型一直挑「换位置/整理手牌」时，自动接管必须很快停下，不能死循环。

做法：用假的 `select_action`（永远返回某个换位动作）逼出循环，看 `auto_step()` 会不会
在 `_MAX_FREE_STREAK` 步内收手。

用法： python copilot\\_selftest_noloop.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from jackdaw.core import Game  # noqa: E402
from jackdaw.engine.actions import SelectBlind  # noqa: E402

from copilot._selftest_buyanduse_offline import SimBackend  # noqa: E402
from prnt.live_steam import action_id_to_jackdaw_action  # noqa: E402

FREE_KINDS = {"SortHand", "SwapHandLeft", "SwapHandRight", "SwapJokersLeft", "SwapJokersRight"}


def free_action_ids(cp: Any) -> list[int]:
    """当前 mask 里的「换位/整理」类动作 id。"""
    obs = cp._obs()
    ids = np.nonzero(np.asarray(obs["action_mask"]).astype(bool))[0]
    out = []
    for aid in ids:
        try:
            act = action_id_to_jackdaw_action(int(aid))
        except Exception:  # noqa: BLE001
            continue
        if type(act).__name__ in FREE_KINDS:
            out.append(int(aid))
    return out


def order_changing_free_id(cp: Any, *, avoid: set[tuple], exclude: int | None = None) -> int | None:
    """找一个「换了之后顺序会变、而且这个顺序还没见过」的换位动作。"""
    from copilot.advisor import _order_key

    game = cp.game
    assert game is not None
    for aid in free_action_ids(cp):
        if aid == exclude:
            continue
        try:
            act = action_id_to_jackdaw_action(aid)
            probe = game.clone()
            probe.step(act)
            key = _order_key(probe)
        except Exception:  # noqa: BLE001
            continue
        if key not in avoid:
            return aid
    return None


def main() -> int:
    g = Game.new("b_red", 1, "DEMO0001", None)
    g.step(SelectBlind())
    g.debug_add(key="j_lusty_joker")
    g.debug_add(key="j_smiley")
    backend = SimBackend(g)

    import copilot.advisor as advisor

    ckpt = next(
        str(ROOT / rel)
        for rel in ("models/v4_stages/stageC_best_ema.pt", "models/v32_stages/stage7_best_ema.pt", "models/v32_stages/stage6_best_ema.pt")
        if (ROOT / rel).is_file()
    )
    cp = advisor.Copilot(ckpt, device="cpu", top_k=3, backend=backend)
    live = cp._poll()
    assert live is not None
    cp._rebuild(live)
    from copilot.advisor import _MAX_FREE_STREAK, _order_key

    aid = order_changing_free_id(cp, avoid={_order_key(cp.game)})
    if aid is None:
        print("[SKIP] 当前局面没有能改变顺序的换位动作")
        return 0
    print("逼模型一直选：", aid, action_id_to_jackdaw_action(aid))

    real_select = advisor.select_action
    pick: dict[str, Any] = {"aid": aid}

    def always_free(model, obs, mask, **kw):  # noqa: ANN001, ANN003
        m = np.asarray(mask).astype(bool).copy()
        m[:] = False
        m[pick["aid"]] = True
        return pick["aid"], [(pick["aid"], 1.0)]

    advisor.select_action = always_free

    # 第 1 轮：一直点同一个换位 → 第 2 次就应该被「会换回去」挡住
    print("\n[A] 同一个换位反复点：")
    ok1, msg1 = cp.auto_step()
    print(f"  第 1 次 ok={ok1} | {msg1}")
    ok2, msg2 = cp.auto_step()
    print(f"  第 2 次 ok={ok2} | {msg2}")

    # 第 2 轮：每次点一个「换了会到新顺序」的换位 → 最多 _MAX_FREE_STREAK 次就得停
    print("\n[B] 一直换到不同顺序（真·连续空转）：")
    stopped_at = None
    try:
        for i in range(10):
            nxt = order_changing_free_id(cp, avoid=cp._order_seen | {_order_key(cp.game)})
            if nxt is None:
                print("  （没有新的顺序可换了）")
                break
            pick["aid"] = nxt
            ok, msg = cp.auto_step()
            print(f"  第 {i+1} 次 ok={ok} | {msg}")
            if not ok:
                stopped_at = i + 1
                break
    finally:
        advisor.select_action = real_select

    print("\nfree_streak =", cp._free_streak, "| 见过的顺序数 =", len(cp._order_seen))
    if not ok2 and stopped_at is not None and stopped_at <= _MAX_FREE_STREAK + 1:
        print(f"[OK] 换回原顺序被挡住（第 2 次就停）；连续空转在第 {stopped_at} 次收手")
        return 0
    print("[FAIL] 还有可能死循环：ok2=", ok2, "stopped_at=", stopped_at)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
