"""探针：把一局 sim 走完几个阶段，存下每个阶段的 bot_view + player_view 样本。

用于写 bot_view → player_view 转换器时对照字段。
输出：logs/pv_<phase>_<STATE>.json 与 logs/bv_<phase>_<STATE>.json
"""
from __future__ import annotations

import itertools
import json
import random
import sys
from pathlib import Path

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
    SkipPack,
    SelectBlind,
)

LOGS = ROOT / "logs"
SEEN: set[str] = set()


def dump(tag: str, g: Game) -> None:
    bv, pv = g.bot_view(), g.player_view(0)
    (LOGS / f"bv_{tag}.json").write_text(json.dumps(bv, ensure_ascii=False, indent=1), encoding="utf-8")
    (LOGS / f"pv_{tag}.json").write_text(json.dumps(pv, ensure_ascii=False, indent=1), encoding="utf-8")
    SEEN.add(tag)
    print(f"  dumped {tag}: state={bv.get('state')} phase={pv.get('phase')} hand={len(pv.get('hand') or [])} "
          f"jokers={len(pv.get('jokers') or [])} deck={len(pv.get('deck') or [])} "
          f"shop={'y' if pv.get('shop') else 'n'} pack={'y' if pv.get('pack') else 'n'} "
          f"blind={'y' if pv.get('blind') else 'n'}", flush=True)


def best_play(g: Game):
    """出当前能出的最高分组合（枚举子集，用引擎的 preview_play 打分）。"""
    n = len(g.hand)
    best, best_total = None, -1.0
    for k in range(1, min(5, n) + 1):
        for combo in itertools.combinations(range(n), k):
            try:
                sc = g.preview_play(list(combo))
            except Exception:  # noqa: BLE001
                continue
            if sc.total > best_total:
                best, best_total = combo, sc.total
    return (PlayHand(card_indices=best) if best else None), best_total


def main() -> None:
    rng = random.Random(3)
    g = Game.new("b_red", 1, "DEMO0001", None)
    for step in range(2000):
        phase, bv = g.phase, g.bot_view()
        state = str(bv.get("state"))
        tag = f"{phase}_{state}"
        if tag not in SEEN:
            dump(tag, g)
        if len(SEEN) >= 8:
            break
        legal = g.legal_actions(Legality.BALATROBOT)
        if phase == "selecting_hand":
            act, total = best_play(g)
            need = max(0.0, float(g.blind.chips) - float(g.chips)) if g.blind else 1e9
            if total < need and g.discards_left > 0:
                n = len(g.hand)
                k = min(5, max(1, n - 3))
                act = Discard(card_indices=tuple(range(k)))
        elif phase == "blind_select":
            act = SelectBlind()
        elif phase == "round_eval":
            act = CashOut()
        elif phase == "shop":
            names = {type(a).__name__ for a in legal}
            order = []
            if "BuyCard" in names:
                order.append(BuyCard)
            if "OpenBooster" in names:
                order.append(OpenBooster)
            if "Reroll" in names:
                order.append(Reroll) if False else None
            if "NextRound" in names:
                order.append(NextRound)
            pool = [a for a in legal if type(a) in order]
            act = pool[0] if pool and rng.random() < 0.7 else (pool[-1] if pool else None)
        elif phase == "pack_opening":
            picks = [a for a in legal if type(a) in (PickPackCard, BuyAndUse, SkipPack)]
            act = picks[rng.randrange(len(picks))] if picks else (legal[0] if legal else None)
        else:
            act = legal[0] if legal else None
        if act is None:
            print(f"  停在第 {step} 步：phase={phase} state={state}")
            break
        try:
            g.step(act)
        except Exception as exc:  # noqa: BLE001
            legal2 = list(g.legal_actions(Legality.BALATROBOT))
            if not legal2:
                print(f"  步 {step} {type(act).__name__} 失败且无动作：{type(exc).__name__}: {exc}")
                break
            g.step(legal2[rng.randrange(len(legal2))])
    print("阶段样本:", sorted(SEEN))
    print("最终 phase:", g.phase, "ante", g.ante, "round", g.round)


if __name__ == "__main__":
    main()
