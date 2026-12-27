"""助手离线自检：用 jackdaw 的 `Game` 假冒「真实游戏」（FakeBackend 提供 gamestate）。

验证三条：
  1. 模型能从本地 ckpt 加载（v3.2 的 467 维 ckpt 在现在的 479 维 env 上照样能跑）；
  2. 「人类」走一步 → 工具能从新的 gamestate **重建**出当前局面（不是猜动作）；
  3. 每步都能给出建议（top-1/top-2 + 概率 + 中文标签）。

用法： python copilot\\test_copilot_offline.py [--steps 30] [--seed 7AMAID6H]
"""
from __future__ import annotations

import argparse
import itertools
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jackdaw.core import Game, Legality  # noqa: E402
from jackdaw.engine.actions import Discard, PlayHand, SelectBlind  # noqa: E402

from copilot.advisor import Copilot  # noqa: E402
from prnt.live_steam import STAKE_FROM_BOT  # noqa: E402


class FakeBalatroBot:
    """假装是 BalatroBot 的 HTTP-RPC：只支持只读的 gamestate / health。"""

    def __init__(self, game: Game) -> None:
        self.game = game

    def handle(self, method: str, params: dict | None = None) -> dict:
        if method == "health":
            return {"status": "ok", "fake": True}
        if method == "gamestate":
            return self.game.bot_view()
        raise AssertionError(f"助手不该发写请求：{method}")


def pick_default_checkpoint() -> str:
    for rel in ("models/v4_stages/stageC_best_ema.pt", "models/v32_stages/stage7_best_ema.pt", "models/v32_stages/stage6_best_ema.pt"):
        p = ROOT / rel
        if p.is_file():
            return str(p)
    raise SystemExit("找不到本地权重，请用 --checkpoint 指定")


def scripted_human_action(game: Game, rng: random.Random):
    """「人类」会做的一步：多半是出牌/弃牌子集，偶尔选盲注/整理手牌。"""
    state = str(game.bot_view().get("state"))
    legal = game.legal_actions(Legality.BALATROBOT)
    if state == "SELECTING_HAND":
        hand_len = len(game.hand)
        k = rng.randint(1, min(3, hand_len))
        combo = tuple(sorted(rng.sample(range(hand_len), k)))
        return Discard(card_indices=combo) if rng.random() < 0.45 else PlayHand(card_indices=combo)
    if not legal:
        legal = game.legal_actions(Legality.VANILLA)
    if not legal:
        # ROUND_EVAL 之类：用 CashOut / NextRound 兜底
        from jackdaw.engine.actions import CashOut, NextRound

        for cand in (NextRound(), CashOut()):
            try:
                t = game.clone()
                t.step(cand)
                return cand
            except Exception:  # noqa: BLE001
                continue
        return None
    return legal[rng.randrange(len(legal))]


def model_advice_action(advice, game: Game):
    """把「模型的建议」变成 jackdaw 动作（模拟人照着建议点）：跳过目标选择类 id。"""
    from prnt.live_steam import action_id_to_jackdaw_action

    for a in advice:
        try:
            act = action_id_to_jackdaw_action(int(a.action_id))
        except Exception:  # noqa: BLE001  目标选择类（1359..1376）等
            continue
        try:
            probe = game.clone()
            probe.step(act)  # 有些建议在当前局面其实执行不了（需要选目标的卡包/塔罗）
        except Exception:  # noqa: BLE001
            continue
        return act
    legal = game.legal_actions(Legality.BALATROBOT)
    return legal[0] if legal else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--seed", default="7AMAID6H")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--mode", choices=("random", "advice"), default="random")
    args = ap.parse_args()

    ckpt = args.checkpoint or pick_default_checkpoint()
    game = Game.new("b_red", 1, args.seed, None)
    fake = FakeBalatroBot(game)

    copilot = Copilot(ckpt, device="cpu", top_k=3, backend=fake)
    print(f"模型：{ckpt}（{copilot.meta.get('weight_source')}，step={copilot.meta.get('global_step')}）")
    print(f"FakeBackend 开局：seed={args.seed} state={game.bot_view()['state']}")

    view = copilot.attach()
    print(f"attach 后：state={view['state']} ante={view['ante_num']} round={view['round_num']}")

    rng = random.Random(0)
    ok_steps = 0
    for step in range(args.steps):
        # 先算当前局面的建议
        st = copilot.tick()
        if not st.advice:
            print(f"step {step}: 没建议（status={st.status} msg={st.message}）")
            break
        if step % 5 == 0:
            top = " | ".join(f"{a.label} {a.prob * 100:.0f}%" for a in st.advice)
            print(f"step {step}: {st.state_zh} ante={st.ante} 建议 → {top}")

        # 「人类」走一步（直接改 fake 的 game，模拟鼠标点击）
        if args.mode == "advice":
            act = model_advice_action(st.advice, game)
            if act is None or game.bot_view().get("state") == "GAME_OVER":
                print(f"  step {step}: 建议里没有可直接执行的动作 / 本局结束，停止")
                break
        else:
            act = scripted_human_action(game, rng)
        if act is None:
            print(f"  step {step}: 该状态没有可执行动作（state={game.bot_view().get('state')}），跳过")
            break
        try:
            game.step(act)
        except Exception as exc:  # noqa: BLE001
            print(f"  human action 失败：{type(exc).__name__}: {exc}（换一步）")
            continue

        # 工具应该能重建出新局面并给出建议
        st2 = copilot.tick()
        if st2.status == "sync_failed":
            print(f"  [FAIL] 第 {step} 步没法重建局面：人做了 {type(act).__name__}；{st2.message}")
            print("         建议：", [a.label for a in st2.advice])
            continue
        ok_steps += 1
        if st2.status == "ok" and "已跟上当前局面" not in st2.message:
            print(f"  status={st2.status} {st2.message}")

    print(f"\n重建成功 {ok_steps}/{args.steps} 步；状态={copilot.state.status}")
    print("中文名字示例：手牌", copilot.state.hand[:3], "| 小丑", copilot.state.jokers[:3],
          "| 盲注", copilot.state.blind_name)
    if copilot.shadow is not None:
        from jackdaw.bridge.viewdiff import diff_views

        diffs = diff_views(copilot.shadow.bot_view(), game.bot_view()).diffs
        print(f"重建的对局 vs 真实游戏：{len(diffs)} 处不同（隐藏替身正常）"
              + (f"，如 {[str(d.path) for d in diffs[:5]]}" if diffs else ""))
    return 0 if copilot.state.sync_failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
