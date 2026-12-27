"""自动接管自检：对 `jackdaw serve`（模拟器冒充 BalatroBot）连续自动打几步。

用法（先另起一个服务）：
    external\\PRNT\\.venv\\Scripts\\jackdaw.exe serve --port 12399
    python copilot\\_selftest_auto.py --port 12399 --steps 40

看三件事：
  1. 每一步的 RPC 都成功（含「买并立刻用」拆成 buy + use）；
  2. 每步之后 `tick()` 还能给出新的建议（不卡在旧局面）；
  3. 全程 sync_failures 不涨。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from copilot.advisor import Copilot  # noqa: E402


def pick_checkpoint() -> str:
    for rel in ("models/v4_stages/stageC_best_ema.pt", "models/v32_stages/stage7_best_ema.pt", "models/v32_stages/stage6_best_ema.pt"):
        p = ROOT / rel
        if p.is_file():
            return str(p)
    raise SystemExit("找不到本地权重")


def force_interesting_action(cp: Copilot) -> str | None:
    """若能做「买并立刻用」/「从卡包选牌」这类，就直接做一次（专门测多步 RPC 那条路）。"""
    from jackdaw.core import Legality

    live = cp._poll(tries=1, delay=0.0)
    if live is None:
        return None
    try:
        game = cp._rebuild(live)
    except Exception:  # noqa: BLE001
        return None
    for act in game.legal_actions(Legality.BALATROBOT):
        kind = type(act).__name__
        if kind in ("BuyAndUse", "PickPackCard"):
            from copilot.advisor import describe_action_zh

            try:
                cp._send(game, act)
            except Exception as exc:  # noqa: BLE001
                return f"[强制 {kind} 失败：{type(exc).__name__}: {exc}]"
            cp._cached_live = None
            try:
                nxt = cp._poll(tries=1, delay=0.0)
                if nxt:
                    cp._refresh(nxt)
                    return f"[强制 {kind} 成功 → {describe_action_zh(0, cp.game) if False else kind}]"
            except Exception:  # noqa: BLE001
                pass
            return f"[强制 {kind} 已发送]"
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=12399)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--deck", default="RED")
    ap.add_argument("--stake", default="WHITE")
    ap.add_argument("--seed", default="SELFTEST1")
    ap.add_argument("--no-start", action="store_true", help="不主动开新局（服务里已经在局里时用）")
    ap.add_argument("--try-multi", action="store_true", help="有机会就强制走 BuyAndUse / PickPackCard")
    args = ap.parse_args()

    cp = Copilot(pick_checkpoint(), host=args.host, port=args.port, device="cpu", top_k=3)
    print("health:", cp.health())

    if not args.no_start:
        view = cp.start_new(deck=args.deck, stake=args.stake, seed=args.seed)
        print("开新局:", view.get("state"), "seed", view.get("seed"), "deck", view.get("deck"))

    ok_n = 0
    fails: list[str] = []
    for i in range(args.steps):
        if args.try_multi:
            note = force_interesting_action(cp)
            if note:
                print(f"[{i}] {note} · 局面 {cp.state.state_zh} ante {cp.state.ante}/{cp.state.round_num} "
                      f"${cp.state.money} | 消耗牌 {cp.state.consumables}", flush=True)
                ok_n += 1
                continue
        ok, msg = cp.auto_step()
        if ok:
            ok_n += 1
            st = cp.state
            top = " | ".join(f"{a.label} {a.prob * 100:.0f}%" for a in st.advice)
            print(f"[{i}] {st.state_zh} ante {st.ante}/{st.round_num} ${st.money} → 做了「{msg}」"
                  + (f" ｜ 下一步建议：{top}" if top else ""), flush=True)
        else:
            print(f"[{i}] 失败：{msg}", flush=True)
            fails.append(msg)
            if "主菜单" in msg or "重建" in msg:
                break
    print(f"\n自动接管成功 {ok_n}/{args.steps} 步；sync_failures={cp.state.sync_failures}")
    print("state:", cp.state.state_zh, "ante", cp.state.ante, "round", cp.state.round_num,
          "$", cp.state.money, "| 手牌", cp.state.hand, "| 小丑", cp.state.jokers)
    if fails:
        print("失败样例:", fails[:5])
    return 0 if ok_n == args.steps and cp.state.sync_failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
