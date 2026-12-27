"""生成 README / Release 用的「助手小窗」截图（**不用开游戏**：拿 jackdaw 假对局当实时游戏）。

做法：用真权重在一个红牌组·金注的假对局上走几步（模型自己选的），
停在「手牌 + 小丑都在、建议是出牌/弃牌」那种最能代表实际用法的局面，
然后把 Qt 小窗 `grab()` 成 PNG。

用法：python scripts/make_screenshot.py [--out docs/assistant_screenshot.png]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "external" / "PRNT" / "src"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/assistant_screenshot.png")
    ap.add_argument("--deck", default="b_red")
    ap.add_argument("--stake", type=int, default=8)  # 8 = 金注
    ap.add_argument("--seed", default="7AMAID6H")
    ap.add_argument("--max-steps", type=int, default=60)
    ap.add_argument("--delay", type=int, default=1600, help="窗口显示多久后抓图（毫秒）")
    args = ap.parse_args()

    from jackdaw.core import Game

    from copilot import default_checkpoint
    from copilot.advisor import Copilot
    from copilot.test_copilot_offline import FakeBalatroBot

    ckpt = default_checkpoint()
    game = Game.new(args.deck, args.stake, args.seed, None)
    fake = FakeBalatroBot(game)
    copilot = Copilot(ckpt, device="cpu", top_k=3, backend=fake)
    print("模型:", ckpt)
    copilot.attach()

    # 让「模型自己」走几步，走到一个适合截图的局面
    best = None
    for step in range(args.max_steps):
        st = copilot.tick()
        if not st.advice:
            break
        bv = game.bot_view()
        state = str(bv.get("state") or "")
        n_jokers = len(((bv.get("jokers") or {}).get("cards") or []))
        has_pct = any(a.prob < 0.99 for a in st.advice)
        label = st.advice[0].label
        score = 0
        if state == "SELECTING_HAND":
            score += 3
            if "弃掉" in label or "打出" in label:
                score += 3
            if has_pct:
                score += 2
        elif state == "SHOP":
            score += 2
        score += min(n_jokers, 3)
        if best is None or score > best[0]:
            best = (score, step, state, n_jokers, label)
        if state == "SELECTING_HAND" and n_jokers >= 2 and ("弃掉" in label or "打出" in label) and has_pct:
            break
        # 用模型建议里的动作往下走（模拟「用户按建议打」）
        try:
            from copilot.test_copilot_offline import model_advice_action

            act = model_advice_action(st.advice, game)
            if act is None:
                break
            game.step(act)
        except Exception as exc:  # noqa: BLE001
            print("  走到这步停:", type(exc).__name__, exc)
            break
    print("最优局面:", best)

    # 回到那个最优局面重新 attach（从当前 game 状态直接算也行，只要建议好看）
    st = copilot.tick()
    print("截图时建议:", [(a.label, f"{a.prob * 100:.0f}%") for a in st.advice])
    print("状态:", st.state_zh, "ante", st.ante, "round", st.round_num)

    # ---- 渲染窗口并抓图 ----
    out = _ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    from PySide6 import QtCore, QtWidgets

    from copilot.ui_qt import CopilotWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    app.setApplicationName("Balatro 助手")
    win = CopilotWindow(
        copilot,
        poll=0.35,
        topmost=False,
        on_restart=lambda _d, _s: None,  # 让「开始新局」按钮也出现（真实窗口就有）
        deck="RED",
        stake="GOLD",
        seed="",
    )
    win.move(40, 40)
    win.show()
    win.start_worker()

    def shoot() -> None:
        pix = win.grab()
        ok = pix.save(str(out))
        print(f"写出 {out}（{pix.width()}x{pix.height()}，{out.stat().st_size / 1024:.0f} KB）" if ok else "保存失败")
        QtCore.QTimer.singleShot(200, app.quit)

    QtCore.QTimer.singleShot(args.delay, shoot)
    app.exec()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
