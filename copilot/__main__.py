"""助手入口：`python -m copilot`（或 `scripts\\run_copilot.bat`）。

流程：
  1. 连上 BalatroBot（默认 http://127.0.0.1:12346）。
  2. 你在游戏里**任何阶段**都行（出牌 / 商店 / 卡包 / 结算 / 选盲注）；
     只在主菜单时才会替你开一局（`--start` 则强制开新局）。
  3. 之后你正常玩，它每 0.35s 看一次局面：**按你看到的信息重建当前局面** →
     模型算「下一步最佳行动」→ 中文建议显示在置顶小窗（或终端）里。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from copilot import DEFAULT_WEIGHTS, default_checkpoint  # noqa: E402
from copilot.advisor import Copilot, CopilotState  # noqa: E402
from copilot.server import AdviceServer  # noqa: E402


def pick_default_checkpoint() -> str | None:
    return default_checkpoint()


def _setup_headless_log() -> Path | None:
    """`pythonw`（无黑框）启动 → 把打印都写进 `logs\\copilot_gui.txt`。

    有控制台时（`python.exe`）不动，日志照旧打在终端里。
    """
    exe = Path(sys.executable).name.lower()
    if "pythonw" not in exe and sys.stdout is not None and sys.stderr is not None:
        return None
    try:
        log_dir = ROOT / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        path = log_dir / "copilot_gui.txt"
        f = path.open("w", encoding="utf-8", buffering=1)
        f.write(f"=== copilot 无黑框启动 {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        f.flush()
        sys.stdout = f
        sys.stderr = f
        return path
    except Exception:  # noqa: BLE001
        return None


def _print_console(state: CopilotState) -> None:
    adv = state.advice
    head = f"[{time.strftime('%H:%M:%S')}] {state.state_zh or state.state_en} · ante {state.ante}/{state.round_num} · ${state.money} · {state.status}"
    print(head, flush=True)
    if state.message:
        print(f"   ({state.message})", flush=True)
    if not adv:
        print("   （暂无建议）", flush=True)
        return
    for a in adv:
        print(f"   {a.rank}. {a.label}  {a.prob * 100:.0f}%", flush=True)


def _mod_hint() -> str:
    """看 Balatro 目录的注入器状态，给一句可操作的提示（只读检查，不改任何东西）。"""
    from pathlib import Path as _P

    for guess in (
        _P(r"D:\SteamLibrary\steamapps\common\Balatro"),
        _P(r"C:\Program Files (x86)\Steam\steamapps\common\Balatro"),
        _P(r"C:\Program Files\Steam\steamapps\common\Balatro"),
    ):
        if not guess.is_dir():
            continue
        if (guess / "winmm.dll").is_file():
            return "mod 注入器已开启 ✓（若仍连不上：游戏是否已用 mod 方式启动？）"
        if (guess / "winmm.dll.off").is_file():
            return (
                "mod 现在是【关闭】的：先双击 scripts\\game_mods_on.bat，再重启游戏，"
                "然后重新跑本工具"
            )
    return ""


def main(argv: list[str] | None = None) -> int:
    _setup_headless_log()  # pythonw（无黑框）启动时，把打印写进 logs\copilot_gui.txt
    p = argparse.ArgumentParser(prog="python -m copilot", description="Balatro 助手（只读建议）")
    p.add_argument("--checkpoint", default=None, help="模型权重 .pt（默认取 models/ 下最好的 v32 权重）")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=12346, help="BalatroBot 端口")
    p.add_argument("--web-port", type=int, default=0, help=">0 则另开一个网页面板（默认不开，用原生小窗）")
    p.add_argument("--device", default="cpu", help="cpu 或 cuda")
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--poll", type=float, default=0.35, help="轮询间隔（秒）")
    p.add_argument("--start", action="store_true", help="【写请求】让工具开新局（默认只 attach 你自己开的局）")
    p.add_argument("--deck", default="RED")
    p.add_argument("--stake", default="WHITE")
    p.add_argument("--seed", default="")
    p.add_argument("--no-ema", action="store_true", help="用 ckpt['model'] 而不是 EMA 权重")
    p.add_argument("--quiet", action="store_true", help="终端不打印建议")
    p.add_argument("--once", action="store_true", help="只算一次就退出（自检用）")
    p.add_argument("--console", action="store_true", help="不开窗口，只在终端刷建议")
    p.add_argument("--no-topmost", action="store_true", help="窗口不置顶")
    p.add_argument("--demo", action="store_true", help="不连游戏：用本地假对局演示界面（看 UI 用）")
    p.add_argument("--auto", action="store_true", help="【写请求】自动接管：让模型自己打（窗口里也有按钮）")
    p.add_argument(
        "--loop-test",
        action="store_true",
        help="【写请求】循环测试：自动接管 → 打完一局 → 自动开新局 → 再来（抓自动接管的 bug，"
        "记录写到 logs\\copilot_loop.txt）",
    )
    p.add_argument("--loop-max-runs", type=int, default=0, help="循环测试跑几局后停（0=一直跑）")
    p.add_argument("--loop-seeds", default="", help="循环测试依次用的 seed（逗号分隔，留空=每局随机）")
    p.add_argument(
        "--loop-gui",
        action="store_true",
        help="【写请求】开小窗并**直接进入循环测试**（等同开窗后点「循环测试」按钮）",
    )
    p.add_argument("--no-boot", action="store_true", help="不自动开 mod/游戏（自己已经弄好环境时用）")
    p.add_argument("--boot-timeout", type=float, default=180.0, help="等 BalatroBot 就绪的最长秒数")
    p.add_argument(
        "--no-restart",
        action="store_true",
        help="（兼容旧参数；现在默认就不会自动重开）",
    )
    p.add_argument(
        "--auto-restart",
        action="store_true",
        help="若游戏已经打到一半，3 秒后自动重开一局（会作废当前这局）",
    )
    args = p.parse_args(argv)

    ckpt = args.checkpoint or pick_default_checkpoint()
    print(f"模型：{ckpt or '（随机基线）'}", flush=True)

    backend = None
    if args.demo:
        from jackdaw.core import Game

        from copilot.test_copilot_offline import FakeBalatroBot

        backend = FakeBalatroBot(Game.new("b_red", 1, args.seed or "7AMAID6H", None))
        print("演示模式：用 jackdaw 假对局当「实时游戏」（不连真游戏）", flush=True)

    copilot = Copilot(
        ckpt,
        host=args.host,
        port=args.port,
        device=args.device,
        top_k=args.top_k,
        use_ema=not args.no_ema,
        backend=backend,
    )
    if not args.demo:
        # 一键启动：开 mod（注入器）→ 开游戏 → 等 BalatroBot 就绪
        if args.no_boot:
            try:
                health = copilot.health()
                print(f"BalatroBot：{health}", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(
                    "连不上 BalatroBot（--no-boot 不会自动开 mod/游戏）。\n"
                    + (f"  提示：{_mod_hint()}\n" if _mod_hint() else "")
                    + f"  错误：{type(exc).__name__}: {exc}",
                    flush=True,
                )
                return 2
        else:
            from copilot import boot

            print("准备环境：mod → 游戏 → BalatroBot …", flush=True)
            if not boot.wait_ready(host=args.host, port=args.port, timeout=args.boot_timeout):
                print(
                    "没等到 BalatroBot。常见原因：Steam 没登录 / 游戏没启动 / mod 没生效。\n"
                    + (f"  提示：{_mod_hint()}" if _mod_hint() else ""),
                    flush=True,
                )
                return 2

    server: AdviceServer | None = None
    if args.web_port:
        server = AdviceServer(port=args.web_port).start()
        print(f"网页面板（可选）：{server.url}", flush=True)

    # 挂上当前局面（任何阶段都行）：
    #   · 窗口模式（默认）→ 不在这里等，窗口自己会反复尝试；挂上了/没挂上都看得到，还能点「重开一局」
    #   · 终端模式（--console / --once）→ 在这里等到挂上为止
    gui_mode = (not args.console) and (not args.once) and (not args.loop_test)
    if args.loop_gui:
        gui_mode = True  # 窗口 + 循环测试（不是纯终端）
    if not gui_mode:
        while True:
            try:
                if args.start and not args.demo:
                    view = copilot.start_new(deck=args.deck, stake=args.stake, seed=args.seed)
                    break
                if copilot.ensure_attached(
                    deck=args.deck, stake=args.stake, seed=args.seed
                ):
                    view = copilot.backend.handle("gamestate", {})
                    break
                msg = copilot.state.message
                if msg and msg != getattr(copilot, "_last_attach_msg", None):
                    copilot._last_attach_msg = msg  # type: ignore[attr-defined]
                    print(msg, flush=True)
                if args.auto_restart and not copilot.is_fresh(copilot.backend.handle("gamestate", {})):
                    for _ in range(3):
                        time.sleep(1.0)
                    view = copilot.start_new(deck=args.deck, stake=args.stake, seed=args.seed)
                    break
                time.sleep(1.5)
            except Exception as exc:  # noqa: BLE001
                print(f"attach 失败：{type(exc).__name__}: {exc}（重试中）", flush=True)
                time.sleep(1.5)
        print(
            f"已挂上：seed={view.get('seed')} deck={view.get('deck')} stake={view.get('stake')}",
            flush=True,
        )

    # 默认：原生置顶小窗（Qt）；--console 则终端刷
    if gui_mode:
        from copilot.ui_qt import run_window

        print("打开助手小窗…（关掉窗口即退出）", flush=True)
        try:
            return run_window(
                copilot,
                poll=args.poll,
                topmost=not args.no_topmost,
                on_restart=lambda d, s: copilot.start_new(deck=d, stake=s, seed=args.seed),
                deck=args.deck,
                stake=args.stake,
                seed=args.seed,
                loop=args.loop_gui,
            )
        except ImportError as exc:  # 没装 PySide6
            print(f"[warn] 没有 Qt（{exc}），退回终端模式", flush=True)

    last_print = 0.0
    last_status = ""
    auto_fails = 0
    try:
        if args.loop_test:
            # 循环测试：自动接管 → 打完一局 → 自动开新局 → 再来
            from copilot.loop_test import LoopTester

            tester = LoopTester(
                copilot,
                deck=args.deck,
                stake=args.stake,
                seeds=[s for s in args.loop_seeds.split(",") if s.strip()],
                max_runs=args.loop_max_runs,
            )
            print(f"循环测试开始（{args.deck}/{args.stake}，最多 {args.loop_max_runs or '无限'} 局）",
                  flush=True)
            while not tester.stopped:
                res = tester.iteration()
                print(f"[循环测试] {res['kind']}: {res['message']}", flush=True)
                if server:
                    server.set_state(copilot.state.to_dict())
                time.sleep(0.35)
            print(tester.summary(), flush=True)
            return 0
        while True:
            if args.auto:
                ok, msg = copilot.auto_step()
                wait_note = any(k in msg for k in ("刚变了", "正在关上", "一直在变", "等一下"))
                auto_fails = 0 if (ok or wait_note) else auto_fails + 1
                if server:
                    server.set_state(copilot.state.to_dict())
                print(f"[{time.strftime('%H:%M:%S')}] 自动 {msg}", flush=True)
                if args.once:
                    break
                if auto_fails >= 5:
                    print("自动接管连续 5 步做不了（多半是空转/过渡态），先停下；"
                          "在游戏里动一下或去掉 --auto 重跑。", flush=True)
                    break
                time.sleep(max(0.25, args.poll))
                continue
            st = copilot.tick()
            if server:
                server.set_state(st.to_dict())
            changed = st.advice != getattr(copilot, "_last_shown", None) or st.status != last_status
            if changed:
                copilot._last_shown = st.advice  # type: ignore[attr-defined]
                last_status = st.status
                if not args.quiet and time.time() - last_print > 0.2:
                    _print_console(st)
                    last_print = time.time()
            if args.once:
                break
            time.sleep(max(0.05, args.poll))
    except KeyboardInterrupt:
        print("\n退出（助手不会改你的存档；建议只读）", flush=True)
    finally:
        if server:
            server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
