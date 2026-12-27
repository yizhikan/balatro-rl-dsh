"""循环测试：不停「开新局 → 一键接管打到结束 → 开新局」，专门抓自动接管的 bug。

用在两处：
  · 窗口上的「循环测试」按钮（`copilot/ui_qt.py`）
  · 命令行 `python -m copilot --loop-test [--loop-max-runs N]`

每跑完一局会记一行到 `logs/copilot_loop.txt`（人看）和 `logs/copilot_loop.jsonl`（机器看）：
  局号 / seed / 结果（通关 or 挂在第几底注）/ 自动动作步数 / 失败次数 / 重建失败次数 / 用时。

⚠️ 它是**真游戏**上的测试（发真 RPC）。想快、想安全的话对着模拟器跑：
    external\\PRNT\\.venv\\Scripts\\jackdaw.exe serve --port 12399
    python -m copilot --no-boot --port 12399 --loop-test --loop-max-runs 3
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from copilot.advisor import STATE_ZH

ROOT = Path(__file__).resolve().parent.parent

#: 这些「失败」其实只是等一等（不算 bug）
_WAIT_WORDS = ("刚变了", "正在关上", "一直在变", "等一下", "没停")

#: 连续多少次「真做不了」就当卡住了（这是要抓的 bug）
_MAX_STUCK = 30


def _is_wait(msg: str) -> bool:
    return any(k in str(msg or "") for k in _WAIT_WORDS)


class LoopTester:
    """开新局 → 自动接管 → 记录 → 再开新局。`iteration()` 跑一步。"""

    def __init__(
        self,
        copilot: Any,
        *,
        deck: str = "RED",
        stake: str = "WHITE",
        seeds: list[str] | None = None,
        max_runs: int = 0,
        log_txt: str | Path | None = None,
        log_jsonl: str | Path | None = None,
        on_event: Any = None,
    ) -> None:
        self.cp = copilot
        self.deck = str(deck or "RED").upper()
        self.stake = str(stake or "WHITE").upper()
        self.seeds = [str(s) for s in (seeds or [])]
        self.max_runs = int(max_runs or 0)
        self.log_txt = Path(log_txt) if log_txt else ROOT / "logs" / "copilot_loop.txt"
        self.log_jsonl = Path(log_jsonl) if log_jsonl else ROOT / "logs" / "copilot_loop.jsonl"
        self.on_event = on_event if callable(on_event) else None
        self.run_idx = 0
        self.need_new = True
        self.stopped = False
        self.runs: list[dict[str, Any]] = []
        self._run: dict[str, Any] = {}
        self._down = 0
        self._stuck = 0
        self._last_state = ""
        self._started_at = time.time()

    # -- 记录 ---------------------------------------------------------------

    def _say(self, text: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {text}"
        try:
            self.log_txt.parent.mkdir(parents=True, exist_ok=True)
            with self.log_txt.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:  # noqa: BLE001
            pass
        if self.on_event is not None:
            try:
                self.on_event(line)
            except Exception:  # noqa: BLE001
                pass

    def _append_json(self, row: dict[str, Any]) -> None:
        try:
            self.log_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with self.log_jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except Exception:  # noqa: BLE001
            pass

    # -- 一局的起止 ---------------------------------------------------------

    def _new_run(self) -> tuple[bool, str]:
        self.run_idx += 1
        seed = self.seeds[self.run_idx - 1] if self.run_idx - 1 < len(self.seeds) else ""
        try:
            self.cp.start_new(deck=self.deck, stake=self.stake, seed=seed)
        except Exception as exc:  # noqa: BLE001
            msg = f"新开第 {self.run_idx} 局失败：{type(exc).__name__}: {exc}"
            self._say(msg)
            return False, msg
        try:
            self.cp.clear_cache()
            self.cp.rearm_auto()
        except Exception:  # noqa: BLE001
            pass
        self.need_new = False
        self._stuck = 0
        self._run = {
            "run": self.run_idx,
            "seed": seed or "随机",
            "deck": self.deck,
            "stake": self.stake,
            "t0": time.time(),
            "ok": 0,
            "wait": 0,
            "fails": 0,
            "rebuild_fail": 0,
            "fail_msgs": [],
        }
        self._say(f"=== 第 {self.run_idx} 局开始（{self.deck}/{self.stake}，seed={seed or '随机'}）===")
        return True, f"第 {self.run_idx} 局开始"

    def _finish_run(self, live: dict[str, Any], why: str) -> dict[str, Any]:
        r = dict(self._run or {})
        r.pop("t0", None)
        r.update(
            {
                "ante": int(live.get("ante_num") or 0),
                "round": int(live.get("round_num") or 0),
                "money": int(live.get("money") or 0),
                "won": bool(live.get("won")),
                "final_state": str(live.get("state") or ""),
                "why": why,
                "seconds": round(time.time() - float((self._run or {}).get("t0", time.time())), 1),
            }
        )
        self.runs.append(r)
        self._append_json(r)
        verdict = "通关 🎉" if r["won"] else f"没通关（ante {r['ante']} round {r['round']}）"
        self._say(
            f"--- 第 {r['run']} 局结束：{verdict} · 自动动作 {r['ok']} 步 · 等 {r['wait']} 次 · "
            f"失败 {r['fails']} 次 · 重建失败 {r['rebuild_fail']} 次 · 用时 {r['seconds']}s ---"
        )
        if r["fail_msgs"]:
            self._say("    失败样例：" + " ｜ ".join(r["fail_msgs"][:3]))
        return r

    # -- 一步 ---------------------------------------------------------------

    def iteration(self) -> dict[str, Any]:
        """跑一步循环，返回 {"kind":..., "message":...}（给界面/终端显示用）。"""
        if self.stopped:
            return {"kind": "end", "message": "循环测试已经停了"}

        live = self.cp._poll(tries=1, delay=0.0)
        if live is None:
            self._down += 1
            if self._down >= 15:
                self.stopped = True
                msg = "连续读不到 gamestate —— 游戏可能崩了 / BalatroBot 掉线，循环测试停了"
                self._say("!!! " + msg)
                return {"kind": "error", "message": msg}
            return {"kind": "wait", "message": f"读不到 gamestate（第 {self._down} 次）"}
        self._down = 0

        state = str(live.get("state") or "")
        won = bool(live.get("won"))
        self._last_state = state

        if self.need_new:
            ok, msg = self._new_run()
            return {"kind": "start" if ok else "error", "message": msg}

        # 一局结束：挂了 / 通关 / 回到主菜单
        if state == "GAME_OVER" or won or state in ("MENU", "", "UNKNOWN"):
            why = "通关" if won else ("回到主菜单" if state in ("MENU", "", "UNKNOWN") else "挂了")
            r = self._finish_run(live, why)
            if self.max_runs and self.run_idx >= self.max_runs:
                self.stopped = True
                msg = f"跑完 {self.run_idx} 局，循环测试结束"
                self._say("=== " + msg + " ===")
                return {"kind": "end", "message": msg}
            self.need_new = True
            return {"kind": "end", "message": f"第 {r['run']} 局结束（{why}），准备开下一局"}

        ok, msg = self.cp.auto_step()
        if ok:
            self._run["ok"] = int(self._run.get("ok", 0)) + 1
            self._stuck = 0
            return {"kind": "play", "message": msg}
        if _is_wait(msg):
            self._run["wait"] = int(self._run.get("wait", 0)) + 1
            return {"kind": "wait", "message": msg}

        # 真做不了
        self._run["fails"] = int(self._run.get("fails", 0)) + 1
        if msg.startswith("重建局面失败"):
            self._run["rebuild_fail"] = int(self._run.get("rebuild_fail", 0)) + 1
        msgs = self._run.setdefault("fail_msgs", [])
        if len(msgs) < 8 and msg not in msgs:
            msgs.append(msg)
        self._stuck += 1
        if self._stuck >= _MAX_STUCK:
            self.stopped = True
            out = (
                f"连续 {self._stuck} 次做不了（state={STATE_ZH.get(state, state)}）——"
                f"像是卡住了，循环测试停了：{msg}"
            )
            self._say("!!! " + out)
            return {"kind": "error", "message": out}
        return {"kind": "fail", "message": msg}

    # -- 汇总 ---------------------------------------------------------------

    def summary(self) -> str:
        n = len(self.runs)
        if not n:
            return f"循环测试：跑了 0 局（第 {self.run_idx} 局进行中）"
        wins = sum(1 for r in self.runs if r.get("won"))
        ants = [r.get("ante", 0) for r in self.runs]
        fails = sum(r.get("fails", 0) for r in self.runs)
        steps = sum(r.get("ok", 0) for r in self.runs)
        return (
            f"循环测试：{n} 局，通关 {wins} 局（{wins / n * 100:.0f}%）"
            f"，平均 ante {sum(ants) / n:.2f}，自动动作 {steps} 步，失败 {fails} 次"
        )
