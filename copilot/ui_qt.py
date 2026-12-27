"""原生置顶小窗（Qt）：**打开就弹一个面板**，随你的游戏实时刷新，不再需要浏览器。

布局：
  ┌ Balatro 助手         [一键接管][开始新局] ☑置顶 ●状态 ┐
  │ 牌组 [红色（默认）▾]    注级 [白注（最低难度）▾]        │
  │ 消息/状态                                                │
  │ ★ 建议（大字）                                   xx%     │
  │ 2 ...                                            yy%     │
  │ 3 ...                                            zz%     │
  │ 阶段 / 底注·回合 / 盲注 / 分数 / 手数弃牌 / 钱            │
  │ 手牌 · 小丑 · 消耗牌                                      │
  │ 模型 · 已操作步数 · 重建失败 · 时间                        │
  └──────────────────────────────────────────────────────────┘
"""
from __future__ import annotations

import html
import os
import threading
import time
from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets

QSS = """
QWidget#root { background: #c1c7d0; }
QLabel { color: #1b2027; font-family: "Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI"; }
QLabel#title { font-size: 15px; font-weight: 700; letter-spacing: 1px; color: #151a21; }
QLabel#pill { font-size: 12px; padding: 2px 10px; border-radius: 10px; background: #aeb6c2; color: #274a6b; }
QLabel#pill[st="ok"] { background: #a9c9ad; color: #17512c; }
QLabel#pill[st="waiting"] { background: #b6bcc6; color: #4d5560; }
QLabel#pill[st="sync_failed"] { background: #d5bb9c; color: #70430f; }
QLabel#pill[st="error"] { background: #d9b2b0; color: #7e1c24; }
QLabel#msg { color: #4d5560; font-size: 11px; }
QFrame#card { background: #d3d7de; border: 1px solid #a4aab5; border-radius: 9px; }
QFrame#cardTop { background: #c2dcc6; border: 1px solid #6fa27c; border-radius: 9px; }
QLabel#advLabel { font-size: 15px; font-weight: 600; color: #1b2027; }
QLabel#advLabelTop { font-size: 21px; font-weight: 700; color: #14341f; }
QLabel#advRank { color: #6d7480; font-size: 12px; }
QLabel#pct { color: #464e59; font-size: 13px; }
QLabel#pctTop { color: #17522f; font-size: 15px; font-weight: 700; }
QProgressBar#bar { background: #b6bcc6; border: none; border-radius: 2px; max-height: 4px; }
QProgressBar#barTop { background: #a8c4ad; border: none; border-radius: 2px; max-height: 4px; }
QProgressBar#bar::chunk { background: #3f6f9f; }
QProgressBar#barTop::chunk { background: #2f8a52; }
QLabel#cellKey { color: #5f6672; font-size: 10px; }
QLabel#cellVal { font-size: 13px; font-weight: 600; color: #1b2027; }
QLabel#cardsKey { color: #5f6672; font-size: 10px; }
QLabel#cardsVal { font-size: 13px; letter-spacing: 1px; color: #1b2027; }
QLabel#cardsValLight {
  font-size: 14px; letter-spacing: 1px;
  color: #14181e; background: #dde1e7;
  border: 1px solid #a4aab5; border-radius: 7px;
  padding: 5px 8px;
}
QLabel#foot { color: #5f6672; font-size: 10px; }
QCheckBox { color: #4d5560; font-size: 11px; }
QPushButton#btn {
  color: #262c34; background: #d3d7de; border: 1px solid #9aa1ac;
  border-radius: 8px; padding: 4px 10px; font-size: 11px;
}
QPushButton#btn:hover { background: #dee2e8; color: #12171d; }
QPushButton#btn[on="true"] {
  color: #17512c; background: #a9c9ad; border: 1px solid #6fa27c;
}
QPushButton#btn[on="true"]:hover { background: #b8d4bb; }
QComboBox {
  color: #1b2027; background: #d3d7de; border: 1px solid #9aa1ac;
  border-radius: 7px; padding: 2px 6px; font-size: 11px;
}
QComboBox QAbstractItemView { background: #d3d7de; color: #1b2027; }
"""

_SUIT_RED = ("♥", "♦")
_SUIT_BLACK = ("♠", "♣")


def _cards_html(items: Any) -> str:
    """手牌 → 富文本：♥♦ 红，♠♣ 黑（整个面板是浅色底，所以黑就是真黑）。"""
    seq = [str(x) for x in (items or [])]
    if not seq:
        return '<span style="color:#6d7480;">—</span>'
    parts = []
    for t in seq:
        safe = html.escape(t).replace(" ", "&nbsp;")
        if any(s in t for s in _SUIT_RED):
            color = "#a82722"
        elif any(s in t for s in _SUIT_BLACK):
            color = "#14181e"
        else:
            color = "#6d7480"  # 暗牌 / 没花色
        parts.append(f'<span style="color:{color}; font-weight:700;">{safe}</span>')
    return "&nbsp;&nbsp;".join(parts)


def _advice_html(text: str) -> str:
    """建议那一行里的牌上色：♥♦ 红、♠♣ 黑（面板浅底，直接上字色就行）。"""
    s = str(text or "")
    if not s:
        return ""
    out = []
    for tok in s.split(" "):
        if not tok:
            out.append("&nbsp;")
            continue
        if any(su in tok for su in _SUIT_RED):
            out.append(f'<span style="color:#a82722; font-weight:700;">{html.escape(tok)}</span>')
        elif any(su in tok for su in _SUIT_BLACK):
            out.append(f'<span style="color:#14181e; font-weight:700;">{html.escape(tok)}</span>')
        else:
            out.append(html.escape(tok))
    return " ".join(out)


_STATUS_TEXT = {
    "ok": "已就绪",
    "waiting": "等你操作",
    "sync_failed": "重建失败",
    "error": "出错",
    "connecting": "连接中",
}

#: 自动接管里这些「消息」只是让等一下（不算失败，不暂停）
_WAIT_NOTES = ("刚变了", "正在关上", "一直在变", "等一下", "没停")


def _is_wait_note(msg: str) -> bool:
    m = str(msg or "")
    return any(k in m for k in _WAIT_NOTES)

#: 牌组中文名（显示）→ BalatroBot 英文枚举（真值）
DECKS_ZH = [
    ("红色（默认）", "RED"),
    ("蓝色", "BLUE"),
    ("黄色", "YELLOW"),
    ("绿色", "GREEN"),
    ("黑色", "BLACK"),
    ("魔术", "MAGIC"),
    ("星云", "NEBULA"),
    ("幽灵", "GHOST"),
    ("废弃", "ABANDONED"),
    ("格子", "CHECKERED"),
    ("黄道", "ZODIAC"),
    ("彩绘", "PAINTED"),
    ("浮雕", "ANAGLYPH"),
    ("等离子", "PLASMA"),
    ("古怪", "ERRATIC"),
]

#: 注级中文名（显示）→ BalatroBot 英文枚举
STAKES_ZH = [
    ("白注（最低难度）", "WHITE"),
    ("红注", "RED"),
    ("绿注", "GREEN"),
    ("黑注", "BLACK"),
    ("蓝注", "BLUE"),
    ("紫注", "PURPLE"),
    ("橙注", "ORANGE"),
    ("金注（最高难度）", "GOLD"),
]


class CopilotWindow(QtWidgets.QWidget):
    """助手面板：后台线程跑 advisor 的 tick / auto_step，界面每 200ms 刷新。"""

    def __init__(
        self,
        copilot: Any,
        *,
        poll: float = 0.35,
        topmost: bool = True,
        on_restart: Any = None,
        deck: str = "RED",
        stake: str = "WHITE",
        seed: str = "",
    ) -> None:
        super().__init__()
        self.copilot = copilot
        self._on_restart = on_restart
        self._seed = seed
        # 下拉框的初值（`--deck/--stake` 传进来的）；以前 _build_ui 里用了未定义的名字，
        # 被 try/except 吞掉 → 下拉框永远显示第一项，这里先存下来。
        self._init_deck = str(deck or "RED").upper()
        self._init_stake = str(stake or "WHITE").upper()
        self._auto = False
        self._auto_fails = 0
        self._loop_test = False
        self._tester: Any = None
        self._ticks = 0
        self._poll = max(0.05, float(poll))
        self._stop = threading.Event()
        self._latest: dict[str, Any] = {
            "status": "connecting",
            "message": "正在连接实时局面…",
        }
        self._worker: threading.Thread | None = None

        self.setWindowTitle("Balatro 助手")
        self.setObjectName("root")
        self.setStyleSheet(QSS)
        self.resize(450, 700)
        self.setMinimumWidth(400)
        if topmost:
            self.setWindowFlag(QtCore.Qt.WindowType.WindowStaysOnTopHint, True)

        self._build_ui()
        # 默认放到屏幕右侧（不挡游戏主要区域）
        try:
            screen = QtWidgets.QApplication.primaryScreen()
            geo = screen.availableGeometry() if screen is not None else None
            if geo is not None:
                self.move(geo.right() - self.width() - 40, geo.top() + 70)
        except Exception:  # noqa: BLE001
            pass

        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self._refresh)
        self._timer.start(200)

    # -- 界面 ---------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(8)

        # 顶部：标题 + 按钮 + 状态灯
        top = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel("♠ Balatro 助手")
        title.setObjectName("title")
        self.pill = QtWidgets.QLabel("连接中")
        self.pill.setObjectName("pill")
        self.pill.setProperty("st", "connecting")

        self.auto_btn = QtWidgets.QPushButton("一键接管")
        self.auto_btn.setObjectName("btn")
        self.auto_btn.setToolTip("让模型自己打（再点一下暂停）")
        self.auto_btn.clicked.connect(self._toggle_auto)

        self.restart_btn = QtWidgets.QPushButton("开始新局")
        self.restart_btn.setObjectName("btn")
        self.restart_btn.setToolTip("用下面的牌组 / 注级开一局新的（当前这局会作废）")
        self.restart_btn.clicked.connect(self._on_restart_clicked)
        self.restart_btn.setVisible(self._on_restart is not None)

        self.loop_btn = QtWidgets.QPushButton("循环测试")
        self.loop_btn.setObjectName("btn")
        self.loop_btn.setToolTip(
            "循环压力测试：自动接管 → 打到结束 → 自动开新局 → 再来（专抓自动接管的 bug；\n"
            "记录在 logs\\copilot_loop.txt）。再点一下停。"
        )
        self.loop_btn.clicked.connect(self._toggle_loop_test)

        self.keep_toggle = QtWidgets.QCheckBox("置顶")
        self.keep_toggle.setChecked(bool(self.windowFlags() & QtCore.Qt.WindowType.WindowStaysOnTopHint))
        self.keep_toggle.stateChanged.connect(self._toggle_topmost)

        # 按钮单独占一行（标题那行放不下了：一按下去文案变长就被截断）
        btns = QtWidgets.QHBoxLayout()
        btns.setSpacing(6)
        for b in (self.auto_btn, self.restart_btn, self.loop_btn):
            b.setMinimumHeight(28)
            b.setMinimumWidth(88)
            b.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed)
            b.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.PointingHandCursor))
            btns.addWidget(b)

        top.addWidget(title)
        top.addStretch(1)
        top.addWidget(self.keep_toggle)
        top.addWidget(self.pill)
        root.addLayout(top)
        root.addLayout(btns)

        # 开局选择：牌组 / 注级（中文显示）
        pick = QtWidgets.QHBoxLayout()
        pick.setSpacing(6)
        self.deck_box = QtWidgets.QComboBox()
        for label, value in DECKS_ZH:
            self.deck_box.addItem(label, value)
        self.stake_box = QtWidgets.QComboBox()
        for label, value in STAKES_ZH:
            self.stake_box.addItem(label, value)
        try:
            idx = self.deck_box.findData(self._init_deck)
            if idx >= 0:
                self.deck_box.setCurrentIndex(idx)
            idx = self.stake_box.findData(self._init_stake)
            if idx >= 0:
                self.stake_box.setCurrentIndex(idx)
        except Exception:  # noqa: BLE001
            pass
        lbl_d = QtWidgets.QLabel("牌组")
        lbl_d.setObjectName("cardsKey")
        lbl_s = QtWidgets.QLabel("注级")
        lbl_s.setObjectName("cardsKey")
        pick.addWidget(lbl_d)
        pick.addWidget(self.deck_box, 1)
        pick.addWidget(lbl_s)
        pick.addWidget(self.stake_box, 1)
        root.addLayout(pick)

        self.msg = QtWidgets.QLabel("")
        self.msg.setObjectName("msg")
        self.msg.setWordWrap(True)
        root.addWidget(self.msg)

        # 建议区：1 个主卡 + 2 个备选卡
        self.adv_rows: list[dict[str, Any]] = []
        for i in range(3):
            is_top = i == 0
            card = QtWidgets.QFrame()
            card.setObjectName("cardTop" if is_top else "card")
            v = QtWidgets.QVBoxLayout(card)
            v.setContentsMargins(12, 10, 12, 10)
            v.setSpacing(4)
            row = QtWidgets.QHBoxLayout()
            rank = QtWidgets.QLabel("★" if is_top else str(i + 1))
            rank.setObjectName("advRank")
            label = QtWidgets.QLabel("等待建议…")
            label.setObjectName("advLabelTop" if is_top else "advLabel")
            label.setTextFormat(QtCore.Qt.TextFormat.RichText)
            label.setWordWrap(True)
            pct = QtWidgets.QLabel("")
            pct.setObjectName("pctTop" if is_top else "pct")
            bar = QtWidgets.QProgressBar()
            bar.setObjectName("barTop" if is_top else "bar")
            bar.setTextVisible(False)
            bar.setRange(0, 1000)
            bar.setValue(0)
            row.addWidget(rank)
            row.addWidget(label, 1)
            row.addWidget(pct)
            v.addLayout(row)
            v.addWidget(bar)
            root.addWidget(card)
            self.adv_rows.append({"card": card, "label": label, "pct": pct, "bar": bar, "rank": rank})

        # 局面信息（2 列 x 3 行）
        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)
        self.cells: dict[str, QtWidgets.QLabel] = {}
        specs = [
            ("stage", "阶段"),
            ("ante", "底注 / 回目"),
            ("blind", "盲注（目标分）"),
            ("chips", "本回合分数"),
            ("moves", "手数 / 弃牌"),
            ("money", "钱"),
        ]
        for idx, (key, title_text) in enumerate(specs):
            cell = QtWidgets.QFrame()
            cell.setObjectName("card")
            v = QtWidgets.QVBoxLayout(cell)
            v.setContentsMargins(10, 7, 10, 7)
            v.setSpacing(1)
            k = QtWidgets.QLabel(title_text)
            k.setObjectName("cellKey")
            val = QtWidgets.QLabel("—")
            val.setObjectName("cellVal")
            val.setWordWrap(True)
            v.addWidget(k)
            v.addWidget(val)
            grid.addWidget(cell, idx // 2, idx % 2)
            self.cells[key] = val
        root.addLayout(grid)

        # 手牌 / 小丑 / 消耗牌
        cards = QtWidgets.QVBoxLayout()
        cards.setSpacing(4)
        self.card_labels: dict[str, QtWidgets.QLabel] = {}
        for key, title_text in (("hand", "手牌"), ("jokers", "小丑"), ("consumables", "消耗牌")):
            k = QtWidgets.QLabel(title_text)
            k.setObjectName("cardsKey")
            val = QtWidgets.QLabel("—")
            # 手牌用浅色「牌面」底：黑桃/梅花是纯黑，只有浅底才分得清
            val.setObjectName("cardsValLight" if key == "hand" else "cardsVal")
            val.setTextFormat(QtCore.Qt.TextFormat.RichText)
            val.setWordWrap(True)
            cards.addWidget(k)
            cards.addWidget(val)
            self.card_labels[key] = val
        root.addLayout(cards)

        root.addStretch(1)
        self.foot = QtWidgets.QLabel("")
        self.foot.setObjectName("foot")
        self.foot.setWordWrap(True)
        root.addWidget(self.foot)

    # -- 控制 ---------------------------------------------------------------

    def _toggle_topmost(self, state: int) -> None:
        on = bool(state)
        self.setWindowFlag(QtCore.Qt.WindowType.WindowStaysOnTopHint, on)
        self.show()  # 改 flag 后需要重新 show

    def _deck(self) -> str:
        return str(self.deck_box.currentData() or "RED")

    def _stake(self) -> str:
        return str(self.stake_box.currentData() or "WHITE")

    def _on_restart_clicked(self) -> None:
        if self._on_restart is None:
            return
        self._auto = False
        self._loop_test = False
        self._tester = None
        self._set_btn(self.loop_btn, "循环测试", False)
        self._set_btn(self.auto_btn, "一键接管", False)
        try:
            self._on_restart(self._deck(), self._stake())
            # 让 advisor 回到「第一次」状态：下一次 tick 重新算建议
            self.copilot.clear_cache()
            self._latest = {"status": "waiting", "message": "已开新局，等你点盲注…", "ts": time.time()}
        except Exception as exc:  # noqa: BLE001
            self._latest = {
                "status": "error",
                "message": f"开新局失败：{type(exc).__name__}: {exc}",
                "ts": time.time(),
            }

    def _set_btn(self, btn: Any, text: str, on: bool = False) -> None:
        """按钮文案/状态（改文案后重新抛光一下样式表，让 [on=true] 生效）。"""
        btn.setText(text)
        btn.setProperty("on", "true" if on else "false")
        try:
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        except Exception:  # noqa: BLE001
            pass

    def _toggle_loop_test(self) -> None:
        """「循环测试」开关：自动接管 + 一局完就自动开新局，一直循环。"""
        if self._loop_test:
            self._loop_test = False
            self._tester = None
            self._set_btn(self.loop_btn, "循环测试", False)
            self._auto = False
            self._set_btn(self.auto_btn, "一键接管", False)
            self._latest = {
                **self._latest,
                "status": "waiting",
                "message": "循环测试已停止",
                "ts": time.time(),
            }
            return
        from copilot.loop_test import LoopTester

        self._tester = LoopTester(
            self.copilot,
            deck=self._deck(),
            stake=self._stake(),
            seeds=[self._seed] if self._seed else None,
        )
        self._loop_test = True
        self._auto = True
        self._auto_fails = 0
        self._set_btn(self.loop_btn, "停止循环", True)
        self._set_btn(self.auto_btn, "暂停接管", True)
        self._latest = {
            **self._latest,
            "status": "ok",
            "message": "循环测试开始：自动接管 → 打完一局 → 自动开新局",
            "ts": time.time(),
        }

    def _toggle_auto(self) -> None:
        if self._auto:
            self._auto = False
            self._set_btn(self.auto_btn, "一键接管", False)
            self._latest = {"status": "waiting", "message": "已暂停自动接管", "ts": time.time()}
            return
        # 还没挂上局面时别乱开新局（会把在打的局冲掉）：
        #   · 在主菜单 + 有进行中的存档 → 接着打（跟游戏里点「继续」一样）
        #   · 在主菜单 + 没有存档      → 开一局新的
        #   · 在局里（只是动画里没读到）→ 什么都不做，worker 自己会挂上
        if not self.copilot.attached:
            state = self.copilot.peek_state()
            if state in ("", "UNKNOWN", "MENU"):
                if not self.copilot.resume_saved() and self._on_restart is not None:
                    self._on_restart_clicked()
            else:
                self._latest = {
                    "status": "connecting",
                    "message": "正在接上当前这局…",
                    "ts": time.time(),
                }
        self._auto = True
        self._auto_fails = 0
        self.copilot.rearm_auto()  # 空转计数清零；通关后暂停也在这里解除
        self._set_btn(self.auto_btn, "暂停接管", True)

    def start_worker(self) -> None:
        self._worker = threading.Thread(target=self._loop, name="copilot-worker", daemon=True)
        self._worker.start()

    def _loop(self) -> None:
        last_key: Any = None
        while not self._stop.is_set():
            try:
                if self._loop_test and self._tester is not None:
                    res = self._tester.iteration()
                    kind = str(res.get("kind") or "")
                    msg = str(res.get("message") or "")
                    print(f"[循环测试] {kind}: {msg}", flush=True)
                    self._latest = {
                        **self.copilot.state.to_dict(),
                        "message": f"循环测试 · {msg}",
                        "ts": time.time(),
                    }
                    if getattr(self._tester, "stopped", False):
                        summary = self._tester.summary()
                        print(f"[循环测试] {summary}", flush=True)
                        self._loop_test = False
                        self._tester = None
                        self._auto = False
                        self._set_btn(self.loop_btn, "循环测试", False)
                        self._set_btn(self.auto_btn, "一键接管", False)
                        self._latest = {**self._latest, "message": f"{msg}｜{summary}"}
                    self._stop.wait(0.35)
                    continue
                if not self.copilot.attached:
                    ok = self.copilot.ensure_attached(
                        deck=self._deck(),
                        stake=self._stake(),
                        seed=self._seed,
                        allow_start_at_menu=False,  # 不替用户开：让他在窗口里选牌组/注级
                    )
                    if not ok:
                        self._latest = self.copilot.state.to_dict()
                        self._stop.wait(0.8)
                        continue
                if self._auto:
                    ok, msg = self.copilot.auto_step()
                    self._latest = self.copilot.state.to_dict()
                    if ok:
                        self._auto_fails = 0
                    elif _is_wait_note(msg):
                        # 「局面刚变 / 动画没停」这类是正常的等一等，不算失败
                        self._latest = {**self._latest, "message": f"自动接管：{msg}"}
                    else:
                        # 真做不了（被拒 / 只剩空动作 / 通关停手）→ 连错 3 次才停
                        self._auto_fails = getattr(self, "_auto_fails", 0) + 1
                        self._latest = {**self._latest, "message": f"自动接管：{msg}"}
                        if self._auto_fails >= 3:
                            self._auto = False
                            self._auto_fails = 0
                            self._set_btn(self.auto_btn, "一键接管", False)
                            self._latest = {
                                **self._latest,
                                "message": f"自动接管已暂停：{msg}",
                            }
                    self._stop.wait(max(0.25, self._poll))
                    continue
                st = self.copilot.tick()
                self._latest = st.to_dict()
                key = (
                    st.status,
                    st.state_en,
                    tuple((a.action_id, round(a.prob, 2)) for a in st.advice),
                )
                if key != last_key:
                    last_key = key
                    print(
                        f"[{time.strftime('%H:%M:%S')}] {st.state_zh or st.state_en} · "
                        f"ante {st.ante}/{st.round_num} · ${st.money} · {st.status}",
                        flush=True,
                    )
                    if st.message:
                        print(f"   ({st.message})", flush=True)
                    for a in st.advice[:3]:
                        print(f"   {a.rank}. {a.label}  {a.prob * 100:.0f}%", flush=True)
            except Exception as exc:  # noqa: BLE001
                self._latest = {
                    "status": "error",
                    "message": f"{type(exc).__name__}: {exc}",
                    "ts": time.time(),
                }
            self._stop.wait(self._poll)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802
        self._stop.set()
        if self._worker is not None:
            self._worker.join(timeout=2.0)
        super().closeEvent(event)

    # -- 刷新 ---------------------------------------------------------------

    def _refresh(self) -> None:
        # 置顶时每秒把窗口顶一下，免得被别的置顶窗口压住
        if self.keep_toggle.isChecked():
            self._ticks += 1
            if self._ticks % 5 == 0:
                self.raise_()
        s = self._latest
        st = str(s.get("status") or "connecting")
        self.pill.setText(_STATUS_TEXT.get(st, st))
        self.pill.setProperty("st", st)
        self.pill.style().unpolish(self.pill)
        self.pill.style().polish(self.pill)
        self.msg.setText(str(s.get("message") or ""))

        adv = s.get("advice") or []
        for i, row in enumerate(self.adv_rows):
            if i < len(adv):
                a = adv[i]
                p = float(a.get("prob") or 0.0)
                row["label"].setText(_advice_html(str(a.get("label") or "")))
                row["pct"].setText(f"{p * 100:.0f}%")
                row["bar"].setValue(int(max(0.0, min(1.0, p)) * 1000))
                row["card"].setVisible(True)
            else:
                if i == 0:
                    row["label"].setText("等待建议…")
                    row["pct"].setText("")
                    row["bar"].setValue(0)
                    row["card"].setVisible(True)
                else:
                    row["card"].setVisible(False)

        self.cells["stage"].setText(str(s.get("state_zh") or "—"))
        self.cells["ante"].setText(f"{s.get('ante', '-')} / {s.get('round_num', '-')}")
        blind = str(s.get("blind_name") or "—")
        score = s.get("blind_score") or 0
        self.cells["blind"].setText(blind + (f"（{_num(score)}）" if score else ""))
        self.cells["chips"].setText(f"{_num(s.get('round_chips'))} / {_num(score)}")
        self.cells["moves"].setText(f"{s.get('hands_left', 0)} 手 / {s.get('discards_left', 0)} 弃")
        self.cells["money"].setText(f"${s.get('money', 0)}")

        self.card_labels["hand"].setText(_cards_html(s.get("hand") or []))
        self.card_labels["jokers"].setText("  ".join(s.get("jokers") or []) or "—")
        self.card_labels["consumables"].setText("  ".join(s.get("consumables") or []) or "—")

        step = s.get("model_step")
        step_txt = f"{int(step):,}" if step else "—"
        model = str(s.get("model") or "—")
        model = os.path.basename(model) if model not in ("-", "None") else model
        stamp = time.strftime("%H:%M:%S", time.localtime(float(s.get("ts") or time.time())))
        self.foot.setText(
            f"模型 {model}（{s.get('model_note') or ''}，step {step_txt}）· 已操作 {s.get('steps', 0)} 步"
            f" · 重建失败 {s.get('sync_failures', 0)} 次"
            + (" · 正在选目标" if s.get("target_select") else "")
            + (" · 自动接管中" if self._auto else "")
            + f" · {stamp}"
        )


def _num(v: Any) -> str:
    try:
        n = float(v)
    except (TypeError, ValueError):
        return "—"
    if abs(n) >= 1e9:
        return f"{n / 1e9:.2f}B"
    if abs(n) >= 1e6:
        return f"{n / 1e6:.2f}M"
    if abs(n) >= 1e4:
        return f"{n / 1e3:.1f}k"
    return str(int(round(n)))


def run_window(
    copilot: Any,
    *,
    poll: float = 0.35,
    topmost: bool = True,
    on_restart: Any = None,
    deck: str = "RED",
    stake: str = "WHITE",
    seed: str = "",
    loop: bool = False,
) -> int:
    """打开面板（阻塞到窗口关闭）。`loop=True` → 一开窗就进「循环测试」模式。"""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    app.setApplicationName("Balatro 助手")
    win = CopilotWindow(
        copilot, poll=poll, topmost=topmost, on_restart=on_restart, deck=deck, stake=stake, seed=seed
    )
    win.show()
    win.start_worker()
    if loop:
        win._toggle_loop_test()
    return int(app.exec())
