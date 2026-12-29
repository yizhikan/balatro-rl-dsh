"""助手核心：读实时 gamestate → 按「玩家视野」重建对局 → 模型给建议。

路线（v2，取代旧的「影子锁步」）
------------------------------
1. 从 BalatroBot 拿 `gamestate`（真实游戏数据，只读）；
2. `copilot.live_view.convert()` 把它翻译成 `jackdaw.player_view/1`；
3. `Game.from_player_view()` **按玩家看得见的信息重建一局**（隐藏部分用替身）——
   官方保证「合法动作一样、给的观测一样」；
4. 用训练时的同一条编码管线（`restore_env` + `resample_and_encode`）得到 obs / mask，
   模型前向 → top-k → 中文动作名。

好处：不需要锁步、不需要猜用户点了什么，商店 reroll / 开卡包 / 买券改了 RNG 也不影响，
盲注选择、出牌、结算、商店、卡包任何阶段都能算。
"""
from __future__ import annotations

import dataclasses
import itertools
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from jackdaw.core import Game, Legality, ViewTracker
from jackdaw.engine.actions import BuyAndUse, Discard, PlayHand, UseConsumable

from prnt.env import FastBalatroVecEnv
from prnt.live_steam import (
    ACTION_DIM,
    ACT_BUY_AND_USE_START,
    ACT_CANCEL_TARGET,
    ACT_CONFIRM_TARGET,
    ACT_PICK_PACK_START,
    ACT_SORT_HAND_RANK,
    ACT_SORT_HAND_SUIT,
    ACT_SWAP_HAND_RIGHT_START,
    ACT_SWAP_JOKER_RIGHT_START,
    ACT_TARGET_CARD_START,
    ACT_USE_CONSUMABLE_START,
    PendingTargetState,
    UrllibLiveBackend,
    _game_snapshot_json,
    action_id_to_jackdaw_action,
    format_action_label,
    is_target_select_obs,
    load_policy,
    select_action,
    selected_targets_from_obs,
    sync_shadow_env,
)

from copilot import onnx_policy, zh
from copilot import macro as macro_mod
from copilot.live_view import TRANSIENT_STATES, AbilityTable, ViewBook, convert

#: 游戏状态 → 中文。Bot 的 `gamestate.state`。
STATE_ZH = {
    "MENU": "主菜单",
    "BLIND_SELECT": "选盲注",
    "SELECTING_HAND": "出牌/弃牌",
    "HAND_PLAYED": "出牌结算中",
    "DRAW_TO_HAND": "发牌中",
    "NEW_ROUND": "新回合",
    "ROUND_EVAL": "本回合结算",
    "SHOP": "商店",
    "GAME_OVER": "本局结束",
    "SMODS_BOOSTER_OPENED": "开卡包",
}

#: 「排序/换位」这类自由动作：模型会给幅度，但它们不是真正的决策，
#: 显示建议时先排除（除非整个局面只剩这些）。
_FREE_IDS = frozenset(
    {ACT_SORT_HAND_RANK, ACT_SORT_HAND_SUIT}
    | {ACT_SWAP_HAND_RIGHT_START + i for i in range(16)}
    | {ACT_SWAP_JOKER_RIGHT_START + i for i in range(12)}
)

#: 每个动作 → BalatroBot 的 RPC 方法（`game.bot_request()` 那一列）
_ACTION_KIND_METHOD = {
    "PlayHand": "play",
    "Discard": "discard",
    "SellCard": "sell",
    "UseConsumable": "use",
    "BuyCard": "buy",
    "BuyAndUse": "buy",
    "RedeemVoucher": "buy",
    "OpenBooster": "buy",
    "Reroll": "reroll",
    "NextRound": "next_round",
    "CashOut": "cash_out",
    "PickPackCard": "pack",
    "SkipPack": "pack",
    "SelectBlind": "select",
    "SkipBlind": "skip",
    "SortHand": "rearrange",
    "SwapHandLeft": "rearrange",
    "SwapHandRight": "rearrange",
    "SwapJokersLeft": "rearrange",
    "SwapJokersRight": "rearrange",
    "RerollBoss": "",  # 没有对应 RPC（模拟器专用动作）
}

#: 每个 RPC 只在哪些 state 下能用（照 mod 的 `endpoints/*.lua` 里 `requires_state` 抄的）。
#: 例如：**开卡包时不能卖小丑**（引擎的合法动作里有，mod 会拒），卖/用只在出牌和商店能用。
_METHOD_STATES = {
    "play": {"SELECTING_HAND"},
    "discard": {"SELECTING_HAND"},
    "sell": {"SELECTING_HAND", "SHOP"},
    "use": {"SELECTING_HAND", "SHOP"},
    "buy": {"SHOP"},
    "reroll": {"SHOP"},
    "next_round": {"SHOP"},
    "cash_out": {"ROUND_EVAL"},
    "pack": {"SMODS_BOOSTER_OPENED"},
    "select": {"BLIND_SELECT"},
    "skip": {"BLIND_SELECT"},
    "rearrange": {"SELECTING_HAND", "SHOP", "SMODS_BOOSTER_OPENED"},
}

_KIND_CACHE: dict[int, str | None] = {}


def _kind_of(aid: int) -> str | None:
    """动作 ID → 引擎动作类名（缓存在模块里）。"""
    if aid in _KIND_CACHE:
        return _KIND_CACHE[aid]
    try:
        kind: str | None = type(action_id_to_jackdaw_action(int(aid))).__name__
    except Exception:  # noqa: BLE001  目标选择类等
        kind = None
    _KIND_CACHE[aid] = kind
    return kind


def live_mask(mask: np.ndarray, state_en: str) -> np.ndarray:
    """把「实时 mod 会拒绝」的动作从 mask 里去掉（`state_en` = bot 的 `gamestate.state`）。

    引擎的合法动作比 BalatroBot 的 API 宽松（比如开卡包时引擎允许卖小丑，但 mod 的
    `sell` 只允许 SELECTING_HAND / SHOP）。不过滤的话模型会一直挑那些动作，点了没反应。
    全被过滤光时退回原 mask（宁可试一下，也不要什么都不给）。
    """
    out = np.asarray(mask).astype(bool).copy()
    for aid in np.nonzero(out)[0]:
        kind = _kind_of(int(aid))
        if kind is None:
            continue  # 不认识的就留着
        method = _ACTION_KIND_METHOD.get(kind)
        if method is None:
            continue
        if method == "" or state_en not in _METHOD_STATES.get(method, set()):
            out[aid] = False
    if not out.any():
        return np.asarray(mask).astype(bool).copy()
    return out


#: 「空转」动作：换位 / 整理手牌。模型有时会一直点它们（看不到任何进展）→ 死循环。
_FREE_KINDS = frozenset(
    {"SortHand", "SwapHandLeft", "SwapHandRight", "SwapJokersLeft", "SwapJokersRight"}
)
#: 上面那些动作的 id 掩码（用来「一次性把所有空转动作从 mask 里剔掉」）
_FREE_MASK = np.zeros(ACTION_DIM, dtype=bool)
for _fid in _FREE_IDS:
    if 0 <= int(_fid) < ACTION_DIM:
        _FREE_MASK[int(_fid)] = True


def _no_free(mask: np.ndarray) -> np.ndarray:
    """mask 里把「换位/整理」这些空转动作全部去掉（全被去掉时退回原 mask）。"""
    out = np.asarray(mask).astype(bool) & ~_FREE_MASK
    if not out.any():
        return np.asarray(mask).astype(bool).copy()
    return out
#: 连续最多做几次空转动作，再多就停（防止任何没想到的循环）
_MAX_FREE_STREAK = 4


def _order_key(game: Game) -> tuple:
    """手牌顺序 + 小丑顺序（换位动作为了改的就是这个）。"""
    bv = game.bot_view()
    hand = tuple(str((c or {}).get("key")) for c in ((bv.get("hand") or {}).get("cards") or []))
    jokers = tuple(str((c or {}).get("key")) for c in ((bv.get("jokers") or {}).get("cards") or []))
    return (hand, jokers)

_SUIT_ZH = {"H": "♥", "S": "♠", "D": "♦", "C": "♣"}


def _card_key_to_zh(key: str) -> str:
    """`S_A` → `A♠`；小丑/消耗牌的 center key → 中文名。"""
    m = re.fullmatch(r"([SHDC])_([2-9TJQKA])", str(key or ""))
    if m:
        return f"{m.group(2)}{_SUIT_ZH[m.group(1)]}"
    return zh.center_name(key)


def describe_action_zh(action_id: int, game: Game | None) -> str:
    """把动作 ID 翻成中文短句（基于 live_steam.format_action_label 再本地化）。"""
    raw = format_action_label(action_id, game)
    for en, z in (
        ("SelectBlind", "打这个盲注"),
        ("SkipBlind", "跳过这个盲注"),
        ("CashOut", "收钱，进入下一回合"),
        ("RerollShop", "重掷商店"),
        ("NextRound", "进入下一回合"),
        ("SkipPack", "跳过卡包"),
        ("ConfirmTarget", "确认目标"),
        ("CancelTarget", "取消选目标"),
    ):
        if raw == en:
            return z
    m = re.match(r"^Play \[(.*)\]$", raw)
    if m:
        return _face_down_zh("打出 " + _zh_cards(m.group(1)))
    m = re.match(r"^Discard \[(.*)\]$", raw)
    if m:
        return _face_down_zh("弃掉 " + _zh_cards(m.group(1)))
    m = re.match(r"^Target \[(.*)\]$", raw)
    if m:
        return _face_down_zh("选目标 " + _zh_cards(m.group(1)))
    m = re.match(
        r"^(BuyShop|RedeemVoucher|OpenBooster|PickPack|SellJoker|SellConsumable|UseConsumable|BuyAndUse)"
        r"\[(\d+)\](?: \((.*)\))?$",
        raw,
    )
    if m:
        kind, idx, key = m.group(1), int(m.group(2)), m.group(3)
        name = f"「{zh.center_name(key)}」" if key else ""
        verb = {
            "BuyShop": "买商店第{}张{}",
            "BuyAndUse": "买并使用商店第{}张{}",
            "RedeemVoucher": "买抵用券{}",
            "OpenBooster": "开卡包{}",
            "PickPack": "从卡包选{}",
            "SellJoker": "卖掉小丑{}",
            "SellConsumable": "卖掉消耗牌{}",
            "UseConsumable": "使用消耗牌{}",
        }[kind]
        if kind == "RedeemVoucher":
            return f"买抵用券{name}" if name else "买抵用券"
        if kind == "SellJoker" and name:
            return f"卖掉小丑{name}"
        if kind == "SellConsumable" and name:
            return f"卖掉消耗牌{name}"
        if kind == "UseConsumable" and name:
            return f"使用消耗牌{name}"
        return verb.format(idx + 1, name)
    m = re.match(r"^SortHand\((\w+)\)$", raw)
    if m:
        return "整理手牌（排序）"
    m = re.match(r"^SwapJoker\((\d+)<->(\d+)\)$", raw)
    if m:
        return f"调换小丑位置 {int(m.group(1)) + 1}↔{int(m.group(2)) + 1}"
    m = re.match(r"^SwapHand\((\d+)<->(\d+)\)$", raw)
    if m:
        return f"调换手牌位置 {int(m.group(1)) + 1}↔{int(m.group(2)) + 1}"
    if raw.startswith("Confirm "):
        return "确认目标"
    return raw


def _zh_cards(inner: str) -> str:
    parts = [p.strip() for p in inner.split(",")]
    return " ".join(_card_key_to_zh(p) for p in parts)


def _face_down_zh(text: str) -> str:
    """`?#0` 这种暗牌的占位名 → `暗牌`（The House 那种发暗牌的回合）。"""
    return re.sub(r"\?#\d+", "暗牌", text)


# ---------------------------------------------------------------------------
# 兼容旧诊断脚本的小工具
# ---------------------------------------------------------------------------


#: 会随鼠标/动画乱变的字段（不算「局面变了」）：鼠标划过手牌会把 `state.highlight` 翻来翻去
_VOLATILE_KEYS = frozenset({"highlight", "highlighted", "hover", "hovered"})


def _strip_volatile(v: Any) -> Any:
    """把会随鼠标乱变的字段剔掉（递归，只处理 dict/list）。"""
    if isinstance(v, dict):
        return {k: _strip_volatile(x) for k, x in v.items() if k not in _VOLATILE_KEYS}
    if isinstance(v, list):
        return [_strip_volatile(x) for x in v]
    return v


def _same_view(a: dict, b: dict) -> bool:
    """两个 bot_view 是否表示同一个局面（数值容错 + 忽略鼠标高亮这类噪声）。"""
    if a == b:
        return True

    def norm(v: Any) -> Any:
        if isinstance(v, float):
            return round(v, 4)
        if isinstance(v, dict):
            return {k: norm(x) for k, x in v.items() if k not in _VOLATILE_KEYS}
        if isinstance(v, (list, tuple)):
            return [norm(x) for x in v]
        return v

    return norm(a) == norm(b)


def candidate_actions(game: Game) -> list[Any]:
    """枚举「这一步可能做了什么」的候选动作（诊断用）。

    `legal_actions(Legality.BALATROBOT)` 里 `PlayHand()` / `Discard()` 是**占位**（不带牌子集），
    这里展开成手牌子集；带目标的消耗牌 / 卡包也展开目标组合。
    """
    out: list[Any] = []
    hand_len = len(game.hand)
    try:
        legal = game.legal_actions(Legality.BALATROBOT)
    except Exception:  # noqa: BLE001
        legal = []

    for act in legal:
        if isinstance(act, (PlayHand, Discard)):
            continue
        if isinstance(act, (UseConsumable, BuyAndUse)):
            targets = getattr(act, "target_indices", None) or ()
            if targets:
                out.append(act)
                continue
            for k in (1, 2):
                if k > hand_len:
                    continue
                for combo in itertools.combinations(range(hand_len), k):
                    try:
                        out.append(dataclasses.replace(act, target_indices=tuple(combo)))
                    except Exception:  # noqa: BLE001
                        pass
            out.append(act)
            continue
        out.append(act)

    for k in range(1, min(5, hand_len) + 1):
        for combo in itertools.combinations(range(hand_len), k):
            out.append(PlayHand(card_indices=tuple(combo)))
            out.append(Discard(card_indices=tuple(combo)))
    return out


# ---------------------------------------------------------------------------
# 助手主体
# ---------------------------------------------------------------------------


@dataclass
class Advice:
    rank: int
    action_id: int
    prob: float
    label: str


@dataclass
class CopilotState:
    """一次快照（给显示层）。"""

    ts: float = 0.0
    status: str = "connecting"  # connecting / waiting / ok / sync_failed / error
    message: str = ""
    state_en: str = ""
    state_zh: str = ""
    ante: int = 0
    round_num: int = 0
    blind_name: str = ""
    blind_score: float = 0.0
    round_chips: float = 0.0
    hands_left: int = 0
    discards_left: int = 0
    money: int = 0
    hand: list[str] = field(default_factory=list)
    jokers: list[str] = field(default_factory=list)
    consumables: list[str] = field(default_factory=list)
    advice: list[Advice] = field(default_factory=list)
    target_select: bool = False
    steps: int = 0
    sync_failures: int = 0
    model: str = ""
    model_step: int | None = None
    model_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["advice"] = [dataclasses.asdict(a) for a in self.advice]
        return d


def _view_digest(view: dict[str, Any]) -> CopilotState:
    """从 bot_view 提取显示信息（全中文）。"""
    st = CopilotState()
    st.state_en = str(view.get("state") or "")
    st.state_zh = STATE_ZH.get(st.state_en, st.state_en)
    st.ante = int(view.get("ante_num") or 0)
    st.round_num = int(view.get("round_num") or 0)
    st.money = int(view.get("money") or 0)

    rnd = view.get("round") or {}
    if isinstance(rnd, dict):
        st.round_chips = float(rnd.get("chips") or 0)
        st.hands_left = int(rnd.get("hands_left") or 0)
        st.discards_left = int(rnd.get("discards_left") or 0)

    blinds = view.get("blinds") or {}
    if isinstance(blinds, dict):
        cur = None
        for v in blinds.values():
            if isinstance(v, dict) and str(v.get("status", "")).upper() == "CURRENT":
                cur = v
                break
        if cur is None:
            for v in blinds.values():
                if isinstance(v, dict):
                    cur = v
                    break
        if cur:
            st.blind_name = zh.blind_name(str(cur.get("name") or cur.get("type") or ""))
            try:
                st.blind_score = float(cur.get("score") or 0)
            except (TypeError, ValueError):
                st.blind_score = 0.0

    for section, bucket in (("hand", st.hand), ("jokers", st.jokers), ("consumables", st.consumables)):
        node = view.get(section)
        cards = []
        if isinstance(node, dict):
            cards = node.get("cards") or []
        elif isinstance(node, list):
            cards = node
        for c in cards:
            if not isinstance(c, dict):
                continue
            key = str(c.get("key") or "")
            val = c.get("value") or {}
            if section == "hand" and val.get("suit") and val.get("rank"):
                key = f"{val['suit']}_{val['rank']}"
            text = _card_key_to_zh(key)
            mod = c.get("modifier") if isinstance(c.get("modifier"), dict) else {}
            enh = str(mod.get("enhancement") or "").strip()
            if section == "hand" and enh:
                # 强化牌：把强化名加在前面（玻璃牌 A♥）
                enh_key = (zh.DEFS.get("enhancements") or {}).get(enh.upper())
                if enh_key:
                    text = f"{zh.center_name(enh_key)} {text}"
            bucket.append(text)
    return st


def saved_run_file() -> Path | None:
    """游戏自己存的「进行中」那一局（主菜单「继续」读的就是它：`<档案>/save.jkr`）。

    输了会被 `remove_save()` 删掉；赢了还在（无尽模式还能接着打）。
    找不到/是空文件 → None。
    """
    base = Path(os.environ.get("APPDATA") or (Path.home() / "AppData" / "Roaming")) / "Balatro"
    if not base.is_dir():
        return None
    best: Path | None = None
    for p in base.glob("*/save.jkr"):
        try:
            if p.stat().st_size < 64:  # 空壳/没写成功
                continue
            if best is None or p.stat().st_mtime > best.stat().st_mtime:
                best = p
        except OSError:
            continue
    return best


class Copilot:
    """助手：读实时局面 → 重建 → 给建议（可一键接管自动打）。"""

    def __init__(
        self,
        checkpoint: str | None,
        *,
        host: str = "127.0.0.1",
        port: int = 12346,
        device: str = "cpu",
        top_k: int = 3,
        use_ema: bool = True,
        timeout: float = 15.0,
        backend: Any = None,
    ) -> None:
        self.device = device
        self.top_k = int(top_k)
        # 策略后端：有 torch 就走 torch 的 BalatroEntityNet（和训练/评测完全一套）；
        # 没有 torch（小打包版）就走 ONNX + onnxruntime（数值等价，见 copilot/onnx_policy.py）。
        self.onnx: Any = None
        self.model: Any = None
        self.macro: Any = None
        self.policy_kind = "torch"
        self._load_policy(checkpoint, use_ema=use_ema)
        self.backend = backend or UrllibLiveBackend(host=host, port=port, timeout=timeout)
        self.book = ViewBook()
        self.ability = AbilityTable()
        self.tracker = ViewTracker()
        self.run_key: tuple[str, int] | None = None
        self.env: FastBalatroVecEnv | None = None
        self.game: Game | None = None
        self.state = CopilotState()
        self.state.model = str(self.meta.get("checkpoint") or "random")
        self.state.model_step = self.meta.get("global_step")
        self.state.model_note = str(self.meta.get("weight_source") or "")
        self._cached_live: dict[str, Any] | None = None
        self._cached_advice: list[Advice] = []
        self._live_state: str = ""
        # 自动接管的「空转」记账：连做几次换位/整理、出现过哪些手牌小丑顺序
        self._free_streak = 0
        self._order_seen: set[tuple] = set()
        # 通关（`won`）之后先停手，让用户自己点「无尽模式 / 新开一局」
        self._last_won = False
        self._win_hold = False
        # 局面稳定时长（秒）：动作要等动画播完再发，不然会踩到游戏的过渡帧
        self.settle_seconds = 0.8
        self._stable_state: str | None = None

    # -- 策略（torch / ONNX） -------------------------------------------------

    def _load_policy(self, checkpoint: str | None, *, use_ema: bool = True) -> None:
        """按环境挑后端：显式给了 .onnx / 目录 → ONNX；没 torch → ONNX；否则 torch。

        `COPILOT_POLICY=onnx|torch` 可以强制（自测/对比用）。
        """
        want = str(os.environ.get("COPILOT_POLICY") or "").strip().lower()
        ckpt = str(checkpoint) if checkpoint else ""
        ckpt_p = Path(ckpt) if ckpt else None
        looks_like_onnx = bool(
            ckpt_p is not None
            and (ckpt_p.suffix.lower() == ".onnx" or (ckpt_p.is_dir() and onnx_policy.resolve(ckpt_p)))
        )
        onnx_path = onnx_policy.resolve(ckpt_p) if ckpt_p is not None else None
        torch_ok = onnx_policy.torch_available()

        if onnx_path is not None:
            if want == "onnx" or looks_like_onnx:
                use_onnx = True
            elif want == "torch":
                use_onnx = False
            else:
                use_onnx = not torch_ok
        else:
            use_onnx = False
            if not torch_ok:
                raise RuntimeError(
                    "这个环境里没有 torch，也找不到对应的 ONNX 模型"
                    f"（checkpoint={checkpoint!r}）。\n"
                    "请先导出：`python scripts/export_onnx_policy.py "
                    "--checkpoint X.pt --out <目录>\\\\model.onnx`"
                )
        if use_onnx and onnx_path is not None:
            if not onnx_policy.ort_available():
                raise RuntimeError("没有 onnxruntime（pip install onnxruntime）")
            self.onnx = onnx_policy.OnnxPolicy(onnx_path)
            self.model = None
            self.macro = self.onnx.macro
            self.meta = dict(self.onnx.meta)
            self.policy_kind = "onnx"
            return
        self.model, meta = load_policy(ckpt or None, device=self.device, use_ema=use_ema)
        self.onnx = None
        self.meta = dict(meta or {})
        self.meta.setdefault("weight_source", "torch")
        self.policy_kind = "torch"
        # v6：宏观头在旁边的 ONNX 里（torch 路拿主干 logits + 宏观头的候选重排）。
        # 找不到宏观头但 ckpt 里明明有 macro_head.* 权重 ⇒ 那份权重单独跑只有主干水平，
        # 说清楚，别让人以为拿到的是 40.5% 的那套。
        macro_path = macro_mod.resolve_macro(onnx_path)
        if macro_path is not None and onnx_policy.ort_available():
            self.macro = macro_mod.MacroHook(macro_path)
            self.meta["macro_head"] = str(macro_path)
            self.meta["weight_source"] = f"{self.meta.get('weight_source', 'torch')}+macro"
        elif ckpt_p is not None and macro_mod.ckpt_has_macro_head(ckpt_p):
            sys.stderr.write(
                f"[copilot] ⚠️ {ckpt_p.name} 带 macro_head.* 权重，但旁边找不到 "
                "macro_head.onnx ⇒ 这份权重会**只跑主干**（会低于它报的胜率）。\n"
                "           要么用 ONNX 目录（`models\\v6_onnx\\model.onnx`），"
                "要么先跑 `scripts\\export_onnx_macro.py` 把宏观头导出来。\n"
            )
            self.meta["macro_head"] = "missing"

    # -- 连接 / 状态 ---------------------------------------------------------

    @property
    def shadow(self) -> Game | None:
        """（旧名字）当前重建出来的对局。"""
        return self.game

    @property
    def attached(self) -> bool:
        return self.game is not None

    def health(self) -> dict[str, Any]:
        return self.backend.handle("health", {})

    def is_fresh(self, view: dict[str, Any]) -> bool:
        """是不是「刚开的新局、还没点盲注」。"""
        return (
            str(view.get("state") or "") == "BLIND_SELECT"
            and int(view.get("round_num") or 0) == 0
            and int(view.get("ante_num") or 0) <= 1
        )

    def _set(self, status: str, message: str) -> None:
        self.state.status = status
        self.state.message = message
        self.state.ts = time.time()

    def _poll(self, *, tries: int = 4, delay: float = 0.25) -> dict[str, Any] | None:
        err = ""
        for _ in range(max(1, tries)):
            try:
                live = self.backend.handle("gamestate", {})
            except Exception as exc:  # noqa: BLE001
                err = f"{type(exc).__name__}: {exc}"
                time.sleep(delay)
                continue
            if isinstance(live, dict) and "state" in live:
                return live
            time.sleep(delay)
        self._set("error", f"读不到 gamestate：{err or '返回格式不对'}")
        return None

    # -- 开新局 / 挂上 -------------------------------------------------------

    def start_new(self, deck: str = "RED", stake: str = "WHITE", seed: str = "") -> dict[str, Any]:
        """【写请求】让工具帮你点「新开一局」（BalatroBot: menu + start）。"""
        from prnt.live_steam import normalize_deck, normalize_stake

        _back_key, bot_deck = normalize_deck(deck)
        _stake_int, bot_stake = normalize_stake(stake)
        clean_seed = seed.strip() if isinstance(seed, str) and seed.strip() else None
        self.backend.handle("menu", {})
        params: dict[str, Any] = {"deck": bot_deck, "stake": bot_stake}
        if clean_seed:
            params["seed"] = clean_seed
        view = self.backend.handle("start", params)
        self._reset_run()
        self.state.status = "ok"
        self.state.message = f"已开新局（牌组 {zh.center_name(DEFS_BACK.get(deck, deck))} / 注级 {stake}）"
        return view if isinstance(view, dict) else (self._poll() or {})

    def peek_state(self) -> str:
        """读一次 mod 的 `state` 名（连不上 → 空串）。"""
        live = self._poll(tries=1, delay=0.0)
        if live is None:
            return ""
        return str(live.get("state") or "")

    def resume_saved(self) -> bool:
        """把「进行中」那局接着打（BalatroBot `load` 读游戏自己的 save.jkr）。

        只在**主菜单**上做：在局里（只是还没挂上）绝不拿旧存档去覆盖当前局面。
        没有存档 / 失败 → False（调用方再去考虑开新局）。
        """
        path = saved_run_file()
        if path is None:
            return False
        if self.peek_state() not in ("", "UNKNOWN", "MENU"):
            return False
        try:
            self.backend.handle("load", {"path": str(path)})
        except Exception as exc:  # noqa: BLE001
            self._set("error", f"读存档失败：{type(exc).__name__}: {exc}")
            return False
        self._reset_run()
        self.state.status = "ok"
        self.state.message = "已接着打刚才那局（从游戏存档恢复）"
        return True

    def clear_cache(self) -> None:
        """丢掉「上一次局面」的缓存（开新局 / 点了重开之后调用）。"""
        self._cached_live = None
        self._cached_advice = []
        self.state.advice = []
        self.game = None
        self.run_key = None
        self.book.reset()
        self.tracker.reset()
        self.env = None
        self._free_streak = 0
        self._order_seen = set()
        self.rearm_auto()

    def rearm_auto(self) -> None:
        """重新打开「一键接管」（用户又点了一次按钮时调用）。"""
        self._free_streak = 0
        self._order_seen = set()
        self._win_hold = False

    def attach(self) -> dict[str, Any]:
        """挂上「现在这局」：只读，任何阶段都行（不必是新开局）。"""
        live = self._poll()
        if live is None:
            raise RuntimeError(self.state.message or "读不到 gamestate")
        self._reset_run()
        self._rebuild(live)
        self._cached_live = None
        return live

    def _reset_run(self) -> None:
        self.book.reset()
        self.tracker.reset()
        self.run_key = None
        self.game = None
        self.env = None
        self._cached_live = None
        self._cached_advice = []

    def ensure_attached(
        self,
        *,
        deck: str = "RED",
        stake: str = "WHITE",
        seed: str = "",
        allow_start_at_menu: bool = True,
    ) -> bool:
        """能不能开始算建议：只要能读到局面就行（**任何阶段都行**，不必是新开局）。

        · 在局里（任何阶段）→ 直接重建 → True；
        · 在主菜单 → `allow_start_at_menu` 时自动帮你开一局；
        · 连不上 → False（窗口会一直重试）。
        """
        live = self._poll(tries=1, delay=0.0)
        if live is None:
            return False
        state = str(live.get("state") or "")
        if state in ("MENU", "", "UNKNOWN"):
            if allow_start_at_menu:
                try:
                    self.start_new(deck=deck, stake=stake, seed=seed)
                    return True
                except Exception as exc:  # noqa: BLE001
                    self._set("error", f"自动开新局失败：{type(exc).__name__}: {exc}")
                    return False
            self._set("connecting", "游戏在主菜单——在游戏里开一局；有存档的话点「一键接管」会接着打")
            self._fill_display(live)
            return False
        if state in TRANSIENT_STATES:
            self._set("connecting", f"游戏在动画中（{STATE_ZH.get(state, state)}）…")
            self._fill_display(live)
            return False
        try:
            self._rebuild(live)
        except Exception as exc:  # noqa: BLE001
            self._set("error", f"重建当前局面失败：{type(exc).__name__}: {exc}")
            self._fill_display(live)
            return False
        return True

    # -- 重建当前局面 --------------------------------------------------------

    def _rebuild(self, live: dict[str, Any]) -> Game:
        """bot_view → player_view → 重建一局（隐藏部分用替身）。"""
        self._live_state = str(live.get("state") or "")
        view = convert(live, self.book, self.ability)
        if view is None:
            raise RuntimeError(f"这个阶段没法重建（state={live.get('state')}）")
        run = view.get("run") or {}
        run_key = (str(run.get("back") or "b_red"), int(run.get("stake") or 1))
        if run_key != self.run_key:
            self.tracker.reset()
            self.run_key = run_key
            self.env = None
        try:
            game = self.tracker.update(view)
        except Exception:
            # 记账偏差（极少见：塔罗造牌/毁牌之类）：退回「不记账弃牌堆」的严格自洽模式
            view = convert(live, self.book, self.ability, loose=True)
            self.tracker.reset()
            game = self.tracker.update(view)
        if self.env is None:
            self.env = FastBalatroVecEnv(
                num_envs=1,
                back_keys=[run_key[0]],
                stakes=[run_key[1]],
                num_threads=1,
                auto_reset=False,
            )
        self.game = game
        return game

    def _obs(self) -> dict[str, Any]:
        assert self.game is not None and self.env is not None
        return sync_shadow_env(self.env, self.game)

    # -- 建议 ---------------------------------------------------------------

    def _targets_zh(self, game: Game, targets: tuple[int, ...]) -> str:
        """目标牌的显示名（`K♥ J♣`）。"""
        hand = (game.player_view(0).get("hand") or [])
        names = []
        for i in targets:
            if 0 <= i < len(hand):
                names.append(zh.card_name(hand[i].get("key"), front=hand[i].get("front")))
            else:
                names.append(f"#{i}")
        return " ".join(names)

    def _label_for(self, aid: int, game: Game) -> tuple[str, bool]:
        """候选动作 → (中文标签, 到底做不做得成)。

        「要选目标」的卡（皇后/魔术师/塔罗卡包…）在这里就把它在子阶段里跑完：
        模型不确认（点取消）的，就当「这一步不做」，让建议列表换下一个候选
        ——这样**显示的建议 === 一键接管会做的动作**。
        """
        kind = _kind_of(aid)
        label = describe_action_zh(aid, game)
        if kind not in ("UseConsumable", "PickPackCard", "BuyAndUse"):
            return label, True
        try:
            action = action_id_to_jackdaw_action(aid)
        except Exception:  # noqa: BLE001
            return label, False
        try:
            probe = game.clone()
            probe.step(action)
            return label, True
        except Exception:  # noqa: BLE001  多半是要先选目标
            pass
        resolved, note = self._resolve_targets(aid, kind)
        if resolved is None:
            return f"{label}（先不做：{note}）", False
        targets = tuple(getattr(resolved, "target_indices", None) or ())
        if targets:
            label = f"{label}（目标：{self._targets_zh(game, targets)}）"
        return label, True

    def _select(
        self,
        obs: dict[str, np.ndarray],
        mask: np.ndarray,
        *,
        greedy: bool = True,
        top_k: int = 3,
    ) -> tuple[int, list[tuple[int, float]]]:
        """选动作：torch / ONNX 两条路，数学完全一样（见 copilot/onnx_policy.py）。

        v6 的权重还带一个宏观头（`macro_head.onnx`，见 `copilot/macro.py`）：有它就先把
        宏观决策行（选盲注 / 商店 / 卡包）的分布换成候选集上的宏观策略，再选动作。
        torch 路也一样走它 —— 同一个局面两条路必须给出同一个建议。
        """
        if self.onnx is not None:
            return onnx_policy.select_action_onnx(
                self.onnx, obs, mask, greedy=greedy, top_k=top_k
            )
        if self.macro is not None:
            base = self._torch_logits(obs, mask)
            return onnx_policy.select_action_from_logits(
                self.macro.apply(base, obs, mask), mask, greedy=greedy, top_k=top_k
            )
        return select_action(
            self.model, obs, mask, device=self.device, greedy=greedy, top_k=top_k
        )

    def _torch_logits(self, obs: dict[str, np.ndarray], mask: np.ndarray) -> np.ndarray:
        """torch 前向拿主干那一行 logits（宏观头吃它，所以单独抽出来）。"""
        import torch  # noqa: PLC0415  按需导入：不带 torch 的打包里这条不走到

        with torch.inference_mode():
            logits = self.model(
                torch.from_numpy(obs["global_feats"][None]).to(self.device),
                torch.from_numpy(obs["tok_valid"][None]).to(self.device),
                torch.from_numpy(obs["tok_kind"][None]).to(self.device),
                torch.from_numpy(obs["tok_center"][None]).to(self.device),
                torch.from_numpy(obs["tok_slot"][None]).to(self.device),
                torch.from_numpy(obs["tok_feats"][None]).to(self.device),
                torch.from_numpy(obs["play_previews"][None]).to(self.device),
                torch.from_numpy(np.asarray(mask).reshape(1, -1)).to(self.device),
            )[0]
        return logits[0].detach().cpu().numpy().astype(np.float32)

    def _compute_advice(self) -> list[Advice]:
        game = self.game
        assert game is not None and self.env is not None
        obs = self._obs()
        self.state.target_select = bool(is_target_select_obs(obs["global_feats"]))
        mask = live_mask(np.asarray(obs["action_mask"]).astype(bool), self._live_state)
        if not mask.any():
            raise RuntimeError("重建出来的局面没有任何合法动作（阶段过渡中？）")
        k = min(ACTION_DIM, max(int(self.top_k), 1) + 8)
        _chosen, top = self._select(obs, mask, greedy=True, top_k=k)
        # 「排序/换位」这类自由动作不显示（除非只剩这些）
        has_real = any(int(aid) not in _FREE_IDS for aid, _p in top)
        pairs: list[tuple[int, float, str]] = []
        for aid, p in top:
            aid = int(aid)
            if aid in _FREE_IDS and has_real:
                continue
            label, ok = self._label_for(aid, game)
            if not ok and has_real:
                continue  # 做不成的（比如模型自己取消了选目标）→ 换下一个候选
            pairs.append((aid, float(p), label))
            if len(pairs) >= max(1, int(self.top_k)):
                break
        if not pairs:
            # 兜底：模型只肯给「换位/整理」这类空转动作（比如 Amber Acorn 把小丑翻面之后），
            # 那就把空转动作全剔掉，重新在剩下的真动作里挑一个（否则界面只会显示「调换小丑位置」）。
            real_mask = _no_free(mask)
            if bool((real_mask != mask).any()):
                _c2, top2 = self._select(obs, real_mask, greedy=True, top_k=k)
                for aid, p in top2:
                    aid = int(aid)
                    if aid in _FREE_IDS:
                        continue
                    label, ok = self._label_for(aid, game)
                    if not ok:
                        continue
                    pairs.append((aid, float(p), label))
                    if len(pairs) >= max(1, int(self.top_k)):
                        break
        if not pairs:
            pairs = [(int(a), float(p), describe_action_zh(int(a), game)) for a, p in top[:1]]
        total = sum(p for _a, p, _l in pairs) or 1.0
        return [
            Advice(rank=i + 1, action_id=a, prob=p / total, label=label)
            for i, (a, p, label) in enumerate(pairs)
        ]

    def _refresh(self, live: dict[str, Any]) -> None:
        """重建 + 算建议 + 更新显示。"""
        prev_state = str((self._cached_live or {}).get("state") or "")
        if prev_state and prev_state != str(live.get("state") or ""):
            # 换阶段了 = 有真进展，空转记账清零
            self._free_streak = 0
            self._order_seen = set()
        self._rebuild(live)
        self._fill_display(live)
        advice = self._compute_advice()
        self.state.advice = advice
        self._cached_advice = advice
        self._cached_live = live
        self.state.ts = time.time()

    # -- 一轮 ---------------------------------------------------------------

    def tick(self) -> CopilotState:
        """读一次实时局面 → 重建 → 算建议。内部不写任何东西（只读）。"""
        live = self._poll()
        if live is None:
            return self.state
        state_name = str(live.get("state") or "")

        if state_name in ("MENU", "", "UNKNOWN"):
            self.state.advice = []
            self._cached_advice = []
            self._cached_live = None
            self._fill_display(live)
            self._set("connecting", "游戏在主菜单——在游戏里开一局；有存档的话点「一键接管」会接着打")
            return self.state

        # 局面没变（用户还没动）→ 沿用上次建议
        if self._cached_live is not None and _same_view(live, self._cached_live):
            self._fill_display(live)
            self.state.advice = list(self._cached_advice)
            self._set("waiting", "等你操作…" if self._cached_advice else "等你操作…")
            return self.state

        # 过渡态（动画里点不了）→ 保留上一份建议
        if state_name in TRANSIENT_STATES:
            self._fill_display(live)
            self.state.advice = list(self._cached_advice)
            self._set("waiting", f"{STATE_ZH.get(state_name, state_name)}…")
            return self.state

        try:
            self._refresh(live)
            self._set("ok", "已跟上当前局面")
            self.state.sync_failures = 0
        except Exception as exc:  # noqa: BLE001
            self.state.sync_failures += 1
            prev_state = str((self._cached_live or {}).get("state") or "")
            keep = bool(self._cached_advice) and prev_state == state_name
            self.state.advice = list(self._cached_advice) if keep else []
            if not keep:
                self._cached_advice = []
            self._fill_display(live)
            self._set(
                "sync_failed",
                f"没法重建这个局面（{type(exc).__name__}: {exc}）——"
                + ("先看上一份建议" if keep else "稍等一帧，或在游戏里动一下"),
            )
        return self.state

    # -- 一键接管：让模型自己打 ------------------------------------------------

    # -- 「要选目标」的卡（塔罗/卡包牌）：让模型自己在子阶段里挑目标 ----------------

    def _resolve_targets(self, aid: int, kind: str | None) -> tuple[Any, str]:
        """模型挑的是「需要选目标」的动作（皇后/魔术师/塔罗卡包…）时，把目标也选出来。

        训练时这类动作是**两步**：先选那张牌（动作 id），env 进入「选目标」子阶段，
        模型再挑目标牌 id（1359..1374），最后确认（1375）。真游戏里这对应**一条** RPC
        （`use {"consumable": i, "cards": [...]}`），所以这里在 env 里把子阶段跑完，
        再拼出那一个引擎动作。返回 (动作 或 None, 说明)。
        """
        if kind == "UseConsumable":
            index = aid - ACT_USE_CONSUMABLE_START
            pending_kind = "use_consumable"
        elif kind == "PickPackCard":
            index = aid - ACT_PICK_PACK_START
            pending_kind = "pick_pack"
        elif kind == "BuyAndUse":
            index = aid - ACT_BUY_AND_USE_START
            pending_kind = "buy_and_use"
        else:
            return None, f"{kind} 这个动作不需要（也不支持）选目标"
        if self.env is None or self.game is None:
            return None, "还没挂上对局"
        try:
            snap = _game_snapshot_json(self.game)
            self.env.restore_env(0, snap)
            self.env.step(np.array([int(aid)], dtype=np.int64))
            obs = self.env.resample_and_encode(0, 0)
        except Exception as exc:  # noqa: BLE001
            return None, f"进不去选目标：{type(exc).__name__}: {exc}"
        if not is_target_select_obs(obs["global_feats"]):
            return None, "这个动作不是「选目标」那类（或引擎不接受）"
        picked: list[int] = []
        for _ in range(12):
            mask = np.asarray(obs["action_mask"]).astype(bool)
            if not mask.any():
                break
            # 目标子阶段的 mask 只有「选目标 / 确认 / 取消」，不能再套 live_mask 过滤
            chosen, _top = self._select(obs, mask, greedy=True, top_k=1)
            nid = int(chosen)
            if nid == ACT_CONFIRM_TARGET:
                targets = selected_targets_from_obs(obs["tok_valid"], obs["tok_feats"])
                if not targets:
                    targets = tuple(sorted(i - ACT_TARGET_CARD_START for i in picked))
                if pending_kind == "buy_and_use":
                    return BuyAndUse(shop_index=index, target_indices=targets), ""
                return PendingTargetState(kind=pending_kind, index=index).build_action(targets), ""
            if nid == ACT_CANCEL_TARGET:
                return None, "模型自己取消了选目标"
            if ACT_TARGET_CARD_START <= nid < ACT_CONFIRM_TARGET:
                picked.append(nid)
            try:
                self.env.step(np.array([nid], dtype=np.int64))
                obs = self.env.resample_and_encode(0, 0)
            except Exception as exc:  # noqa: BLE001
                return None, f"选目标时出错：{type(exc).__name__}: {exc}"
        return None, "选目标没走完（模型没确认）"

    def auto_step(
        self,
        *,
        greedy: bool = True,
        tries: int = 12,
        settle: float | None = None,
        settle_wait: float = 2.5,
    ) -> tuple[bool, str]:
        """自动打**一步**（会向游戏发 RPC）：用当前建议的 top-1 动作。

        返回 (是否成功, 说明)。需要选目标的动作会在一步里带上目标；做不了就试下一个候选。

        ⚠️ 会**等画面稳定**再发（同一 state 连续 `settle` 秒不变）：BalatroBot 的接口只查 state
        不查 `STATE_COMPLETE`，动画没播完就发动作会踩到游戏的过渡帧（实测能把游戏弄成 OOPS 画面，
        例如结算动画里发 `cash_out`，游戏自己排的 UI 事件就会去索引已经没了的 `G.round_eval`）。
        """
        settle = self.settle_seconds if settle is None else float(settle)
        t0 = time.time()
        last_state, since = None, time.time()
        live: dict[str, Any] | None = None
        while True:
            live = self._poll(tries=1, delay=0.0)
            if live is None:
                return False, "读不到 gamestate"
            st_now = str(live.get("state") or "")
            if st_now != last_state:
                last_state, since = st_now, time.time()
            if time.time() - since >= settle:
                break
            if time.time() - t0 > settle_wait:
                return False, f"画面一直在变（{STATE_ZH.get(st_now, st_now)}），等稳定一点再来"
            time.sleep(0.1)
        self._stable_state = last_state
        state_name = str(live.get("state") or "")
        if state_name in ("MENU", "", "UNKNOWN"):
            return False, "游戏在主菜单"
        if state_name in TRANSIENT_STATES:
            return False, f"游戏在{STATE_ZH.get(state_name, state_name)}，等一下"

        # 刚通关（`won` 由 false 变 true）→ 先停手：让用户自己点「无尽模式 / 新开一局」，
        # 免得自动接管和通关弹窗抢着点（那正是上一次把游戏点崩的时机）。
        won = bool(live.get("won"))
        if won and not self._last_won:
            self._win_hold = True
        self._last_won = won
        if self._win_hold:
            return (
                False,
                "🎉 通关了（第 8 底注 Boss 打掉）——此刻请自己点「无尽模式」或「新开一局」，"
                "点完后再点一次「一键接管」继续",
            )
        try:
            self._rebuild(live)
            obs = self._obs()
        except Exception as exc:  # noqa: BLE001
            return False, f"重建局面失败：{type(exc).__name__}: {exc}"
        mask = live_mask(np.asarray(obs["action_mask"]).astype(bool).copy(), state_name)
        if not mask.any():
            return False, "当前没有可执行的合法动作（可能刚进新阶段，等一下）"
        game = self.game
        assert game is not None
        # —— 防空转：换位 / 整理手牌这类动作**不改变可玩内容**，模型有时会一直点它
        #    （换过去再换回来）。这里记着已经出现过的「手牌顺序+小丑顺序」，
        #    只允许往**没见过的顺序**换，且连续空转最多 _MAX_FREE_STREAK 次。
        seen = set(self._order_seen)
        try:
            seen.add(_order_key(game))
        except Exception:  # noqa: BLE001
            pass
        streak = self._free_streak
        if streak >= _MAX_FREE_STREAK:
            self._free_streak = 0
            self._order_seen = set()
            return False, f"连续 {streak} 步都在「换位置/整理」，判定为空转，自动接管已停（点一下继续）"
        for _ in range(max(1, tries)):
            if not mask.any():
                break
            chosen, _top = self._select(obs, mask, greedy=greedy, top_k=1)
            aid = int(chosen)
            try:
                action = action_id_to_jackdaw_action(aid)
            except Exception:  # noqa: BLE001  目标选择类
                mask[aid] = False
                continue
            try:
                probe = game.clone()
                probe.step(action)
            except Exception:  # noqa: BLE001  可能是「要先选目标」的卡（皇后/塔罗卡包…）
                resolved, note = self._resolve_targets(aid, type(action).__name__)
                if resolved is None:
                    mask[aid] = False
                    continue
                action = resolved
                try:
                    probe = game.clone()
                    probe.step(action)
                except Exception:  # noqa: BLE001  选完目标还是不合法
                    mask[aid] = False
                    continue
            free = type(action).__name__ in _FREE_KINDS
            if free:
                try:
                    nxt_key = _order_key(probe)
                except Exception:  # noqa: BLE001
                    nxt_key = None
                if streak >= 2 or nxt_key in seen:
                    # 换了也白换（要么换回去了，要么已经连着换了好几次）→
                    # **一次性把空转动作全剔掉**再重挑（只 mask 掉这一个的话，模型下一名还是换位，
                    # 12 个候选轮完就报「这一步做不了」——Amber Acorn 把小丑翻面时就是这么卡死的）
                    real = _no_free(mask)
                    if bool((real != mask).any()):
                        mask = real
                    else:
                        mask[aid] = False
                    if not mask.any():
                        break
                    continue
            label = describe_action_zh(aid, game)
            # —— 发之前再读一次局面：万一这期间游戏变了（你在点/上一个动作的动画），
            #    这份「算好的动作」就过期了 —— 拿着过期动作去点，是今天两次把游戏点崩的原因
            #    （尤其卡包：`G.pack_cards.cards` 已经没了，mod 的 `pack` 端点直接炸）。
            fresh = self._poll(tries=1, delay=0.0)
            if fresh is None:
                return False, "读不到 gamestate"
            if not _same_view(fresh, live):
                self._cached_live = None
                return False, "局面刚变了（你在操作或动画没停），这一步先不发，马上重来"
            # 卡包额外保险：牌已经不在（正在关包）就绝不发 `pack`
            if state_name == "SMODS_BOOSTER_OPENED":
                pack_cards = ((fresh.get("pack") or {}).get("cards") or [])
                if not pack_cards:
                    return False, "卡包正在关上（牌已经收走），等一下再选"
            try:
                self._send(game, action)
            except Exception as exc:  # noqa: BLE001
                # 实时 mod 拒了这一手：别连着猛试（会连着发好几条 RPC）→ 直接收手
                self._set("error", f"自动接管：这一步执行失败（{type(exc).__name__}: {exc}）")
                if state_name == "SMODS_BOOSTER_OPENED":
                    return False, f"卡包这一步被拒了：{exc}"
                mask[aid] = False
                continue
            if free:
                self._free_streak = streak + 1
                if nxt_key is not None:  # type: ignore[possibly-undefined]
                    self._order_seen.add(nxt_key)
            else:
                self._free_streak = 0
                self._order_seen = set()
            self.state.steps += 1
            self._cached_live = None  # 下一步重新读
            try:
                nxt = self._poll(tries=1, delay=0.0)
                if nxt:
                    self._refresh(nxt)
            except Exception:  # noqa: BLE001
                pass
            self._set("ok", f"自动接管：刚做了 {label}")
            return True, label
        return False, "这一步做不了（需要选目标的卡包/塔罗，或只剩换位这类空动作）"

    def _send(self, game: Game, action: Any) -> None:
        """把一个引擎动作变成 BalatroBot 的 RPC 发出去。"""
        # 真机里 mod 会等动画播完再动手（结算那一手最慢，玩家开着「比赛信息」这种浮层时
        # 还会一直等到浮层关掉），别拿读局面那套 15 秒超时把动作请求掐了。
        slow = getattr(self.backend, "timeout", None)
        bumped = isinstance(slow, (int, float)) and float(slow) < 90.0
        if bumped:
            try:
                self.backend.timeout = 90.0
            except Exception:  # noqa: BLE001
                bumped = False
        try:
            self._send_inner(game, action)
        finally:
            if bumped:
                try:
                    self.backend.timeout = slow
                except Exception:  # noqa: BLE001
                    pass

    def _send_inner(self, game: Game, action: Any) -> None:
        request = game.bot_request(action)
        if request is not None:
            method, params = request
            self.backend.handle(method, params)
            return
        if isinstance(action, BuyAndUse):
            # 「买下并立刻使用」在 RPC 里是两步：buy →（重新读局面找它的位置）→ use
            self.backend.handle("buy", {"card": int(action.shop_index)})
            live = self._poll()
            if live is None:
                raise RuntimeError("买完之后读不到局面")
            cards = ((live.get("consumables") or {}).get("cards") or [])
            if not cards:
                raise RuntimeError("买完之后消耗牌区是空的（这张牌用不了？）")
            params: dict[str, Any] = {"consumable": len(cards) - 1}
            targets = list(getattr(action, "target_indices", None) or ())
            if targets:
                params["cards"] = targets
            self.backend.handle("use", params)
            return
        raise RuntimeError(f"{type(action).__name__} 没有可用的 BalatroBot 请求")

    # -- 显示 ---------------------------------------------------------------

    def _fill_display(self, live: dict[str, Any]) -> None:
        dig = _view_digest(live)
        keep = (
            self.state.status,
            self.state.message,
            self.state.advice,
            self.state.steps,
            self.state.sync_failures,
            self.state.model,
            self.state.model_step,
            self.state.model_note,
            self.state.ts,
            self.state.target_select,
        )
        self.state = dig
        (
            self.state.status,
            self.state.message,
            self.state.advice,
            self.state.steps,
            self.state.sync_failures,
            self.state.model,
            self.state.model_step,
            self.state.model_note,
            self.state.ts,
            self.state.target_select,
        ) = keep


#: 牌组名 → center key（`start_new` 的中文提示用）
DEFS_BACK = {
    "RED": "b_red",
    "BLUE": "b_blue",
    "YELLOW": "b_yellow",
    "GREEN": "b_green",
    "BLACK": "b_black",
    "MAGIC": "b_magic",
    "NEBULA": "b_nebula",
    "GHOST": "b_ghost",
    "ABANDONED": "b_abandoned",
    "CHECKERED": "b_checkered",
    "ZODIAC": "b_zodiac",
    "PAINTED": "b_painted",
    "ANAGLYPH": "b_anaglyph",
    "PLASMA": "b_plasma",
    "ERRATIC": "b_erratic",
}


def diagnose_action_zh(action: Any) -> str:
    """动作对象 → 一行中文（状态行用）。"""
    name = type(action).__name__
    return {
        "PlayHand": "出牌",
        "Discard": "弃牌",
        "BuyCard": "买商店牌",
        "BuyAndUse": "买并立刻使用",
        "UseConsumable": "使用消耗牌",
        "SellCard": "卖牌",
        "OpenBooster": "开卡包",
        "PickPackCard": "从卡包选牌",
        "RedeemVoucher": "买抵用券",
        "Reroll": "重掷商店",
        "NextRound": "进入下一回合",
        "CashOut": "收钱",
        "SelectBlind": "打这个盲注",
        "SkipBlind": "跳过这个盲注",
        "SkipPack": "跳过卡包",
        "SortHand": "整理手牌",
    }.get(name, name)
