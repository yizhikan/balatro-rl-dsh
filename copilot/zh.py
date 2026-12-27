"""中文名字表：小丑 / 塔罗 / 星球 / 幻灵 / 优惠券 / 卡包 / 盲注 / 标签 / 牌型 / 牌面。

数据在 `copilot/names_zh.json`，由 `scripts/gen_zh_names.py` 从游戏本体
（`Balatro.exe` 里的 `localization/zh_CN.lua`）抠出来。
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
_NAMES = json.loads((_HERE / "names_zh.json").read_text(encoding="utf-8"))
_DEFS = json.loads((_HERE / "defs.json").read_text(encoding="utf-8"))
DEFS = _DEFS  # 给外面读（强化名之类）

_CENTERS: dict[str, str] = _NAMES.get("centers") or {}
_HANDS: dict[str, str] = _NAMES.get("hands") or {}
_SUITS: dict[str, str] = _NAMES.get("suits") or {}
_RANKS: dict[str, str] = _NAMES.get("ranks") or {}
_DICT: dict[str, str] = _NAMES.get("dictionary") or {}

_SUIT_SYM = {"Spades": "♠", "Hearts": "♥", "Clubs": "♣", "Diamonds": "♦"}
_SUIT_LETTER_SYM = {"S": "♠", "H": "♥", "C": "♣", "D": "♦"}
_TAIL = re.compile(r"_\d+$")
_FRONT = re.compile(r"^([SHCD])_([2-9TJQKA])$")


def center_name(key: Any) -> str:  # noqa: ANN401
    """center key（`j_lusty_joker` / `c_pluto` / `p_arcana_normal_3`）→ 中文名。"""
    k = str(key or "")
    if not k:
        return ""
    if k in _CENTERS:
        return _CENTERS[k]
    base = _TAIL.sub("", k)  # 卡包：p_arcana_normal_3 → p_arcana_normal
    if base in _CENTERS:
        return _CENTERS[base]
    if k in _DICT:
        return _DICT[k]
    return k


def card_name(key: Any, *, front: str | None = None) -> str:  # noqa: ANN401
    """一张牌的显示名：玩家牌给牌面（`A♠`），其它给中文 center 名。"""
    if front:
        return front_zh(front)
    k = str(key or "")
    m = _FRONT.match(k)
    if m:
        return f"{m.group(2)}{_SUIT_LETTER_SYM[m.group(1)]}"
    return center_name(k)


def front_zh(front: str) -> str:
    """`S_A` → `A♠`。"""
    m = _FRONT.match(str(front or ""))
    if not m:
        return str(front or "")
    return f"{m.group(2)}{_SUIT_LETTER_SYM[m.group(1)]}"


def hand_name(en: str) -> str:
    """牌型：`High Card` → `高牌`（bot_view 里的键是英文名）。"""
    return _HANDS.get(str(en or ""), str(en or ""))


def blind_name(name_or_key: str) -> str:
    """盲注：bot 给英文名（`The Pillar`），也接受 key（`bl_pillar`）。"""
    s = str(name_or_key or "")
    if s in _CENTERS:
        return _CENTERS[s]
    known = (_DEFS.get("blinds") or {}).get(s)
    if known and known.get("key"):
        return center_name(known["key"])
    return s


def tag_name(name_or_key: str) -> str:
    s = str(name_or_key or "")
    if s in _CENTERS:
        return _CENTERS[s]
    key = (_DEFS.get("tags") or {}).get(s)
    return center_name(key) if key else s


def suit_name(suit: str) -> str:
    return _SUITS.get(str(suit or ""), str(suit or ""))


def rank_name(rank: str) -> str:
    return _RANKS.get(str(rank or ""), str(rank or ""))


def suit_symbol(suit: str) -> str:
    return _SUIT_SYM.get(str(suit or ""), "")


def card_zh(front: str) -> str:
    """`S_A` → `A♠`（和 `card_name` 同义，名字更直白）。"""
    return front_zh(front)
