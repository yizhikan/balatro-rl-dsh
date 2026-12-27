"""把 BalatroBot 的 `gamestate`（bot_view）翻译成 jackdaw 的 `player_view/1`。

为什么这么做
------------
以前助手靠「影子对局」锁步：影子从新开局跑，每一步都要猜用户点了什么再 `step` 过去，
商店里 RNG 一分叉就永远追不上（reroll / 开卡包 / 买券都会改 RNG）。

jackdaw 有 `Game.from_player_view(view, shadow=..., seed=...)`：**只按玩家能看到的信息**
重建一局，隐藏部分（牌堆顺序、RNG、暗牌）用替身。官方文档保证：

> a game whose every field a player sees is the view's ... It offers the same legal actions
> and gives the same observation as the run.

所以只要能把「实时 bot_view」翻译成「player_view」，助手在任何时刻、任何阶段
（盲注选择 / 出牌 / 结算 / 商店 / 卡包 / game over）都能重建出当前局面算建议，
**不需要锁步，也不怕 RNG 分叉**。

字段对照（bot_view → player_view）见 `convert()`，静态数据见 `copilot/defs.json`
（由 `scripts/gen_copilot_defs.py` 从 jackdaw 的 `generated.rs` 导出）。
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

DEFS_PATH = Path(__file__).with_name("defs.json")
DEFS: dict[str, Any] = json.loads(DEFS_PATH.read_text(encoding="utf-8"))

FORMAT = "jackdaw.player_view/1"

# bot 的 state 名 → jackdaw 的 phase 名（引擎里只有 6 个阶段）
PHASE_BY_STATE: dict[str, str | None] = {
    "BLIND_SELECT": "blind_select",
    "SELECTING_HAND": "selecting_hand",
    "DRAW_TO_HAND": "selecting_hand",
    "HAND_PLAYED": "selecting_hand",
    "NEW_ROUND": "blind_select",
    "ROUND_EVAL": "round_eval",
    "SHOP": "shop",
    "SMODS_BOOSTER_OPENED": "pack_opening",
    "GAME_OVER": "game_over",
    "MENU": None,
    "UNKNOWN": None,
}

# 过渡态（游戏在播动画，用户还点不了）：不给建议，沿用上一份
TRANSIENT_STATES = {"HAND_PLAYED", "DRAW_TO_HAND", "NEW_ROUND"}

SUIT_NAME = {"H": "Hearts", "D": "Diamonds", "C": "Clubs", "S": "Spades"}
RANK_NAME = {
    "2": "2",
    "3": "3",
    "4": "4",
    "5": "5",
    "6": "6",
    "7": "7",
    "8": "8",
    "9": "9",
    "T": "10",
    "J": "Jack",
    "Q": "Queen",
    "K": "King",
    "A": "Ace",
}
_SUIT_ORDER = {"Spades": 0, "Hearts": 1, "Clubs": 2, "Diamonds": 3}
_RANK_ORDER = {
    "Ace": 0,
    "King": 1,
    "Queen": 2,
    "Jack": 3,
    "10": 4,
    "9": 5,
    "8": 6,
    "7": 7,
    "6": 8,
    "5": 9,
    "4": 10,
    "3": 11,
    "2": 12,
}
_FRONT_RE = re.compile(r"^[SHCD]_[2-9TJQKA]$")
_BLIND_BY_KEY = {
    v["key"]: {**v, "name": name} for name, v in DEFS["blinds"].items() if v.get("key")
}

# 优惠券带来的可推导数值（bot_view 里只有 used_vouchers 的 key）
_DISCOUNT_BY_VOUCHER = {"v_clearance_sale": 25, "v_liquidation": 50}
_INTEREST_CAP_BY_VOUCHER = {"v_seed_money": 50, "v_money_tree": 100}
# 卡包种类（引擎 `LuaState::for_pack` 认得这五个）
_PACK_KIND = {
    "JOKER": "Buffoon",
    "TAROT": "Arcana",
    "PLANET": "Celestial",
    "SPECTRAL": "Spectral",
    "DEFAULT": "Standard",
    "ENHANCED": "Standard",
    "EDITION": "Standard",
}


# ---------------------------------------------------------------------------
# 卡牌的 ability（bot_view 里没有，靠引擎算「新卡默认值」）
# ---------------------------------------------------------------------------


def _empty_ability() -> dict[str, Any]:
    return {
        "bonus": 0,
        "d_size": 0,
        "extra": None,
        "extra_value": 0,
        "forced_selection": None,
        "h_dollars": 0,
        "h_mult": 0,
        "h_size": 0,
        "h_x_mult": 0,
        "hands_played_at_create": 0,
        "mult": 0,
        "p_dollars": 0,
        "perma_bonus": 0,
        "t_chips": 0,
        "t_mult": 0,
        "x_mult": 1,
    }


class AbilityTable:
    """`ability` 的默认值表：拿引擎（debug_add）现造一张卡读回来，缓存住。"""

    def __init__(self) -> None:
        self._cache: dict[tuple, dict[str, Any]] = {}
        self._scratch: Any = None

    def ability(
        self,
        key: str,
        *,
        enhancement: str | None = None,
        edition: str | None = None,
        seal: str | None = None,
        center_key: str | None = None,
    ) -> dict[str, Any]:
        ck = (key, enhancement, edition, seal)
        got = self._cache.get(ck)
        if got is None:
            got = self._build(key, enhancement=enhancement, edition=edition, seal=seal,
                              center_key=center_key)
            self._cache[ck] = got
        return dict(got)

    # -- 内部 ---------------------------------------------------------------

    def _build(
        self,
        key: str,
        *,
        enhancement: str | None,
        edition: str | None,
        seal: str | None,
        center_key: str | None,
    ) -> dict[str, Any]:
        center = center_key or enhancement or key
        extra = DEFS["center_extra"].get(center)
        if center.startswith(("v_", "p_")):
            # 优惠券 / 卡包：debug_add 不会把它们摆出来，ability 只带 config 的 extra
            out = _empty_ability()
            if extra is not None:
                out["extra"] = extra
            return out
        try:
            made = self._from_engine(center, enhancement=enhancement, edition=edition, seal=seal)
        except Exception:  # noqa: BLE001
            made = _empty_ability()
            if extra is not None:
                made["extra"] = extra
        return made

    def _from_engine(
        self,
        center: str,
        *,
        enhancement: str | None,
        edition: str | None,
        seal: str | None,
    ) -> dict[str, Any]:
        from jackdaw.core import GameBuilder

        if self._scratch is None:
            self._scratch = GameBuilder("b_red", stake=1, seed="COPILOT").select_blind().build()
        g = self._scratch
        spec: dict[str, Any] = {"key": center}
        if enhancement:
            spec["enhancement"] = enhancement
        if edition:
            spec["edition"] = edition
        if seal:
            spec["seal"] = seal
        before = {
            area: len(g.player_view(0).get(area) or [])
            for area in ("hand", "jokers", "consumables")
        }
        g.debug_add(**spec)
        pv = g.player_view(0)
        for area in ("hand", "jokers", "consumables"):
            cards = pv.get(area) or []
            new = cards[before[area]:] if len(cards) > before[area] else []
            for c in reversed(new or cards):
                if c.get("key") == center:
                    return dict(c["ability"])
        raise KeyError(f"引擎没造出这张卡：{spec}")


# ---------------------------------------------------------------------------
# 跨 tick 的记账（玩家看得见、但 bot_view 没直接给的信息）
# ---------------------------------------------------------------------------


class ViewBook:
    """记住「弃牌堆里有什么」「跳过几个盲注」「用了哪些消耗牌」这类信息。"""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.run_key: tuple[str, str, str] | None = None
        self.discard: Counter[tuple] = Counter()
        self.last_hand: list[tuple] = []
        self.ante: int | None = None
        self.round_num: int | None = None
        self.phase: str | None = None
        self.blinds_state: tuple[str, str, str] = ("", "", "")
        self.skips = 0
        self.unused_discards = 0
        self.round_eval_counted = False
        self.last_hand_played: str | None = None
        self.hands_played_seen = 0.0
        self.hands_played_round: float = 0.0
        self.discards_used_round: float = 0.0
        self.most_played_hand = "High Card"
        self.blind_on_deck: str | None = None
        self.last_blind_boss = False
        self.consumable_usage: dict[str, float] = {}
        self.last_tarot_planet: str | None = None
        self.last_consumables: list[tuple[str, str]] = []
        self.last_money: float = 0.0
        self.hand_levels: dict[str, float] = {}
        self.hand_played_by_name: dict[str, float] = {}
        # 每张卡「被造出来时」本局打了几手（小丑的 ability.hands_played_at_create）
        self.card_hands: dict[int, float] = {}
        # 这一底注里打出去过的牌（The Pillar 会削它们）；按**卡 id**（= 真 sort_id）记
        self.played_ante: set[int] = set()
        self.last_hand_ids: list[int] = []
        self.pending_play = False
        self.pending_discard = False
        self.warnings: list[str] = []


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------


def _state_flags(card: dict[str, Any]) -> dict[str, Any]:
    st = card.get("state")
    return st if isinstance(st, dict) else {}


def _mod(card: dict[str, Any]) -> dict[str, Any]:
    m = card.get("modifier")
    return m if isinstance(m, dict) else {}


def _cost(card: dict[str, Any]) -> tuple[float, float]:
    c = card.get("cost")
    if not isinstance(c, dict):
        return 0.0, 0.0
    return float(c.get("buy") or 0), float(c.get("sell") or 0)


def _set_of(card: dict[str, Any]) -> str:
    return str(card.get("set") or "").upper()


def _is_playing(card: dict[str, Any]) -> bool:
    return _set_of(card) in ("DEFAULT", "ENHANCED", "")


def _card_center(card: dict[str, Any]) -> tuple[str, str | None, str | None]:
    """(center key, enhancement key, front)：玩家牌的 center 是 c_base 或强化卡。"""
    raw_key = str(card.get("key") or "")
    if not _is_playing(card):
        return raw_key, None, None
    front = raw_key if _FRONT_RE.match(raw_key) else None
    enh_label = str(_mod(card).get("enhancement") or "").strip().upper()
    enh_key = DEFS["enhancements"].get(enh_label)
    return (enh_key or "c_base"), enh_key, front


def _card_identity(card: dict[str, Any]) -> tuple:
    """甲板视图里「分不清的两张牌」= 这些字段全相同（引擎的 `Identity`）。"""
    center, _enh, front = _card_center(card)
    ed = str(_mod(card).get("edition") or "").strip().upper()
    edition = DEFS["editions"].get(ed)
    sl = str(_mod(card).get("seal") or "").strip().upper()
    seal = DEFS["seals"].get(sl)
    if center == "m_stone":
        front = None
    return (center, front, edition, seal, 0.0)


def _ability_key(card: dict[str, Any]) -> str:
    center, enh_key, front = _card_center(card)
    if front and center == "c_base":
        return front
    return enh_key or center


def _face(
    card: dict[str, Any],
    *,
    area: str,
    ability: AbilityTable,
    hands_played: float,
    played_ante: set[int] | None = None,
) -> dict[str, Any]:
    """一张**正面朝上**的卡在 player_view 里的字段。"""
    center, enh_key, front = _card_center(card)
    mod = _mod(card)
    ed = str(mod.get("edition") or "").strip().upper()
    edition = DEFS["editions"].get(ed)
    sl = str(mod.get("seal") or "").strip().upper()
    seal = DEFS["seals"].get(sl)
    value = card.get("value") if isinstance(card.get("value"), dict) else {}
    suit = SUIT_NAME.get(str(value.get("suit") or "")) if front else None
    rank = RANK_NAME.get(str(value.get("rank") or "")) if front else None
    if center == "m_stone":
        front, suit, rank = None, None, None
    eternal = bool(mod.get("eternal"))
    perish_tally = mod.get("perishable")
    perishable = bool(perish_tally)
    rental = bool(mod.get("rental"))
    buy, sell = _cost(card)
    sellable = area in ("jokers", "consumables") and not eternal
    ab = ability.ability(
        _ability_key(card),
        enhancement=enh_key,
        edition=edition,
        seal=seal,
        center_key=enh_key or center,
    )
    # 引擎造卡时把当时的手数记进 ability（To Do List 之类的要读它）。
    # 玩家牌是开局的 52 张（创建时 0 手），小丑/消耗牌/商店的是本局中途造的。
    if not _is_playing(card):
        ab["hands_played_at_create"] = float(hands_played)
    # 这一底注打出去过的牌（The Pillar 会削它们）：按卡 id 认，同款的两张不会串
    if played_ante and int(card.get("id") or 0) in played_ante:
        ab["played_this_ante"] = True
    return {
        "id": int(card.get("id") or 0),
        "face_down": False,
        "key": center,
        "front": front,
        "suit": suit,
        "rank": rank,
        "edition": edition,
        "seal": seal,
        "debuff": bool(_state_flags(card).get("debuff")),
        "cost": buy,
        "sell_cost": sell,
        "stickers": {
            "eternal": eternal,
            "perishable": perishable,
            "perish_tally": float(perish_tally) if perishable else None,
            "rental": rental,
            "pinned": False,
        },
        "ability": ab,
        "shape": DEFS["shapes"].get(center),
        "sellable": sellable,
        "shaking": False,
        "forced": False,
    }


def _face_down_card(card: dict[str, Any], *, area: str) -> dict[str, Any]:
    """背面朝上的卡：view 里除了 id / 大小 / 卖不卖 / 抖不抖 / 强制选择，全是 null。"""
    center = str(card.get("key") or "")
    return {
        "id": int(card.get("id") or 0),
        "face_down": True,
        "key": None,
        "front": None,
        "suit": None,
        "rank": None,
        "edition": None,
        "seal": None,
        "debuff": False,
        "cost": None,
        "sell_cost": None,
        "stickers": {
            "eternal": False,
            "perishable": False,
            "perish_tally": None,
            "rental": False,
            "pinned": False,
        },
        "ability": _empty_ability(),
        "shape": DEFS["shapes"].get(center),
        "sellable": None,
        "shaking": False,
        "forced": False,
    }


def _view_card(
    card: dict[str, Any],
    *,
    area: str,
    ability: AbilityTable,
    hands_played: float,
    played_ante: set[int] | None = None,
) -> dict[str, Any]:
    hidden = bool(_state_flags(card).get("hidden"))
    if hidden and area in ("hand", "play", "jokers"):
        return _face_down_card(card, area=area)
    return _face(
        card,
        area=area,
        ability=ability,
        hands_played=hands_played,
        played_ante=played_ante,
    )


def _cards(
    listing: Any,
    *,
    area: str,
    ability: AbilityTable,
    hands_played: float,
    played_ante: set[int] | None = None,
    hands_at_create: dict[int, float] | None = None,
) -> list[dict[str, Any]]:
    cards = (listing or {}).get("cards") if isinstance(listing, dict) else None
    if not cards:
        return []
    out = []
    for c in cards:
        created = hands_played
        if hands_at_create is not None and not _is_playing(c):
            cid = int(c.get("id") or 0)
            if cid:
                created = hands_at_create.setdefault(cid, hands_played)
        out.append(
            _view_card(
                c,
                area=area,
                ability=ability,
                hands_played=created,
                played_ante=played_ante,
            )
        )
    return out


def _deck_entry(card: dict[str, Any], *, remaining: bool) -> dict[str, Any]:
    center, _enh, front = _card_center(card)
    mod = _mod(card)
    ed = str(mod.get("edition") or "").strip().upper()
    edition = DEFS["editions"].get(ed)
    sl = str(mod.get("seal") or "").strip().upper()
    seal = DEFS["seals"].get(sl)
    value = card.get("value") if isinstance(card.get("value"), dict) else {}
    suit = SUIT_NAME.get(str(value.get("suit") or "")) if front else None
    rank = RANK_NAME.get(str(value.get("rank") or "")) if front else None
    if center == "m_stone":
        front, suit, rank = None, None, None
    return {
        "key": center,
        "front": front,
        "suit": suit,
        "rank": rank,
        "edition": edition,
        "seal": seal,
        "perma_bonus": 0.0,
        "remaining": bool(remaining),
    }


def _deck_sort_key(entry: dict[str, Any]) -> tuple:
    suit = _SUIT_ORDER.get(str(entry.get("suit") or ""), 9)
    rank = _RANK_ORDER.get(str(entry.get("rank") or ""), 99)
    front = str(entry.get("front") or "")
    return (suit, rank, front or "~", str(entry.get("key") or ""))


# ---------------------------------------------------------------------------
# 记账：把「只有玩家知道」的部分从 bot_view 的变化里推出来
# ---------------------------------------------------------------------------


def _track(book: ViewBook, bv: dict[str, Any], phase: str, blind: dict[str, Any] | None) -> None:
    rnd = bv.get("round") if isinstance(bv.get("round"), dict) else {}
    ante = int(bv.get("ante_num") or 0)
    round_num = int(bv.get("round_num") or 0)

    # 换局 / 换底注 / 换回合 → 弃牌堆清空
    if ante != book.ante or round_num != book.round_num:
        book.discard.clear()
        book.round_eval_counted = False
    if ante != book.ante:
        book.played_ante.clear()
    book.ante, book.round_num = ante, round_num

    # 盲注状态：跳过盲注、击败 Boss
    blinds = bv.get("blinds") if isinstance(bv.get("blinds"), dict) else {}
    states = tuple(str((blinds.get(s) or {}).get("status") or "") for s in ("small", "big", "boss"))
    prev = book.blinds_state
    if prev != ("", "", ""):
        for i in range(3):
            if states[i] == "SKIPPED" and prev[i] != "SKIPPED":
                book.skips += 1
    book.blinds_state = states

    # blind_on_deck：盲注选择时挑「还没打的第一个」，其余阶段沿用上一次
    if phase == "blind_select":
        for slot in ("Small", "Big", "Boss"):
            st = str((blinds.get(slot.lower()) or {}).get("status") or "").upper()
            if st not in ("DEFEATED", "SKIPPED", "HIDE"):
                book.blind_on_deck = slot
                break
    elif all(s == "UPCOMING" for s in states):
        # 打完 Boss 结账进商店 → 下一个底注的盲注重置成 Small
        book.blind_on_deck = "Small"
    elif book.blind_on_deck is None and blind is not None:
        for slot in ("Small", "Big", "Boss"):
            if (blinds.get(slot.lower()) or {}).get("status") == "CURRENT":
                book.blind_on_deck = slot
                break

    # 回合结束 → 记下这回合剩的弃牌次数（Garbage Tag 用）
    if phase == "round_eval" and not book.round_eval_counted:
        book.unused_discards += int(round(float(rnd.get("discards_left") or 0)))
        book.round_eval_counted = True

    # 牌型：出过哪一手（The Fool 之类要读 last_hand_played）
    bot_hands = bv.get("hands") if isinstance(bv.get("hands"), dict) else {}
    total_played = sum(float((h or {}).get("played") or 0) for h in bot_hands.values())
    if total_played > book.hands_played_seen:
        for name, info in bot_hands.items():
            n = float((info or {}).get("played") or 0)
            if n > book.hand_played_by_name.get(str(name), 0.0):
                book.last_hand_played = str(name)
    for name, info in bot_hands.items():
        book.hand_played_by_name[str(name)] = float((info or {}).get("played") or 0)
    book.hands_played_seen = total_played

    # 这一回合打了几手 / 弃了几次（用来分辨「手牌少掉的牌」是打出去的还是弃掉的）
    hands_played_round = float(rnd.get("hands_played") or 0)
    discards_used_round = float(rnd.get("discards_used") or 0)
    played_now = hands_played_round > book.hands_played_round
    discarded_now = discards_used_round > book.discards_used_round
    book.hands_played_round = hands_played_round
    book.discards_used_round = discards_used_round
    book.pending_play = played_now
    book.pending_discard = discarded_now

    # 击败 Boss 之后，`most_played_hand` 才按 pairs 顺序重算；The Pillar 的记账也清空
    if book.last_blind_boss and phase == "round_eval":
        best_name, best_n = "High Card", -1.0
        for name in DEFS["pairs_order"]:
            n = float((bot_hands.get(name) or {}).get("played") or 0)
            if n >= best_n:
                best_name, best_n = name, n
        book.most_played_hand = best_name
        book.last_blind_boss = False
        book.played_ante.clear()
    if blind is not None and bool(blind.get("boss")):
        book.last_blind_boss = True

    # 消耗牌用没用：两条线索合起来看
    #   (a) 消耗牌区里少了一张（不是卖掉）→ 用过；
    #   (b) 某牌型等级涨了但消耗牌区没少牌 → 「买了直接用」（BuyAndUse），是星球牌。
    money = float(bv.get("money") or 0)
    now_consumables = [
        (str(c.get("key") or ""), _set_of(c))
        for c in ((bv.get("consumables") or {}).get("cards") or [])
    ]
    vanished: list[tuple[str, str]] = []
    if book.last_consumables and money <= book.last_money:
        for item, n in (Counter(book.last_consumables) - Counter(now_consumables)).items():
            vanished.extend([item] * n)
    up_planets: list[str] = []
    for name, info in bot_hands.items():
        lvl = float((info or {}).get("level") or 1)
        prev = book.hand_levels.get(str(name))
        if prev is not None and lvl > prev:
            planet = DEFS["planet_by_hand"].get(str(name))
            if planet:
                up_planets.extend([planet] * int(round(lvl - prev)))
        book.hand_levels[str(name)] = lvl

    vanished_planets = [k for k, s in vanished if s == "PLANET"]
    for key, set_name in vanished:
        _bump_usage(book, set_name, 1)
        if set_name in ("TAROT", "PLANET"):
            book.last_tarot_planet = key
    for planet in up_planets:
        if planet in vanished_planets:
            vanished_planets.remove(planet)
            book.last_tarot_planet = planet  # 已知是这张星球
            continue
        _bump_usage(book, "PLANET", 1)
        book.last_tarot_planet = planet
    book.last_consumables = now_consumables
    book.last_money = money


def _bump_usage(book: ViewBook, set_name: str, n: int = 1) -> None:
    if not book.consumable_usage:
        for k in ("tarot", "planet", "spectral", "tarot_planet", "all"):
            book.consumable_usage[k] = 0.0
    if set_name == "TAROT":
        book.consumable_usage["tarot"] += n
        book.consumable_usage["tarot_planet"] += n
    elif set_name == "PLANET":
        book.consumable_usage["planet"] += n
        book.consumable_usage["tarot_planet"] += n
    elif set_name == "SPECTRAL":
        book.consumable_usage["spectral"] += n
    book.consumable_usage["all"] += n


# ---------------------------------------------------------------------------
# 主转换
# ---------------------------------------------------------------------------


def convert(
    bv: dict[str, Any],
    book: ViewBook | None = None,
    ability: AbilityTable | None = None,
    *,
    loose: bool = False,
) -> dict[str, Any] | None:
    """bot_view → player_view（`jackdaw.player_view/1`）。

    返回 None 表示「不在能算建议的状态」（主菜单 / 未知）。
    `loose=True`：不记账弃牌堆（回退模式，永远自洽，但 `discard_size` 记 0）。
    """
    if not isinstance(bv, dict) or "state" not in bv:
        return None
    state_name = str(bv.get("state") or "")
    phase = PHASE_BY_STATE.get(state_name)
    if phase is None:
        return None

    book = book if book is not None else ViewBook()
    ability = ability if ability is not None else AbilityTable()

    deck_name = str(bv.get("deck") or "RED").upper()
    stake_name = str(bv.get("stake") or "WHITE").upper()
    seed = str(bv.get("seed") or "")
    run_key = (deck_name, stake_name, seed)
    if book.run_key != run_key:
        book.reset()
        book.run_key = run_key

    back = DEFS["decks"].get(deck_name, "b_red")
    stake = int(DEFS["stakes"].get(stake_name, 1))
    ante = int(bv.get("ante_num") or 0)
    round_num = int(bv.get("round_num") or 0)
    money = float(bv.get("money") or 0)
    rnd = bv.get("round") if isinstance(bv.get("round"), dict) else {}
    chips = float(rnd.get("chips") or 0)
    hands_left = float(rnd.get("hands_left") or 0)
    discards_left = float(rnd.get("discards_left") or 0)
    hands_played_round = float(rnd.get("hands_played") or 0)
    discards_used = float(rnd.get("discards_used") or 0)
    reroll_cost = float(rnd.get("reroll_cost") or 0)

    bot_hands = bv.get("hands") if isinstance(bv.get("hands"), dict) else {}
    hands_played_run = sum(float((h or {}).get("played") or 0) for h in bot_hands.values())

    # -- 盲注 ---------------------------------------------------------------
    bot_blinds = bv.get("blinds") if isinstance(bv.get("blinds"), dict) else {}
    blinds: dict[str, Any] = {}
    current_slot: str | None = None
    for slot in ("Small", "Big", "Boss"):
        info = bot_blinds.get(slot.lower()) or {}
        name = str(info.get("name") or "")
        known = DEFS["blinds"].get(name) or {}
        status = str(info.get("status") or "UPCOMING").upper()
        if status == "CURRENT":
            current_slot = slot
        tag_key = None
        if slot != "Boss":
            tag_name = str(info.get("tag_name") or "")
            tag_key = DEFS["tags"].get(tag_name) if tag_name else None
        blinds[slot] = {
            "key": known.get("key"),
            "state": status.capitalize(),
            "chips": float(info.get("score") or 0),
            "tag": tag_key,
            "orbital_hand": None,
        }

    blind: dict[str, Any] | None = None
    if current_slot is not None:
        info = bot_blinds.get(current_slot.lower()) or {}
        name = str(info.get("name") or "")
        known = DEFS["blinds"].get(name) or {}
        blind = {
            "key": known.get("key"),
            "name": name,
            "chips": float(info.get("score") or 0),
            "mult": float(known.get("mult") or 1.0),
            "dollars": float(known.get("dollars") or 0.0),
            "boss": bool(known.get("boss")),
            "disabled": False,
            "eye_hands": [],
            "mouth_hand": None,
        }

    _track(book, bv, phase, blind)

    # -- 牌区 ---------------------------------------------------------------
    raw_hand = (bv.get("hand") or {}).get("cards") or []
    raw_deck = (bv.get("cards") or {}).get("cards") or []

    # 弃牌堆 / 甲板视图（先把「手牌里消失的牌」算清楚，再建 view 里的卡）
    if phase == "blind_select" or loose:
        book.discard.clear()

    hand_ids = [_card_identity(c) for c in raw_hand]
    deck_ids = [_card_identity(c) for c in raw_deck]
    hand_card_ids = {int(c.get("id") or 0) for c in raw_hand}
    deck_card_ids = {int(c.get("id") or 0) for c in raw_deck}
    if not loose:
        deck_count = Counter(deck_ids)
        for ident, n in Counter(book.last_hand).items():
            # 上一 tick 在手里、这一 tick 也不在抽牌堆 → 打掉/弃掉了
            gone = n - min(n, deck_count[ident])
            if gone > 0:
                book.discard[ident] += gone
        # 这一底注打出去过的牌（The Pillar 会削它们）：按卡 id 认，同款的两张不会串。
        # 出牌那一 tick，手牌里少掉的牌就是打出去的；但若那一手直接结束了回合，
        # 剩下的手牌也会一起进弃牌堆（分不清哪几张是打出去的）→ 这种情况不标，宁可漏标不误标。
        if book.pending_play and hand_card_ids:
            for cid in book.last_hand_ids:
                if cid and cid not in hand_card_ids:
                    book.played_ante.add(cid)
        # 已经在抽牌堆里的，就不算弃牌堆了（洗牌回去）
        now_counts = Counter(deck_ids) + Counter(hand_ids)
        for ident in list(book.discard):
            leftover = book.discard[ident] - now_counts[ident]
            if leftover > 0:
                book.discard[ident] = leftover
            else:
                del book.discard[ident]
    book.last_hand = hand_ids
    book.last_hand_ids = [int(c.get("id") or 0) for c in raw_hand]

    played_ante = book.played_ante if not loose else None
    created = book.card_hands
    hand = _cards(bv.get("hand"), area="hand", ability=ability, hands_played=hands_played_run,
                  played_ante=played_ante)
    play = _cards(bv.get("play"), area="play", ability=ability, hands_played=hands_played_run,
                  played_ante=played_ante)
    jokers = _cards(bv.get("jokers"), area="jokers", ability=ability, hands_played=hands_played_run,
                    hands_at_create=created)
    consumables = _cards(
        bv.get("consumables"), area="consumables", ability=ability, hands_played=hands_played_run,
        hands_at_create=created,
    )

    entries: list[dict[str, Any]] = []
    for c in raw_deck:
        entries.append(_deck_entry(c, remaining=True))
    for c in raw_hand:
        entries.append(_deck_entry(c, remaining=bool(_state_flags(c).get("hidden"))))
    discard_cards = 0
    if not loose:
        for ident, n in book.discard.items():
            center, front, edition, seal, perma = ident
            suit = None
            rank = None
            if front and "_" in front:
                s_letter, r_letter = front.split("_", 1)
                suit = SUIT_NAME.get(s_letter)
                rank = RANK_NAME.get(r_letter)
            for _ in range(n):
                entries.append(
                    {
                        "key": center,
                        "front": front,
                        "suit": suit,
                        "rank": rank,
                        "edition": edition,
                        "seal": seal,
                        "perma_bonus": float(perma),
                        "remaining": False,
                    }
                )
                discard_cards += 1
    entries.sort(key=_deck_sort_key)

    # -- 牌型等级 -----------------------------------------------------------
    hands: dict[str, Any] = {}
    for name, info in bot_hands.items():
        info = info if isinstance(info, dict) else {}
        played = float(info.get("played") or 0)
        hands[str(name)] = {
            "level": float(info.get("level") or 1),
            "chips": float(info.get("chips") or 0),
            "mult": float(info.get("mult") or 0),
            "played": played,
            "played_this_round": float(info.get("played_this_round") or 0),
            "visible": bool(DEFS["hand_visible"].get(str(name), True)) or played > 0,
        }
    if not hands:
        return None

    # -- 优惠券 / 标签 ------------------------------------------------------
    used_vouchers = bv.get("used_vouchers")
    if isinstance(used_vouchers, dict):
        vouchers = sorted(str(k) for k in used_vouchers)
    elif isinstance(used_vouchers, list):
        vouchers = sorted(str(k) for k in used_vouchers)
    else:
        vouchers = []
    tags: list[str] = []
    bot_tags = bv.get("tags")
    if isinstance(bot_tags, dict):
        for k in bot_tags:
            key = DEFS["tags"].get(str(k)) or (str(k) if str(k).startswith("tag_") else None)
            if key:
                tags.append(key)
    elif isinstance(bot_tags, list):
        for k in bot_tags:
            if isinstance(k, str) and k.startswith("tag_"):
                tags.append(k)
            elif isinstance(k, str) and DEFS["tags"].get(k):
                tags.append(DEFS["tags"][k])

    discount = max([_DISCOUNT_BY_VOUCHER.get(v, 0) for v in vouchers] or [0])
    interest_cap = max([_INTEREST_CAP_BY_VOUCHER.get(v, 0) for v in vouchers] or [25])

    # -- 商店 / 卡包 --------------------------------------------------------
    shop = None
    if phase in ("shop", "pack_opening"):
        shop = {
            "jokers": _cards(bv.get("shop"), area="shop", ability=ability,
                             hands_played=hands_played_run, hands_at_create=created),
            "vouchers": _cards(bv.get("vouchers"), area="shop", ability=ability,
                               hands_played=hands_played_run, hands_at_create=created),
            "boosters": _cards(bv.get("packs"), area="shop", ability=ability,
                               hands_played=hands_played_run, hands_at_create=created),
        }

    pack = None
    if phase == "pack_opening":
        pack_cards = _cards(
            bv.get("pack"), area="pack", ability=ability, hands_played=hands_played_run,
            hands_at_create=created,
        )
        raw_pack = ((bv.get("pack") or {}).get("cards") or [])
        pack = {
            "kind": _guess_pack_kind(raw_pack),
            "choices_remaining": _guess_pack_choices(raw_pack),
            "cards": pack_cards,
        }

    # -- 结算能拿的钱（Cash Out 按钮上的数字）--------------------------------
    cash_out = 0.0
    if phase == "round_eval":
        # 这一回合的盲注（round_eval 时 `blind` 已经是 null，只能从 blinds 里挑被打掉的）
        beaten = None
        for slot in ("Small", "Big", "Boss"):
            info = blinds.get(slot) or {}
            if info.get("state") == "Defeated":
                beaten = _BLIND_BY_KEY.get(str(info.get("key") or ""))
        dollars_reward = float((beaten or {}).get("dollars") or 0.0)
        cash_out = dollars_reward + hands_left
        if money >= 5.0:
            cash_out += 1.0 * min(money // 5.0, float(interest_cap) / 5.0)

    view: dict[str, Any] = {
        "format": FORMAT,
        "phase": phase,
        "run": {
            "back": back,
            "stake": stake,
            "challenge": None,
            "win_ante": 8.0,
            "won": bool(bv.get("won")),
        },
        "game": {
            "ante": float(ante),
            "round": float(round_num),
            "dollars": money,
            "chips": chips,
            "skips": float(book.skips),
            "hands_played": hands_played_run,
            "unused_discards": float(book.unused_discards),
            "hand_size": float((bv.get("hand") or {}).get("limit") or 8),
            "joker_slots": float((bv.get("jokers") or {}).get("limit") or 5),
            "consumable_slots": float((bv.get("consumables") or {}).get("limit") or 2),
            "interest_amount": 1.0,
            "interest_cap": float(interest_cap),
            "discount_percent": float(discount),
            "inflation": 0.0,
            "rental_rate": 3.0,
            "bankrupt_at": 0.0,
            "probabilities_normal": 1.0,
            "last_tarot_planet": book.last_tarot_planet,
            "last_hand_played": book.last_hand_played,
            "most_played_hand": book.most_played_hand,
            "blind_on_deck": book.blind_on_deck,
            "boss_rerolled": False,
        },
        "current_round": {
            "hands_left": hands_left,
            "discards_left": discards_left,
            "hands_played": hands_played_round,
            "discards_used": discards_used,
            "reroll_cost": reroll_cost,
            "free_rerolls": 0.0,
            "cash_out": cash_out,
        },
        "blind": blind,
        "blinds": blinds,
        "hands": hands,
        "vouchers": vouchers,
        "tags": tags,
        "consumable_usage": dict(book.consumable_usage),
        "hand": hand,
        "play": play,
        "jokers": jokers,
        "consumables": consumables,
        "shop": shop,
        "pack": pack,
        "deck": entries,
        "deck_size": float(len(raw_deck)),
        "discard_size": float(discard_cards),
        "last_score": None,
        "last_play": None,
    }
    return view


# ---------------------------------------------------------------------------
# 卡包种类 / 可选次数（bot_view 只说有什么牌，不说是什么包）
# ---------------------------------------------------------------------------


def _guess_pack_kind(cards: list[dict[str, Any]]) -> str:
    if not cards:
        return "Arcana"
    kinds = [_PACK_KIND.get(_set_of(c), "Standard") for c in cards]
    counts = Counter(kinds)
    return counts.most_common(1)[0][0]


def _guess_pack_choices(cards: list[dict[str, Any]]) -> float:
    kind = _guess_pack_kind(cards)
    n = len(cards)
    prefix = f"p_{kind.lower()}_"
    cands = [
        k
        for k in DEFS["pack_choose"]
        if k.startswith(prefix) and int(DEFS["center_extra"].get(k, 0)) == n
    ]
    if not cands:
        return 1.0
    cands.sort(key=lambda k: (0 if "normal" in k else 1 if "jumbo" in k else 2, k))
    return float(DEFS["pack_choose"].get(cands[0], 1.0))
