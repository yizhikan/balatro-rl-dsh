"""把 jackdaw 的 static 数据（盲注 / 标签 / 强化 / 版本 / 印章 / 牌组 / 注级）导出成 JSON。

助手要拿「BalatroBot 的 gamestate」重建 `player_view`，而 bot 视图里的盲注、标签只有英文名字
（"The Pillar" / "D6 Tag"），没有 key；强化卡只有 `modifier.enhancement = "BONUS"` 没有 `m_bonus`。
这些映射都在 `external/jackdaw-v0.3.2/crates/jackdaw-data/src/generated.rs` 里，这里一次性抽出来。

用法： python scripts/gen_copilot_defs.py  →  copilot/defs.json
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GENERATED = ROOT / "external" / "jackdaw-v0.3.2" / "crates" / "jackdaw-data" / "src" / "generated.rs"
OUT = ROOT / "copilot" / "defs.json"


def block(src: str, table: str) -> str:
    """Return the body of `pub static <table>: [...] = [ ... ];`."""
    start = src.index(f"pub static {table}:")
    open_at = src.index("[", src.index("= [", start))
    depth = 0
    for i in range(open_at, len(src)):
        if src[i] == "[":
            depth += 1
        elif src[i] == "]":
            depth -= 1
            if depth == 0:
                return src[open_at : i + 1]
    raise ValueError(f"unbalanced {table}")


def entries(body: str) -> list[str]:
    """Split a Rust array body into its top-level `Name { ... },` items."""
    out, depth, start = [], 0, None
    for i, ch in enumerate(body):
        if ch == "{":
            depth += 1
            if depth == 1 and start is None:
                start = i
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                out.append(body[max(0, start - 40) : i + 1])
                start = None
    return out


def gstr(item: str, field: str) -> str | None:
    m = re.search(rf'\b{field}: "((?:[^"\\]|\\.)*)"', item)
    return m.group(1) if m else None


def gnum(item: str, field: str) -> float | None:
    m = re.search(rf"\b{field}: (-?[0-9.]+)", item)
    return float(m.group(1)) if m else None


def main() -> None:
    src = GENERATED.read_text(encoding="utf-8")

    blinds = {}
    for item in entries(block(src, "BLINDS")):
        key, name = gstr(item, "key"), gstr(item, "name")
        if not key:
            continue
        blinds[name] = {
            "key": key,
            "mult": gnum(item, "mult"),
            "dollars": gnum(item, "dollars"),
            "boss": "boss: Some(" in item,
        }

    tags = {}
    for item in entries(block(src, "TAGS")):
        key, name = gstr(item, "key"), gstr(item, "name")
        if key:
            tags[name] = key

    # 强化卡：bot 给的是 `modifier.enhancement`（= center.effect 大写、去掉 " Card"）
    enhancements = {}
    for item in entries(block(src, "CENTERS")):
        if "set: CenterSet::Enhanced" not in item:
            continue
        key = gstr(item, "key")
        m = re.search(r'effect: Some\("((?:[^"\\]|\\.)*)"\)', item)
        if key and m:
            enhancements[m.group(1).replace(" Card", "").upper()] = key

    shapes = {}
    for key, sh in (
        ("j_half", "half"),
        ("j_photograph", "photograph"),
        ("j_square", "square"),
        ("j_wee", "wee"),
    ):
        shapes[key] = sh

    # 牌型（`hands`）的基础 visible：三张「隐藏牌型」要先打出来才显示
    hand_visible = {}
    for item in entries(block(src, "HANDS")):
        name = gstr(item, "name")
        if name:
            hand_visible[name] = "visible: true" in item

    # 所有 center 的 config 数值（voucher / booster 的 ability.extra、卡包的 choose）
    center_extra: dict[str, float] = {}
    pack_choose: dict[str, float] = {}
    planet_by_hand: dict[str, str] = {}
    for item in entries(block(src, "CENTERS")):
        key = gstr(item, "key")
        if not key:
            continue
        m = re.search(r'\("extra", Value::Num\((-?[0-9.]+)\)\)', item)
        if m:
            center_extra[key] = float(m.group(1))
        m = re.search(r'\("choose", Value::Num\((-?[0-9.]+)\)\)', item)
        if m:
            pack_choose[key] = float(m.group(1))
        m = re.search(r'\("hand_type", Value::Str\("([^"]+)"\)\)', item)
        if m and key.startswith("c_"):
            planet_by_hand[m.group(1)] = key

    data = {
        "hand_visible": hand_visible,
        "pairs_order": [
            "Flush House",
            "Full House",
            "Flush",
            "Pair",
            "High Card",
            "Straight Flush",
            "Straight",
            "Two Pair",
            "Flush Five",
            "Five of a Kind",
            "Three of a Kind",
            "Four of a Kind",
        ],
        "center_extra": center_extra,
        "pack_choose": pack_choose,
        "planet_by_hand": planet_by_hand,
        "blinds": blinds,
        "tags": tags,
        "enhancements": enhancements,
        "editions": {"FOIL": "foil", "HOLO": "holo", "POLYCHROME": "polychrome", "NEGATIVE": "negative"},
        "seals": {"RED": "Red", "BLUE": "Blue", "GOLD": "Gold", "PURPLE": "Purple"},
        "decks": {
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
        },
        "stakes": {
            "WHITE": 1,
            "RED": 2,
            "GREEN": 3,
            "BLACK": 4,
            "BLUE": 5,
            "PURPLE": 6,
            "ORANGE": 7,
            "GOLD": 8,
        },
        "shapes": shapes,
    }
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    print(f"写出 {OUT}")
    print(f"  blinds={len(blinds)} tags={len(tags)} enhancements={len(enhancements)}")
    print("  enhancements:", sorted(enhancements))
    print("  blinds sample:", {k: blinds[k]["key"] for k in list(blinds)[:4]})
    print("  tags sample:", dict(list(tags.items())[:4]))


if __name__ == "__main__":
    main()
