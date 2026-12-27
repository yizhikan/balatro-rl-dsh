"""从游戏本体里抠出中文名字表（小丑 / 塔罗 / 星球 / 幻灵 / 优惠券 / 卡包 / 盲注 / 标签 / 牌型…）。

Balatro 的 Lua 和资源都打包在 `Balatro.exe`（就是个大 zip）里，
`localization/zh_CN.lua` 里有每个 center 的 `name=`。助手界面要全中文，就靠它。

用法： python scripts/gen_zh_names.py [--exe <Balatro.exe 路径>]  →  copilot/names_zh.json
"""
from __future__ import annotations

import argparse
import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "copilot" / "names_zh.json"
DEFAULT_EXES = [
    r"D:\SteamLibrary\steamapps\common\Balatro\Balatro.exe",
    r"C:\Program Files (x86)\Steam\steamapps\common\Balatro\Balatro.exe",
    r"C:\Program Files\Steam\steamapps\common\Balatro\Balatro.exe",
]


def find_exe(given: str | None) -> Path:
    for cand in ([given] if given else []) + DEFAULT_EXES:
        if cand and Path(cand).is_file():
            return Path(cand)
    raise SystemExit("找不到 Balatro.exe，请用 --exe 指定（Steam 库里的游戏安装目录）")


def block_at(text: str, open_idx: int) -> str:
    """Return the `{...}` block starting at `open_idx` (brace matched, strings skipped)."""
    depth = 0
    i = open_idx
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == '"':
            i += 1
            while i < n:
                if text[i] == "\\":
                    i += 2
                    continue
                if text[i] == '"':
                    break
                i += 1
        elif ch == "-" and text[i : i + 2] == "--":
            j = text.find("\n", i)
            i = j if j >= 0 else n
            continue
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_idx : i + 1]
        i += 1
    raise ValueError("unbalanced block")


def sections(text: str, indent: int = 8) -> dict[str, str]:
    """Split a Lua table body into its `Name={...}` children at a given indentation."""
    out: dict[str, str] = {}
    pat = re.compile(rf"^\s{{{indent}}}([A-Za-z_0-9]+)={{", re.M)
    for m in pat.finditer(text):
        brace = text.index("{", m.end() - 1)
        out[m.group(1)] = block_at(text, brace)
    return out


def names_in(body: str, indent: int = 12) -> dict[str, str]:
    """`key={ ... name="..." ... }` entries inside a section body."""
    out: dict[str, str] = {}
    pat = re.compile(rf'^\s{{{indent}}}(?:\["([^"]+)"\]|([A-Za-z_0-9]+))={{', re.M)
    for m in pat.finditer(body):
        key = m.group(1) or m.group(2)
        brace = body.index("{", m.end() - 1)
        inner = block_at(body, brace)
        nm = re.search(r'\bname="((?:[^"\\]|\\.)*)"', inner)
        if nm:
            out[key] = nm.group(1)
    return out


def strings_in(body: str, indent: int = 12) -> dict[str, str]:
    """`key="value"` entries (misc tables like poker_hands / suits / ranks)."""
    out: dict[str, str] = {}
    pat = re.compile(
        rf'^\s{{{indent}}}(?:\["([^"]+)"\]|([A-Za-z_0-9]+))\s*=\s*"((?:[^"\\]|\\.)*)"', re.M
    )
    for m in pat.finditer(body):
        key = m.group(1) or m.group(2)
        out[key] = m.group(3)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=None)
    args = ap.parse_args()

    exe = find_exe(args.exe)
    with zipfile.ZipFile(exe) as z:
        raw = z.read("localization/zh_CN.lua").decode("utf-8")

    # descriptions = { Back={...}, Blind={...}, Edition={...}, Enhanced={...}, Joker={...}, ... }
    desc_at = raw.index("descriptions={")
    desc = block_at(raw, raw.index("{", desc_at))
    centers: dict[str, str] = {}
    by_section: dict[str, dict[str, str]] = {}
    for sec, body in sections(desc, indent=8).items():
        got = names_in(body, indent=12)
        by_section[sec] = got
        centers.update(got)

    # misc
    misc_at = raw.index("misc={")
    misc = block_at(raw, raw.index("{", misc_at))
    misc_secs = sections(misc, indent=8)
    hands = strings_in(misc_secs.get("poker_hands", ""), indent=12)
    ranks = strings_in(misc_secs.get("ranks", ""), indent=12)
    suits = strings_in(misc_secs.get("suits_singular", ""), indent=12)
    dic = strings_in(misc_secs.get("dictionary", ""), indent=12)

    data = {
        "source": str(exe),
        "centers": centers,
        "sections": {k: len(v) for k, v in by_section.items()},
        "hands": hands,
        "ranks": ranks,
        "suits": suits,
        "dictionary": dic,
    }
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    print(f"写出 {OUT}")
    print("  centers:", len(centers), "| sections:", data["sections"])
    print("  hands:", hands)
    for probe in ("j_lusty_joker", "j_blueprint", "c_pluto", "c_empress", "v_clearance_sale",
                  "p_arcana_normal_3", "m_glass", "bl_small", "bl_pillar", "tag_investment",
                  "stake_white", "b_red", "e_polychrome"):
        print(f"  {probe} → {centers.get(probe)}")


if __name__ == "__main__":
    main()
