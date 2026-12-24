"""[一次性] 检查我们数据里有哪些小丑 key（判断攻略里提到的牌在不在当前版本）。"""
from __future__ import annotations

import io
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "external" / "jackdaw-v0.3.2" / "crates" / "jackdaw-data" / "src" / "generated.rs"


def joker_keys() -> list[str]:
    s = io.open(SRC, encoding="utf-8").read()
    seg = s[s.find("pub static CENTERS"):]
    out = []
    for b in re.findall(r"Center \{(.*?)\n    \}", seg, re.S):
        if "CenterSet::Joker" not in b:
            continue
        m = re.search(r'key: "(j_[a-z0-9_]+)"', b)
        if m:
            out.append(m.group(1))
    return out


def main() -> None:
    keys = joker_keys()
    print(f"jokers in data: {len(keys)}")
    check = sys.argv[1:] or []
    for c in check:
        print(f"  {c:22s} {'YES' if c in keys else 'NO'}")
    if not check:
        print(", ".join(sorted(keys)))


if __name__ == "__main__":
    main()
