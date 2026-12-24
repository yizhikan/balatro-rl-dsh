"""[一次性] 星球 → 升级哪种牌型（从 generated.rs 的 config 里抽）。"""
from __future__ import annotations

import io
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "external" / "jackdaw-v0.3.2" / "crates" / "jackdaw-data" / "src" / "generated.rs"
HAND = {
    "HighCard": "高牌", "Pair": "对子", "TwoPair": "双对", "Three": "三条", "Straight": "顺子",
    "Flush": "同花", "FullHouse": "葫芦", "Four": "四条", "StraightFlush": "同花顺",
    "Five": "五条", "FlushHouse": "同花葫芦", "FlushFive": "同花五条",
}
P1 = re.compile(r'\("hand_type", Value::Str\("([A-Za-z]+)"\)\)')
P2 = re.compile(r'key: "(c_[a-z0-9_]+)"')
P3 = re.compile(r'set: CenterSet::(\w+)')
P4 = re.compile(r'name: "([^"]*)"')


def main() -> int:
    s = io.open(GEN, encoding="utf-8").read()
    seg = s[s.find("pub static CENTERS"):]
    for b in re.findall(r"Center \{(.*?)\n    \}", seg, re.S):
        k, st = P2.search(b), P3.search(b)
        if not (k and st and st.group(1) == "Planet"):
            continue
        ht = P1.search(b)
        nm = P4.search(b)
        name = ht.group(1) if ht else "?"
        print(f"  {k.group(1):16s} {nm.group(1) if nm else '':12s} → {HAND.get(name, name)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
