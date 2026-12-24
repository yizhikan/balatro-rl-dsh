"""[一次性] 从 jackdaw 数据里抽「星球 → 升级哪种牌型」的映射（核对表格用）。"""
from __future__ import annotations

import io
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "external" / "jackdaw-v0.3.2" / "crates" / "jackdaw-data" / "src" / "generated.rs"

HAND_NAMES = {
    "HighCard": "高牌", "Pair": "对子", "TwoPair": "双对", "Three": "三条", "Straight": "顺子",
    "Flush": "同花", "FullHouse": "葫芦", "Four": "四条", "StraightFlush": "同花顺",
    "Five": "五条", "FlushHouse": "同花葫芦", "FlushFive": "同花五条",
}


def main() -> int:
    s = io.open(GEN, encoding="utf-8").read()
    seg = s[s.find("pub static CENTERS"):]
    rows = re.findall(r"Center \{(.*?)\n    \}", seg, re.S)
    for b in rows:
        k = re.search(r'key: "(c_[a-z0-9_]+)"', b)
        st = re.search(r"set: CenterSet::(\w+)", b)
        nm = re.search(r'name: "([^"]*)"', b)
        if not (k and st and st.group(1) == "Planet"):
            continue
        # 找里面的手牌名 / config
        cfg = re.search(r"config: Some\(\{(.*?)\}\)", b, re.S)
        hands = [h for h in HAND_NAMES if h in b] or [h for h in HAND_NAMES if cfg and h in cfg.group(1)]
        hs = ",".join(HAND_NAMES[h] for h in hands) if hands else "?"
        print(f"  {k.group(1):16s} {nm.group(1) if nm else '':14s} → {hs}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
