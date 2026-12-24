"""[一次性] 把 jackdaw 数据里「会成长」的小丑列出来（effect 文本里含 gain/increase）。"""
from __future__ import annotations

import io
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "external" / "jackdaw-v0.3.2" / "crates" / "jackdaw-data" / "src" / "generated.rs"


def main() -> None:
    s = io.open(SRC, encoding="utf-8").read()
    seg = s[s.find("pub static CENTERS"):]
    rows = re.findall(r"Center \{(.*?)\n    \}", seg, re.S)
    print(f"{len(rows)} centers")
    hits = []
    for b in rows:
        key = re.search(r'key: "([^"]+)"', b)
        st = re.search(r"set: CenterSet::(\w+)", b)
        eff = re.search(r'effect: Some\("([^"]*)"\)', b)
        cfg = re.search(r"config: Some\(\{(.*?)\}\)", b, re.S)
        if not key or not st:
            continue
        if st.group(1) != "Joker":
            continue
        e = eff.group(1) if eff else ""
        if re.search(r"gain|Gain|increase|Increase", e):
            hits.append((key.group(1), e, cfg.group(1).replace("\n", " ")[:120] if cfg else ""))
    print(f"{len(hits)} growth-ish jokers\n")
    for k, e, c in hits:
        print(f"{k:28s} | {e[:110]}")
        if c:
            print(f"{'':28s} |   cfg: {c[:110]}")


if __name__ == "__main__":
    main()
