"""[一次性] 列出游戏里所有消耗牌（塔罗 / 星球 / 幻灵）：key、英文名、套装、价格、是否在 jackdaw 里实现。"""
from __future__ import annotations

import io
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "external" / "jackdaw-v0.3.2" / "crates" / "jackdaw-data" / "src" / "generated.rs"
CORE = ROOT / "external" / "jackdaw-v0.3.2" / "crates" / "jackdaw-core" / "src"


def implemented() -> set[str]:
    """扫 jackdaw-core 的所有源文件，找 `\"c_xxx\" =>` 这样的分发表条目。"""
    found: set[str] = set()
    for p in CORE.rglob("*.rs"):
        src = io.open(p, encoding="utf-8").read()
        for m in re.finditer(r'"(c_[a-z0-9_]+)"\s*=>', src):
            found.add(m.group(1))
    return found


def main() -> int:
    seeds = set(implemented())
    s = io.open(GEN, encoding="utf-8").read()
    seg = s[s.find("pub static CENTERS"):]
    rows = re.findall(r"Center \{(.*?)\n    \}", seg, re.S)
    out = []
    for b in rows:
        k = re.search(r'key: "(c_[a-z0-9_]+)"', b)
        st = re.search(r"set: CenterSet::(\w+)", b)
        nm = re.search(r'name: "([^"]*)"', b)
        co = re.search(r"cost: Some\(([\d.]+)\)", b)
        if not (k and st):
            continue
        out.append((k.group(1), st.group(1), nm.group(1) if nm else "", co.group(1) if co else "?"))
    order = {"Tarot": 0, "Planet": 1, "Spectral": 2}
    out.sort(key=lambda r: (order.get(r[1], 9), r[0]))
    print(f"{len(out)} consumables (implemented: {sum(1 for r in out if r[0] in seeds)})\n")
    cur = None
    for key, st, nm, co in out:
        if st != cur:
            cur = st
            print(f"=== {st} ===")
        flag = "ok" if key in seeds else "?"
        print(f"  {key:22s} {nm:24s} ${co:<5s} {flag}")
    print("\n未在 jackdaw 分发表里找到的（可能是通用实现/别名）:")
    for key, st, nm, co in out:
        if key not in seeds:
            print(f"  {key:22s} {nm:24s} {st}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
