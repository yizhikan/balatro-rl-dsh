"""[一次性] 从 jackdaw 的小丑实现里挖出「会成长」的小丑 key 名单。

做法：把 `joker/*.rs` 切成 `fn <name>(...) { ... }` 块，凡是块内出现
`grow_chips(` / `ability.x_mult +=` / `ability.mult +=` / `set_extra_num(` /
`ability.extra_value +=` / `ability.invis_rounds` / `ability.yorick_discards` /
`ability.caino_xmult` / `ability.h_x_mult` 的，就当成长型；再用分发表
`"j_xxx" => <name>` 反查 key。输出 json 给探针脚本用。
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JOKER_DIR = ROOT / "external" / "jackdaw-v0.3.2" / "crates" / "jackdaw-core" / "src" / "joker"
OUT = ROOT / "logs" / "growth_jokers.json"

GROW_PAT = re.compile(
    r"grow_chips\(|ability\.x_mult\s*\+=|ability\.mult\s*\+=|set_extra_num\(|"
    r"ability\.extra_value\s*\+=|ability\.invis_rounds|ability\.yorick_discards|"
    r"ability\.caino_xmult|ability\.h_x_mult|ability\.mult\s*-="
)


def main() -> None:
    fn_blocks: dict[str, str] = {}
    dispatch: dict[str, str] = {}
    for p in sorted(JOKER_DIR.glob("*.rs")):
        src = p.read_text(encoding="utf-8")
        # fn name -> block（用下一个 `\nfn ` 或文件尾切）
        for m in re.finditer(r"\n(?:pub )?fn (\w+)\(", src):
            start = m.start()
            nxt = re.search(r"\n(?:pub )?fn \w+\(", src[m.end():])
            end = m.end() + nxt.start() if nxt else len(src)
            fn_blocks.setdefault(m.group(1), src[start:end])
        for m in re.finditer(r'"(j_[a-z0-9_]+)"\s*=>\s*(\w+)', src):
            dispatch[m.group(1)] = m.group(2)

    growth: dict[str, list[str]] = {}
    for key, fname in dispatch.items():
        blk = fn_blocks.get(fname, "")
        hits = sorted(set(GROW_PAT.findall(blk)))
        if hits:
            growth[key] = hits

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(growth, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(dispatch)} jokers in dispatch tables, {len(growth)} growth jokers → {OUT}\n")
    for k in sorted(growth):
        print(f"  {k:22s} {growth[k]}")


if __name__ == "__main__":
    main()
