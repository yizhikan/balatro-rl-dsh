"""[一次性] 列出所有优惠券：key / 英文名 / 价格 / config（效果参数）。"""
from __future__ import annotations

import io
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "external" / "jackdaw-v0.3.2" / "crates" / "jackdaw-data" / "src" / "generated.rs"
P_KEY = re.compile(r'key: "(v_[a-z0-9_]+)"')
P_SET = re.compile(r"set: CenterSet::(\w+)")
P_NAME = re.compile(r'name: "([^"]*)"')
P_COST = re.compile(r"cost: Some\(([\d.]+)\)")
P_CFG = re.compile(r"config: &\[(.*?)\],\n", re.S)


def main() -> int:
    s = io.open(GEN, encoding="utf-8").read()
    seg = s[s.find("pub static CENTERS"):]
    n = 0
    for b in re.findall(r"Center \{(.*?)\n    \}", seg, re.S):
        k, st = P_KEY.search(b), P_SET.search(b)
        if not (k and st and st.group(1) == "Voucher"):
            continue
        n += 1
        nm = P_NAME.search(b)
        co = P_COST.search(b)
        cfg = P_CFG.search(b)
        c = re.sub(r"\s+", " ", cfg.group(1)).strip() if cfg else ""
        c = c.replace("Value::Num(", "").replace("Value::Str(", "").replace("Value::Bool(", "")
        print(f"{k.group(1):22s} {nm.group(1) if nm else '':22s} ${co.group(1) if co else '?':<5s} {c[:110]}")
    print(f"\ntotal {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
