"""[v3.2] 对比两份 boss_report JSON：Boss 课程的靶子（高致死 Boss）有没有被治好。

用法（远端）： python src/_remote_boss_cmp.py /tmp/br_v32s4.json /tmp/br_v3s4.json
"""
from __future__ import annotations

import json
import sys

KILLER = ["The Wall", "The Needle", "The Eye", "The Water", "The Mouth", "The Club",
          "The Flint", "The Wheel", "The Fish"]


def load(p: str) -> dict:
    d = json.load(open(p, encoding="utf-8"))
    bosses = d.get("bosses") or d.get("per_boss") or d
    rows = {}
    if isinstance(bosses, dict):
        for k, v in bosses.items():
            if isinstance(v, dict):
                rows[k] = (v.get("deaths", v.get("dead", 0)), v.get("encounters", v.get("seen", 0)))
            elif isinstance(v, (list, tuple)) and len(v) >= 2:
                rows[k] = (v[0], v[1])
    elif isinstance(bosses, list):
        for v in bosses:
            k = v.get("boss") or v.get("key") or v.get("name")
            if k:
                rows[k] = (v.get("deaths", v.get("dead", 0)), v.get("encounters", v.get("seen", 0)))
    return {"rows": rows, "win": d.get("win_rate", d.get("clear_rate")), "raw": d}


def main() -> int:
    a, b = sys.argv[1], sys.argv[2]
    A, B = load(a), load(b)
    print(f"A={a}  win={A['win']}")
    print(f"B={b}  win={B['win']}")
    keys = sorted(set(A["rows"]) | set(B["rows"]))
    if not keys:
        print("JSON 结构没认出来，键：", list(A["raw"].keys())[:12])
        return 0

    def rate(D, k):
        d, e = D["rows"].get(k, (0, 0))
        return (d, e, (d / e if e else 0.0))

    print(f"\n{'Boss':<16}{'A 死/遇/率':>22}{'B 死/遇/率':>22}")
    tot_a = tot_b = 0.0
    for k in keys:
        da, ea, ra = rate(A, k)
        db, eb, rb = rate(B, k)
        if k in KILLER:
            tot_a += da
            tot_b += db
        print(f"{k:<16}{da:>6}/{ea:<5}{100 * ra:5.1f}%   {db:>6}/{eb:<5}{100 * rb:5.1f}%")
    ka = sum(rate(A, k)[1] for k in KILLER)
    kb = sum(rate(B, k)[1] for k in KILLER)
    print(f"\n杀手组合计: A {int(tot_a)}/{int(ka)} = {100 * tot_a / max(1, ka):.1f}%   "
          f"B {int(tot_b)}/{int(kb)} = {100 * tot_b / max(1, kb):.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
