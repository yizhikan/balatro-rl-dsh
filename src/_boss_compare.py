"""v1 / v2 / v3(S5) 的逐 Boss 死亡对照 + 「防 Boss」相关行为的可见性检查。"""
from __future__ import annotations

import json

D = {
    "v1 (311M)": json.load(open("logs/boss_report_v1.json", encoding="utf-8")),
    "v2 (320M)": json.load(open("logs/boss_report_v2.json", encoding="utf-8")),
    "v3 S5 (139M)": json.load(open("logs/boss_report_v3_s5.json", encoding="utf-8")),
}

print("== 总览 ==")
for k, d in D.items():
    n = d["n"]
    print(f"  {k:14s} n={n} 赢={d['wins']} ({100 * d['wins'] / n:.1f}%)  "
          f"死在非 Boss={d['deaths_non_boss']}  死在 Boss={sum(b['deaths'] for b in d['bosses'])}")

print("\n== 逐 Boss 致死率（死/遇到）==")
names = sorted({b["name"] for d in D.values() for b in d["bosses"]})
print("%-18s" % "Boss" + "".join(f"{k:>18s}" for k in D))
rows = []
for nm in names:
    cells = []
    for k, d in D.items():
        b = next((x for x in d["bosses"] if x["name"] == nm), None)
        cells.append(f"{b['deaths']}/{b['seen']}={100 * b['death_rate']:.0f}%" if b else "—")
    # 排序用：v3 的致死率
    b3 = next((x for x in D["v3 S5 (139M)"]["bosses"] if x["name"] == nm), None)
    rows.append((nm, cells, b3["death_rate"] if b3 else -1))
for nm, cells, _ in sorted(rows, key=lambda r: -r[2]):
    print("%-18s" % nm + "".join(f"{c:>18s}" for c in cells))

print("\n== 死在哪个底注 ==")
antes = sorted({int(a) for d in D.values() for a in d["deaths_by_ante"]})
print("%-6s" % "ante" + "".join(f"{k:>18s}" for k in D))
for a in antes:
    print("%-6d" % a + "".join(f"{d['deaths_by_ante'].get(str(a), 0):18d}" for d in D.values()))
