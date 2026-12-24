"""① Boss 致死率排名（pooled 1200 局 + v3 单独）② Joker 买概率统计。"""
from __future__ import annotations

import json
import math

# ---------- ① Boss 致死 ----------
REPORTS = {
    "v1": "logs/boss_report_v1.json",
    "v2": "logs/boss_report_v2.json",
    "v3s5": "logs/boss_report_v3_s5.json",
}
RULE = {"The Needle", "The Water", "The Psychic", "The Eye", "The Mouth"}
DEBUFF = {"The Club", "The Goad", "The Head", "The Window", "The Pillar"}
HARD = {"The Wall", "The Flint", "The Arm", "The Manacle", "The Ox", "The Tooth", "The Serpent", "The Mark", "The Hook", "The House", "The Fish", "The Wheel"}
FINAL = {"Amber Acorn", "Cerulean Bell", "Crimson Heart", "Verdant Leaf", "Violet Vessel"}


def kind(nm: str) -> str:
    if nm in RULE:
        return "规则型"
    if nm in DEBUFF:
        return "debuff 型"
    if nm in FINAL:
        return "终局型"
    if nm in HARD:
        return "加量/削分"
    return "?"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


rep = {k: json.load(open(v, encoding="utf-8")) for k, v in REPORTS.items()}
A = {}
for k, d in rep.items():
    for b in d["bosses"]:
        r = A.setdefault(b["name"], {"deaths": 0, "seen": 0, "games": 0, "by": {}})
        r["deaths"] += b["deaths"]
        r["seen"] += b["seen"]
        r["by"][k] = (b["deaths"], b["seen"])
for k, d in rep.items():
    for b in d["bosses"]:
        A[b["name"]]["games"] += d["n"]

total_games = sum(d["n"] for d in rep.values())
print(f"== ① Boss 致死率（v1+v2+v3S5 合并，{total_games} 局金注）==")
print("%-16s %-9s %5s %5s %10s %12s %12s" % ("Boss", "类型", "死", "遇", "致死率", "95%CI", "每局致死"))
rows = []
for nm, r in A.items():
    lo, hi = wilson(r["deaths"], r["seen"])
    rows.append((nm, r["deaths"] / max(1, r["seen"]), r["deaths"], r["seen"], r["deaths"] / total_games, lo, hi))
for nm, p, k, n, per, lo, hi in sorted(rows, key=lambda x: -x[1]):
    if n < 6:
        continue
    print("%-16s %-9s %5d %5d %9.1f%% [%5.1f%%–%5.1f%%] %12.3f"
          % (nm, kind(nm), k, n, 100 * p, 100 * lo, 100 * hi, per))

print("\n-- 按类型汇总 --")
g = {}
for nm, p, k, n, per, lo, hi in rows:
    kk = kind(nm)
    gg = g.setdefault(kk, [0, 0])
    gg[0] += k
    gg[1] += n
for kk, (k, n) in sorted(g.items(), key=lambda kv: -kv[1][0] / max(1, kv[1][1])):
    lo, hi = wilson(k, n)
    print("  %-10s %4d/%-5d = %5.1f%%  [%5.1f%%–%5.1f%%]" % (kk, k, n, 100 * k / n, 100 * lo, 100 * hi))

print("\n-- Boss 关 vs 非 Boss 关 --")
tb = sum(sum(b["deaths"] for b in d["bosses"]) for d in rep.values())
tnb = sum(d["deaths_non_boss"] for d in rep.values())
print(f"  死在 Boss: {tb}  死在非 Boss: {tnb}  （Boss 占 {100 * tb / (tb + tnb):.1f}%）")

# ---------- ② Joker 买概率 ----------
P = {"v2": json.load(open("logs/joker_pick_probe_v2.json", encoding="utf-8")),
     "v3_s2": json.load(open("logs/joker_pick_probe_v3_s2.json", encoding="utf-8")),
     "v3_s5": json.load(open("logs/joker_pick_probe_v3_s5.json", encoding="utf-8"))}
EXP = ["j_runner", "j_hologram", "j_red_card", "j_flash", "j_madness", "j_square", "j_green_joker",
       "j_castle", "j_wee", "j_obelisk", "j_invisible", "j_campfire", "j_yorick", "j_hit_the_road",
       "j_vampire", "j_constellation", "j_trousers", "j_ride_the_bus", "j_dna", "j_ceremonial",
       "j_blueprint", "j_brainstorm", "j_photograph", "j_hanging_chad", "j_baron", "j_mime",
       "j_certificate", "j_shortcut", "j_stone", "j_perkeo", "j_caino", "j_triboulet", "j_duo",
       "j_seeing_double", "j_blackboard", "j_card_sharp"]
s5 = {r["key"]: r for r in P["v3_s5"]["rows"]}
jokers = {k: r for k, r in s5.items() if k.startswith("j_")}
cons = {k: r for k, r in s5.items() if k.startswith("c_")}

print(f"\n== ② Joker 买概率（v3 S5，{P['v3_s5']['shop_steps']} 个商店决策点）==")
tot_n = sum(r["n"] for r in s5.values())
tot_buy = sum(r["buy_prob"] * r["n"] for r in s5.values())
print(f"  总体加权买概率 {tot_buy / tot_n:.4f}（n={tot_n}）")
for label, grp in (("小丑", jokers), ("消耗品", cons)):
    nn = sum(r["n"] for r in grp.values())
    bb = sum(r["buy_prob"] * r["n"] for r in grp.values())
    print(f"  {label}: {len(grp)} 种，加权买概率 {bb / nn:.4f}（n={nn}）")

print("\n  -- 买得最多的 12 个 --")
for k, r in sorted(s5.items(), key=lambda kv: -kv[1]["buy_prob"])[:12]:
    print("    %-20s n=%5d 买概率 %5.1f%%" % (k, r["n"], 100 * r["buy_prob"]))
print("\n  -- 一次都没买过（n≥20）--")
zero = [(k, r) for k, r in s5.items() if r["buy_prob"] < 0.005 and r["n"] >= 20]
print("    共 %d 种：" % len(zero) + " ".join(k for k, _ in zero))
print("\n  -- 专家名单（小丑）--")
ex = [s5[k] for k in EXP if k in s5]
print("    加权买概率 %.4f  |  n=0 的 %d 个: %s"
      % (sum(r["buy_prob"] * r["n"] for r in ex) / max(1, sum(r["n"] for r in ex)), len(ex),
         " ".join(k for k in EXP if k in s5 and s5[k]["buy_prob"] < 0.005)))
g_ = [r for r in jokers.values() if r.get("growth")]
ng = [r for r in jokers.values() if not r.get("growth")]
wavg = lambda xs: sum(r["buy_prob"] * r["n"] for r in xs) / max(1, sum(r["n"] for r in xs))
print("    成长型 %d 种 %.4f | 非成长 %d 种 %.4f | 比 %.2f"
      % (len(g_), wavg(g_), len(ng), wavg(ng), wavg(g_) / wavg(ng)))
print("\n  -- 三版对照（同 key 加权）--")
for label, keys in (("全 Joker", set(jokers)), ("专家名单", set(EXP)),
                    ("成长型", {k for k, r in jokers.items() if r.get("growth")})):
    cells = []
    for tag, d in P.items():
        m = {r["key"]: r for r in d["rows"]}
        xs = [m[k] for k in keys if k in m]
        cells.append("%.4f" % (sum(r["buy_prob"] * r["n"] for r in xs) / max(1, sum(r["n"] for r in xs))))
    print("    %-10s v2 %s  v3S2 %s  v3S5 %s" % (label, *cells))
