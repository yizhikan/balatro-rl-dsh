"""v2 vs v3(S5) 的商店购买偏好对照（joker_pick_probe）。"""
import json

v2 = {r["key"]: r for r in json.load(open("logs/joker_pick_probe_v2.json", encoding="utf-8"))["rows"]}
v3 = {r["key"]: r for r in json.load(open("logs/joker_pick_probe_v3_s5.json", encoding="utf-8"))["rows"]}

EXP_J = [
    "j_runner", "j_hologram", "j_red_card", "j_flash", "j_madness", "j_square",
    "j_green_joker", "j_castle", "j_wee", "j_obelisk", "j_invisible", "j_campfire",
    "j_yorick", "j_hit_the_road", "j_vampire", "j_constellation", "j_trousers",
    "j_ride_the_bus", "j_dna", "j_ceremonial", "j_blueprint", "j_brainstorm",
    "j_photograph", "j_hanging_chad", "j_baron", "j_mime", "j_certificate",
    "j_shortcut", "j_stone", "j_perkeo", "j_caino", "j_triboulet", "j_duo",
    "j_seeing_double", "j_blackboard", "j_card_sharp",
]


def wavg(d, keys):
    tot = n = 0
    for k in keys:
        r = d.get(k)
        if not r:
            continue
        tot += r["buy_prob"] * r["n"]
        n += r["n"]
    return tot / max(1, n)


growth = {k for k, r in v3.items() if r.get("growth")}
nongrowth = set(v3) - growth
print("加权买概率（条件=出现在商店且买得起）")
print("  成长型小丑   v2 %.4f   v3 %.4f" % (wavg(v2, growth), wavg(v3, growth)))
print("  非成长小丑   v2 %.4f   v3 %.4f" % (wavg(v2, nongrowth), wavg(v3, nongrowth)))
print("  成长/非成长比 v2 %.2f   v3 %.2f" % (
    wavg(v2, growth) / wavg(v2, nongrowth), wavg(v3, growth) / wavg(v3, nongrowth)))
print("  专家名单小丑 v2 %.4f   v3 %.4f" % (wavg(v2, EXP_J), wavg(v3, EXP_J)))
print()
print("%-20s %6s %6s %8s %8s %8s" % ("key", "n_v2", "n_v3", "p_v2", "p_v3", "Δ"))
rows = []
for k in sorted(set(v2) | set(v3)):
    a, b = v2.get(k), v3.get(k)
    pa = a["buy_prob"] if a else None
    pb = b["buy_prob"] if b else None
    if pa is None or pb is None:
        continue
    if max(pa, pb) < 0.05 and k not in EXP_J:
        continue
    rows.append((k, a["n"], b["n"], pa, pb, pb - pa, bool(b.get("growth"))))
for k, n2, n3, pa, pb, d, g in sorted(rows, key=lambda t: -abs(t[5]))[:40]:
    tag = "成长" if g else "    "
    print("%-20s %6d %6d %8.3f %8.3f %+8.3f %s" % (k, n2, n3, pa, pb, d, tag))
