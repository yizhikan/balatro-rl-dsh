"""v1 / v2 / v3(第一跑 S1) / v3(S5) 的 400 局金注行为对照（看 v3 的新机制有没有生效）。"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = {
    "v1 (S6 311M)": ROOT / "logs" / "failure_analysis_v1.json",
    "v2 (S6 320M)": ROOT / "logs" / "failure_analysis_v2.json",
    "v3 S1 (20M)": ROOT / "logs" / "failure_analysis_v3_s1.json",
    "v3 S5 (139M)": ROOT / "logs" / "failure_analysis_v3_s5.json",
}
KEYS = [
    ("ante", "死在哪一底注/通关=8-9"),
    ("rounds", "清掉的盲注数"),
    ("actions", "总决策步数"),
    ("play", "出牌次数"),
    ("discard", "弃牌次数"),
    ("reroll_shop", "重掷商店"),
    ("reroll_boss", "重掷 Boss ★"),
    ("skip_blind", "跳盲注"),
    ("buy_joker", "买小丑"),
    ("buy_consumable", "买消耗品"),
    ("buy_voucher", "买优惠券 ★"),
    ("open_booster", "开卡包"),
    ("pick_pack", "卡包挑卡"),
    ("sell_joker", "卖小丑"),
    ("sell_consumable", "卖消耗品"),
    ("use_consumable", "用消耗品 ★"),
    ("use_Planet", "用星球牌"),
    ("use_Tarot", "用塔罗牌"),
    ("use_Spectral", "用幻灵牌"),
    ("steel_hand_steps", "手里有钢铁牌"),
    ("money_max", "手上钱最高值"),
    ("money_at_end", "结束时手上的钱"),
    ("spent", "累计花掉的钱"),
]

data = {}
for k, p in FILES.items():
    if p.exists():
        data[k] = json.loads(p.read_text(encoding="utf-8"))
    else:
        print("缺文件:", p)

print("== 规模 ==")
for k, d in data.items():
    print(f"  {k:14s} n={d['n']} 赢={d['wins']} ({100 * d['wins'] / d['n']:.1f}%)")
print()

for part, label in (("agg_loss", "失败局"), ("agg_win", "通关局")):
    print(f"== {label} ==")
    print("%-22s" % "指标" + "".join(f"{k:>15s}" for k in data))
    for key, name in KEYS:
        row = []
        for k, d in data.items():
            v = d[part].get(key)
            row.append(f"{'—':>15s}" if v is None else f"{v:15.2f}")
        print("%-22s" % name + "".join(row))
    print()

print("== 相对 v2 的变化（失败局）==")
base = data.get("v2 (S6 320M)", {}).get("agg_loss", {})
for k, d in data.items():
    if k == "v2 (S6 320M)":
        continue
    cur = d.get("agg_loss", {})
    diffs = []
    for key, name in KEYS:
        a, b = base.get(key), cur.get(key)
        if a is None or b is None or a == 0:
            continue
        diffs.append(f"{name}={b:+.2f}({100 * (b - a) / max(a, 1e-9):+.0f}%)")
    print(f"  {k}: " + "  ".join(diffs))
