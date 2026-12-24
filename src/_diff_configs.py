"""Diff the saved config.json of v1 / v2 / v3 stage 1."""
import json

a = json.load(open("runs/stage1/config.json", encoding="utf-8"))
b = json.load(open("runs/v2/b_red/stage1/config.json", encoding="utf-8"))
c = json.load(open("logs/config_v3_stage1.json", encoding="utf-8"))
keys = sorted(set(a) | set(b) | set(c))
print("%-30s %-26s %-26s %-26s" % ("key", "v1", "v2", "v3"))
for k in keys:
    va, vb, vc = a.get(k, "—"), b.get(k, "—"), c.get(k, "—")
    if va != vb or vb != vc:
        print("%-30s %-26s %-26s %-26s" % (k, str(va)[:26], str(vb)[:26], str(vc)[:26]))
