"""Scan a metrics.jsonl: list early-stops, loss spikes and the first few rows."""
import json
import sys

path = sys.argv[1]
rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]

print("== first 5 rows (fresh env pool) ==")
for r in rows[:5]:
    print("  upd=%3d win=%.3f n=%d ent=%.2f vf=%.2f kl=%.4f es=%s" % (
        r["update"], r["train_win_rate"], r["ep_count"], r["ent_tac"], r["v_loss"], r["approx_kl"], r.get("early_stop")))

print("== early stops ==")
es = [r for r in rows if r.get("early_stop")]
print("  count:", len(es), "/", len(rows))
for r in es:
    print("  upd=%3d kl=%.4f vf=%.2f pg=%.4f win=%.3f (roll=%.2f upd=%.2f)" % (
        r["update"], r["approx_kl"], r["v_loss"], r["pg_loss"], r["train_win_rate"],
        r["t_roll"], r["t_upd"]))
