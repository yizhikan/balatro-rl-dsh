"""Dump the tail of a metrics.jsonl with the fields that matter for diagnosing resumes."""
import json
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "runs/v3/b_red/stage1/metrics.jsonl"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 14
rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
print("rows:", len(rows))
keys = rows[-1].keys()
print("keys:", ",".join(sorted(keys)))
for r in rows[-n:]:
    print(
        "upd=%3d step=%10d kl=%.4f es=%s ent=%.2f win=%.3f ante=%.2f vf=%.2f pg=%.4f lr=%.2e"
        % (
            r.get("update", -1),
            r.get("step", -1),
            r.get("approx_kl", -1),
            r.get("early_stop"),
            r.get("ent_tac", -1),
            r.get("train_win_rate", -1),
            r.get("train_ante", -1),
            r.get("v_loss", -1),
            r.get("pg_loss", 0),
            r.get("lr", 0),
        )
    )
