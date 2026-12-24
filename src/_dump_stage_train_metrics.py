"""远端跑：聚合每个 stage 的训练侧指标（验证 BC / money / 成长 / 阶梯 等机制真的在算）。"""
import glob
import json
import os

KEYS = ["bc_loss", "money_loss", "aux_loss", "future_loss", "v_loss", "pg_loss",
        "ladder_blind", "ladder_ante", "ladder_run", "reroll_practice", "blind_pos_rate",
        "aux_pos_rate", "aux_cover", "early_stop", "approx_kl", "ent_tac", "sps"]

for p in sorted(glob.glob("/root/balatro-rl/runs/v3/b_red/stage*/metrics.jsonl")):
    stage = os.path.basename(os.path.dirname(p))
    rows = []
    for l in open(p, encoding="utf-8"):
        l = l.strip()
        if not l:
            continue
        try:
            rows.append(json.loads(l))
        except Exception:
            pass
    if not rows:
        continue
    agg = {}
    for k in KEYS:
        vals = [r[k] for r in rows if k in r and r[k] is not None]
        if not vals:
            continue
        agg[k] = {
            "n": len(vals),
            "mean": round(sum(vals) / len(vals), 5),
            "max": round(max(vals), 5),
            "n_nonzero": sum(1 for v in vals if abs(v) > 1e-9),
            "sum": round(sum(vals), 3) if k.startswith("ladder") or k == "reroll_practice" else None,
        }
    print(f"== {stage} (updates={len(rows)}, last_step={int(rows[-1]['step']):,}) ==")
    for k, v in agg.items():
        extra = f" sum={v['sum']}" if v["sum"] is not None else ""
        print(f"   {k:<16} n={v['n']:<4} mean={v['mean']:<10} max={v['max']:<10} "
              f"非零={v['n_nonzero']}{extra}")
