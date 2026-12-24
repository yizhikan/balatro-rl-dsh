"""在远端跑：把各 stage 的 eval 行导出成紧凑 JSON（省得整份 metrics 下载）。"""
import glob
import json
import os

out = []
for p in sorted(glob.glob("/root/balatro-rl/runs/v3/b_red/stage*/metrics.jsonl")):
    stage = os.path.basename(os.path.dirname(p))
    cfg_p = os.path.join(os.path.dirname(p), "config.json")
    cfg = json.load(open(cfg_p, encoding="utf-8")) if os.path.exists(cfg_p) else {}
    rows = []
    for l in open(p, encoding="utf-8"):
        l = l.strip()
        if not l:
            continue
        try:
            r = json.loads(l)
        except Exception:
            continue
        rows.append(r)
    ev = [
        {
            "upd": int(r["update"]),
            "step": int(r["step"]),
            "win": round(r["eval_win_rate"], 4),
            "ante": round(r.get("eval_mean_ante", 0.0), 3),
            "rounds": round(r.get("eval_mean_rounds", 0.0), 2),
        }
        for r in rows
        if "eval_win_rate" in r
    ]
    out.append(
        {
            "stage": stage,
            "total_steps": cfg.get("total_steps"),
            "stakes": cfg.get("stakes"),
            "eval_stake": cfg.get("eval_stake"),
            "n_rows": len(rows),
            "last_step": int(rows[-1]["step"]) if rows else 0,
            "evals": ev,
        }
    )
json.dump(out, open("/root/balatro-rl/logs/v3_stage_evals.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(json.dumps([{k: v for k, v in s.items() if k != "evals"} for s in out],
                 ensure_ascii=False, indent=1))
