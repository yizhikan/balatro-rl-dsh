"""[只读] v4 审计第三步：init_noopt 的来源 / 结果 json 里的 dev200 / 健康脚本 / 指标序列（loss 是否在动）。"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path("/root/balatro-rl")
CHAIN = ROOT / "runs/v4/final_v40_long_chain_refined_to1300m"
STAGEA = CHAIN / "stageA_50gold_lr6250e_800u"


def sh(c: str, n: int = 3500) -> str:
    try:
        return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=120).stdout.strip()[:n]
    except Exception as e:  # noqa: BLE001
        return f"<err {e}>"


print("== results/ 里最近的 dev200 json（按 mtime 倒序 12 个）==")
print(sh("ls -t /root/balatro-rl/scratch_v4/results/*dev200*.json | head -n 12"))

print("\n== 这些 json 里 win 数字 ==")
print(sh(
    "cd /root/balatro-rl/scratch_v4/results && for f in $(ls -t *dev200*.json | head -n 8); do "
    "python3 -c \"import json,sys;d=json.load(open('$f'));print('$f', json.dumps(d)[:200])\"; done"))

print("\n== init_noopt.pt 来源线索：谁写过它 / 谁 best_wr=0.195 ==")
print(sh("ls -lt --time-style=+%m-%d_%H:%M /root/balatro-rl/runs/v4/final_v40_long_chain_refined_to1300m/init_noopt.pt"))
print(sh("cd /root/balatro-rl && grep -rn 'init_noopt' scratch_v4/*.py scratch_v4/*.sh 2>/dev/null | head -n 10"))

print("\n== health_v40_stage.py ==")
p = ROOT / "scratch_v4/health_v40_stage.py"
print(p.read_text(encoding="utf-8", errors="replace")[:4000] if p.exists() else "缺")

print("\n== stageA metrics 序列（loss / ent / kl / ante 每 10 行取一点）==")
rows = [json.loads(l) for l in (STAGEA / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
print(f"共 {len(rows)} 行")
for r in rows[::10] + [rows[-1]]:
    print(f"upd {int(r['update']):>6} step {int(r['step']):>12,} sps {r['sps']:6.0f} "
          f"ante {r['train_mean_ante']:5.2f} win {100 * r['train_win_rate']:5.1f}% "
          f"pg {r['pg_loss']:+.4f} v {r['v_loss']:5.2f} aux {r['aux_loss']:5.2f} "
          f"fut {r['future_loss']:5.2f} mon {r['money_loss']:5.3f} endl {r['endless_loss']:5.3f} "
          f"kl {r['approx_kl']:.4f} ent {r['ent_tac']:.2f}/{r['ent_mac']:.2f} "
          f"ev {r.get('eval_win_rate', '')}")
