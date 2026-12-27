"""[本地只读] v3.3d 的「阶段时间线」：现在在哪个阶段、每个阶段还差多久。"""
from __future__ import annotations

import json
import statistics
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "runs/v33d/b_red/stage1"

# ⚠️ 蒸馏/退火/总步数**从 config.json 读**，别写死：16:1x 把纯蒸馏从 30M 砍到 12M 过，
#    写死就会报错的时间线（旧版把「纯蒸馏结束」报成 19:48、「退火结束」报成 23:29）。
_cfg = json.loads((RUN / "config.json").read_text(encoding="utf-8"))
DISTILL = int(_cfg.get("distill_only_steps") or 0)
ANNEAL = int(_cfg.get("teacher_kl_steps") or 0)
TOTAL = int(_cfg.get("total_steps") or 200_000_000)

rows = [json.loads(l) for l in (RUN / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()]
last = rows[-1]
step = int(last["step"])
upd = int(last["update"])
sps = statistics.median([float(r["sps"]) for r in rows[-100:]])
now = datetime.now()

phase = "纯蒸馏（rl=0）" if step < DISTILL else (
    "退火期（RL 已开 + 老师 KL 退场）" if step < DISTILL + ANNEAL else "纯 RL")
print(f"现在 {now:%H:%M} | step={step:,} upd={upd} sps≈{sps:,.0f} | 当前阶段: {phase}")
print(f"  teacher_kl={last.get('teacher_loss', 0):.3f}  agree={100 * last.get('teacher_agree', 0):.1f}%"
      f"  coef={last.get('teacher_kl_coef', 0):.2f}  rl_scale={last.get('rl_scale')}")
for name, target in (("纯蒸馏结束（30M）", DISTILL),
                     ("退火结束 = 纯 RL 开始（50M）", DISTILL + ANNEAL),
                     ("整阶段跑完（200M）", TOTAL)):
    rem = max(0, target - step)
    eta = now + timedelta(seconds=rem / max(sps, 1))
    print(f"  {name:<28} 目标 {target:>12,}  剩 {rem:>12,} 步  ≈ {rem / sps / 3600:5.1f} 小时"
          f"  → {eta:%m-%d %H:%M}")
