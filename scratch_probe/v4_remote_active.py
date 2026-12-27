"""[只读] v4 当前在跑的那条链：脚本 / 配置 / 指标 / 日志。"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path("/root/balatro-rl")
RUN = ROOT / "runs/v4/final_v40_long_chain_refined_to1300m"


def sh(c: str, n: int = 4000) -> str:
    try:
        return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=60).stdout.strip()[:n]
    except Exception as e:  # noqa: BLE001
        return f"<err {e}>"


print("== run_v40_long_chain.sh ==")
p = ROOT / "scratch_v4/run_v40_long_chain.sh"
print(p.read_text(encoding="utf-8", errors="replace") if p.exists() else "缺")

print("\n== 当前 run dir 结构 ==")
print(sh(f"ls -lt --time-style=+%m-%d_%H:%M {RUN} ; echo ---; ls -lt --time-style=+%m-%d_%H:%M {RUN}/* | head -n 30"))

for sub in sorted(RUN.iterdir()):
    if not sub.is_dir():
        continue
    print(f"\n===== {sub.name} =====")
    print(sh(f"ls -lt --time-style=+%m-%d_%H:%M {sub} | head -n 12"))
    cfg = sub / "config.json"
    if cfg.exists():
        try:
            c = json.loads(cfg.read_text(encoding="utf-8"))
            keep = {k: c[k] for k in sorted(c) if k not in ("expert_keys",) and not isinstance(c[k], (list, dict))}
            print("config:", json.dumps(keep, ensure_ascii=False)[:1800])
        except Exception as e:  # noqa: BLE001
            print("config 读不了:", e)
    m = sub / "metrics.jsonl"
    if m.exists():
        rows = [json.loads(l) for l in m.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"metrics: {len(rows)} 行")
        if rows:
            last = rows[-1]
            print("末行 keys:", sorted(last))
            print("末行:", json.dumps(last, ensure_ascii=False)[:1500])
