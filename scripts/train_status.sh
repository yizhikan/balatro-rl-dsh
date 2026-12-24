#!/usr/bin/env bash
# Linux 版状态速查：进程 / 阶段链 / 最新 sps / GPU / 日志尾。
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOGS="$ROOT/logs"

echo "=== 进程 ==="
pgrep -af 'train_stages.py|train_auto.py|prnt.train' || echo "  （没有训练进程）"

echo
echo "=== 阶段链状态 ==="
if [ -f "$LOGS/stages_v3_state.json" ]; then
  python - "$LOGS/stages_v3_state.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
print("  recipe", d.get("recipe"), "| chain_started", d.get("chain_started"))
for k, v in d.get("stages", {}).items():
    print(f"  {k:28s} {v.get('status','?'):10s} step={v.get('step','?'):>12} / {v.get('total','?')}"
          + (f"  {v.get('elapsed_min'):.1f} min" if v.get("elapsed_min") else ""))
PY
else
  echo "  （没有 stages_v3_state.json）"
fi

echo
echo "=== 最新日志尾 ==="
for f in $(ls -t "$LOGS"/v3_*_stage*.log "$LOGS"/stages.out.log 2>/dev/null | head -2); do
  echo "--- $f"
  grep -E '^upd=|EVAL|\[expert-bc\]|\[combo-bc\]|训练正常结束' "$f" | tail -n 5
done

echo
echo "=== GPU ==="
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null || echo "  nvidia-smi 不可用"
echo
echo "=== 磁盘 ==="
du -sh "$ROOT/runs" 2>/dev/null || true
df -h "$ROOT" | tail -n 1
