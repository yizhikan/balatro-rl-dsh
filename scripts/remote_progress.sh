#!/usr/bin/env bash
# 远端一屏进度（v3.1 优先，找不到再退回 v3）：时间 / state / 各阶段 eval / 当前阶段最近几行
ROOT=/root/balatro-rl
VER=v31
[ -f "$ROOT/logs/stages_v31_state.json" ] || VER=v3
echo "== 现在 =="; date '+%F %T'
echo "== state ($VER) =="
cat "$ROOT/logs/stages_${VER}_state.json"
echo
echo "== 各阶段 eval（最近 2 次）=="
for f in "$ROOT"/logs/${VER}_b_red_stage*.log; do
  [ -f "$f" ] || continue
  echo "[$(basename "$f")]"
  grep EVAL "$f" | tail -2 | sed 's/^/  /'
done
echo "== 当前阶段最近 3 行 =="
for f in "$ROOT"/logs/${VER}_b_red_stage*.log; do
  [ -f "$f" ] || continue
  if ! grep -q '训练正常结束' "$f"; then
    echo "[$(basename "$f")]"
    tail -3 "$f" | sed 's/^/  /'
  fi
done
echo "== 守护 =="
if pgrep -f autoshutdown_when_done >/dev/null 2>&1; then echo "  在跑 ✅"; else echo "  没在跑 ❌"; fi
echo "== GPU =="
nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader
