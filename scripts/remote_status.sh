#!/usr/bin/env bash
# 远端一屏状态：进程 / 守护 / 各阶段最后一行 / state（避免在命令行里写带 | 的引号）
ROOT=/root/balatro-rl
echo "== 进程 =="
ps -eo pid,etime,pcpu,cmd | grep -E 'train_stages|train_auto|prnt\.train|autoshutdown' | grep -v grep || echo "  (无)"
echo "== 守护(autoshutdown) =="
if pgrep -f autoshutdown_when_done >/dev/null 2>&1; then echo "  在跑 ✅"; else echo "  没在跑 ❌"; fi
tail -3 "$ROOT/logs/autoshutdown.log" 2>/dev/null | sed 's/^/  /'
echo "== state =="
cat "$ROOT/logs/stages_v3_state.json"
echo "== 各阶段日志最后一行 =="
for f in "$ROOT"/logs/v3_b_red_stage*.log; do
  [ -f "$f" ] || continue
  echo "[$(basename "$f")] $(tail -1 "$f")"
done
echo "== GPU =="
nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw --format=csv,noheader
echo "== 显存/磁盘 =="
df -h /root | tail -1
