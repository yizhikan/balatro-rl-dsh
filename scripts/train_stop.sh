#!/usr/bin/env bash
# Linux 版停止训练：先礼后兵（TERM → 等 15s → KILL）。
# 检查点是原子写的，随时可停；再跑 train_stages_start.sh 会自动 --resume 续训。
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOGS="$ROOT/logs"

PAT='train_stages.py|train_auto.py|prnt.train'
if ! pgrep -af "$PAT" >/dev/null 2>&1; then
  echo "没有在跑的训练。"
  exit 0
fi

echo "停止中："; pgrep -af "$PAT" || true
pkill -TERM -f "$PAT" || true
for _ in $(seq 1 15); do
  pgrep -f "$PAT" >/dev/null 2>&1 || break
  sleep 1
done
if pgrep -af "$PAT" >/dev/null 2>&1; then
  echo "还在，强制 KILL："; pkill -KILL -f "$PAT" || true
  sleep 2
fi
rm -f "$LOGS/train.pid"
echo "已停止。检查点仍在 runs/ 下，重启即自动 --resume。"
