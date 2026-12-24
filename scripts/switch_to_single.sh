#!/usr/bin/env bash
# 把「3 种子链」留下的 seed42 进度改成「单种子链」的目录布局，然后从断点续跑。
#   seed 3 链： runs/v3/b_red/seed42/stageN , logs/v3_b_red_seed42_stageN.log , stages_v3_state.json(键 b_red_seed42/...)
#   单种子链： runs/v3/b_red/stageN         , logs/v3_b_red_stageN.log       , stages_v3_state.json(键 b_red/...)
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOGS="$ROOT/logs"
RUNS="$ROOT/runs/v3/b_red"

if [ -d "$RUNS/seed42" ]; then
  mkdir -p "$RUNS"
  for d in "$RUNS/seed42"/stage*; do
    [ -d "$d" ] || continue
    b="$(basename "$d")"
    if [ -d "$RUNS/$b" ]; then
      echo "  $RUNS/$b 已存在，保留它，删掉 $d"
      rm -rf "$d"
    else
      mv "$d" "$RUNS/$b"
      echo "  moved $b → $RUNS/$b"
    fi
  done
  rm -rf "$RUNS/seed42" "$RUNS/seed43" "$RUNS/seed44"
fi

for f in "$LOGS"/v3_b_red_seed42_stage*.log; do
  [ -f "$f" ] || continue
  n="$(basename "$f" | sed 's/_seed42_/_/')"
  if [ -f "$LOGS/$n" ]; then
    cat "$f" >> "$LOGS/$n"; rm -f "$f"
    echo "  appended $(basename "$f") → $n"
  else
    mv "$f" "$LOGS/$n"
    echo "  renamed $(basename "$f") → $n"
  fi
done
rm -f "$LOGS"/stages_v3_state_seed4*.json
echo "当前 runs/v3/b_red："; ls "$RUNS" 2>/dev/null || true
echo "当前 stage1 检查点："; ls -la "$RUNS/stage1" 2>/dev/null | tail -4
