#!/usr/bin/env bash
# S5 是从 stage4/latest.pt（eval 3.5%）起步的 —— 想让它从 stage4/best.pt（eval 7.0%）起步。
# 原因：S4 一结束**旧链进程**（内存里还是老配方）当场拉起了 S5，比 15s 轮询的监听快一步；
# 而 S5 在头 10 秒里就写出了第一份 stage5/latest.pt ⇒ 新链只看到「S5 已有检查点」就续训了。
#
# 这里把刚起步的 stage5（才 ~10 个 update）改名归档，再重启链 ⇒ 新链会用新配方
# `--start-from runs/v32/b_red/stage4/best.pt` 干净开跑。
#
# ⚠️ 只归档、不删：grep 得到的更新数 < 40 才动手，否则中止（说明跑远了，别乱来）。
set -uo pipefail
ROOT=/root/balatro-rl
cd "$ROOT"
PY=/root/miniconda3/bin/python

STAGE5="$ROOT/runs/v32/b_red/stage5"
lines=0
[ -f "$STAGE5/metrics.jsonl" ] && lines=$(wc -l < "$STAGE5/metrics.jsonl")
echo "[fix] stage5 metrics 行数 = $lines"
if [ "$lines" -ge 40 ]; then
  echo "[fix] 已经跑了 $lines 个 update，不动了（价值不大、风险不小）"; exit 0
fi

# 1) 停掉一切（同 start_v32.sh 的做法）
pkill -f 'train_stages[.]py' 2>/dev/null
pkill -f 'train_auto[.]py' 2>/dev/null
pkill -f 'prnt[.]train' 2>/dev/null
pkill -f 'autoshutdown_when_done' 2>/dev/null
for _w in $(seq 1 45); do
  pgrep -f 'prnt[.]train' > /dev/null 2>&1 || break
  sleep 1
done
if pgrep -f 'prnt[.]train' > /dev/null 2>&1; then
  echo "[fix] 优雅退出超时 → SIGKILL"
  pkill -9 -f 'train_stages[.]py' 2>/dev/null
  pkill -9 -f 'train_auto[.]py' 2>/dev/null
  pkill -9 -f 'prnt[.]train' 2>/dev/null
  sleep 3
fi

# 2) 归档刚起步的 stage5
if [ -d "$STAGE5" ]; then
  dst="$ROOT/runs/v32/b_red/stage5_aborted_latest_start"
  rm -rf "$dst"
  mv "$STAGE5" "$dst"
  echo "[fix] stage5 已归档到 $dst"
fi

# 3) 重启链（stage5 不存在 ⇒ 会用 --start-from stage4/best.pt）
bash scripts/start_v32.sh > logs/fix_s5.out 2>&1
tail -8 logs/fix_s5.out
echo "[fix] S5 起点确认："
grep -m1 -E '起点=|start-from' logs/v32_b_red_stage5.log 2>/dev/null | cut -c1-200
