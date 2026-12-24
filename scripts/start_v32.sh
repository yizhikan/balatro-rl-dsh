#!/usr/bin/env bash
# 在租用机上把 **v3.2**（= v3 基线 + 高分指引 + 顺序预览 + Boss 课程）从 S1 起跑，
# 并重置自动关机守护（守护要盯 v3.2 的 state 文件）。
#
# 会先停掉 v3.1 的链 / 守护 / 阶段监听，但**不删任何 runs/ 与 logs/**（v3.1 的进度留着备查）。
set -uo pipefail
ROOT=/root/balatro-rl
cd "$ROOT"

# 1) 停掉旧链（v3.1）、旧守护、以及那个「等 S5 跑完就重启链」的监听
#    ⚠️ 用 `XXX[.]py` 的写法只是为了避免 pkill 匹配到**自己这条命令**（踩过两次）。
pkill -f 'train_stages[.]py' 2>/dev/null
pkill -f 'train_auto[.]py' 2>/dev/null
pkill -f 'prnt[.]train' 2>/dev/null
pkill -f 'autoshutdown_when_done' 2>/dev/null
pkill -f 'restart_when_stage_done' 2>/dev/null
# tc train.py 装了 SIGTERM 处理器：先把当前 update 跑完、存好 latest.pt 才退（4~10s）
for _w in $(seq 1 45); do
  pgrep -f 'prnt[.]train' > /dev/null 2>&1 || break
  sleep 1
done
if pgrep -f 'prnt[.]train' > /dev/null 2>&1; then
  echo "[start_v32] 优雅退出超时 → SIGKILL"
  pkill -9 -f 'train_stages[.]py' 2>/dev/null
  pkill -9 -f 'train_auto[.]py' 2>/dev/null
  pkill -9 -f 'prnt[.]train' 2>/dev/null
  sleep 3
fi
pgrep -af 'prnt[.]train' && echo "[start_v32] 还有残留进程 ⚠️" || echo "[start_v32] 旧训练已停干净"

# 2) 起 v3.2 链（从 S1；S1 是 20M 步白注）
bash scripts/train_stages_start.sh --recipe v3.2 --deck b_red --train-seeds 1 --from-stage 1 --to-stage 7 \
  > logs/start_v32.out 2>&1
tail -6 logs/start_v32.out

# 3) 守护：盯 v3.2 的 state 文件，等 b_red/stage7 done 才关机
nohup bash scripts/autoshutdown_when_done.sh \
  --state "$ROOT/logs/stages_v32_state.json" --last b_red/stage7 \
  > /dev/null 2>&1 &
sleep 2
echo "== 守护 =="
pgrep -af 'autoshutdown_when_done' || echo "  守护没起来 ❌"
echo "== 训练进程 =="
ps -eo pid,etime,cmd --no-headers | grep -E 'train_stages\.py|train_auto\.py|prnt\.train' | cut -c1-110
echo "== 这跑的配方 =="
head -3 logs/v32_b_red_stage1.log 2>/dev/null | tail -1
