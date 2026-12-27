#!/usr/bin/env bash
# 在训练机上把 v3.1 从 S1 起跑，并重置自动关机守护（守护要盯 v3.1 的 state 文件）。
set -uo pipefail
ROOT=/root/balatro-rl
cd "$ROOT"

# 1) 停掉旧链（v3）与旧守护
# ⚠️ train.py 装了 SIGTERM 处理器：收到信号后要**先把当前 update 跑完**再保存 latest.pt
#    再退出（实测 4~10s，卷上还有 torch.compile 的收尾）。原来 `sleep 3` 太短 ⇒ 进程还活着，
#    接着 `train_stages_start.sh` 就报「已经有训练在跑」直接放弃，等于什么都没重启。
#    所以这里改成「等它自己优雅退出，超时再 -9」，并且用 `pgrep` 复查。
pkill -f 'train_stages[.]py' 2>/dev/null
pkill -f 'train_auto[.]py' 2>/dev/null
pkill -f 'prnt[.]train' 2>/dev/null
pkill -f 'autoshutdown_when_done' 2>/dev/null
for _w in $(seq 1 40); do
  if ! pgrep -f 'prnt[.]train' > /dev/null 2>&1; then break; fi
  sleep 1
done
if pgrep -f 'prnt[.]train' > /dev/null 2>&1; then
  echo "[start_v31] 优雅退出超时，改用 SIGKILL"
  pkill -9 -f 'train_stages[.]py' 2>/dev/null
  pkill -9 -f 'train_auto[.]py' 2>/dev/null
  pkill -9 -f 'prnt[.]train' 2>/dev/null
  sleep 3
fi
pgrep -af 'prnt[.]train' && echo "[start_v31] 还有残留进程 ⚠️" || echo "[start_v31] 旧训练已停干净"

# 2) 起 v3.1 链（从 S1）
bash scripts/train_stages_start.sh --recipe v3.1 --deck b_red --train-seeds 1 --from-stage 1 --to-stage 7 \
  > logs/start_v31.out 2>&1
tail -6 logs/start_v31.out

# 3) 守护：盯 v3.1 的 state 文件，等 b_red/stage7 done 才关机
nohup bash scripts/autoshutdown_when_done.sh \
  --state "$ROOT/logs/stages_v31_state.json" --last b_red/stage7 \
  > /dev/null 2>&1 &
sleep 2
echo "== 守护 =="
pgrep -af autoshutdown_when_done || echo "  守护没起来 ❌"
echo "== 训练进程 =="
ps -eo pid,etime,cmd | grep -E 'train_stages|train_auto|prnt\.train' | grep -v grep | head -4
