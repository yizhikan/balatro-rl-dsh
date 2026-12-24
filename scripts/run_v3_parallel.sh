#!/usr/bin/env bash
# 在一张卡上并行跑多个种子（v3）。每个种子一条独立链（--train-seeds 1 + --seed N），
# 各自独立状态文件/pid/日志。
#
#   bash scripts/run_v3_parallel.sh                       # 默认 3 个种子，每进程 16 线程
#   bash scripts/run_v3_parallel.sh --seeds=42,43 --threads=8
#   bash scripts/run_v3_parallel.sh --shutdown-done       # 全部跑完后关机（AutoDL 省钱）
#
# 注意：AutoDL 容器常有 CPU 配额（cat /sys/fs/cgroup/cpu.max，例如 1600000/100000 = 16 核）。
# 线程数 × 进程数不要超过配额，否则线程互相抢，实测吞吐会掉 10 倍。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOGS="$ROOT/logs"
SEEDS="${SEEDS:-42,43,44}"
THREADS="${THREADS:-16}"
SHUTDOWN_DONE=0
for a in "$@"; do
  case "$a" in
    --seeds=*) SEEDS="${a#*=}" ;;
    --threads=*) THREADS="${a#*=}" ;;
    --shutdown-done) SHUTDOWN_DONE=1 ;;
    *) echo "未知参数 $a"; exit 2 ;;
  esac
done
mkdir -p "$LOGS"

if ! command -v python >/dev/null 2>&1; then
  for d in /root/miniconda3/bin /opt/conda/bin /usr/local/bin /usr/bin; do
    [ -x "$d/python" ] && export PATH="$d:$PATH" && break
  done
fi
command -v python >/dev/null 2>&1 || { echo "找不到 python"; exit 1; }
export PATH="$HOME/.cargo/bin:$PATH"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/balatro-rl-target}"

if pgrep -f 'train_stages.py' >/dev/null 2>&1; then
  echo "已有链在跑，先停：bash $ROOT/scripts/remote_ctl.sh stop"
  pgrep -af 'train_stages.py' || true
  exit 1
fi

QUOTA="?"
[ -r /sys/fs/cgroup/cpu.max ] && QUOTA="$(cat /sys/fs/cgroup/cpu.max)"
echo "并行启动 v3：种子 [$SEEDS]，每个 $THREADS 个 env 线程（CPU 配额: $QUOTA）"

for S in ${SEEDS//,/ }; do
  pidf="$LOGS/train_seed${S}.pid"
  out="$LOGS/stages_seed${S}.out.log"
  rm -f "$pidf"
  nohup python "$ROOT/src/train_stages.py" --recipe v3 --deck b_red --train-seeds 1 --seed "$S" \
      --env-threads "$THREADS" --from-stage 1 --to-stage 7 --pid-file "$pidf" \
      > "$out" 2>&1 &
  disown || true
  echo "  seed $S 启动中 → 日志 $out"
  sleep 2
done

if [ "$SHUTDOWN_DONE" = "1" ]; then
  nohup bash -c 'while pgrep -f "train_stages.py" >/dev/null 2>&1; do sleep 60; done; echo "[shutdown] $(date)" >> '"$LOGS"'/shutdown.log; /usr/bin/shutdown' >/dev/null 2>&1 &
  disown || true
  echo "已挂「全部跑完自动关机」守护 ✅"
fi
sleep 2
echo "看状态： bash $ROOT/scripts/remote_ctl.sh status"
