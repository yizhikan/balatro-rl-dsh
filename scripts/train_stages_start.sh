#!/usr/bin/env bash
# Linux 版链式训练启动器（远端 GPU 机 等）。
#
#   bash scripts/train_stages_start.sh                    # v3 / b_red / 3 个种子 / S1→S7
#   bash scripts/train_stages_start.sh --train-seeds 1    # 只跑一个种子（最快出结果）
#   bash scripts/train_stages_start.sh --shutdown-done    # 跑完自动关机（省钱，远端 GPU 机 用）
#
# 参数原样透传给 src/train_stages.py；额外支持的开关：
#   --shutdown-done   跑完（成功或失败）自动 /usr/bin/shutdown
#   --foreground      前台跑（默认 nohup 后台 + 写日志）
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PRNT="$ROOT/external/PRNT"
LOGS="$ROOT/logs"
PIDFILE="$LOGS/train.pid"
OUTLOG="$LOGS/stages.out.log"
mkdir -p "$LOGS"

# 自动找 python（远端 GPU 机 的非交互 shell 里 PATH 常没有 conda）
if ! command -v python >/dev/null 2>&1; then
  for d in /root/miniconda3/bin /opt/conda/bin /usr/local/bin /usr/bin; do
    [ -x "$d/python" ] && export PATH="$d:$PATH" && break
  done
fi
command -v python >/dev/null 2>&1 || { echo "找不到 python，请先 source /etc/profile 或 conda activate"; exit 1; }
export PATH="$HOME/.cargo/bin:$PATH"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/balatro-rl-target}"
# [v3.1] Rust 引擎 panic 时打完整 backtrace（否则只看得到 `panicked at rng.rs:784`，
# 不知道是哪个调用点 —— 2026-12-20 那次 `pseudorandom_element over an empty table`
# 就是这样卡在崩溃—重启循环里查不出原因）。开销：只在真 panic 时才打印。
export RUST_BACKTRACE="${RUST_BACKTRACE:-1}"

ARGS=()
SHUTDOWN_DONE=0
FOREGROUND=0
for a in "$@"; do
  case "$a" in
    --shutdown-done) SHUTDOWN_DONE=1 ;;
    --foreground) FOREGROUND=1 ;;
    *) ARGS+=("$a") ;;
  esac
done
[ ${#ARGS[@]} -eq 0 ] && ARGS=(--recipe v3 --deck b_red --train-seeds 3 --from-stage 1 --to-stage 7)

# 已经有训练在跑就别重复拉起（按命令行匹配，不只看 PID —— 机器重启后 PID 会复用）
if pgrep -af "train_stages.py|train_auto.py|prnt.train" >/dev/null 2>&1; then
  echo "已经有训练在跑："; pgrep -af "train_stages.py|train_auto.py|prnt.train" || true
  echo "要停： bash $ROOT/scripts/train_stop.sh"
  exit 1
fi

RUNNER=()
if [ "$SHUTDOWN_DONE" = "1" ]; then
  RUNNER=(bash -c 'trap "/usr/bin/shutdown" EXIT')
fi

cmd=(python "$ROOT/src/train_stages.py" "${ARGS[@]}" --pid-file "$PIDFILE")

if [ "$FOREGROUND" = "1" ]; then
  if [ "$SHUTDOWN_DONE" = "1" ]; then
    ( "${cmd[@]}" > "$OUTLOG" 2>&1; rc=$?; echo "训练退出 rc=$rc"; /usr/bin/shutdown ) || true
    tail -n 20 "$OUTLOG"
  else
    "${cmd[@]}" 2>&1 | tee -a "$OUTLOG"
  fi
else
  if [ "$SHUTDOWN_DONE" = "1" ]; then
    nohup bash -c "\"${cmd[@]}\" > \"$OUTLOG\" 2>&1; rc=\$?; echo \"[chain] 结束 rc=\$rc $(date)\" >> \"$OUTLOG\"; /usr/bin/shutdown" >/dev/null 2>&1 &
  else
    nohup "${cmd[@]}" > "$OUTLOG" 2>&1 &
  fi
  disown || true
  sleep 3
  echo "已在后台启动 ✅  PID=$(cat "$PIDFILE" 2>/dev/null || echo '?')"
fi

echo "参数: ${ARGS[*]}"
echo "总日志: $OUTLOG"
echo "分阶段: $LOGS/v3_b_red_seed42_stage1.log … stage7.log"
echo "看状态: bash $ROOT/scripts/train_status.sh   （或 tail -f $OUTLOG）"
