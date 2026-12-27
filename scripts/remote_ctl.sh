#!/usr/bin/env bash
# 训练机上的总控小脚本（避免一层层引号地狱）。
#   bash scripts/remote_ctl.sh stop          # 停掉所有训练相关进程
#   bash scripts/remote_ctl.sh clean         # 清 runs/v3 + 状态文件（准备重跑）
#   bash scripts/remote_ctl.sh status        # 进程 / GPU / 各链最后一行
#   bash scripts/remote_ctl.sh bench         # 单进程吞吐自检（4 次更新）
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PRNT="$ROOT/external/PRNT"
LOGS="$ROOT/logs"
if ! command -v python >/dev/null 2>&1; then
  for d in /root/miniconda3/bin /opt/conda/bin /usr/local/bin /usr/bin; do
    [ -x "$d/python" ] && export PATH="$d:$PATH" && break
  done
fi
export PATH="$HOME/.cargo/bin:$PATH"

case "${1:-status}" in
  stop)
    pkill -f 'train_stages.py' 2>/dev/null
    pkill -f 'train_auto.py' 2>/dev/null
    pkill -f 'prnt.train' 2>/dev/null
    for _ in $(seq 1 15); do pgrep -f 'train_stages.py|train_auto.py|prnt.train' >/dev/null 2>&1 || break; sleep 1; done
    pkill -9 -f 'train_stages.py' 2>/dev/null
    pkill -9 -f 'train_auto.py' 2>/dev/null
    pkill -9 -f 'prnt.train' 2>/dev/null
    sleep 2
    pgrep -af 'train_stages.py|train_auto.py|prnt.train' || echo "已清空 ✅"
    ;;
  clean)
    rm -rf "$ROOT/runs/v3" "$LOGS"/stages_v3_state*.json "$LOGS"/v3_b_red_seed*_stage*.log "$LOGS"/v3_b_red_stage*.log
    echo "已清理 runs/v3 与阶段状态/日志 ✅"
    ;;
  status)
    echo "== 进程 =="; pgrep -af 'train_stages.py|train_auto.py|prnt.train' || echo "  (无)"
    echo "== GPU =="; nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
    echo "== CPU 配额 =="; cat /sys/fs/cgroup/cpu.max 2>/dev/null || true
    echo "== 各链最后一行 =="
    for f in "$LOGS"/v3_b_red*_stage*.log; do
      [ -f "$f" ] || continue; echo "[$(basename "$f")]"; tail -1 "$f"
    done
    ;;
  bench)
    cd "$PRNT"
    export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/balatro-rl-target}"
    rm -rf /tmp/bench && python -m prnt.train \
      --num-envs 512 --num-threads "${2:-16}" --rollout-steps 128 --ppo-epochs 1 \
      --minibatch-size 4096 --microbatch-size 1024 --n-layers 4 --d-model 256 --compile \
      --ema-decay 0.9994 --aux-coef 0.25 --future-coef 0.05 --money-coef 0.1 \
      --growth-shaping 0.03 --reward-mode milestone_ante --backs b_red --stakes 1 \
      --lr-muon 1e-3 --lr-adam 5e-4 --ent-tac 0.003 --ent-mac 0.005 \
      --total-steps 262144 --eval-every 0 --save-every 0 --early-stop-kl-mult 3.0 \
      --run-dir /tmp/bench 2>&1 | grep -E '^upd=' | tail -3
    ;;
  *)
    echo "用法: bash scripts/remote_ctl.sh {stop|clean|status|bench [threads]}"
    ;;
esac
