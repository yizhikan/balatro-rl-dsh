#!/usr/bin/env bash
# A/B（第 2 版，**串行**）：`--bp-shop-mix` = 0.0 / 0.5（顺序跑，每条吃满 16 核）。
#
# 为什么改串行：这台机器的 CPU 配额只有 **16 核**（cgroup cpu.max = 1600000/100000），
# 上一版三条并行（3×384 env / 12 线程）把 load 顶到 45，三条都掉到 ~800 sps（合计 2.4k），
# 比单开一条 3.5k 还慢 —— 并行不划算。
#
# 每条：512 env / 16 线程（= 生产同款），跑 +8M 步，eval-every 20（≈65.5 万步一次，
# 每条能拿 ~12 次 DEV-200 金注 eval ⇒ 均值标准误 ~0.7pp）。
set -uo pipefail
ROOT=/root/balatro-rl
cd "$ROOT"
PY=/root/miniconda3/bin/python

SRC_CKPT="$ROOT/runs/v32/b_red/stage5/latest.bak.pt"
[ -f "$SRC_CKPT" ] || SRC_CKPT="$ROOT/runs/v32/b_red/stage5/latest.pt"
cp -f "$SRC_CKPT" /tmp/ab2_start.pt
STEP=$($PY -c "import torch; c=torch.load('/tmp/ab2_start.pt', map_location='cpu', weights_only=False); print(int(c['global_step']))")
TOTAL=$((STEP + 8000000))
echo "[ab2] 起点 $SRC_CKPT step=$STEP → 每条跑到 $TOTAL（+8M 步）"

COMMON="--num-envs 512 --num-threads 16 --rollout-steps 128 --ppo-epochs 1 \
--minibatch-size 4096 --microbatch-size 1024 --d-model 256 --n-layers 4 --compile \
--ema-decay 0.9994 --aux-coef 0.25 --future-coef 0.05 --money-coef 0.1 \
--growth-shaping 0.03 --early-stop-kl-mult 3.0 --save-every 0 --eval-every 20 \
--eval-seeds 200 --reward-mode milestone_ante --backs b_red --stakes 6,7,8,8 \
--lr-muon 2.5e-4 --lr-adam 1.25e-4 --ent-tac 0.0015 --ent-mac 0.0015 \
--eval-stake 8 --lr-plateau-patience 10 --lr-min-scale 0.25 \
--boss-practice-prob 0.20 --boss-practice-min-ante 4 --boss-practice-capture-prob 0.35 \
--boss-practice-warmup 128 --boss-practice-failure-driven \
--retry-same-seed-max 2 --retry-ladder 2,1,1 \
--ladder-blind-snap-prob 0.35 --ladder-blind-min-ante 2 \
--reroll-practice-prob 0.30 --reroll-practice-min-ante 4 \
--voucher-explore-bonus 0.02 --voucher-explore-steps 50000000 \
--score-margin-coef 0.02 --boss-swap-prob 0.15 \
--plr-temperature 1.0 --plr-staleness 0.25 --bp-band-low 0.25 --bp-band-high 0.75 \
--combo-file $ROOT/logs/combos_verified.json \
--total-steps $TOTAL"

run_arm() {
  local MIX="$1" TAG="$2"
  local RD="$ROOT/runs/v32/ab2_shop$TAG"
  rm -rf "$RD"; mkdir -p "$RD"
  echo "[ab2] ==== 开跑 bp-shop-mix=$MIX (run-dir=$RD) @ $(date) ===="
  $PY src/train_auto.py --run-dir "$RD" --max-retries 3 \
      --start-from /tmp/ab2_start.pt -- $COMMON --bp-shop-mix "$MIX" \
      > "logs/ab2_shop$TAG.out" 2>&1
  echo "[ab2] ==== 完 bp-shop-mix=$MIX @ $(date) ===="
}

run_arm 0.0  0
run_arm 0.5  50
run_arm 0.25 25
echo "[ab2] 全部跑完 @ $(date)"
