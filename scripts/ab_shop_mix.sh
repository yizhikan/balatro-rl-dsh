#!/usr/bin/env bash
# A/B：`--bp-shop-mix` 到底有没有害（Boss 课程里「商店开局快照的采样占比」）。
#
# 用户 2026-12-21 要求：不用等 S5 跑完，现在就拿三条岔路比 eval 胜率：
#   A：--bp-shop-mix 0.00   （完全不练「商店开局」）
#   B：--bp-shop-mix 0.25
#   C：--bp-shop-mix 0.50   （现在的生产设置 = 对照组）
#
# 设计：
#   - 三条岔路从**同一个检查点**起步（`stage5/latest.bak.pt` 的拷贝），
#   - 除了 `--bp-shop-mix` 之外**所有参数一模一样**（含随机种子 = 默认 42 ⇒ 共同随机数），
#   - 每条 384 env / 12 线程（租用机 128 核 / 24GB，S5 还在跑也不挤），
#   - 每条跑 12M 步（约 80 分钟），eval 每 30 个 update（≈1.47M 步）做一次 200 局金注。
#
# 落盘：runs/v32/ab_shop{0,25,50}/ 、日志 logs/ab_shop{0,25,50}.out
# 停：pkill -f 'train_aut[o].py'（⚠️ 连 S5 的 train_auto 一起停；先 kill 岔路请按 pid）
set -uo pipefail
ROOT=/root/balatro-rl
cd "$ROOT"
PY=/root/miniconda3/bin/python

SRC_CKPT="$ROOT/runs/v32/b_red/stage5/latest.bak.pt"
[ -f "$SRC_CKPT" ] || SRC_CKPT="$ROOT/runs/v32/b_red/stage5/latest.pt"
[ -f "$SRC_CKPT" ] || { echo "找不到 v3.2 S5 的检查点"; exit 1; }
cp -f "$SRC_CKPT" /tmp/ab_start.pt
STEP=$($PY -c "import torch; c=torch.load('/tmp/ab_start.pt', map_location='cpu', weights_only=False); print(int(c['global_step']))")
TOTAL=$((STEP + 12000000))
echo "[ab] 起点 $SRC_CKPT step=$STEP → 每条跑到 $TOTAL（+12M 步）"

# 公共参数 = 现在 S5 在跑的那套（只改 num-envs / num-threads / total-steps / 输出目录）
COMMON="--num-envs 384 --num-threads 12 --rollout-steps 128 --ppo-epochs 1 \
--minibatch-size 4096 --microbatch-size 1024 --d-model 256 --n-layers 4 \
--ema-decay 0.9994 --aux-coef 0.25 --future-coef 0.05 --money-coef 0.1 \
--growth-shaping 0.03 --early-stop-kl-mult 3.0 --save-every 200 --eval-every 30 \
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

for MIX in 0.0 0.25 0.5; do
  TAG=$(echo "$MIX" | tr -d '.')          # 0.0 → 00 ; 0.25 → 025 ; 0.5 → 05
  case "$MIX" in 0.0) TAG="0";; 0.25) TAG="25";; 0.5) TAG="50";; esac
  RD="$ROOT/runs/v32/ab_shop$TAG"
  rm -rf "$RD"
  mkdir -p "$RD"
  nohup $PY src/train_auto.py --run-dir "$RD" --max-retries 3 \
      --start-from /tmp/ab_start.pt -- $COMMON --bp-shop-mix "$MIX" \
      > "logs/ab_shop$TAG.out" 2>&1 &
  echo "[ab] 起 bp-shop-mix=$MIX → run-dir=$RD (pid=$!)"
  sleep 2
done

sleep 20
echo "== 进程 =="
ps -eo pid,etime,cmd --no-headers | grep 'ab_shop' | cut -c1-120
