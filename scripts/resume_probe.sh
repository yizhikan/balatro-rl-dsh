#!/usr/bin/env bash
# 续训体检：把 v3.2 S1 的 latest.pt 拷到 /tmp，用**同一套模型参数**（但 env 开小、2 个 update）
# 试一次 --resume。目的：确认「检查点 model_config 不一致 → train_auto 5 秒一轮疯狂重启」
# 那个老坑不会在 v3.2 里复现（历史上它一次就白烧 10 分钟）。
#
# 不碰正式 run dir：--run-dir 用 /tmp/rp_run，--save-every 0，--eval-every 0。
set -uo pipefail
ROOT=/root/balatro-rl
cd "$ROOT"
PY=/root/miniconda3/bin/python
SRC="$ROOT/runs/v32/b_red/stage1/latest.pt"
[ -f "$SRC" ] || { echo "缺检查点 $SRC"; exit 1; }
cp -f "$SRC" /tmp/resume_probe.pt
STEP=$($PY -c "import torch; c=torch.load('/tmp/resume_probe.pt', map_location='cpu', weights_only=False); print(int(c['global_step']))")
TOTAL=$((STEP + 512))
echo "[resume-probe] ckpt step=$STEP → 试跑到 total=$TOTAL（约 4 个 update）"
rm -rf /tmp/rp_run
PYTHONPATH="$ROOT/external/PRNT/src" $PY -m prnt.train \
  --run-dir /tmp/rp_run --num-envs 8 --num-threads 2 --rollout-steps 32 \
  --ppo-epochs 1 --minibatch-size 64 --microbatch-size 32 \
  --d-model 256 --n-layers 4 --ema-decay 0.9994 \
  --aux-coef 0.25 --future-coef 0.05 --money-coef 0.1 --growth-shaping 0.03 \
  --early-stop-kl-mult 3.0 --eval-every 0 --save-every 0 \
  --reward-mode milestone_ante --backs b_red --stakes 1 \
  --score-margin-coef 0.02 --boss-swap-prob 0.15 \
  --plr-temperature 1.0 --plr-staleness 0.25 \
  --bp-band-low 0.25 --bp-band-high 0.75 --bp-shop-mix 0.5 \
  --total-steps "$TOTAL" --resume /tmp/resume_probe.pt 2>&1 | tail -12
echo "[resume-probe] rc=$?"
