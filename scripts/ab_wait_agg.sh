#!/usr/bin/env bash
# 等 ab_shop_mix2.sh 三路全跑完 → 自动汇总 eval 均值到 logs/ab2_agg.txt
set -uo pipefail
ROOT=/root/balatro-rl
cd "$ROOT"
echo "[agg] $(date) 等三路 A/B 跑完…"
while ! grep -q '全部跑完' logs/ab2.out 2>/dev/null; do
  sleep 60
done
echo "[agg] $(date) 三路跑完 → 汇总"
/root/miniconda3/bin/python src/_remote_ab_agg.py | tee logs/ab2_agg.txt
