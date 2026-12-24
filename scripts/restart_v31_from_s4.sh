#!/usr/bin/env bash
# 停掉 v3.1 链 → 清掉 stage4（让它从 stage3/latest.pt 重新开始）→ 用新配方重启链。
# 新配方 = V31_EXTRA 里把 --purchase-novelty-bonus 与 --sil-coef 置 0（见 src/train_stages.py）。
set -uo pipefail
ROOT=/root/balatro-rl
LOGS="$ROOT/logs"
cd "$ROOT"
# ⚠️ 非交互 shell 里 PATH 常常没有 conda / cargo —— 上次就是 `python: command not found` 导致状态文件没改
export PATH="/root/miniconda3/bin:$HOME/.cargo/bin:/usr/local/bin:/usr/bin:/bin:$PATH"

echo "== 1) 停链 + 停守护 =="
pkill -f 'train_stages.py' 2>/dev/null
pkill -f 'train_auto.py' 2>/dev/null
pkill -f 'prnt.train' 2>/dev/null
pkill -f autoshutdown_when_done 2>/dev/null
for _ in $(seq 1 20); do pgrep -f 'train_stages.py|prnt.train' >/dev/null 2>&1 || break; sleep 1; done
pkill -9 -f 'train_stages.py' 2>/dev/null
pkill -9 -f 'train_auto.py' 2>/dev/null
pkill -9 -f 'prnt.train' 2>/dev/null
sleep 3
pgrep -af 'train_stages.py|train_auto.py|prnt.train' && { echo "  ⚠️ 还有训练进程，退出"; exit 1; } || echo "  已全部停掉 ✅"

echo "== 2) 归档 stage4 现状（留证据）=="
mkdir -p "$LOGS/archive_v31_s4_run1"
cp -f "$LOGS/v31_b_red_stage4.log" "$LOGS/archive_v31_s4_run1/" 2>/dev/null || true
cp -f "$ROOT/runs/v31/b_red/stage4/metrics.jsonl" "$LOGS/archive_v31_s4_run1/" 2>/dev/null || true
cp -f "$LOGS/stages_v31_state.json" "$LOGS/archive_v31_s4_run1/state.json" 2>/dev/null || true

echo "== 3) 清掉 stage4（train_auto 只要有 latest.pt 就会续，所以必须整个删）=="
rm -rf "$ROOT/runs/v31/b_red/stage4"
rm -f "$LOGS/v31_b_red_stage4.log"

echo "== 4) 状态文件里把 stage4 摘掉（S1-S3 保持 done）=="
python - <<'PY'
import json
p = "/root/balatro-rl/logs/stages_v31_state.json"
st = json.load(open(p, encoding="utf-8"))
st.get("stages", {}).pop("b_red/stage4", None)
json.dump(st, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("state stages:", list(st.get("stages", {})))
PY

echo "== 5) 确认新配方里的两个 0 =="
grep -n -A3 'purchase-novelty-bonus' "$ROOT/src/train_stages.py" | head -8

echo "== 6) 重启链 =="
bash scripts/train_stages_start.sh --recipe v3.1 --deck b_red --train-seeds 1 \
  --from-stage 1 --to-stage 7 > "$LOGS/start_v31.out" 2>&1
tail -4 "$LOGS/start_v31.out"

echo "== 7) 重启自动关机守护（盯 v3.1 state）=="
nohup bash scripts/autoshutdown_when_done.sh \
  --state "$LOGS/stages_v31_state.json" --last b_red/stage7 > /dev/null 2>&1 &
sleep 2
pgrep -af autoshutdown_when_done || echo "  守护没起来 ❌"
