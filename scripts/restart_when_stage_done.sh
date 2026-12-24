#!/usr/bin/env bash
# 等某个阶段跑完 → 立刻重启训练链，好让**下一个阶段**用上新的配方/参数
# （train_stages.py 的阶段参数是在链启动时读进去的，改参数必须重启链；
#   在阶段边界重启最划算：下一阶段本来就该从 --start-from 开跑，几乎不丢东西）。
#
# 用法： bash scripts/restart_when_stage_done.sh [阶段名=b_red/stage4] [启动脚本=scripts/start_v32.sh]
set -uo pipefail
ROOT="${ROOT:-/root/balatro-rl}"
STAGE="${1:-b_red/stage4}"
STARTER="${2:-scripts/start_v32.sh}"
# state 文件跟着启动脚本走：start_v32.sh → stages_v32_state.json
case "$STARTER" in
  *v32*) STATE_PREFIX="stages_v32" ;;
  *v31*) STATE_PREFIX="stages_v31" ;;
  *)     STATE_PREFIX="stages_v3" ;;
esac
STATE="$ROOT/logs/${STATE_PREFIX}_state.json"
cd "$ROOT"

echo "[watch] $(date) 等 $STAGE 完成（state=$STATE，完成后跑 $STARTER）"
while true; do
  st=$(/root/miniconda3/bin/python - "$STATE" "$STAGE" <<'PY'
import json, sys
state, stage = sys.argv[1], sys.argv[2]
try:
    d = json.load(open(state))
    print(d.get("stages", {}).get(stage, {}).get("status", "?"))
except Exception as exc:  # noqa: BLE001
    print("err:" + type(exc).__name__)
PY
)
  echo "[watch] $(date) $STAGE=$st"
  [ "$st" = "done" ] && break
  sleep 15
done

echo "[watch] $(date) $STAGE 已 done → 重启链（$STARTER）"
bash "$STARTER" > logs/watch_restart.out 2>&1
tail -8 logs/watch_restart.out
