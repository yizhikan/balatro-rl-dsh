#!/usr/bin/env bash
# 后台守护：等链式训练**把最后一个阶段跑完**再关机（AutoDL 省钱），其他情况一律不关机。
#
#   bash scripts/autoshutdown_when_done.sh                    # 默认等 b_red/stage7 done
#   bash scripts/autoshutdown_when_done.sh --last b_red/stage5
#   bash scripts/autoshutdown_when_done.sh --dry-run          # 只打印，不真关
#
# 判据（避免「我停训练改代码」时被误关机）：
#   1) 训练进程（train_stages.py / prnt.train）都不在了；
#   2) state 文件里 `--last` 那个阶段的状态是 done。
# 两条同时满足才 /usr/bin/shutdown。进程没了但没跑完 → 记一行日志后退出，不关机。
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOGS="$ROOT/logs"
STATE="$LOGS/stages_v3_state.json"
LAST="b_red/stage7"
DRY=0
INTERVAL=300

while [ $# -gt 0 ]; do
  case "$1" in
    --last) LAST="$2"; shift 2 ;;
    --state) STATE="$2"; shift 2 ;;
    --interval) INTERVAL="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    *) echo "未知参数 $1"; exit 2 ;;
  esac
done

if ! command -v python >/dev/null 2>&1; then
  for d in /root/miniconda3/bin /opt/conda/bin /usr/local/bin /usr/bin; do
    [ -x "$d/python" ] && export PATH="$d:$PATH" && break
  done
fi

log() { echo "[autoshutdown $(date '+%F %T')] $*" >> "$LOGS/autoshutdown.log"; echo "$*"; }

log "守护启动：等 $LAST 跑完（state=$STATE，每 ${INTERVAL}s 看一眼，dry=$DRY）"

while true; do
  sleep "$INTERVAL"
  if pgrep -f "train_stages.py|prnt.train|train_auto.py" >/dev/null 2>&1; then
    continue
  fi
  done_ok=$(STATE="$STATE" LAST="$LAST" python - <<'PY'
import json, os
try:
    st = json.load(open(os.environ["STATE"], encoding="utf-8"))
except Exception as e:
    print("err"); print(e, file=__import__("sys").stderr); raise SystemExit(0)
row = st.get("stages", {}).get(os.environ["LAST"])
print("done" if (row or {}).get("status") == "done" else "no")
PY
)
  if [ "$done_ok" = "done" ]; then
    log "全部阶段跑完（$LAST done），关机"
    if [ "$DRY" = "1" ]; then
      log "[dry-run] 不真关机"
    else
      /usr/bin/shutdown -h now || shutdown -h now || true
    fi
    exit 0
  fi
  log "训练进程不在了但 $LAST 还没 done（state=$done_ok）→ 不关机，守护退出"
  exit 0
done
