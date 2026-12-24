#!/usr/bin/env bash
# 远端（Linux）重编译 balatro-fast 并把 .so 装回 src/prnt/（不跑 pip / maturin，直接拷）。
#   bash scripts/remote_rebuild.sh
set -euo pipefail
ROOT="${ROOT:-/root/balatro-rl}"
export PATH="$HOME/.cargo/bin:/root/miniconda3/bin:/usr/local/bin:$PATH"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/balatro-rl-target}"

cd "$ROOT/external/PRNT"
cargo build --release -p balatro-fast 2>&1 | tail -4
# ⚠️ 原子替换：正在跑的进程 mmap 着这个 .so，`cp -f` 原地覆盖会让它读到半新半旧的页（段错误）。
# 先写 .tmp 再 mv（同盘 rename）⇒ 老进程继续用旧 inode，新进程才看到新版本。
cp -f "$CARGO_TARGET_DIR/release/lib_fast.so" "$ROOT/external/PRNT/src/prnt/_fast.abi3.so.tmp"
mv -f "$ROOT/external/PRNT/src/prnt/_fast.abi3.so.tmp" "$ROOT/external/PRNT/src/prnt/_fast.abi3.so"
echo "[rebuild] .so 已更新: $(ls -la "$ROOT/external/PRNT/src/prnt/_fast.abi3.so")"
cd "$ROOT"
python scripts/verify_env.py | tail -6
python -m pytest -q tests/test_v3_features.py -k "wide_combo or voucher_and_consumable" --no-header 2>&1 | tail -3 || true
python - <<'PY'
from prnt import _fast
print("[smoke] combo_probe_ext:", _fast.combo_probe_ext(["j_onyx_agate"], ["c_ouija"], None, 40, 1, "SYN1", False, True, False))
PY
