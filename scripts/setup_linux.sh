#!/usr/bin/env bash
# Linux（AutoDL 等租用机）一键环境搭建：Rust 工具链 + Rust 扩展 + 依赖自检。
# 镜像选「PyTorch ≥2.6 + CUDA 12.4+ + Python 3.12」。
#
#   bash scripts/setup_linux.sh            # 正常装
#   MIRROR=0 bash scripts/setup_linux.sh   # 不走国内镜像
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PRNT="$ROOT/external/PRNT"
MIRROR="${MIRROR:-1}"

# ---- 0. 找 python（AutoDL 的非交互 shell 里 PATH 可能没有 conda）----
if ! command -v python >/dev/null 2>&1; then
  for d in /root/miniconda3/bin /opt/conda/bin /usr/local/bin /usr/bin; do
    if [ -x "$d/python" ]; then export PATH="$d:$PATH"; break; fi
  done
fi
command -v python >/dev/null 2>&1 || { echo "找不到 python！先 source /etc/profile 或 conda activate"; exit 1; }

echo "== 0/5 环境 =="
echo "python: $(command -v python)"
python - <<'PY'
import sys
print("python", sys.version.split()[0])
import torch
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      "| cap", torch.cuda.get_device_capability() if torch.cuda.is_available() else None)
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0), "| vram GB",
          round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
try:
    import triton
    print("triton", triton.__version__)
except Exception as e:  # noqa: BLE001
    print("triton 缺失:", e)
try:
    import numpy
    print("numpy", numpy.__version__)
except Exception as e:  # noqa: BLE001
    print("numpy 缺失:", e)
PY

echo "== 1/5 numpy / pytest（缺就装） =="
python -c "import numpy" 2>/dev/null || python -m pip install -q numpy -i https://pypi.tuna.tsinghua.edu.cn/simple
python -c "import pytest" 2>/dev/null || python -m pip install -q pytest -i https://pypi.tuna.tsinghua.edu.cn/simple

echo "== 2/5 镜像源（pip / rustup / crates.io 全走国内镜像） =="
if [ "$MIRROR" = "1" ]; then
  export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
  export PIP_TRUSTED_HOST=pypi.tuna.tsinghua.edu.cn
  mkdir -p "$HOME/.pip" && cat > "$HOME/.pip/pip.conf" <<'EOF'
[global]
index-url = https://pypi.tuna.tsinghua.edu.cn/simple
trusted-host = pypi.tuna.tsinghua.edu.cn
timeout = 120
EOF
  export RUSTUP_DIST_SERVER=https://mirrors.tuna.tsinghua.edu.cn/rustup
  export RUSTUP_UPDATE_ROOT=https://mirrors.tuna.tsinghua.edu.cn/rustup/rustup
  mkdir -p "$HOME/.cargo" && cat > "$HOME/.cargo/config.toml" <<'EOF'
[source.crates-io]
replace-with = 'tuna'

[source.tuna]
registry = "sparse+https://mirrors.tuna.tsinghua.edu.cn/crates.io-index/"

[net]
git-fetch-with-cli = true
retry = 3
EOF
  echo "  pip → tuna, rustup → tuna, crates.io → tuna（sparse index）"
fi

echo "== 3/5 Rust 工具链 =="
if ! command -v cargo >/dev/null 2>&1; then
  if [ "$MIRROR" = "1" ]; then
    curl --proto '=https' --tlsv1.2 -sSf \
      https://mirrors.tuna.tsinghua.edu.cn/rustup/rustup/dist/x86_64-unknown-linux-gnu/rustup-init -o /tmp/rustup-init
    chmod +x /tmp/rustup-init
    /tmp/rustup-init -y --default-toolchain stable --profile minimal
  else
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs -o /tmp/rustup-init.sh
    sh /tmp/rustup-init.sh -y --default-toolchain stable --profile minimal
  fi
  # shellcheck disable=SC1091
  source "$HOME/.cargo/env"
fi
cargo --version; rustc --version

echo "== 4/5 编译 Rust 扩展（balatro-fast + jackdaw），约 3–6 分钟 =="
cd "$PRNT"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/balatro-rl-target}"
cargo build --release --manifest-path crates/balatro-fast/Cargo.toml

echo "== 5/5 安装 prnt（--no-deps：别动镜像里的 torch） =="
python -m pip install -e . --no-deps

echo "== 自检 =="
python - <<'PY'
from prnt.env import D_GLOBAL, D_PRIV, D_TOKEN, D_PREVIEW
from prnt import _fast
print(f"D_GLOBAL={D_GLOBAL} D_PRIV={D_PRIV} D_TOKEN={D_TOKEN} D_PREVIEW={D_PREVIEW}")
assert (D_GLOBAL, D_PRIV, D_TOKEN, D_PREVIEW) == (312, 86, 34, 18), "扩展版本不对"
print("combo_probe:", _fast.combo_probe(["j_square"], 4, 1, "SETUP", False)[:3])
print("OK ✅")
PY

echo
echo "单测（可选）： cd $PRNT && python -m pytest tests -q"
echo "开训：        bash $ROOT/scripts/train_stages_start.sh"
