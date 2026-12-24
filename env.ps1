# Balatro RL 项目环境脚本 —— dot-source 使用:  . .\env.ps1
$root = "D:\DSH Desktop\workplace\balatro-rl"
$env:UV_CACHE_DIR          = "$root\tools\uv-cache"
$env:UV_PYTHON_INSTALL_DIR = "$root\tools\uv-python"
$env:UV_TOOL_DIR           = "$root\tools\uv-tools"
$env:PIP_CACHE_DIR         = "$root\tools\pip-cache"
$env:CARGO_HOME            = "$root\tools\cargo"
$env:RUSTUP_HOME           = "$root\tools\rustup"
$env:RUSTUP_DIST_SERVER    = "https://mirror.sjtu.edu.cn/rust-static"
$env:RUSTUP_UPDATE_ROOT    = "https://mirror.sjtu.edu.cn/rust-static/rustup"
$env:CARGO_TARGET_DIR      = "$root\tools\cargo-target"
$env:UV_PYTHON_DOWNLOADS   = "never"
# 国内镜像（pypi 官方在这台机器上很慢）
$env:UV_DEFAULT_INDEX      = "https://pypi.tuna.tsinghua.edu.cn/simple"
$env:PATH = "$root\tools\python312;$root\tools\python312\Scripts;$root\tools\cargo\bin;$env:PATH"
Write-Host "env ready:  python=$( & "$root\tools\python312\python.exe" --version )  uv=$( & "$root\tools\python312\Scripts\uv.exe" --version )"



