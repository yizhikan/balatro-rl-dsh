# 把助手打包成「别人没环境也能一键打开」的**小**包（PyInstaller onedir，不带 torch）
#
# 为什么不带 torch：光 `torch_cpu.dll` 就 295MB（CUDA 版 3GB），
# 而推理只需要「一次前向」。所以模型走 **ONNX + onnxruntime**（~40MB）：
#   · 权重  v6_onnx/model.onnx（17.7MB）+ 宏观头 v6_onnx/macro_head.onnx（11.7MB）
#           ——和 .pt 数值一致，见 scripts/verify_onnx_parity.py / scripts/verify_v6_play.py
#   · 运行时 onnxruntime + numpy + PySide6（精简 Qt）+ jackdaw/prnt 的 .pyd（7MB）
#   · 游戏侧 mod 三件套（tools\mods，~3MB）
# 目标：整包 ~200MB 上下、压缩后 ~90MB（对比：带 torch 的版本 600MB~2.5GB）。
#
# 前提（首次）：
#   external\PRNT\.venv\Scripts\python.exe -m pip install pyinstaller onnxruntime
#   （torch 只在「导出 ONNX」时用得到：scripts\export_onnx_policy.py / export_onnx_macro.py）
#
# 用法：  powershell -File scripts\build_copilot.ps1 [-OnnxDir models\v6_onnx] [-Name BalatroAssistant]
# 产物：  dist\BalatroAssistant\  （BalatroAssistant.exe + run.bat + 权重 + mods + 使用说明.txt）
#
param(
    [string]$OnnxDir = "models\v6_onnx",
    [string]$Name = "BalatroAssistant",
    [switch]$Console              # 调试用：保留黑框（能看到报错）
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root "external\PRNT\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "找不到 venv python: $py" }
$onnx = Join-Path $root (Join-Path $OnnxDir "model.onnx")
if (-not (Test-Path $onnx)) {
    throw "找不到 ONNX 权重: $onnx`n先导出： $py scripts\export_onnx_policy.py --checkpoint <ckpt.pt> --out $OnnxDir\model.onnx"
}

# 1) 入口脚本（PyInstaller 要一个 .py，不是包）
$entry = Join-Path $root "copilot\__pyinstaller_entry.py"
@'
from copilot.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main())
'@ | Set-Content -LiteralPath $entry -Encoding UTF8

# 2) 打包
$mode = if ($Console) { "--console" } else { "--windowed" }
$argsList = @(
    "--noconfirm", "--clean",
    "--name", $Name, "--onedir", $mode,
    "--paths", $root,
    "--paths", (Join-Path $root "external\PRNT\src"),
    # 只收运行时真要的东西
    "--collect-binaries", "jackdaw",
    "--hidden-import", "jackdaw.core",
    "--hidden-import", "jackdaw.engine",
    "--hidden-import", "jackdaw.bridge",
    "--collect-binaries", "prnt",
    "--hidden-import", "prnt.env",
    "--hidden-import", "prnt.live_steam",
    "--hidden-import", "onnxruntime",
    "--hidden-import", "copilot.onnx_policy",
    "--hidden-import", "copilot.macro",
    "--hidden-import", "copilot.ui_qt"
)
# 数据文件：JSON 表 + ONNX 权重（有才加）。落点和仓库里的相对路径一致
# （`models\v6_onnx\...` 就打到 `_internal\models\v6_onnx\...`），
# 因为 `copilot/__init__.py` 的 DEFAULT_WEIGHTS 就是按仓库相对路径找权重的。
$onnxDst = $OnnxDir
$data = @(
    "copilot\defs.json;copilot",
    "copilot\names_zh.json;copilot",
    "copilot\ui.html;copilot",
    "$OnnxDir\model.onnx;$onnxDst",
    "$OnnxDir\policy.json;$onnxDst",
    # v6：宏观决策头（有就带；v4 那些权重没有这个文件）
    "$OnnxDir\macro_head.onnx;$onnxDst",
    "$OnnxDir\macro.json;$onnxDst"
)
foreach ($d in $data) {
    $src = ($d -split ";")[0]
    if (Test-Path $src) { $argsList += @("--add-data", $d) }
}
# —— 关键：把 torch 整棵排除（模型走 ONNX）；训练/评测用的模块也都不要 ——
$excludes = @(
    "torch", "torchvision", "torchaudio", "onnx", "onnxscript", "sympy", "scipy",
    "transformers", "datasets", "tensorboard", "matplotlib", "PIL", "pytest",
    "tkinter", "IPython", "notebook", "pandas",
    "jackdaw.cli", "jackdaw.env",
    "prnt.train", "prnt.search", "prnt.replay", "prnt.macro_search", "prnt.evaluate",
    "prnt.model", "prnt.ppo", "prnt.seeds", "prnt.dashboard", "prnt.boss_practice",
    "PySide6.QtNetwork", "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtQuick3D",
    "PySide6.QtOpenGL", "PySide6.QtSql", "PySide6.QtXml", "PySide6.QtTest",
    "PySide6.QtDBus", "PySide6.QtPrintSupport", "PySide6.QtMultimedia", "PySide6.QtWebEngineCore"
)
foreach ($m in $excludes) { $argsList += @("--exclude-module", $m) }
$argsList += $entry

& $py -m PyInstaller @argsList
if ($LASTEXITCODE -ne 0) { throw "PyInstaller 失败（exit $LASTEXITCODE）" }

# 2.5) 手工瘦身：这些是 PySide6 自动带上、但纯文本小窗根本用不到的
$qt = Join-Path $root "dist\$Name\_internal\PySide6"
$junk = @(
    (Join-Path $qt "opengl32sw.dll"),                 # 软渲染 OpenGL 回退 19.7MB（小窗是 raster 绘制，不用 GL）
    (Join-Path $qt "translations"),                   # 99 个翻译文件 6.8MB
    (Join-Path $qt "plugins\imageformats"),           # 不读图片 2.3MB
    (Join-Path $qt "plugins\generic"),                # qtuiotouch 0.1MB
    (Join-Path $qt "plugins\iconengines"),            # svg 图标 0.1MB
    (Join-Path $qt "plugins\platforms\qminimal.dll"),
    (Join-Path $qt "plugins\platforms\qoffscreen.dll")
)
foreach ($j in $junk) { if (Test-Path $j) { Remove-Item $j -Recurse -Force -ErrorAction SilentlyContinue } }

# 3) 游戏侧 mod 三件套（只拷运行要的：Lovely 注入器、smods、balatrobot 的 lua/src）
$dist = Join-Path $root "dist\$Name"
$modsDst = Join-Path $dist "tools\mods"
New-Item -ItemType Directory -Force -Path $modsDst | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $modsDst "lovely") | Out-Null
$dll = "tools\mods\lovely\winmm.dll"
if (Test-Path $dll) { Copy-Item $dll (Join-Path $modsDst "lovely\winmm.dll") -Force }
else { Copy-Item "tools\mods\lovely-windows.zip" (Join-Path $modsDst "lovely-windows.zip") -Force }
Copy-Item "tools\mods\smods-26.1002.0" (Join-Path $modsDst "smods-26.1002.0") -Recurse -Force
New-Item -ItemType Directory -Force -Path (Join-Path $modsDst "balatrobot-1.5.2") | Out-Null
Copy-Item "tools\mods\balatrobot-1.5.2\src" (Join-Path $modsDst "balatrobot-1.5.2\src") -Recurse -Force
Copy-Item "tools\mods\balatrobot-1.5.2\balatrobot.lua" (Join-Path $modsDst "balatrobot-1.5.2\") -Force
Copy-Item "tools\mods\balatrobot-1.5.2\balatrobot.json" (Join-Path $modsDst "balatrobot-1.5.2\") -Force
# balatrobot 里只留 lua + json + LICENSE，别带 python/文档
Copy-Item "tools\mods\balatrobot-1.5.2\LICENSE" (Join-Path $modsDst "balatrobot-1.5.2\") -Force -ErrorAction SilentlyContinue
Get-ChildItem (Join-Path $modsDst "balatrobot-1.5.2") -Force | Where-Object {
    $_.Name -notin @("src", "balatrobot.lua", "balatrobot.json", "LICENSE")
} | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue

# 3.5) 许可/说明（第三方许可是 GPL-3.0 / LGPL-3.0 / MIT …，必须随包带上）
foreach ($f in @("LICENSE", "THIRD_PARTY_NOTICES.md")) {
    if (Test-Path $f) { Copy-Item $f (Join-Path $dist $f) -Force }
}
if (Test-Path "docs\assistant_screenshot.png") {
    New-Item -ItemType Directory -Force -Path (Join-Path $dist "docs") | Out-Null
    Copy-Item "docs\assistant_screenshot.png" (Join-Path $dist "docs\assistant_screenshot.png") -Force
}

# 4) 一键启动脚本 + 使用说明
@"
@echo off
cd /d "%~dp0"
start "" "$Name.exe" %*
"@ | Set-Content -LiteralPath (Join-Path $dist "run.bat") -Encoding ASCII

@'
用法（基本不用手动准备环境）：
1) mod 会自动装：程序启动时自己把三件套装好（缺什么补什么）
     - Lovely 注入器 → 游戏目录 winmm.dll
     - Steamodded     → %APPDATA%\Balatro\Mods\smods
     - BalatroBot     → %APPDATA%\Balatro\Mods\balatrobot
   文件在 tools\mods\（本目录里带的那几个）
2) 游戏装在哪儿也不用填：读 Steam 注册表 + libraryfolders.vdf 自己找；
   装在冷门盘就设环境变量 BALATRO_DIR=<Balatro 目录>
3) 双击 run.bat —— 自动开游戏（steam://rungameid/2379780）、等 BalatroBot、弹出置顶小窗
4) 之后正常打：你走一步，小窗就刷新「下一步建议」；也可以点「一键接管」让模型自己打
   日志在 logs\copilot_gui.txt

这个包是「小包」：模型走 ONNX（onnxruntime），不带 torch。
关掉 mod 回原版： 把游戏目录里的 winmm.dll 改名成 winmm.dll.off
'@ | Set-Content -LiteralPath (Join-Path $dist "使用说明.txt") -Encoding UTF8

Write-Host "完成 → $dist"
$s = Get-ChildItem $dist -Recurse -File | Measure-Object Length -Sum
Write-Host ("  总大小 {0:N1} MB / {1} 个文件" -f ($s.Sum / 1MB), $s.Count)

# 4.5) 打成 zip（GitHub Release 附件就传这个）
$zip = Join-Path $root "dist\$Name.zip"
if (Test-Path $zip) { Remove-Item $zip -Force }
Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::CreateFromDirectory(
    $dist, $zip, [System.IO.Compression.CompressionLevel]::Optimal, $true)
Write-Host ("  zip {0}  {1:N1} MB" -f (Split-Path $zip -Leaf), ((Get-Item $zip).Length / 1MB))

# 5) 打完顺手查一遍有没有夹带密钥/凭据（脚本、训练机密码、ssh 之类）
Write-Host "`n=== 密钥审计 ==="
& $py (Join-Path $root "scripts\audit_bundle.py") "$dist"
if ($LASTEXITCODE -ne 0) { Write-Warning "审计有高危命中，别直接发出去！" }
