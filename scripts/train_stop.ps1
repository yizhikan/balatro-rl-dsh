<#
.SYNOPSIS
  停止脱离 DSH 运行的训练（强杀进程树）。

  安全性：检查点是原子写入（.tmp + fsync + os.replace）并保留 latest.bak.pt，
  所以任何时候强杀都不会损坏 latest.pt；最多丢失「上次检查点之后」的进度。
#>
param([string]$RunDir = "runs\stage1")

$root = Split-Path -Parent $PSScriptRoot
if (-not [System.IO.Path]::IsPathRooted($RunDir)) { $RunDir = Join-Path $root $RunDir }
$runDirAbs = [System.IO.Path]::GetFullPath($RunDir)
$logDir = Join-Path $root "logs"
$pidFile = Join-Path $logDir "train.pid"

$killed = 0
if (Test-Path $pidFile) {
    $p = Get-Content $pidFile -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($p -and (Get-Process -Id $p -ErrorAction SilentlyContinue)) {
        & taskkill.exe /PID $p /T /F 2>&1 | ForEach-Object { "  " + $_ }
        $killed++
    }
}
# 兜底：清掉任何残留的 prnt.train 子进程
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*prnt.train*' } | ForEach-Object {
    & taskkill.exe /PID $_.ProcessId /T /F 2>&1 | ForEach-Object { "  " + $_ }
    $killed++
}
Remove-Item $pidFile -ErrorAction SilentlyContinue

"已停止（处理了 $killed 个进程）"

$ckpt = Join-Path $runDirAbs "latest.pt"
if (Test-Path $ckpt) {
    "最新检查点: latest.pt  {0:yyyy-MM-dd HH:mm:ss}  {1} MB（完好，可直接续训）" -f `
        (Get-Item $ckpt).LastWriteTime, [math]::Round((Get-Item $ckpt).Length / 1MB, 1)
    "续训：再跑一次 .\scripts\train_start.ps1（会自动 --resume）"
}
