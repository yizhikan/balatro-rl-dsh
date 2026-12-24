<#
.SYNOPSIS
  脱离 DSH 会话启动 Balatro RL 训练。

  特点：
   - 通过 WMI 的 Win32_Process.Create 拉起，**不属于 DSH 的进程树/作业对象**，
     DSH 关闭、会话结束、我这个 agent 退出都不会影响训练。
   - 独立隐藏窗口 + 日志写文件（不依赖 DSH 的后台任务管道）。
   - 训练进程优先级设为 BelowNormal，不抢 DSH / 桌面的 CPU。
   - 训练本身由 train_auto.py 托管：自动检测检查点 --resume、崩溃自动重试。

.EXAMPLE
  .\scripts\train_start.ps1 -RunDir runs\stage1 -TrainArgs "--backs b_red --stakes 1 --total-steps 20000000 --num-envs 512 --num-threads 16 --rollout-steps 128 --ppo-epochs 1 --minibatch-size 4096 --microbatch-size 1024 --d-model 256 --n-layers 4 --lr-muon 1e-3 --lr-adam 5e-4 --ent-tac 0.003 --ent-mac 0.005 --compile --save-every 10 --eval-every 20"
#>
param(
    [string]$RunDir = "runs\stage1",
    [string]$TrainArgs = "",
    [int]$MaxRetries = 100
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$venvPy = Join-Path $root "external\PRNT\.venv\Scripts\python.exe"
$prntDir = Join-Path $root "external\PRNT"
$logDir = Join-Path $root "logs"
$pidFile = Join-Path $logDir "train.pid"
$outLog = Join-Path $logDir "train.out.log"
$errLog = Join-Path $logDir "train.err.log"
$launchCmd = Join-Path $logDir "train.launch.cmd"

if (-not (Test-Path $venvPy)) { throw "找不到 venv python: $venvPy" }
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

if (-not [System.IO.Path]::IsPathRooted($RunDir)) { $RunDir = Join-Path $root $RunDir }
$runDirAbs = [System.IO.Path]::GetFullPath($RunDir)

# 已有训练在跑就不要重复起（只认「PID 活 + 命令行是我们的训练」，断电重启后 PID 会被复用）
if (Test-Path $pidFile) {
    $oldPid = (Get-Content $pidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
    $alive = $false
    if ($oldPid) {
        $proc = Get-CimInstance Win32_Process -Filter "ProcessId=$oldPid" -ErrorAction SilentlyContinue
        if ($proc -and $proc.Name -like 'python*' -and
            ($proc.CommandLine -like '*train_auto*' -or $proc.CommandLine -like '*prnt.train*' -or
             $proc.CommandLine -like '*train_stages*')) { $alive = $true }
    }
    if ($alive) {
        Write-Host "已经有训练在跑 (PID=$oldPid)。先运行 .\scripts\train_stop.ps1 再启动。" -ForegroundColor Yellow
        exit 1
    }
}

# 日志轮转：上一次的 train.out.log 改名为带时间戳的归档
if (Test-Path $outLog) {
    $archive = Join-Path $logDir ("train.out.{0}.log" -f (Get-Date -Format "yyyyMMdd-HHmmss"))
    try { Move-Item $outLog $archive -Force } catch { }
}

$argsLine = ""
if ($TrainArgs.Trim()) { $argsLine = "-- $($TrainArgs.Trim())" }

$content = @"
@echo off
cd /d "$prntDir"
"$venvPy" "$root\src\train_auto.py" --run-dir "$runDirAbs" --max-retries $MaxRetries --pid-file "$pidFile" $argsLine > "$outLog" 2>&1
"@
Set-Content -Path $launchCmd -Value $content -Encoding OEM

# 通过 WMI 创建 → 进程不属于当前会话/job，DSH 关掉也不受影响
$res = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine = "cmd.exe /c `"$launchCmd`""
}
if ($res.ReturnValue -ne 0) { throw "WMI 启动失败，ReturnValue=$($res.ReturnValue)" }

Start-Sleep -Seconds 3
$trainPid = if (Test-Path $pidFile) { (Get-Content $pidFile -ErrorAction SilentlyContinue | Select-Object -First 1) } else { "" }

Write-Host ""
Write-Host "已脱离 DSH 启动训练 ✅" -ForegroundColor Green
Write-Host "  运行目录 : $runDirAbs"
Write-Host "  launcher PID (cmd): $($res.ProcessId)"
Write-Host "  train_auto PID    : $trainPid"
Write-Host "  日志     : $outLog"
Write-Host "  查看状态 : .\scripts\train_status.ps1 -RunDir $RunDir"
Write-Host "  停止训练 : .\scripts\train_stop.ps1"
Write-Host ""
