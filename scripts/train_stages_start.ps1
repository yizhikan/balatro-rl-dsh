<#
.SYNOPSIS
  脱离 DSH 启动「S1 → S6 链式训练」。v2 = **每种牌组一个网络**（难度共享，换牌组才换网络）。

  与 train_start.ps1 的区别：
   - train_start.ps1 跑单次运行（一个 run-dir）
   - 本脚本跑整条六阶段链：stage1 → stage2 → ... → stage6，
     每阶段写入自己的 run dir，起点是上一阶段检查点（stage2 用 stage1 的 best.pt）。
   - v2 配方：`-Deck b_red` 就是「b_red 一个牌组、一个网络」，六阶段的 `--backs` 全是 b_red，
     难度才是共享的（`--stakes all` / `6,7,8,8` / …）。run dir = runs\v2\b_red\stageN
   - `-DeckSteps 120`：把这条链截短到累积 120M 步（会跳过目标步数超过它的阶段）

.EXAMPLE
  .\scripts\train_stages_start.ps1 -Deck b_red              # ⭐ v2：b_red 一个网络，S1→S6
  .\scripts\train_stages_start.ps1 -Recipe v3 -Deck b_red -ToStage 7   # ⭐ v3：S1→S7（1.3B 步）
  .\scripts\train_stages_start.ps1 -Deck b_red -DeckSteps 120   # 只训到 120M 步
  .\scripts\train_stages_start.ps1 -Deck b_red,b_blue       # 两个牌组各一个网络（先后跑）
  .\scripts\train_stages_start.ps1 -Recipe v1 -FromStage 2  # 老 v1 配方（对照）
#>
param(
    [ValidateSet("v1", "v2", "v2-shared", "v3", "v3.1", "v3.2", "v3.3", "v3.3d")][string]$Recipe = "v2",
    [string]$Deck = "b_red",
    [int]$DeckSteps = 0,
    [int]$FromStage = 1,
    [int]$ToStage = 0,
    [int]$TrainSeeds = 1,
    # ── v3.3d（老师在线蒸馏）专用；其它配方忽略 ────────────────────────────────
    [int]$DistillSteps = 0,        # 0 = 用 train_stages.py 的默认（30M）
    [int]$KlSteps = 0,             # 0 = 默认（20M）
    [double]$TeacherEnvFrac = -1,  # <0 = 默认（0.25）
    [double]$FreeWeight = -1,      # <0 = 默认（1.0）
    [double]$ShopWeight = -1       # <0 = 默认（1.0）
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$venvPy = Join-Path $root "external\PRNT\.venv\Scripts\python.exe"
$prntDir = Join-Path $root "external\PRNT"
$logDir = Join-Path $root "logs"
$pidFile = Join-Path $logDir "train.pid"
$outLog = Join-Path $logDir "stages.out.log"
$launchCmd = Join-Path $logDir "train_stages.launch.cmd"

if (-not (Test-Path $venvPy)) { throw "找不到 venv python: $venvPy" }
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

if (Test-Path $pidFile) {
    $oldPid = (Get-Content $pidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
    # 只认「PID 还活着 且 命令行确实是我们的训练」——断电重启后 PID 会被别的进程复用，
    # 光看 PID 存活会误判成「已经有训练在跑」而拒绝启动。
    $alive = $false
    if ($oldPid) {
        $proc = Get-CimInstance Win32_Process -Filter "ProcessId=$oldPid" -ErrorAction SilentlyContinue
        if ($proc -and $proc.Name -like 'python*' -and
            ($proc.CommandLine -like '*train_stages*' -or $proc.CommandLine -like '*train_auto*' -or
             $proc.CommandLine -like '*prnt.train*')) { $alive = $true }
    }
    if ($alive) {
        Write-Host "已经有训练在跑 (PID=$oldPid)。先运行 .\scripts\train_stop.ps1。" -ForegroundColor Yellow
        exit 1
    }
}

if (Test-Path $outLog) {
    $archive = Join-Path $logDir ("stages.out.{0}.log" -f (Get-Date -Format "yyyyMMdd-HHmmss"))
    try { Move-Item $outLog $archive -Force } catch { }
}

# v3 有 7 个阶段（S7 = stake-8 长尾到 1.3B 步），没显式给 -ToStage 就跑满整条链
$isV3 = $Recipe -like "v3*"
$stagesTotal = if ($Recipe -eq "v3.3d") { 1 } elseif ($Recipe -eq "v3.3") { 4 } elseif ($isV3) { 7 } else { 6 }
if ($ToStage -le 0) { $ToStage = $stagesTotal }
$extra = "--recipe $Recipe --from-stage $FromStage --to-stage $ToStage"
if ($Recipe -eq "v2") { $extra += " --decks $Deck" }
if ($isV3) {
    $extra += " --deck $Deck"
    if ($TrainSeeds -gt 1) { $extra += " --train-seeds $TrainSeeds" }
}
if ($DeckSteps -gt 0) { $extra += " --cap-steps $DeckSteps" }
# v3.3d 的蒸馏时间线（不给就用 train_stages.py 里的默认值）
if ($Recipe -eq "v3.3d") {
    if ($DistillSteps -gt 0) { $extra += " --distill-steps $DistillSteps" }
    if ($KlSteps -gt 0) { $extra += " --kl-steps $KlSteps" }
    if ($TeacherEnvFrac -ge 0) { $extra += " --teacher-env-frac $TeacherEnvFrac" }
    if ($FreeWeight -ge 0) { $extra += " --teacher-free-weight $FreeWeight" }
    if ($ShopWeight -ge 0) { $extra += " --teacher-shop-weight $ShopWeight" }
}

$content = @"
@echo off
cd /d "$prntDir"
"$venvPy" "$root\src\train_stages.py" $extra --pid-file "$pidFile" > "$outLog" 2>&1
"@
Set-Content -Path $launchCmd -Value $content -Encoding OEM

$res = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine = "cmd.exe /c `"$launchCmd`""
}
if ($res.ReturnValue -ne 0) { throw "WMI 启动失败，ReturnValue=$($res.ReturnValue)" }

Start-Sleep -Seconds 3
$trainPid = if (Test-Path $pidFile) { (Get-Content $pidFile -ErrorAction SilentlyContinue | Select-Object -First 1) } else { "" }

$firstDeck = ($Deck -split ',')[0].Trim()
Write-Host ""
Write-Host "已脱离 DSH 启动链式训练（$Recipe）S$FromStage → S$ToStage ✅" -ForegroundColor Green
if ($Recipe -eq "v2") {
    Write-Host "  牌组（一个牌组一个网络）: $Deck"
    if ($DeckSteps -gt 0) { Write-Host "  步数上限               : 累积 ${DeckSteps}M 步" }
}
if ($isV3) {
    Write-Host "  牌组（一个牌组一个网络）: $Deck"
    Write-Host "  配方                   : v3（4 层 / 1.3B 步 / 异步 rollout / 金钱规划 / 回退阶梯）"
    Write-Host "  种子数                 : $TrainSeeds（seed42, seed43, ... 顺序跑，跑完按 eval 挑最好）"
    if ($DeckSteps -gt 0) { Write-Host "  步数上限               : 累积 ${DeckSteps}M 步" }
}
Write-Host "  launcher PID (cmd): $($res.ProcessId)"
Write-Host "  orchestrator PID  : $trainPid"
Write-Host "  总日志           : $outLog"
if ($Recipe -eq "v1") {
    Write-Host "  分阶段日志       : $logDir\stage1.log ... stage6.log"
    Write-Host "  run dir          : runs\stageN"
} elseif ($Recipe -eq "v2-shared") {
    Write-Host "  分阶段日志       : $logDir\v2_shared_stage1.log ... v2_shared_stage6.log"
    Write-Host "  run dir          : runs\v2\shared\stageN"
} elseif ($isV3) {
    Write-Host "  分阶段日志       : $logDir\$($Recipe -replace '\.','')_${firstDeck}_stage1.log ... stageN.log"
    Write-Host "  run dir          : runs\$($Recipe -replace '\.','')_$firstDeck\stageN"
} else {
    Write-Host "  分阶段日志       : $logDir\v2_${firstDeck}_stage1.log ... v2_${firstDeck}_stage6.log"
    Write-Host "  run dir          : runs\v2\$firstDeck\stageN"
}
Write-Host "  查看状态         : .\scripts\train_status.ps1"
Write-Host "  停止             : .\scripts\train_stop.ps1"
Write-Host ""
