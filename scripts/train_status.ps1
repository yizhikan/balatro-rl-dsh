<#
.SYNOPSIS
  查看训练状态（只读）。支持单次运行（train_start.ps1）和阶段链（train_stages_start.ps1）。
#>
param([string]$RunDir = "")

$root = Split-Path -Parent $PSScriptRoot
$logDir = Join-Path $root "logs"
$pidFile = Join-Path $logDir "train.pid"
$venvPy = Join-Path $root "external\PRNT\.venv\Scripts\python.exe"

"=== 进程 ==="
if (Test-Path $pidFile) {
    $p = Get-Content $pidFile -ErrorAction SilentlyContinue | Select-Object -First 1
    $proc = if ($p) { Get-Process -Id $p -ErrorAction SilentlyContinue } else { $null }
    if ($proc) {
        "  主进程 PID={0}  {1}  优先级={2}  CPU={3:N0}s  内存={4:N0}MB" -f `
            $proc.Id, $proc.ProcessName, $proc.PriorityClass, $proc.CPU, ($proc.WorkingSet64 / 1MB)
    } else { "  PID 文件存在但进程已退出（PID=$p）" }
} else { "  没有 PID 文件（未启动？）" }

$stageOfProc = ""
$runOfProc = ""
$logOfProc = ""
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {
    $_.CommandLine -like '*prnt.train*' -or $_.CommandLine -like '*train_auto*' -or $_.CommandLine -like '*train_stages*'
} | ForEach-Object {
    $c = $_.CommandLine
    if ($c -match '--run-dir\s+"([^"]+)"') { $runOfProc = $Matches[1] }
    elseif ($c -match '--run-dir\s+(\S+)') { $runOfProc = $Matches[1] }
    if ($c -match 'runs\\v3\\([a-z_]+)\\seed(\d+)\\stage(\d)') { $stageOfProc = "v3_$($Matches[1])_seed$($Matches[2])_stage$($Matches[3])" }
    elseif ($c -match 'runs\\v3\\([a-z_]+)\\stage(\d)') { $stageOfProc = "v3_$($Matches[1])_stage$($Matches[2])" }
    elseif ($c -match 'runs\\v2\\([a-z_]+)\\stage(\d)') { $stageOfProc = "v2_$($Matches[1])_stage$($Matches[2])" }
    elseif ($c -match 'runs\\v2\\stage(\d)') { $stageOfProc = "v2_stage$($Matches[1])" }
    elseif ($c -match 'runs\\stage(\d)') { $stageOfProc = "stage$($Matches[1])" }
    if ($c -match 'train_stages') { $role = "编排器" } elseif ($c -match 'train_auto') { $role = "auto" } else { $role = "训练" }
    $kind = if ($c -like '*tools\python312*') { $role } else { "$role-蹦床" }
    "  {0} PID={1} 优先级={2}" -f $kind, $_.ProcessId, (Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue).PriorityClass
}
if ($stageOfProc) { $logOfProc = Join-Path $logDir "$stageOfProc.log" }

# ---- 阶段链状态 ----
$stFiles = Get-ChildItem $logDir -Filter "stages*state.json" -ErrorAction SilentlyContinue
foreach ($f in $stFiles) {
    $stFile = $f.FullName
    "`n=== 阶段链（$($f.Name)）==="
    $j = Get-Content $stFile -Raw | ConvertFrom-Json
    "  链开始: $($j.chain_started)  配方: $($j.recipe)"
    foreach ($p in $j.stages.PSObject.Properties) {
        $s = $p.Value
        $extra = if ($s.step) { "step={0:N0} / {1:N0}" -f [int64]$s.step, [int64]$s.total } else { "total={0:N0}" -f [int64]$s.total }
        $el = if ($s.elapsed_min) { "  {0} 分钟" -f $s.elapsed_min } else { "" }
        "  {0}: {1,-14} {2}{3}" -f $p.Name, $s.status, $extra, $el
    }
}

# ---- 进度（默认取“正在跑的 run dir”，否则用 -RunDir / stage1）----
if (-not $RunDir) {
    if ($runOfProc) { $RunDir = $runOfProc }
    elseif ($stageOfProc -match '^v3_(.+)_seed(\d+)_stage(\d)$') { $RunDir = "runs\v3\$($Matches[1])\seed$($Matches[2])\stage$($Matches[3])" }
    elseif ($stageOfProc -match '^v2_(.+)_stage(\d)$') { $RunDir = "runs\v2\$($Matches[1])\stage$($Matches[2])" }
    elseif ($stageOfProc) { $RunDir = "runs\$stageOfProc" }
    else { $RunDir = "runs\stage1" }
}
if (-not [System.IO.Path]::IsPathRooted($RunDir)) { $RunDir = Join-Path $root $RunDir }
$runDirAbs = [System.IO.Path]::GetFullPath($RunDir)

"`n=== 训练进度 ($([System.IO.Path]::GetFileName($runDirAbs))) ==="
$ckpt = Join-Path $runDirAbs "latest.pt"
$cfg = Join-Path $runDirAbs "config.json"
if (Test-Path $ckpt) {
    $info = & $venvPy -c @"
import torch
c = torch.load(r'$ckpt', map_location='cpu', weights_only=False)
print(c['global_step'], c['update_idx'], c.get('lr_scale', 1.0))
"@ 2>$null
    if ($info) {
        $parts = $info.Trim() -split '\s+'
        $step = [int64]$parts[0]; $upd = [int]$parts[1]; $lrs = [double]$parts[2]
        $total = 0
        if (Test-Path $cfg) { $total = (Get-Content $cfg -Raw | ConvertFrom-Json).total_steps }
        $pct = if ($total -gt 0) { 100.0 * $step / $total } else { 0 }
        "  latest.pt : step={0:N0}  update={1}  lr_scale={2:F3}  进度={3:F1}% (总 {4:N0} 步)" -f $step, $upd, $lrs, $pct, $total
        "  修改时间  : {0}" -f (Get-Item $ckpt).LastWriteTime.ToString("yyyy-MM-dd HH:mm:ss")
    }
    $bak = Join-Path $runDirAbs "latest.bak.pt"
    if (Test-Path $bak) { "  备份      : latest.bak.pt  {0} MB" -f [math]::Round((Get-Item $bak).Length / 1MB, 1) }
} else { "  还没有检查点（$ckpt）" }

# ---- 日志尾部 ----
$logCand = @()
if ($logOfProc) { $logCand += $logOfProc }
$logCand += (Join-Path $logDir "train.out.log")
$logCand += (Join-Path $logDir "stages.out.log")
$shown = $false
foreach ($lg in $logCand) {
    if (Test-Path $lg) {
        "`n=== 日志尾部（$([System.IO.Path]::GetFileName($lg))）==="
        Get-Content $lg -Tail 7 | ForEach-Object { "  " + $_ }
        $shown = $true
        break
    }
}
if (-not $shown) { "`n=== 日志 ===`n  （没找到日志文件）" }

"`n=== GPU ==="
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader 2>&1 | ForEach-Object { "  " + $_ }
