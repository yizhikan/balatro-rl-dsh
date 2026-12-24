# 等到某个 step 就自动停训练（给「退火跑完就断，之后手动续」用）。
# 只读 metrics.jsonl + 到点调 train_stop.ps1，不改训练代码。
param(
    [string]$RunDir = "runs\v33d\b_red\stage1",
    [int64]$UntilStep = 32000000,
    [int]$PollSeconds = 60,
    [int]$MaxMinutes = 180
)

$root = Split-Path -Parent $PSScriptRoot
if (-not [System.IO.Path]::IsPathRooted($RunDir)) { $RunDir = Join-Path $root $RunDir }
$metrics = Join-Path $RunDir "metrics.jsonl"
$deadline = (Get-Date).AddMinutes($MaxMinutes)

Write-Host "[wait] 盯 $metrics，等 step >= $UntilStep 就停训练（最多等 $MaxMinutes 分钟）"
while ((Get-Date) -lt $deadline) {
    if (-not (Test-Path $metrics)) { Start-Sleep -Seconds $PollSeconds; continue }
    $last = Get-Content $metrics -Tail 1 -ErrorAction SilentlyContinue
    if ($last) {
        try {
            $step = [int64](($last | ConvertFrom-Json).step)
        } catch { $step = 0 }
        if ($step -ge $UntilStep) {
            Write-Host "[wait] step=$step >= $UntilStep @ $(Get-Date -Format 'HH:mm:ss') → 停训练"
            & (Join-Path $root "scripts\train_stop.ps1") -RunDir $RunDir
            exit 0
        }
    }
    Start-Sleep -Seconds $PollSeconds
}
Write-Host "[wait] 超时（$MaxMinutes 分钟）没等到 $UntilStep，脚本退出，训练照常跑"
