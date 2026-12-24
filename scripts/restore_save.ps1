<#
.SYNOPSIS
  把 Balatro 存档恢复到指定备份（默认取最新的一份备份）。

.DESCRIPTION
  对应场景：真游戏仲裁在游戏里开过几局，会改动 settings.jkr / save.jkr / profile.jkr /
  meta.jkr。本脚本先把**当前**状态另存一份（backups\balatro-save-<时间>-before-restore），
  再从备份还原，所以任何一步都可以反悔。

  注意：Balatro 有 Steam 云存档。建议**先关掉 Steam** 再还原，否则可能弹「云存档冲突」；
  若弹出来，选「使用本地文件」即可。

.EXAMPLE
  .\scripts\restore_save.ps1                     # 用最新备份还原
  .\scripts\restore_save.ps1 -Backup backups\balatro-save-20261215-0800
#>
param([string]$Backup = "")

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$appData = Join-Path $env:APPDATA "Balatro"
$bkRoot = Join-Path $root "backups"

if (Get-Process Balatro -ErrorAction SilentlyContinue) { throw "游戏正在运行，请先关闭 Balatro。" }
$steam = Get-Process steam -ErrorAction SilentlyContinue
if ($steam) { Write-Host "⚠️ Steam 正在运行：还原后可能弹「云存档冲突」，选「使用本地文件」即可。" -ForegroundColor Yellow }

if (-not $Backup) {
    $latest = Get-ChildItem $bkRoot -Directory | Sort-Object Name -Descending | Select-Object -First 1
    if (-not $latest) { throw "backups 目录里没有备份。" }
    $Backup = $latest.FullName
}
if (-not [System.IO.Path]::IsPathRooted($Backup)) { $Backup = Join-Path $root $Backup }
if (-not (Test-Path $Backup)) { throw "找不到备份: $Backup" }

# 先把当前状态另存
$pre = Join-Path $bkRoot ("balatro-save-{0}-before-restore" -f (Get-Date -Format "yyyyMMdd-HHmm"))
Copy-Item $appData $pre -Recurse -Force
Write-Host "当前状态已另存: $pre" -ForegroundColor Cyan

# 还原（只覆盖备份里存在的文件）
$n = 0
Get-ChildItem $Backup -Recurse -File | ForEach-Object {
    $rel = $_.FullName.Substring($Backup.Length).TrimStart('\')
    $dst = Join-Path $appData $rel
    New-Item -ItemType Directory -Force -Path (Split-Path $dst -Parent) | Out-Null
    Copy-Item $_.FullName $dst -Force
    $n++
}
Write-Host "已从备份还原 $n 个文件: $Backup" -ForegroundColor Green
Write-Host "（要反悔：把 $pre 里的文件拷回 $appData 即可）"
