<#
.SYNOPSIS
  开关 Balatro 的 mod（Lovely 注入器 + Steamodded + BalatroBot），用于在
  「正常玩原版」和「跑真游戏仲裁」之间切换。

.DESCRIPTION
  -Off  : 把 Lovely 的 winmm.dll 改名为 winmm.dll.off → 游戏注入器不加载，
          Steamodded / BalatroBot 也就不会生效 → 原版体验。
          （Mods 目录原封不动留着，随时能开回来）
  -On   : 改回 winmm.dll → mod 恢复（BalatroBot 会接管并改变游戏设置）。
  -Status（默认）: 只看当前状态。

.EXAMPLE
  .\scripts\game_mods.ps1 -Off      # 正常玩
  .\scripts\game_mods.ps1 -On       # 恢复 mod（做真游戏仲裁时用）
#>
param(
    [switch]$On,
    [switch]$Off
)

$ErrorActionPreference = "Stop"
$game = "D:\SteamLibrary\steamapps\common\Balatro"
$dll = Join-Path $game "winmm.dll"
$dllOff = Join-Path $game "winmm.dll.off"
$mods = Join-Path $env:APPDATA "Balatro\Mods"

function Get-ModsStatus {
    "=== Balatro mod 状态 ==="
    "  注入器 winmm.dll      : " + (Test-Path $dll)
    "  注入器 winmm.dll.off  : " + (Test-Path $dllOff)
    "  Mods\smods            : " + (Test-Path (Join-Path $mods "smods"))
    "  Mods\balatrobot       : " + (Test-Path (Join-Path $mods "balatrobot"))
    $running = Get-Process Balatro -ErrorAction SilentlyContinue
    "  游戏是否在运行        : " + $(if ($running) { "是（改 mod 前需要先关掉游戏）" } else { "否" })
    if (Test-Path $dll) {
        ""
        "  ⚠️ mod 已启用：启动游戏时 BalatroBot 会静音 + 4 倍速 + 关阴影/泛光 + 跳过教程，并监听 127.0.0.1:12346"
        "     想正常玩请执行: .\scripts\game_mods.ps1 -Off"
    } else {
        ""
        "  ✅ 当前是原版模式（mod 已停用）"
        "     要做真游戏仲裁请执行: .\scripts\game_mods.ps1 -On"
    }
}

if ($On) {
    if (Get-Process Balatro -ErrorAction SilentlyContinue) { throw "游戏正在运行，请先关闭 Balatro 再切换 mod。" }
    if (-not (Test-Path $dllOff)) { throw "找不到 $dllOff —— 注入器可能从未安装或被删除。" }
    Move-Item $dllOff $dll -Force
    "已启用 mod（winmm.dll 已恢复）→ 可做真游戏仲裁：BALATROBOT_HEADLESS=1 BALATROBOT_FAST=1 启动游戏"
    Get-ModsStatus
    exit 0
}

if ($Off) {
    if (Get-Process Balatro -ErrorAction SilentlyContinue) { throw "游戏正在运行，请先关闭 Balatro 再切换 mod。" }
    if (Test-Path $dll) {
        Move-Item $dll $dllOff -Force
        "已停用 mod（winmm.dll → winmm.dll.off），可以正常玩原版了。"
    } else {
        "mod 本来就已停用。"
    }
    Get-ModsStatus
    exit 0
}

Get-ModsStatus
