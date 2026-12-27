@echo off
rem 一键关闭 Balatro 的 mod（回到原版玩法；Mods 目录保留，随时能开回来）
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0game_mods.ps1" -Off
echo.
pause
