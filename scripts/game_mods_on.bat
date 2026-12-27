@echo off
rem 一键开启 Balatro 的 mod（Lovely 注入器 + Steamodded + BalatroBot）
rem 点一下就行；之后启动游戏（Steam），BalatroBot 会监听 127.0.0.1:12346
rem 注意：mod 生效后 BalatroBot 会静音 + 4 倍速 + 关特效；想正常玩请点 game_mods_off.bat
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0game_mods.ps1" -On
echo.
pause
