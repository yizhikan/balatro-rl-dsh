@echo off
rem Balatro 助手无黑框启动 —— 只弹置顶小窗，不留终端窗口
rem 双击即可：自动【开 mod → 开游戏 → 等 BalatroBot → 弹小窗】；关掉小窗即退出
rem 日志（出问题时排查用）：logs\copilot_gui.txt（pythonw 没控制台，由程序自己写）
rem 要带终端看日志：scripts\run_copilot_debug.bat（等于原来的行为）
rem 参数跟以前一样加在后面：--deck BLUE --stake GOLD / --checkpoint <pt> / --no-boot / --demo / --auto / --loop-gui
setlocal
cd /d "%~dp0.."
set PYW=external\PRNT\.venv\Scripts\pythonw.exe
if not exist "%PYW%" (
  echo [ERROR] 找不到 %PYW%
  pause
  exit /b 1
)
if not exist logs mkdir logs
start "" "%PYW%" -m copilot %*
endlocal
