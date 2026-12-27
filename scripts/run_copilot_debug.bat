@echo off
rem Balatro 助手**带终端**启动 —— 这个黑框会一直显示日志，方便排查
rem 平时用 run_copilot.bat（无黑框）；这个只在要看日志/看报错时用
rem 常用参数：--deck BLUE --stake GOLD / --checkpoint <pt> / --no-boot / --console / --demo
setlocal
cd /d "%~dp0.."
set PY=external\PRNT\.venv\Scripts\python.exe
if not exist "%PY%" (
  echo [ERROR] 找不到 %PY%
  pause
  exit /b 1
)
"%PY%" -m copilot %*
if errorlevel 1 pause
endlocal
