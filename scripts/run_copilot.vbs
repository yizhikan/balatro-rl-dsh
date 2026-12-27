' 双击我 → 完全无窗口启动 Balatro 助手（连 .bat 的黑框闪一下都不会有）
' 需要带终端看日志时用 scripts\run_copilot_debug.bat
Dim fso, sh, dir
Set fso = CreateObject("Scripting.FileSystemObject")
Set sh = CreateObject("WScript.Shell")
dir = fso.GetParentFolderName(WScript.ScriptFullName)
sh.Run """" & dir & "\run_copilot.bat""", 0, False
