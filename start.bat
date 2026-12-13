@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo [Socratic-EduAgent] 正在检查并清理旧的 8000 端口驻留进程...
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }"
if exist "%LOCALAPPDATA%\Python\bin\python.exe" (
    "%LOCALAPPDATA%\Python\bin\python.exe" app.py
) else (
    python app.py
)
pause
