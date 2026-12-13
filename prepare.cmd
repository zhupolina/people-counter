@echo off
setlocal
cd /d "%~dp0"
py -3.11 -B "%~dp0prepare.py"
if errorlevel 1 (
    echo Setup failed. See the message above and README.md.
    pause
    exit /b 1
)
pause
