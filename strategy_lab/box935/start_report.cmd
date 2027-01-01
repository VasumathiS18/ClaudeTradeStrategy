@echo off
rem Double-click to open the 09:35 box report. Close this window to stop it.
cd /d "%~dp0..\.."
python -m strategy_lab.box935.serve %*
pause
