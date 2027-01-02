@echo off
rem Double-click to open the NIFTY 500 momentum backtest. Close this window to stop it.
cd /d "%~dp0..\.."
python -m strategy_lab.momentum500.serve %*
pause
